"""Find a supported annular landing band on an input's existing outer rim.

The rim may be circular, wavy, rectangular or nonconvex. Its definition uses
the actual wire-center geometry and an enclosing annulus, never a filename,
nominal radius, broad interior patch or open tip. It adds no support or metal."""
from dataclasses import dataclass
import math
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from .electrode_region import geometric_origin
from .geometry_io import _polygonal


REVISION = 'explicit_supported_ring_v2'


class RingTargetError(ValueError):
    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


@dataclass
class ExistingRingTarget:
    center_region: object
    support_region: object
    interior: object
    origin: tuple
    grid_um: float
    record: dict

    def edge_intervals(self, a, b, *, search=True):
        # The routing domain is clipped at this annulus' inner boundary. The
        # small tolerance covers overlay roundoff only; the exported endpoint
        # is independently checked against the original supported landing band.
        line = LineString([a, b])
        if self.center_region.distance(line) <= max(1e-8, self.grid_um*1e-3):
            midpoint = line.interpolate(.5, normalized=True)
            if self.center_region.distance(midpoint) <= max(1e-8, self.grid_um*1e-3):
                return [(np.asarray(a), np.asarray(b))]
        return []


def find_existing_ring(support, center_domain, *, wire_clearance_um,
                       grid_um=.001, preferred_depth_um=25., origin=None):
    if grid_um <= 0 or wire_clearance_um <= 0 or preferred_depth_um <= 0:
        raise ValueError('Ring target dimensions must be positive')
    origin = tuple(origin) if origin is not None else geometric_origin(support, grid_um)
    reference = Point(origin)
    candidates = []
    for component in _polygonal(center_domain):
        exterior = Polygon(component.exterior)
        if component.interiors and exterior.contains(reference):
            candidates.append((exterior.area, component, exterior))
    diagnostics = {'revision': REVISION, 'reference_um': list(origin),
                   'wire_clearance_um': wire_clearance_um,
                   'enclosing_wire_center_components': len(candidates),
                   'scope': 'construction target detection; failure is not a global infeasibility proof'}
    for _, component, exterior in sorted(candidates, key=lambda item: -item[0]):
        # A collar shall not swallow a mesh hole or mistake a central mesh
        # cell for the target. Its depth stays below the distance from the
        # *outer exterior* to every hole, guaranteeing an exterior annulus.
        gaps = shapely.distance(component.exterior,
                                np.asarray(list(component.interiors), dtype=object))
        gap = float(np.min(gaps))
        depth = min(preferred_depth_um, .4*gap)
        if not math.isfinite(depth) or depth < 2*grid_um:
            continue
        interiors = [p for p in _polygonal(exterior.buffer(-depth, quad_segs=16))
                     if p.contains(reference)]
        if len(interiors) != 1:
            continue
        interior = interiors[0]
        band = component.difference(interior)
        annuli = [p for p in _polygonal(band) if len(p.interiors) == 1 and
                  Polygon(p.interiors[0]).contains(reference)]
        if len(annuli) != 1:
            continue
        band = annuli[0]
        # Endpoints lie in the center band. This enclosing physical band is
        # used only as a target marker and is always clipped to original S.
        physical = support.intersection(band.buffer(wire_clearance_um, quad_segs=32))
        record = {**diagnostics, 'detected': True,
                  'target_kind': 'existing_outer_support_rim',
                  'center_band_depth_um': depth,
                  'outer_rim_to_nearest_hole_um': gap,
                  'center_band_area_um2': band.area,
                  'center_band_topology': {'components': 1, 'holes': 1},
                  'support_band_area_um2': physical.area,
                  'routing_interior_area_um2': interior.area,
                  'target_is_shared_metal': False, 'added_target_support_um2': 0.,
                  'source_scope': 'inside the detected existing outer rim and the declared electrode-center disk',
                  'shape_assumption': 'enclosing supported annulus; no circularity or radial routing assumption'}
        return ExistingRingTarget(band, physical, interior, origin, grid_um, record)
    raise RingTargetError('No supported outer rim enclosing the device center was found at the requested wire width and margin. Internal holes and open endpoints are not substitutes.',
                          {**diagnostics, 'detected': False,
                           'reason': 'no_resolvable_supported_enclosing_outer_rim'})


def resolve_ring_target(path, support, center_domain, search, *, wire_clearance_um,
                        grid_um, preferred_depth_um=25.):
    """Reconstruct a requested target using only input geometry and settings.

    Circle/polygon define an annular *selection mask*, never new substrate.
    Intersecting it with the original wire-center domain must yield exactly
    one supported enclosing annulus. Ambiguous or broken rings are errors.
    """
    search.validate()
    requested = search.device_center_um
    origin = (tuple(round(float(v)/grid_um)*grid_um for v in requested)
              if requested is not None else geometric_origin(support, grid_um))
    center_record = {'mode': 'explicit' if requested is not None else 'automatic',
                     'requested_um': list(requested) if requested is not None else None,
                     'effective_um': list(origin), 'native_grid_um': grid_um,
                     'rounding': 'nearest_native_grid_tick'}
    if search.target_mode == 'auto':
        target = find_existing_ring(support, center_domain,
            wire_clearance_um=wire_clearance_um, grid_um=grid_um,
            preferred_depth_um=preferred_depth_um, origin=origin)
        target.record.update(selection_mode='auto', device_center=center_record)
        return target
    if search.target_mode == 'circle':
        c = search.target_center_um if search.target_center_um is not None else origin
        # Fine inscribed outline: at most a quarter native-grid chord error.
        r = search.target_radius_um
        angle = math.acos(max(-1., 1-min(.25, grid_um/(4*r))))
        quad = max(32, math.ceil(math.pi/(4*angle))) if angle else 4096
        outline = Point(c).buffer(r, quad_segs=quad).exterior
        mask = outline.buffer(search.target_width_um/2, quad_segs=32)
    elif search.target_mode == 'polygon':
        polygon = Polygon(search.target_polygon_um)
        outline = polygon.exterior
        mask = outline.buffer(search.target_width_um/2, quad_segs=32)
    else:  # An explicitly tagged ring may have any supported shape.
        from .geometry_io import read_support
        marker, _, _ = read_support(path, *search.target_layer)
        mask = marker.buffer(-wire_clearance_um, quad_segs=32)
    clipped = center_domain.intersection(mask)
    reference = Point(origin)
    annuli = [p for p in _polygonal(clipped) if len(p.interiors) == 1 and
              Polygon(p.interiors[0]).contains(reference)]
    diagnostics = {'revision': REVISION, 'selection_mode': search.target_mode,
        'reference_um': list(origin), 'device_center': center_record,
        'wire_clearance_um': wire_clearance_um, 'supported_enclosing_annuli': len(annuli),
        'target_request': {key: getattr(search, key) for key in
            ('target_mode','target_center_um','target_radius_um','target_width_um',
             'target_polygon_um','target_layer')},
        'scope': 'requested supported target; detection failure is not a global infeasibility proof'}
    if len(annuli) != 1:
        raise RingTargetError('The selected target does not define one supported closed rim enclosing the device center. Check its location, selection width or target layer.',
                              {**diagnostics, 'detected': False})
    band = annuli[0]
    interior = Polygon(band.interiors[0])
    physical = support.intersection(band.buffer(wire_clearance_um, quad_segs=32))
    return ExistingRingTarget(band, physical, interior, origin, grid_um,
        {**diagnostics, 'detected': True, 'target_kind': 'explicit_existing_support_ring',
         'center_band_area_um2': band.area, 'support_band_area_um2': physical.area,
         'routing_interior_area_um2': interior.area,
         'center_band_topology': {'components': 1, 'holes': 1},
         'target_is_shared_metal': False, 'added_target_support_um2': 0.,
         'source_scope': 'inside the requested supported ring and the declared electrode-center disk'})
