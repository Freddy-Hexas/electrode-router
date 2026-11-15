"""Export SU8 / Au / SU8-with-electrode-openings masks without rerouting.

Geometry is flattened, unioned on the source native grid, and independently
re-read with exact integer boundary/area comparisons before publishing.
The original routing GDS and all of its metadata remain read-only."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import math
import time
import gdstk
import numpy as np
import pyclipper


REVISION = 'su8_au_open_su8_native_grid_v2'


class _ClippedPaths(list):
    """Keep contours and their hierarchy from the same integer overlay.

    Re-unioning Clipper's rounded intersections is not idempotent: another
    overlay can change one-tick slivers. Reuse the original PolyTree for
    partitioning instead of recomputing topology from its output contours.
    """
    def __init__(self, tree):
        def contours(node):
            for child in node.Childs:
                yield child.Contour
                yield from contours(child)
        super().__init__(contours(tree))
        self.tree = tree


def _integer_paths(polygons, grid):
    paths = []
    for polygon in polygons:
        scaled = np.asarray(polygon.points) / grid
        rounded = np.rint(scaled)
        if (not np.isfinite(scaled).all() or np.max(np.abs(scaled)) >= 2**52 or
                np.max(np.abs(scaled-rounded)) > 1e-3):
            raise ValueError('GDS vertices are off the native integer grid; refusing to change geometry precision')
        path = [(int(x), int(y)) for x, y in rounded]
        area = sum(a[0]*b[1]-b[0]*a[1] for a, b in zip(path, path[1:]+path[:1]))
        if area:
            paths.append(path if area > 0 else path[::-1])
    return paths


def _clip(first, second=(), operation=pyclipper.CT_UNION):
    if not first:
        return []
    clip = pyclipper.Pyclipper()
    clip.AddPaths(first, pyclipper.PT_SUBJECT, True)
    if second:
        clip.AddPaths(second, pyclipper.PT_CLIP, True)
    return _ClippedPaths(clip.Execute2(operation, pyclipper.PFT_NONZERO, pyclipper.PFT_NONZERO))


def _signed_area2(paths):
    return sum(sum(a[0]*b[1]-b[0]*a[1] for a, b in zip(p, p[1:]+p[:1])) for p in paths)


def _boundary(paths):
    from .exact_gds_audit import _segments
    tree = SimpleNamespace(Childs=[SimpleNamespace(Contour=p, IsHole=False, Childs=[]) for p in paths])
    return frozenset(_segments(tree))


def _equal(first, second):
    # The export partition consists of interior-disjoint simple polygons.
    # Equal directed boundary chains imply equal winding everywhere (zero at
    # infinity). Area is an additional exact cross-check. Do not overlay
    # thousands of triangulation diagonals: Clipper intersection rounding can
    # perturb almost-collinear one-tick triangles even for identical masks.
    return _signed_area2(first) == _signed_area2(second) and _boundary(first) == _boundary(second)


def _area_um2(paths, tick_um):
    twice = _signed_area2(paths)
    return abs(twice) * tick_um**2 / 2


def _triangle_masks(polygon, layer, grid):
    """Partition using existing integer vertices, never rounded cut points.

    Constrained triangulation supplies noncrossing diagonals. Adjacent
    triangles are joined only along a full boundary edge when their third
    vertex is new, producing simple polygons without holes. All coordinates
    remain original integer vertices; groups stop below the GDS point limit.
    """
    import shapely
    triangles = shapely.orient_polygons(shapely.constrained_delaunay_triangles(polygon))
    coordinates = shapely.get_coordinates(triangles)
    if not len(coordinates) or len(coordinates) % 4:
        raise ValueError('Cannot partition a material region with holes while preserving its vertices')
    integer = np.rint(coordinates)
    if not np.array_equal(coordinates, integer):
        raise ValueError('Material partitioning created noninteger vertices; refusing to change the native grid')
    points, indices = np.unique(integer.astype(np.int64), axis=0, return_inverse=True)
    faces = indices.reshape(-1, 4)[:, :3]
    count = len(faces)
    # Pair shared edges in NumPy instead of allocating millions of Python
    # edge objects on large repeated GDS structures.
    edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
    edges.sort(axis=1)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    adjacent = np.all(edges[order[:-1]] == edges[order[1:]], axis=1)
    first, second = order[:-1][adjacent], order[1:][adjacent]
    neighbors = np.full((count, 3), -1, dtype=np.int64)
    neighbors.ravel()[first] = second//3
    neighbors.ravel()[second] = first//3
    used = np.zeros(count, dtype=bool)
    for root in range(count):
        if used[root]:
            continue
        a, b, c = map(int, faces[root])
        boundary = {a: b, b: c, c: a}
        used[root] = True
        pending = list(neighbors[root])
        while pending and len(boundary) < 4000:
            face = int(pending.pop())
            if face < 0 or used[face]:
                continue
            a, b, c = map(int, faces[face])
            for left, right, new in ((a, b, c), (b, c, a), (c, a, b)):
                if boundary.get(right) == left and new not in boundary:
                    boundary[right] = new
                    boundary[new] = left
                    used[face] = True
                    pending.extend(neighbors[face])
                    break
        contour = [a := next(iter(boundary))]
        point = boundary[a]
        while point != a:
            contour.append(point)
            point = boundary[point]
        yield gdstk.Polygon(points[contour].astype(float)*grid, layer=layer, datatype=0)


def _material_polygons(paths, layer, grid):
    from shapely.geometry import Polygon
    import shapely
    if isinstance(paths, _ClippedPaths):
        tree = paths.tree
    else:
        clip = pyclipper.Pyclipper()
        clip.AddPaths(paths, pyclipper.PT_SUBJECT, True)
        tree = clip.Execute2(pyclipper.CT_UNION, pyclipper.PFT_NONZERO, pyclipper.PFT_NONZERO)
    def visit(node):
        for child in node.Childs:
            if not child.IsHole:
                holes = [hole.Contour for hole in child.Childs if hole.IsHole]
                if not holes and len(child.Contour) <= 8190:
                    yield gdstk.Polygon(np.asarray(child.Contour, dtype=float)*grid, layer=layer, datatype=0)
                else:
                    geometry = Polygon(child.Contour, holes)
                    # Touching contours can be valid Clipper sets but invalid
                    # OGC polygon rings. Resolve their topology before using
                    # triangulation; final integer set equality remains strict.
                    if not geometry.is_valid:
                        geometry = shapely.make_valid(geometry)
                    pending = [geometry]
                    while pending:
                        part = pending.pop()
                        if part.geom_type == 'Polygon':
                            yield from _triangle_masks(part, layer, grid)
                        elif hasattr(part, 'geoms'):
                            pending.extend(part.geoms)
            yield from visit(child)
    return list(visit(tree))


def export_simulation_gds(source, destination, layers, *, progress=None):
    """Return an audited report; output specs are exactly 10/0, 20/0, 30/0.

    ``layers`` comes from the saved export mapping, including remapped source
    layers. The target-rim marker is incorporated into BOTH SU8 masks.
    """
    started = time.perf_counter()
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    if source == destination:
        raise ValueError('Postprocessing must write a new file and cannot overwrite routing.gds')
    if destination.exists():
        raise FileExistsError('Postprocessing destination already exists; choose a new path')
    support_spec = tuple(layers['support_layer'])
    if len(support_spec) != 2:
        raise ValueError('The support specification must contain layer and datatype')
    metal_layer = layers['metal_layer']
    electrode_layer = layers['electrode_marker_layer']
    target_layer = layers.get('ring_target_layer')
    selected = [support_spec[0], metal_layer, electrode_layer]
    if target_layer is not None:
        selected.append(target_layer)
    if (len(support_spec) != 2 or any(type(v) is not int or not 0 <= v <= 65535
            for v in (*support_spec, *selected)) or len(set(selected)) != len(selected)):
        raise ValueError('Input layer mapping is invalid or overlapping')
    notify = progress or (lambda stage: None)
    notify('Reading the completed routing GDS')
    original_bytes = source.read_bytes()
    input_hash = sha256(original_bytes).hexdigest()
    timings = {}
    with TemporaryDirectory(prefix='simulation_gds_') as temporary:
        local = Path(temporary)/'source.gds'
        local.write_bytes(original_bytes)
        library = gdstk.read_gds(str(local))
        grid = library.precision/library.unit
        if not math.isfinite(grid) or grid <= 0:
            raise ValueError('Invalid GDS native grid')
        tick_um = library.precision*1e6
        # get_polygons applies references and repetitions, retaining holes as
        # GDS cut-line polygons. No geometry from live runs is opened here.
        polygons = [p for top in library.top_level() for p in top.get_polygons()]
        support = [p for p in polygons if (p.layer, p.datatype) == support_spec]
        targets = [p for p in polygons if target_layer is not None and
                   (p.layer, p.datatype) == (target_layer, 0)]
        metals = [p for p in polygons if p.layer == metal_layer]
        openings = [p for p in polygons if p.layer == electrode_layer]
        if not support or not metals or not openings:
            raise ValueError('Support, Au or electrode openings are missing; cannot create the three-layer simulation GDS')
        if target_layer is not None and not targets:
            raise ValueError('The recorded target-rim marker layer is missing')
        metal_ids = {p.datatype for p in metals}
        if metal_ids != {p.datatype for p in openings}:
            raise ValueError('Electrode opening and Au network identifiers differ')
        source_bottom = _integer_paths([*support, *targets], grid)
        source_metal = _integer_paths(metals, grid)
        source_openings = _integer_paths(openings, grid)
        notify('Unioning bottom SU8 from original support and the target rim')
        tick = time.perf_counter()
        expected_bottom = _clip(source_bottom)
        bottom = _material_polygons(expected_bottom, 10, grid)
        timings['bottom_su8_seconds'] = time.perf_counter()-tick
        notify('Unioning Au electrodes and wires')
        tick = time.perf_counter()
        expected_metal = _clip(source_metal)
        metal = _material_polygons(expected_metal, 20, grid)
        timings['au_seconds'] = time.perf_counter()-tick
        notify('Copying SU8 and subtracting all electrode openings')
        tick = time.perf_counter()
        # Union and subtraction in one overlay of original vertices. Feeding
        # an already-rounded union through Clipper again can lose thin slivers
        # even far from the openings.
        expected_top = _clip(source_bottom, source_openings, pyclipper.CT_DIFFERENCE)
        top = _material_polygons(expected_top, 30, grid)
        timings['top_su8_seconds'] = time.perf_counter()-tick
        if not bottom or not metal or not top:
            raise ValueError('A material layer is empty; check the input geometry')
        output = gdstk.Library(unit=library.unit, precision=library.precision)
        cell = output.new_cell('SIMULATION_SU8_AU_SU8')
        # The integer-vertex partition already respects the GDS point limit;
        # no generic fracture/bridge routine can move boundary vertices here.
        cell.add(*bottom, *metal, *top)
        staged = Path(temporary)/'simulation_3layer.gds'
        output.write_gds(str(staged), max_points=8190)
        notify('Independently reading back and checking all three material sets')
        tick = time.perf_counter()
        reread = gdstk.read_gds(str(staged))
        actual_polygons = [p for c in reread.top_level() for p in c.get_polygons()]
        specs = Counter((p.layer, p.datatype) for p in actual_polygons)
        if set(specs) != {(10, 0), (20, 0), (30, 0)}:
            raise ValueError('Postprocessing output must contain exactly 10/0, 20/0 and 30/0')
        if reread.unit != library.unit or reread.precision != library.precision:
            raise ValueError('Postprocessing changed the GDS unit or native grid')
        actual = {layer: _integer_paths([p for p in actual_polygons if p.layer == layer], grid)
                  for layer in (10, 20, 30)}
        for layer, expected in ((10, expected_bottom), (20, expected_metal), (30, expected_top)):
            if not _equal(actual[layer], expected):
                raise ValueError(f'Native-grid set check failed for layer {layer}; output was not published')
        windows_in_support = _clip(source_openings, source_bottom, pyclipper.CT_INTERSECTION)
        if not _equal([*expected_top, *windows_in_support], expected_bottom):
            raise ValueError('Top SU8 and electrode openings do not exactly reconstruct bottom SU8')
        timings['integer_readback_seconds'] = time.perf_counter()-tick
        if sha256(source.read_bytes()).hexdigest() != input_hash:
            raise ValueError('Source routing GDS changed during postprocessing; output was not published')
        result_bytes = staged.read_bytes()
        report = {'passed': True, 'revision': REVISION, 'input_path': str(source),
            'output_path': str(destination), 'input_sha256': input_hash,
            'output_sha256': sha256(result_bytes).hexdigest(),
            'source_unchanged': True, 'new_routing_or_solver_run': False,
            'unit_m': library.unit, 'precision_m': library.precision,
            'native_grid_um': tick_um, 'source_layers': layers,
            'network_count': len(metal_ids), 'electrode_marker_polygon_count': len(openings),
            'output_datatype': 0, 'target_rim_merged_into_both_su8_layers': True,
            'layers': {
                '10/0': {'material': 'SU8_bottom', 'formula': 'union(source_support, target_rim)',
                         'polygon_count': specs[(10, 0)], 'area_um2': _area_um2(expected_bottom, tick_um)},
                '20/0': {'material': 'Au', 'formula': 'union(all_source_metal_networks)',
                         'polygon_count': specs[(20, 0)], 'area_um2': _area_um2(expected_metal, tick_um)},
                '30/0': {'material': 'SU8_top', 'formula': 'SU8_bottom minus source_electrode_markers',
                         'polygon_count': specs[(30, 0)], 'area_um2': _area_um2(expected_top, tick_um)}},
            'checks': {'exact_layer_specs': True, 'native_units_and_grid_preserved': True,
                'bottom_su8_set_equal': True, 'au_set_equal': True, 'top_su8_set_equal': True,
                'electrode_windows_clear_of_top_su8': True, 'integer_vertex_partition': True},
            'verification_method': 'exact directed integer boundary chains and integer signed areas after GDS readback',
            'timings': timings, 'actual_seconds': time.perf_counter()-started,
            'geometry_kind': '2D material masks; assign thickness and z positions in the simulator'}
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation cannot overwrite a historical or concurrent file.
        with destination.open('xb') as stream:
            stream.write(result_bytes)
    notify('Three-layer GDS readback audit passed')
    return report
