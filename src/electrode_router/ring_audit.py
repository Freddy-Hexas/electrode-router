"""Re-read and audit independent rim nets on the actual GDS integer grid.

All containment, functional width, margin and spacing checks below use the
integer audit kernel. Outer-rim detection/topology remains a separate GEOS
cross-check; this is not a formal proof for arbitrary degenerate polygons."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import math
import time
import numpy as np
from shapely.geometry import box
from shapely.strtree import STRtree
from .exact_gds_audit import _read_layer_paths, _union, _paths, _canonical_path, _outside, _filled_overlap, _count_outer, _segments, _segment_index, _nearby_pairs_clear, _network_pair_clear, _certified_marker_center, _center_in_original_paths, _certified_support_disk, _point_in_filled_tree, _verify_width_path, _independent_polygon_topology, _certified_island_envelope, _signed_area2, BOUNDARY_REVISION
from .electrode_region import exported_center_in_disk
from .geometry_io import read_support, _polygonal
from .ring_target import resolve_ring_target


def _geometry_paths(geometry,grid):
    paths=[]
    for polygon in _polygonal(geometry):
        for ring,hole in [(polygon.exterior,False),*[(h,True) for h in polygon.interiors]]:
            points=[tuple(int(round(v/grid)) for v in xy) for xy in list(ring.coords)[:-1]]
            if len(set(points))<3:continue
            if (_signed_area2(points)>0)==hole:points.reverse()
            paths.append(points)
    return paths


def _nearby_network_pairs(networks,gap):
    ids=list(networks)
    if not ids:return
    bounds=[]
    for network in ids:
        points=np.asarray([p for path in _paths(networks[network]['metal']) for p in path])
        low=points.min(axis=0);high=points.max(axis=0)
        bounds.append(box(low[0],low[1],high[0],high[1]))
    tree=STRtree(bounds)
    for index,bounds_geometry in enumerate(bounds):
        x0,y0,x1,y1=bounds_geometry.bounds
        query=box(x0-gap-2,y0-gap-2,x1+gap+2,y1+gap+2)
        for other in tree.query(query):
            if int(other)<index:yield ids[index],ids[int(other)]


def audit_ring_gds(input_gds,output_gds,layers,rules,settings,*,expected_nets=None,progress=None,
                   search=None,symmetry=None):
    started=time.perf_counter();grid=layers['native_grid_um']
    original,input_hash,_=_read_layer_paths(input_gds,grid)
    exported,output_hash,_=_read_layer_paths(output_gds,grid)
    source_key=tuple(layers['support_layer'])
    raw_source=original.get(source_key,[]);source=_union(raw_source)
    if not source:raise ValueError('Missing original support')
    metal_layer=layers['metal_layer'];electrode_layer=layers['electrode_marker_layer']
    contact_layer=layers['ring_contact_layer'];island_layer=layers['island_marker_layer']
    ids=sorted(d for layer,d in exported if layer==metal_layer)
    if expected_nets is not None and len(ids)!=expected_nets:
        raise ValueError('Exported ring net count differs')
    for layer in (electrode_layer,contact_layer,island_layer):
        if sorted(d for current,d in exported if current==layer)!=ids:
            raise ValueError('Electrode, ring contact and island markers do not match metal nets')
    expected=Counter(map(_canonical_path,raw_source))
    for network in ids:expected.update(map(_canonical_path,exported[(island_layer,network)]))
    if Counter(map(_canonical_path,exported.get(source_key,[])))!=expected:
        raise ValueError('Original support changed, or unmarked support was added')
    raw_islands=[path for network in ids for path in exported[(island_layer,network)]]
    source_topology=_independent_polygon_topology(raw_source)
    if raw_islands and _independent_polygon_topology([*raw_source,*raw_islands])!=source_topology:
        raise ValueError('Exported source islands change support topology')
    # Provenance above proves the output is exactly input support plus the
    # marked islands. Reuse its filled union instead of overlaying all raw
    # overlapping input polygons a second time.
    support=_union([*_paths(source),*raw_islands])
    # Reconstruct the target from the INPUT, not the output's target marker or
    # the solver graph. The landing is then checked with integer containment.
    source_geometry,_,_=read_support(input_gds,*source_key)
    clearance=rules.wire_width_um/2+rules.margin_um+settings.numeric_guard_um
    from .ring_router import RingSettings
    search=search or RingSettings();search.validate()
    target=resolve_ring_target(input_gds,source_geometry,source_geometry.buffer(-clearance,quad_segs=32),search,
        wire_clearance_um=clearance,grid_um=grid,preferred_depth_um=rules.collector_clearance_um)
    target_integer=_union(_geometry_paths(target.support_region,grid))
    interior_paths=_geometry_paths(target.interior,grid)
    if not target_integer:raise ValueError('No native-grid original rim target')
    target_markers=exported.get((layers['ring_target_layer'],0),[])
    if not target_markers or _outside(_union(target_markers),source):
        raise ValueError('Target marker is outside original support')
    witness_bytes=Path(layers['wire_width_witness_path']).read_bytes()
    witness=json.loads(witness_bytes)
    if (witness.get('format')!='exact_grid_ring_centerline_v1' or
            witness.get('input_sha256')!=input_hash or witness.get('output_sha256')!=output_hash or
            witness.get('native_grid_um')!=grid):
        raise ValueError('Ring width witness does not bind this input/output/grid')
    if [route.get('network') for route in witness.get('networks',[])]!=ids:
        raise ValueError('Ring width witness net ids differ')
    required_gap=math.ceil(rules.spacing_um/grid-1e-9)
    margin=math.ceil(rules.margin_um/grid-1e-9)
    wire_radius=math.ceil(rules.wire_width_um/(2*grid)-1e-9)
    diameter=math.ceil(rules.electrode_diameter_um/grid-1e-9)
    island_radius=math.ceil((rules.electrode_diameter_um/2+rules.margin_um+settings.numeric_guard_um)/grid-1e-9)
    island_outer=math.ceil(((rules.electrode_diameter_um/2+rules.margin_um+
        settings.numeric_guard_um+max(.002,settings.export_rounding_guard_um))/
        math.cos(math.pi/256)+2*grid)/grid-1e-9)
    source_segments=_segments(source);source_tree=_segment_index(source_segments)
    support_segments=_segments(support);support_tree=_segment_index(support_segments)
    origin_ticks=tuple(int(round(v/grid)) for v in target.origin)
    centers=[];nets={};islands={};checks=[]
    checked_width=0;checked_support=0;checked_original=0
    for ordinal,(network,witness_route) in enumerate(zip(ids,witness['networks']),1):
        if progress and (ordinal==1 or ordinal%5==0):
            progress(f'Independent integer-grid ring-route audit: {ordinal}/{len(ids)}',.88+.09*ordinal/max(1,len(ids)))
        metal=_union(exported[(metal_layer,network)])
        electrode=_union(exported[(electrode_layer,network)])
        contact=_union(exported[(contact_layer,network)])
        island=_union(exported[(island_layer,network)])
        if any(_count_outer(shape)!=1 for shape in (metal,electrode,contact,island)):
            raise ValueError(f'Ring network {network} is disconnected or fragmented')
        if _outside(metal,support):raise ValueError(f'Ring network {network} metal is outside exported support')
        if _outside(electrode,metal):raise ValueError(f'Ring network {network} electrode is outside metal')
        if _outside(contact,metal):raise ValueError(f'Ring network {network} contact is outside metal')
        if _outside(contact,target_integer):raise ValueError(f'Ring network {network} has a false ring contact')
        if not _filled_overlap(island,source):
            raise ValueError(f'Ring network {network} island is detached')
        center2=_certified_marker_center(electrode,diameter)
        if not _center_in_original_paths(center2,raw_source):
            raise ValueError(f'Ring network {network} source is outside original support')
        if not _center_in_original_paths(center2,interior_paths):
            raise ValueError(f'Ring network {network} source is outside requested ring interior')
        if not exported_center_in_disk(center2,origin_ticks,rules.electrode_region_radius_um,grid):
            raise ValueError(f'Ring network {network} electrode is outside the permitted disk')
        if not _certified_support_disk(center2,island,island_radius):
            raise ValueError(f'Ring network {network} lacks its required substrate disk')
        if not _certified_island_envelope(center2,island,island_outer):
            raise ValueError(f'Ring network {network} source island exceeds its envelope')
        centers.append((network,center2))
        points=witness_route.get('points_grid_ticks')
        if (not isinstance(points,list) or len(points)<2 or any(
                not isinstance(p,list) or len(p)!=2 or any(type(v) is not int for v in p) for p in points)):
            raise ValueError(f'Ring network {network} has an invalid path witness')
        points=[tuple(p) for p in points]
        checked_width+=_verify_width_path(points,metal,electrode,contact,wire_radius)
        # Every actual ring route stays in original support. Reuse one source
        # boundary index instead of unioning the whole source for every net.
        if not _point_in_filled_tree(points[0],source):
            raise ValueError(f'Ring network {network} starts outside original support')
        clear,count=_nearby_pairs_clear(list(zip(points[:-1],points[1:])),
            source_segments,source_tree,wire_radius+margin)
        checked_original+=count
        if not clear:raise ValueError(f'Ring network {network} functional path lacks original-support margin')
        segments=_segments(metal)
        if margin:
            clear,count=_nearby_pairs_clear(segments,support_segments,support_tree,margin)
            checked_support+=count
            if not clear:raise ValueError(f'Ring network {network} metal lacks support margin')
        nets[network]={'metal':metal,'segments':segments,'tree':_segment_index(segments)}
        island_segments=_segments(island)
        islands[network]={'metal':island,'segments':island_segments,'tree':_segment_index(island_segments)}
        checks.append({'network':network,'connected':True,'original_rim_contact_verified':True,
                       'functional_width_and_original_support_margin_verified':True})
    distance2=math.ceil(2*rules.minimum_center_spacing_um/grid-1e-9)**2
    for index,(network,center) in enumerate(centers):
        for other,previous in centers[:index]:
            if sum((a-b)**2 for a,b in zip(center,previous))<distance2:
                raise ValueError(f'Ring electrode centers {network}/{other} violate spacing')
    checked_pairs=0
    for network,other in _nearby_network_pairs(nets,required_gap):
        clear,_=_network_pair_clear(nets[network],nets[other],required_gap)
        if not clear:raise ValueError(f'Ring metal nets {network}/{other} violate isolation/spacing')
        checked_pairs+=1
    island_gap=math.ceil(settings.pad_gap_um/grid-1e-9)
    for network,other in _nearby_network_pairs(islands,island_gap):
        clear,_=_network_pair_clear(islands[network],islands[other],island_gap)
        if not clear:raise ValueError(f'Ring substrate islands {network}/{other} violate spacing')
    symmetry_audit={'enabled':False}
    if symmetry is not None and symmetry.enabled:
        from .symmetry import select_symmetry
        from .ring_symmetry import audit_positions
        symmetry.validate()
        selected,_=select_symmetry(source_geometry,np.asarray(target.origin),0,symmetry,grid)
        tolerance=symmetry.tolerance_um if symmetry.tolerance_um is not None else 2*grid
        symmetry_audit={'enabled':True,'selected':selected,
            **audit_positions([[v*grid/2 for v in c] for _,c in centers],target.origin,selected,tolerance)}
        if not symmetry_audit['passed']:
            raise ValueError('Exported electrode centers violate requested hard symmetry')
    return {'passed':True,'revision':'independent_integer_ring_audit_v3',
        'boundary_revision':BOUNDARY_REVISION,
        'input_sha256':input_hash,'output_sha256':output_hash,'native_grid_um':grid,
        'network_count':len(ids),'ring_connection_verified':True,
        'original_support_exactly_preserved':True,'support_provenance_verified':True,
        'only_marked_source_islands_added':True,'added_outer_ring_or_bridges':False,
        'electrode_disks_and_center_spacing_verified':True,'electrode_region_verified':True,
        'device_center_um':list(target.origin),'symmetry':symmetry_audit,
        'electrode_centers_um':[[v*grid/2 for v in c] for _,c in centers],
        'island_envelopes_verified':True,'island_island_spacing_verified':True,
        'functional_wire_width_verified':True,'functional_path_own_substrate_margin_verified':True,
        'all_functional_paths_use_original_support':True,'independent_nets_verified':True,
        'original_target_reconstructed':target.record,'wire_width_witness_sha256':sha256(witness_bytes).hexdigest(),
        'network_pairs_checked':checked_pairs,'nearby_wire_segment_pairs_checked':checked_width,
        'original_support_boundary_segments':len(source_segments),
        'exported_support_boundary_segments':len(support_segments),
        'nearby_original_support_segment_pairs_checked':checked_original,
        'nearby_support_segment_pairs_checked':checked_support,'net_checks':checks,
        'actual_seconds':time.perf_counter()-started,
        'scope':'exported integer-grid electrode-to-original-rim connectivity, functional width, substrate provenance, margin and independent-net spacing; GEOS topology/target cross-check; no exhaustive routing or full manufacturing DRC proof'}
