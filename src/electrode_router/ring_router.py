"""Independent electrode-to-existing-rim nets, without external Pad fanout."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import math
import time
import gdstk
import numpy as np
from shapely.geometry import Point
from shapely.ops import unary_union
from .geometry_io import _polygonal, read_support
from .electrode_region import region_for_navigation
from .island_router import IslandSettings, build_navigation, _route_columns, _select, betti, disk
from .solver_time_policy import validate_time_limit


REVISION = 'explicit_ring_hard_symmetry_center_preference_v4'


@dataclass(frozen=True)
class RingSettings:
    # A budget limits the finite MILP, not geometric verification or a claim
    # about the continuous optimum. None explicitly requests no solve limit.
    optimization_time_limit_s: float | None = 30.0
    candidate_step_um: float | None = None
    routes_per_candidate: int = 1
    lane_half_steps: int = 1
    device_center_um: tuple | None = None
    target_mode: str = 'auto'
    target_center_um: tuple | None = None
    target_radius_um: float | None = None
    target_width_um: float = 20.
    target_polygon_um: list | None = None
    target_layer: tuple | None = None
    prefer_center: bool = False

    def validate(self):
        validate_time_limit(self.optimization_time_limit_s)
        if type(self.prefer_center) is not bool:
            raise ValueError('prefer_center must be a boolean')
        if self.candidate_step_um is not None and (isinstance(self.candidate_step_um, bool) or
                not isinstance(self.candidate_step_um, (int,float)) or
                not math.isfinite(self.candidate_step_um) or self.candidate_step_um <= 0):
            raise ValueError('Candidate step must be finite and positive, or null for automatic')
        for name, minimum in (('routes_per_candidate',1),('lane_half_steps',0)):
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,int) or value<minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}')
        def xy(value, name):
            if (not isinstance(value,(tuple,list)) or len(value)!=2 or any(
                    isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v)
                    for v in value)):
                raise ValueError(f'{name} must contain two finite coordinates in micrometres')
        for name in ('device_center_um','target_center_um'):
            if getattr(self,name) is not None:xy(getattr(self,name),name)
        if self.target_mode not in ('auto','circle','polygon','layer'):
            raise ValueError('Target mode must be auto, circle, polygon or layer')
        for name in ('target_radius_um','target_width_um'):
            value=getattr(self,name)
            if value is None and name=='target_radius_um' and self.target_mode!='circle':continue
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
                raise ValueError(f'{name} must be finite and positive')
        if self.target_mode=='circle' and self.target_width_um>=2*self.target_radius_um:
            raise ValueError('Target width must be less than the circle diameter')
        if self.target_mode=='polygon':
            from shapely.geometry import Polygon
            if not isinstance(self.target_polygon_um,(tuple,list)) or not 3<=len(self.target_polygon_um)<=4096:
                raise ValueError('Target polygon needs 3 to 4096 vertices')
            for value in self.target_polygon_um:xy(value,'target_polygon_um vertex')
            polygon=Polygon(self.target_polygon_um)
            if not polygon.is_valid or polygon.area<=0:
                raise ValueError('Target polygon must be a simple closed outline without crossings')
        if self.target_mode=='layer' and (not isinstance(self.target_layer,(tuple,list)) or
                len(self.target_layer)!=2 or any(type(v) is not int or not 0<=v<=65535 for v in self.target_layer)):
            raise ValueError('Target layer must be [layer, datatype]')


def settings_for_ring(rules, grid_um, search=RingSettings()):
    rules.validate();search.validate()
    spacing=max(rules.minimum_center_spacing_um,
                rules.electrode_diameter_um+rules.spacing_um,
                rules.wire_width_um+rules.spacing_um)
    return IslandSettings(candidate_step_um=search.candidate_step_um or 2*spacing,
        routes_per_candidate=search.routes_per_candidate,lane_half_steps=search.lane_half_steps,
        numeric_guard_um=max(.05,4*grid_um),pad_gap_um=rules.spacing_um,
        navigation_component_exclusion_distance_um=0.,navigation_prune_leaf_length_um=0.,
        anchor_terminal_search_gap_um=0.,external_portal_mode='full_boundary',
        milp_time_limit_s=search.optimization_time_limit_s,export_rounding_guard_um=2*grid_um)


def build_ring_navigation(path,rules,*,support_spec=(10,0),search=RingSettings(),progress=None,
                          diagnostics_callback=None):
    data=read_support(path,*support_spec)
    grid=data[2]['gds_native_precision_m']*1e6
    settings=settings_for_ring(rules,grid,search)
    from .ring_target import resolve_ring_target
    clearance=rules.wire_width_um/2+rules.margin_um+settings.numeric_guard_um
    target=resolve_ring_target(path,data[0],data[0].buffer(-clearance,quad_segs=32),search,
        wire_clearance_um=clearance,grid_um=grid,preferred_depth_um=rules.collector_clearance_um)
    nav=build_navigation(path,rules,layer=support_spec[0],datatype=support_spec[1],
        outlet_mode='existing_ring',settings=settings,progress=progress,
        diagnostics_callback=diagnostics_callback,support_data=data,existing_ring_target=target)
    return nav,settings


def radial_metrics(points,origin):
    radii=[math.dist(point,origin) for point in points]
    total=math.fsum(r*r for r in radii)
    return {'electrode_count':len(radii),'sum_squared_radius_um2':total,
            'mean_radius_um':math.fsum(radii)/len(radii) if radii else None,
            'rms_radius_um':math.sqrt(total/len(radii)) if radii else None,
            'maximum_radius_um':max(radii,default=None)}


def _topology_subset(support,chosen,original_topology,source_orbits):
    final=support.union(unary_union([c['island'] for c in chosen])) if chosen else support
    if betti(final)==original_topology:return chosen,final,0
    accepted=[];current=support
    by_source={c['source_node']:c for c in chosen}
    bundles=([by_source[n] for n in members] for members in source_orbits
             if set(members)<=by_source.keys()) if source_orbits is not None else ([c] for c in chosen)
    for bundle in sorted(bundles,key=lambda b:sum(c['line_length_um'] for c in b)):
        proposal=current.union(unary_union([c['island'] for c in bundle]))
        if betti(proposal)==original_topology:
            accepted.extend(bundle);current=proposal
    return accepted,current,len(chosen)-len(accepted)


def solve_ring(nav,rules,*,settings,search=RingSettings(),progress=None,
               symmetry_report=None,source_orbits=None):
    if nav.ring_target is None:raise ValueError('Existing-ring navigation is required')
    notify=progress or (lambda *args:None)
    started=time.perf_counter();timings={}
    columns,library=_route_columns(nav,rules,settings,notify)
    timings['candidate_generation_seconds']=time.perf_counter()-started
    # A shifted lane must still land on the detected physical rim. Merely
    # ending at a nearby wide region or graph node is insufficient.
    valid=[];rejected=0;target=nav.ring_target
    for route in columns:
        endpoint=Point(route['outlet_um'])
        if (target.support_region.distance(endpoint)>1e-8 or
                target.support_region.boundary.distance(endpoint)<
                    max(rules.wire_width_um/4,2*target.grid_um)+3*target.grid_um):
            rejected+=1;continue
        valid.append(route)
    library.update(ring_landing_rejections=rejected,path_columns=len(valid),
                   nearest_terminal_storage='one_successor_and_terminal_per_node',
                   pad_combinations_generated=0)
    if symmetry_report is not None:
        from .ring_symmetry import routable_orbits
        valid,complete=routable_orbits(valid,source_orbits)
        symmetry_report.update(routable_complete_orbits=len(complete),
            unroutable_orbits=len(source_orbits)-len(complete))
        source_orbits=complete
        library['path_columns']=len(valid)
    tick=time.perf_counter()
    chosen,optimization=_select(valid,rules,settings,notify,
        center_origin=target.origin,optimize_secondary=search.prefer_center,source_orbits=source_orbits,
        presolve=False)
    primary_ids=optimization.pop('primary_candidate_ids',None)
    primary=[valid[i] for i in primary_ids] if primary_ids is not None else list(chosen)
    primary_metrics=radial_metrics([c['source_um'] for c in primary],target.origin)
    timings['conflict_model_and_selection_seconds']=time.perf_counter()-tick
    tick=time.perf_counter()
    original_topology=betti(nav.support)
    chosen,final,removed=_topology_subset(nav.support,chosen,original_topology,source_orbits)
    topology_fallback=False
    if removed and primary_ids is not None:
        # Centrality must not trade a valid count for a topology-changing
        # island union that pairwise conflict rows alone cannot exclude.
        baseline,baseline_support,baseline_removed=_topology_subset(
            nav.support,primary,original_topology,source_orbits)
        score=lambda routes:radial_metrics([c['source_um'] for c in routes],target.origin)['sum_squared_radius_um2']
        if len(baseline)>len(chosen) or (len(baseline)==len(chosen) and score(baseline)<score(chosen)):
            chosen,final,removed=baseline,baseline_support,baseline_removed
            topology_fallback=True
            optimization.update(secondary_incumbent_accepted=False,secondary_proven_optimal=False,
                                secondary_rejected_reason='joint_substrate_topology')
    if removed:
        optimization['finite_model_proven_optimal']=False
        optimization['finite_lower_bound']=len(chosen)
        optimization['secondary_proven_optimal']=False
    region=region_for_navigation(nav,rules).audit(chosen)
    if not region['passed']:raise RuntimeError('Selected electrode lies outside permitted region')
    if symmetry_report is not None:
        from .ring_symmetry import audit_positions
        checked=audit_positions([c['source_um'] for c in chosen],target.origin,
            symmetry_report['selected'],symmetry_report['tolerance_um'])
        if not checked['passed']:raise RuntimeError('Selected electrodes violate hard symmetry')
        symmetry_report.update(construction_metrics=checked,
            retained_complete_orbits=sum(set(m)<=set(c['source_node'] for c in chosen) for m in source_orbits),
            status='pending_export_audit',construction_within_tolerance=True)
    records=[{k:v for k,v in c.items() if k not in ('metal','wire','electrode','island')}
             for c in chosen]
    # Use necessary USER constraints for an upper bound. Construction guards
    # cannot exclude a tighter feasible layout from the continuous problem.
    distance=max(rules.minimum_center_spacing_um,rules.electrode_diameter_um+rules.spacing_um)
    upper=region_for_navigation(nav,rules).packing_upper_bound(distance)
    timings['joint_topology_and_bounds_seconds']=time.perf_counter()-tick
    timings['routing_total_seconds']=time.perf_counter()-started
    return {'revision':REVISION,'status':'pending_export_audit',
        'model':'independent_electrode_to_existing_outer_rim',
        'rules':asdict(rules),'settings':asdict(settings),'search_settings':asdict(search),
        'electrode_region':region,'ring_target':target.record,'outlet_mode':'existing_ring',
        'retained_routes':len(chosen),'routes':records,'_chosen':chosen,'_final_support':final,
        'substrate_topology_before':original_topology,'substrate_topology_after':betti(final),
        'joint_topology_rejected_routes':removed,
        'added_substrate_area_um2':final.area-nav.support.area,
        'candidate_library':library,'optimization':optimization,'timings':timings,
        'center_preference':{'enabled':search.prefer_center,'reference_um':list(target.origin),
            'objective':'minimize_sum_squared_radius_at_fixed_electrode_count',
            'primary_candidate_metrics':primary_metrics,
            'selected_candidate_metrics':radial_metrics([c['source_um'] for c in chosen],target.origin),
            'finite_fixed_count_optimal':bool(optimization.get('secondary_proven_optimal')),
            'topology_fallback':topology_fallback,
            'scope':'secondary preference within the finite candidate library; count, routing, spacing and hard symmetry take priority'},
        'symmetry_layout':symmetry_report or {'enabled':False},
        'continuous_upper_bound':upper['value'] if upper else None,
        'center_distance_upper_bound':upper,'ring_connection_verified':False,
        'pad_connection_verified':False,'route_completion_scope':'electrode_to_existing_ring_pending_export_audit',
        'capacity_scope':'finite constructive search; analytic center-packing upper bound; no continuous routing optimality claim'}


def _add_geometry(cell,geometry,layer,datatype,grid_um):
    for polygon in _polygonal(geometry):
        shell=gdstk.Polygon(np.asarray(polygon.exterior.coords),layer=layer,datatype=datatype)
        holes=[gdstk.Polygon(np.asarray(h.coords)) for h in polygon.interiors]
        pieces=(gdstk.boolean(shell,holes,'not',precision=grid_um,layer=layer,datatype=datatype)
                if holes else [shell])
        for piece in pieces:
            cell.add(*piece.fracture(max_points=4000,precision=grid_um))


def write_ring_gds(input_path,output_path,nav,routing,support_spec=(10,0)):
    output_path=Path(output_path)
    grid=nav.summary['gds_native_precision_m']*1e6
    with TemporaryDirectory(prefix='ring_export_') as temporary:
        source=Path(temporary)/'input.gds';output=Path(temporary)/'output.gds'
        source.write_bytes(Path(input_path).read_bytes())
        lib=gdstk.read_gds(str(source),unit=1e-6);tops=lib.top_level()
        name='EXISTING_RING_ROUTING';names={c.name for c in lib.cells}
        while name in names:name+='X'
        cell=lib.new_cell(name)
        for top in tops:cell.add(gdstk.Reference(top))
        used={p.layer for top in tops for p in top.get_polygons()}
        def allocate(preferred):
            value=preferred if preferred not in used else next(n for n in range(1020,65000) if n not in used)
            used.add(value);return value
        metal=allocate(20);electrode=allocate(30);contact=allocate(31)
        island=allocate(33);target_layer=allocate(35)
        _add_geometry(cell,nav.ring_target.support_region.buffer(-2*grid),target_layer,0,grid)
        for network,route in enumerate(routing['_chosen'],1):
            if network>65535:raise ValueError('Too many independent nets for a GDS datatype')
            landing=disk(route['outlet_um'],max(routing['rules']['wire_width_um']/4,2*grid),
                         native_grid_guard_um=2*grid)
            for geom,layer,datatype in ((route['island'],*support_spec),
                    (route['island'],island,network),(route['metal'],metal,network),
                    (route['electrode'],metal,network),(landing,metal,network),
                    (route['electrode'],electrode,network),(landing,contact,network)):
                _add_geometry(cell,geom,layer,datatype,grid)
        # Generated polygons are already fractured. A limit above the GDS
        # record maximum avoids changing the original source polygons.
        lib.write_gds(str(output),max_points=8190)
        output_path.write_bytes(output.read_bytes())
    witness_path=output_path.with_suffix('.width_witness.json')
    routes=[]
    for network,route in enumerate(routing['_chosen'],1):
        points=[]
        for xy in route['points_um']:
            p=[int(round(float(v)/grid)) for v in xy]
            if not points or p!=points[-1]:points.append(p)
        routes.append({'network':network,'points_grid_ticks':points})
    witness_path.write_text(json.dumps({'format':'exact_grid_ring_centerline_v1',
        'input_sha256':sha256(Path(input_path).read_bytes()).hexdigest(),
        'output_sha256':sha256(output_path.read_bytes()).hexdigest(),
        'native_grid_um':grid,'networks':routes},separators=(',',':')),encoding='utf-8')
    return {'support_layer':list(support_spec),'metal_layer':metal,
            'electrode_marker_layer':electrode,'ring_contact_layer':contact,
            'island_marker_layer':island,'ring_target_layer':target_layer,
            'native_grid_um':grid,'wire_width_witness_path':str(witness_path.resolve()),
            'ring_target_revision':nav.ring_target.record['revision']}
