"""Audited electrode-to-existing-rim workflow, independent of any web service."""
from dataclasses import asdict
from pathlib import Path
import gzip
import json
import time
from .electrode_region import region_for_navigation
from .island_router import save_navigation_graph, preview_navigation
from .ring_router import REVISION, RingSettings, build_ring_navigation, solve_ring, write_ring_gds, radial_metrics
from .ring_audit import audit_ring_gds
from .serialization import plain as _plain
from .symmetry import SymmetrySettings


def run_ring_workflow(path, output, rules, *, support_spec=(10,0),
                      search=RingSettings(), symmetry=SymmetrySettings(),
                      progress=None, previews=False, save_navigation=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    notify=progress or (lambda *_:None)
    started=time.perf_counter()
    def diagnostics(record):
        (output/'navigation_diagnostics.json').write_text(
            json.dumps(record,ensure_ascii=False,indent=2,default=_plain),encoding='utf-8')
    try:
        nav,settings=build_ring_navigation(path,rules,support_spec=support_spec,search=search,
            progress=notify,diagnostics_callback=diagnostics)
    except Exception as exc:
        if getattr(exc,'diagnostics',None) is not None:diagnostics(exc.diagnostics)
        raise
    navigation_seconds=time.perf_counter()-started
    from .ring_symmetry import prepare_sources
    tick=time.perf_counter()
    symmetry_report,source_orbits=prepare_sources(nav,rules,settings,symmetry,notify)
    symmetry_seconds=time.perf_counter()-tick
    tick=time.perf_counter()
    if save_navigation:
        region={'rules':nav.summary,'navigation_settings':asdict(settings),
            'source_domain':'original support inside existing rim intersected with the declared disk',
            'region_kind':'existing_ring_anchor_domain',
            'attachment_anchor_region_wkb_hex':region_for_navigation(nav,rules).clip(nav.navigation_domain).wkb_hex,
            'support_wkb_hex':nav.support.wkb_hex,
            'ring_target_wkb_hex':nav.ring_target.support_region.wkb_hex}
        with gzip.open(output/'regions.json.gz','wt',encoding='utf-8') as stream:
            json.dump(region,stream,ensure_ascii=False,separators=(',',':'),default=_plain)
        save_navigation_graph(output/'graph.json.gz',nav)
    artifact_seconds=time.perf_counter()-tick
    routing=solve_ring(nav,rules,settings=settings,search=search,progress=notify,
        symmetry_report=symmetry_report,source_orbits=source_orbits if symmetry.enabled else None)
    notify('Exporting independent electrode-to-existing-rim networks for readback',.85)
    tick=time.perf_counter()
    layers=write_ring_gds(path,output/'routing.gds',nav,routing,support_spec)
    export_seconds=time.perf_counter()-tick
    try:
        audit=audit_ring_gds(path,output/'routing.gds',layers,rules,settings,
                            expected_nets=routing['retained_routes'],progress=notify,search=search,symmetry=symmetry)
    except Exception as exc:
        (output/'integer_polygon_audit.json').write_text(json.dumps(
            {'passed':False,'error':f'{type(exc).__name__}: {exc}','verified_lower_bound':None},
            ensure_ascii=False,indent=2),encoding='utf-8')
        raise
    routing.update(status='checked_existing_ring_lower_bound',ring_connection_verified=True,
        route_completion_scope='electrode_to_existing_original_support_rim',
        integer_polygon_audit=audit,gds_output='routing.gds',
        gds_roundtrip_audit={'passed':True,'network_count':routing['retained_routes'],
                             'output_layers':layers,'ring_connection_verified':True})
    routing['center_preference']['exported_metrics']=radial_metrics(
        audit['electrode_centers_um'],nav.ring_target.origin)
    if symmetry.enabled:
        routing['symmetry_layout'].update(status='verified_hard_constraint' if routing['retained_routes'] else 'empty_layout',
            exported_within_tolerance=True,exported_metrics=audit['symmetry'])
    # Evaluate the actual exported centers on the declared layout disk.
    from .distribution_metrics import evaluate_distribution
    tick=time.perf_counter()
    distribution=evaluate_distribution(audit['electrode_centers_um'],
        radius_um=rules.electrode_region_radius_um,center_um=nav.ring_target.origin,
        coverage_distance_um=rules.minimum_center_spacing_um,resolution=384)
    routing['electrode_uniformity']=distribution['uniformity']
    routing['electrode_uniformity_target']=distribution['target']
    uniformity_seconds=time.perf_counter()-tick
    (output/'integer_polygon_audit.json').write_text(
        json.dumps(audit,ensure_ascii=False,indent=2,default=_plain),encoding='utf-8')
    files=['summary.json','navigation_diagnostics.json','routing.gds',
           'routing.width_witness.json','integer_polygon_audit.json']
    if save_navigation:
        files.extend(['regions.json.gz','graph.json.gz'])
    if symmetry.enabled:
        (output/'symmetry_layout.json').write_text(
            json.dumps(routing['symmetry_layout'],ensure_ascii=False,indent=2,default=_plain),encoding='utf-8')
        files.append('symmetry_layout.json')
    tick=time.perf_counter()
    if previews:
        preview_navigation(output/'graph.png',nav)
        preview_navigation(output/'routing.png',nav,routing)
        files.extend(['graph.png','routing.png'])
    routing['timings'].update(navigation_seconds=navigation_seconds,
        symmetry_source_generation_seconds=symmetry_seconds,
        uniformity_seconds=uniformity_seconds,
        navigation_artifacts_seconds=artifact_seconds,export_seconds=export_seconds,
        integer_audit_seconds=audit['actual_seconds'],preview_seconds=time.perf_counter()-tick,
        total_seconds=time.perf_counter()-started)
    public={k:v for k,v in routing.items() if not k.startswith('_')}
    summary={'input_path':str(Path(path).resolve()),'selected_support_layer':list(support_spec),
        'method':'existing_ring','solver_revision':REVISION,'geometry':nav.summary,
        'process_geometry':{'rules':asdict(rules),'electrode_region':public['electrode_region'],
            'attachment_anchor_region_area_um2':region_for_navigation(nav,rules).clip(nav.navigation_domain).area,
            'ordered_junction_windows':sum(len(d.get('ports_ccw',[]))>=3 for _,d in nav.graph.nodes(data=True))},
        'routing':public,'capacity_interval':{'lower_bound':routing['retained_routes'],
            'upper_bound':routing['continuous_upper_bound'],
            'upper_bound_status':'independent analytic center-packing bound; not a tight routing bound',
            'model_proven_optimal':False,'outlet_mode':'existing_ring',
            'minimum_center_spacing_um':rules.minimum_center_spacing_um,
            'integer_polygon_lower_verified':True,
            'scope':'Constructive electrode-to-existing-rim lower bound verified by independent GDS readback; finite-candidate optimality does not imply continuous-layout optimality'}}
    (output/'summary.json').write_text(
        json.dumps(summary,ensure_ascii=False,indent=2,default=_plain),encoding='utf-8')
    return summary,files
