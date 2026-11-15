"""Complete source orbits BEFORE routing, with hard occupancy equalities.

Only electrode positions are constrained; independently certified wires may
take different paths. Local visible connectors enlarge a finite navigation
library and are never a completeness or continuous optimality claim."""
from collections import Counter
import numpy as np
import shapely
from shapely.geometry import LineString, Point, box
from shapely.strtree import STRtree
from .electrode_region import region_for_navigation
from .symmetry import matrices, group_metrics, select_symmetry


def audit_positions(points, origin, selected, tolerance):
    """All group powers require one-to-one matching, including after export."""
    metrics = group_metrics(points, matrices(selected['mode'], selected['axis_angle_deg']),
                            np.asarray(origin, dtype=float))
    error = metrics['bottleneck_um']
    # Zero requested tolerance remains zero, apart from float arithmetic
    # roundoff (never a fraction of a manufacturing or grid dimension).
    roundoff = 64*np.finfo(float).eps*max(1., *(abs(v) for p in points for v in p),
                                        *(abs(v) for v in origin))
    return {**metrics, 'passed': bool(error is None or error <= tolerance+roundoff),
            'tolerance_um': tolerance, 'arithmetic_roundoff_um': float(roundoff),
            'empty_layout': not len(points)}


def prepare_sources(nav, rules, settings, options, notify):
    options.validate()
    if not options.enabled:
        return None, []
    notify('Generating complete electrode-position symmetry orbits before routing', .34)
    grid = nav.ring_target.grid_um
    origin = np.asarray(nav.ring_target.origin)
    selected, ranking = select_symmetry(nav.support, origin, 0, options, grid)
    transforms = matrices(selected['mode'], selected['axis_angle_deg'])
    tolerance = options.tolerance_um if options.tolerance_um is not None else 2*grid
    region = region_for_navigation(nav, rules)
    graph = nav.graph
    old_nodes = list(graph)
    old_xy = np.asarray([graph.nodes[n]['xy_um'] for n in old_nodes])
    tree = STRtree([Point(p) for p in old_xy])
    seeds = [graph.nodes[n]['xy_um'] for n in nav.candidates]
    seeds.append(origin.tolist())
    if selected['mode'] == 'mirror':
        # Fixed-axis sources are legal one-member orbits, not incomplete pairs.
        reflection = transforms[1]
        seeds += [(origin+(np.eye(2)+reflection)@(np.asarray(p)-origin)/2).tolist()
                  for p in list(seeds)]
    seen = set(); groups = []; rejected = Counter(); new_candidates = []
    next_node = max(graph.nodes, default=-1)+1
    shapely.prepare(nav.navigation_domain)
    reach = max(100., 2*settings.candidate_step_um)
    for index, seed in enumerate(seeds):
        ticks = sorted(set(tuple(int(round(v/grid)) for v in origin+q@(np.asarray(seed)-origin))
                           for q in transforms))
        key = tuple(ticks)
        if key in seen: continue
        seen.add(key)
        points = [tuple(v*grid for v in p) for p in ticks]
        if not audit_positions(points, origin, selected, tolerance)['passed']:
            rejected['native_grid_symmetry_tolerance'] += 1; continue
        if any(not region.contains(p, export_safe=True) or
               not nav.navigation_domain.covers(Point(p)) for p in points):
            rejected['orbit_outside_source_domain'] += 1; continue
        if any(np.linalg.norm(np.asarray(a)-b) < rules.minimum_center_spacing_um+2*grid
               for i,a in enumerate(points) for b in points[:i]):
            rejected['orbit_internal_center_spacing'] += 1; continue
        connectors = []
        for p in points:
            ids = tree.query(box(p[0]-reach,p[1]-reach,p[0]+reach,p[1]+reach))
            ids = sorted(ids, key=lambda j: float(np.sum((old_xy[j]-p)**2)))
            links = []
            for j in ids:
                line = LineString([p, old_xy[j]])
                if nav.navigation_domain.covers(line):
                    links.append((old_nodes[j], line))
                    if len(links) == 2: break
            if not links: break
            connectors.append(links)
        if len(connectors) != len(points):
            rejected['no_local_supported_navigation_connector'] += 1; continue
        members = []
        for p, links in zip(points, connectors):
            node = next_node; next_node += 1
            graph.add_node(node, xy_um=list(p), kind='symmetric_candidate')
            for neighbor,line in links:
                graph.add_edge(node,neighbor,points_um=np.asarray(line.coords),
                    weight=line.length,corridor_id=-node-1)
            members.append(node); new_candidates.append(node)
        groups.append(members)
        if index % 100 == 0:
            notify('Checking complete symmetry orbits and original-support connections', .34+.03*index/max(1,len(seeds)))
    nav.candidates = new_candidates
    nav.summary.update(candidate_anchors=len(new_candidates), symmetry_source_orbits=len(groups))
    report = {'enabled': True, 'constraint_stage': 'before_route_generation_and_selection',
        'requested': {key: getattr(options,key) for key in options.__dataclass_fields__},
        'selected': selected, 'relation_ranking': ranking, 'reference_um': origin.tolist(),
        'tolerance_um': tolerance, 'tolerance_source': 'user' if options.tolerance_um is not None else 'native_grid',
        'generated_complete_orbits': len(groups), 'source_count': len(new_candidates),
        'rejected_orbits': dict(rejected), 'asymmetric_fallback_allowed': False,
        'scope': 'hard electrode-position symmetry; wires need not be symmetric; finite local source and path search'}
    return report, groups


def routable_orbits(columns, groups):
    """Remove ALL sources in an orbit when any member lacks a certified route."""
    available = {c['source_node'] for c in columns}
    complete = [members for members in groups if set(members) <= available]
    allowed = {n for members in complete for n in members}
    return [c for c in columns if c['source_node'] in allowed], complete


def complete_subset(ids, columns, groups):
    """A feasible incumbent can only lose whole orbits, including on timeout."""
    by_source = {columns[i]['source_node']: i for i in ids}
    return [by_source[n] for members in groups if set(members) <= by_source.keys() for n in members]
