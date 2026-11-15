"""Geometric outer-window inventory; coverage never means capacity."""
from collections import Counter
from heapq import heappop, heappush
import math
import numpy as np
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree
from .geometry_io import _polygonal


def source_region_exit_windows(nav,rules,policy):
    """Rank outlet alternatives by real throats leaving the source region.

    An exterior annulus can connect every outer-boundary sample into one
    component. The wire throats at the allowed source disk remain distinct.
    Graph distances outside that disk assign samples to these throats. This
    is only a proposal grouping, never a capacity or reachability proof.
    """
    from .electrode_region import region_for_navigation
    region=region_for_navigation(nav,rules)
    if region.radius_um is None:
        return outer_port_groups(nav,policy)
    cut=region.construction_disk.boundary
    clipped=nav.navigation_domain.intersection(cut)
    def lines(geometry):
        if geometry.geom_type=='LineString':return [geometry] if geometry.length>1e-8 else []
        return [line for child in getattr(geometry,'geoms',()) for line in lines(child)]
    from shapely import line_merge
    from shapely.ops import unary_union
    arcs=lines(line_merge(unary_union(lines(clipped))))
    if not arcs:return outer_port_groups(nav,policy)
    arcs.sort(key=lambda line:(*line.bounds,line.length))
    tree=STRtree(arcs)
    inside={n:region.contains(d['xy_um']) for n,d in nav.graph.nodes(data=True)}
    distance={};labels={};queue=[]
    for u,v,data in nav.graph.edges(data=True):
        if inside[u]==inside[v]:continue
        inner,outer=(u,v) if inside[u] else (v,u)
        coordinates=np.asarray(data['points_um'])
        if np.linalg.norm(coordinates[-1]-nav.graph.nodes[inner]['xy_um'])<np.linalg.norm(
                coordinates[0]-nav.graph.nodes[inner]['xy_um']):
            coordinates=coordinates[::-1]
        line=LineString(coordinates);crossing=line.intersection(cut)
        if crossing.is_empty:continue
        group=int(tree.nearest(crossing))
        # An endpoint can be shared by several seeds; the least remaining
        # geometric distance determines the initial label.
        if crossing.geom_type=='Point':
            length=max(0.,line.length-line.project(crossing))
        else:length=line.length
        if length<distance.get(outer,math.inf):
            distance[outer]=length;labels[outer]=group;heappush(queue,(length,outer))
    if not queue:return outer_port_groups(nav,policy)
    while queue:
        length,node=heappop(queue)
        if length>distance[node]+1e-9:continue
        for neighbor,edge in nav.graph[node].items():
            if inside[neighbor]:continue
            candidate=length+edge['weight']
            if candidate<distance.get(neighbor,math.inf)-1e-9:
                distance[neighbor]=candidate;labels[neighbor]=labels[node]
                heappush(queue,(candidate,neighbor))
    mapping={n:labels[n] for n in nav.outlets if n in labels}
    records=[]
    for group,arc in enumerate(arcs):
        records.append({'group':group,'arc_length_um':arc.length,
            'representative_um':list(arc.interpolate(.5,normalized=True).coords[0]),
            'outlets':[n for n in nav.outlets if mapping.get(n)==group],
            'method':'source_disk_throat_and_outside_navigation_distance',
            'scope':'geometry-derived search grouping; no capacity or infeasibility claim'})
    return mapping,records


def outer_port_groups(nav,policy):
    """Group portals by connected exterior arcs of the guarded source domain.

    No angular bins, arm-count preset, labels, or generator connections are
    used. Arcs are real exterior portions outside the policy search circle.
    """
    arcs=[]
    for part in _polygonal(nav.navigation_domain):
        vertices=np.asarray(part.exterior.coords)
        groups=[]
        for a,b in zip(vertices[:-1],vertices[1:]):
            for aa,bb in policy.edge_intervals(a,b,search=True):
                if np.linalg.norm(bb-aa)<1e-9:continue
                if groups and np.linalg.norm(groups[-1][-1]-aa)<1e-8:
                    groups[-1].append(bb)
                else:groups.append([aa,bb])
        if len(groups)>1 and np.linalg.norm(groups[-1][-1]-groups[0][0])<1e-8:
            groups[0]=groups[-1]+groups[0][1:];groups.pop()
        arcs.extend(LineString(group) for group in groups)
    arcs.sort(key=lambda line:(math.atan2(line.centroid.y-policy.origin[1],
                                          line.centroid.x-policy.origin[0]),*line.bounds))
    tree=STRtree(arcs)
    mapping={};records=[]
    for outlet in nav.outlets:
        xy=Point(nav.graph.nodes[outlet]['xy_um'])
        group=int(tree.nearest(xy)) if arcs else None
        if group is not None and arcs[group].distance(xy)<=max(8*policy.grid_um,1e-7):
            mapping[outlet]=group
    for i,line in enumerate(arcs):
        middle=line.interpolate(.5,normalized=True)
        records.append({'group':i,'arc_length_um':line.length,'representative_um':list(middle.coords[0]),
                        'angle_deg':math.degrees(math.atan2(middle.y-policy.origin[1],middle.x-policy.origin[0])),
                        'outlets':[node for node in nav.outlets if mapping.get(node)==i]})
    return mapping,records


def coverage_record(chosen,mapping,groups):
    counts=Counter(mapping[c['outlet_node']] for c in chosen if c.get('outlet_node') in mapping)
    return {'method':'connected_outer_arcs_of_guarded_original_support',
            'geometric_window_count':len(groups),'used_window_count':len(counts),
            'unused_window_count':len(groups)-len(counts),
            'groups':[{**record,'selected_networks':counts.get(record['group'],0)} for record in groups],
            'scope':'exit diversity diagnostic; one window may carry multiple tracks; unused window is not an infeasibility certificate and window count is not a capacity upper bound'}
