"""Independent integer-grid audit of exported GDS metal and contacts.

This checks polygon connectivity, subset relations, boundary clearances and
inter-net spacing. It is deliberately separate from the Shapely checks used
while constructing routes. A passing result covers only the listed polygonal
GDS rules; it does not certify that the candidate library is exhaustive or
that every support addition obeys a future process rule."""
from __future__ import annotations
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import gdstk
import numpy as np
import pyclipper
import shapely
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.ops import unary_union
from shapely.strtree import STRtree


BOUNDARY_REVISION = 'oriented_integer_boundary_v1'


def _signed_area2(path):
    return sum(x0*y1-x1*y0 for (x0,y0),(x1,y1) in
               zip(path,path[1:]+path[:1]))


def _read_layer_paths(path, expected_precision_um):
    raw=Path(path).read_bytes()
    with TemporaryDirectory(prefix='integer_gds_audit_') as temporary:
        local=Path(temporary)/'layout.gds'
        local.write_bytes(raw)
        lib=gdstk.read_gds(str(local),unit=1e-6)
    tick_um=lib.precision*1e6
    if not math.isfinite(tick_um) or tick_um<=0 or abs(tick_um-expected_precision_um)>1e-10:
        raise ValueError('Unexpected GDS native grid')
    layers=defaultdict(list)
    for top in lib.top_level():
        for polygon in top.get_polygons():
            scaled=np.asarray(polygon.points,dtype=float)/tick_um
            rounded=np.rint(scaled)
            if (not np.isfinite(scaled).all() or np.max(np.abs(scaled))>=2**52 or
                    np.max(np.abs(scaled-rounded))>1e-3):
                raise ValueError('Flattened polygon has a vertex off the native grid')
            points=[(int(x),int(y)) for x,y in rounded]
            if len(points)>1 and points[0]==points[-1]:points.pop()
            if len(set(points))<3:continue
            if _signed_area2(points)==0:continue
            if _signed_area2(points)<0:points.reverse()
            layers[(polygon.layer,polygon.datatype)].append(points)
    return layers,sha256(raw).hexdigest(),tick_um


def _union(paths):
    if not paths:return []
    clip=pyclipper.Pyclipper()
    clip.AddPaths(paths,pyclipper.PT_SUBJECT,True)
    tree=clip.Execute2(pyclipper.CT_UNION,pyclipper.PFT_NONZERO,
                       pyclipper.PFT_NONZERO)
    return tree


def _canonical_path(path):
    points=list(path)
    smallest=min(points)
    starts=(index for index,point in enumerate(points) if point==smallest)
    return min(tuple(points[index:]+points[:index]) for index in starts)


def _contours(tree):
    if not tree:return []
    paths=[]
    def visit(node):
        for child in node.Childs:
            if len(child.Contour)>=3:paths.append((list(map(tuple,child.Contour)),child.IsHole))
            visit(child)
    visit(tree)
    return paths


def _paths(tree):
    return [path for path,_ in _contours(tree)]


def _outside(subject,container):
    if not subject:return False
    clip=pyclipper.Pyclipper()
    clip.AddPaths(_paths(subject),pyclipper.PT_SUBJECT,True)
    clip.AddPaths(_paths(container),pyclipper.PT_CLIP,True)
    difference=clip.Execute2(pyclipper.CT_DIFFERENCE,
                             pyclipper.PFT_NONZERO,pyclipper.PFT_NONZERO)
    return bool(_contours(difference))


def _filled_overlap(first,second):
    if not first or not second:return False
    clip=pyclipper.Pyclipper()
    clip.AddPaths(_paths(first),pyclipper.PT_SUBJECT,True)
    clip.AddPaths(_paths(second),pyclipper.PT_CLIP,True)
    return bool(_contours(clip.Execute2(pyclipper.CT_INTERSECTION,
                                        pyclipper.PFT_NONZERO,
                                        pyclipper.PFT_NONZERO)))


def _network_pair_clear(first, second, required_ticks):
    # Positive boundary clearance alone also misses complete containment.
    # Filled metal must be disjoint for every requested process spacing.
    if _filled_overlap(first['metal'], second['metal']):
        return False, 0
    return _nearby_pairs_clear(first['segments'], second['segments'],
                               second['tree'], required_ticks)


def _count_outer(tree):
    return sum(not hole for _,hole in _contours(tree))


def _independent_polygon_topology(paths):
    """Cross-check source/island topology on raw native-grid polygons.

    Clipper can split a component at coincident slivers in a heavily
    overlapping source.  GEOS union is evaluated separately on integer grid
    coordinates.  This is an independent GDS readback cross-check, not a
    claim of exact topological certification for arbitrary degeneracies.
    """
    polygons=[]
    for path in paths:
        polygon=ShapelyPolygon(path)
        if not polygon.is_valid:
            # The source GDS may contain a self-touching ring.  This
            # independent cross-check uses GEOS filled-region repair; its
            # result is explicitly weaker than exact topology certification.
            polygon=polygon.buffer(0)
        if polygon.is_empty or polygon.geom_type not in ('Polygon','MultiPolygon'):
            raise ValueError('Invalid support polygon in topology audit')
        polygons.append(polygon)
    union=unary_union(polygons)
    components=([union] if union.geom_type=='Polygon' else
                list(union.geoms) if union.geom_type=='MultiPolygon' else None)
    if components is None:raise ValueError('Nonpolygonal support in topology audit')
    return (len(components),sum(len(p.interiors) for p in components))


def _segments(tree):
    """Extract the filled-set boundary, cancelling collinear internal seams.

    A Clipper union may retain touching outer/hole contours. Their opposite
    directed shared edges have no filled/unfilled transition and must not be
    clearance obstacles. Endpoints need not match: one contour may subdivide
    a shared edge differently, or share only part of it.

    Group by exact primitive integer direction and line offset, then sweep
    signed intervals on each line. Zero winding cancels only coincident spans;
    exposed remainders, real holes and even one-tick cracks remain. No float
    tolerance, snapping, buffering or polygon input order enters this step.
    Complexity is O(E log E) worst case with O(E) auxiliary storage.
    """
    lines={}
    for path,_ in _contours(tree):
        for a,b in zip(path,path[1:]+path[:1]):
            dx,dy=b[0]-a[0],b[1]-a[1]
            divisor=math.gcd(dx,dy)
            if not divisor:continue
            ux,uy=dx//divisor,dy//divisor
            if ux<0 or (ux==0 and uy<0):ux,uy=-ux,-uy
            key=(ux,uy,ux*a[1]-uy*a[0])
            prior=lines.get(key)
            edge=(a,b)
            if prior is None:lines[key]=edge
            elif isinstance(prior,list):prior.append(edge)
            else:lines[key]=[prior,edge]
    boundary=[]
    for (ux,uy,_),edges in lines.items():
        # Most curved GDS edges occupy distinct lines: avoid allocating and
        # sorting an event map for those single-edge groups.
        if not isinstance(edges,list):
            boundary.append(edges)
            continue
        events={}
        for a,b in edges:
            ta=ux*a[0]+uy*a[1];tb=ux*b[0]+uy*b[1]
            for parameter,point,delta in ((ta,a,1),(tb,b,-1)):
                if parameter in events:events[parameter][1]+=delta
                else:events[parameter]=[point,delta]
        winding=0;start=None
        for parameter in sorted(events):
            point,delta=events[parameter]
            updated=winding+delta
            sign=(winding>0)-(winding<0)
            next_sign=(updated>0)-(updated<0)
            if sign!=next_sign:
                if sign:boundary.append((start,point) if sign>0 else (point,start))
                start=point if next_sign else None
            winding=updated
    return boundary


def _orientation(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def _on_segment(a,b,p):
    return (_orientation(a,b,p)==0 and min(a[0],b[0])<=p[0]<=max(a[0],b[0])
            and min(a[1],b[1])<=p[1]<=max(a[1],b[1]))


def _segments_intersect(a,b,c,d):
    o1,o2=_orientation(a,b,c),_orientation(a,b,d)
    o3,o4=_orientation(c,d,a),_orientation(c,d,b)
    return (((o1==0 and _on_segment(a,b,c)) or
             (o2==0 and _on_segment(a,b,d)) or
             (o3==0 and _on_segment(c,d,a)) or
             (o4==0 and _on_segment(c,d,b))) or
            ((o1>0)!=(o2>0) and (o3>0)!=(o4>0)))


def _point_segment_distance_at_least(p,a,b,threshold2):
    vx,vy=b[0]-a[0],b[1]-a[1]
    wx,wy=p[0]-a[0],p[1]-a[1]
    length2=vx*vx+vy*vy
    projection=wx*vx+wy*vy
    if projection<=0:return wx*wx+wy*wy>=threshold2
    if projection>=length2:
        dx,dy=p[0]-b[0],p[1]-b[1]
        return dx*dx+dy*dy>=threshold2
    cross=wx*vy-wy*vx
    return cross*cross>=threshold2*length2


def _segment_distance_at_least(first,second,threshold2):
    a,b=first;c,d=second
    if _segments_intersect(a,b,c,d):return False
    return (_point_segment_distance_at_least(a,c,d,threshold2) and
            _point_segment_distance_at_least(b,c,d,threshold2) and
            _point_segment_distance_at_least(c,a,b,threshold2) and
            _point_segment_distance_at_least(d,a,b,threshold2))


def _segment_index(segments):
    if not segments:return None
    lines=shapely.linestrings(np.asarray(segments,dtype=float))
    return STRtree(lines)


def _nearby_pairs_clear(left_segments,right_segments,right_tree,required_ticks):
    """Integer exact distance; float STRtree only indexes exact integer boxes."""
    if not left_segments or not right_segments:return False,0
    threshold2=required_ticks*required_ticks
    # A zero-width box can be empty for horizontal/vertical segments. Expand
    # the broad phase by one tick; the exact predicate still uses threshold 0.
    broad_ticks=max(1,required_ticks)
    checked=0
    for start in range(0,len(left_segments),256):
        chunk=left_segments[start:start+256]
        # Native GDS integer boxes are exactly represented by these doubles.
        # Batch only the broad phase; every accepted distance predicate below
        # still uses arbitrary-precision integer orientation and squares.
        bounds=np.asarray([(min(a[0],b[0])-broad_ticks,min(a[1],b[1])-broad_ticks,
                            max(a[0],b[0])+broad_ticks,max(a[1],b[1])+broad_ticks)
                           for a,b in chunk],dtype=float)
        pairs=right_tree.query(shapely.box(*bounds.T))
        for left,index in zip(*pairs):
            checked+=1
            if not _segment_distance_at_least(chunk[int(left)],right_segments[int(index)],threshold2):
                return False,checked
    return True,checked


def _certified_marker_center(marker,diameter_ticks):
    """Return a twice-grid center whose full ideal disk is inside the marker."""
    contours=_contours(marker)
    if len(contours)!=1 or contours[0][1]:
        raise ValueError('Electrode marker is not one simply connected polygon')
    path=contours[0][0]
    xs=[p[0] for p in path];ys=[p[1] for p in path]
    center2=(min(xs)+max(xs),min(ys)+max(ys))
    doubled=[(2*x,2*y) for x,y in path]
    if pyclipper.PointInPolygon(center2,doubled)<=0:
        raise ValueError('Electrode marker bounding-box center is outside metal')
    threshold2=diameter_ticks*diameter_ticks
    if any(not _point_segment_distance_at_least(center2,a,b,threshold2)
           for a,b in zip(doubled,doubled[1:]+doubled[:1])):
        raise ValueError('Electrode marker fails minimum inscribed diameter')
    return center2


def _center_in_original_paths(center2,raw_paths):
    """A half-grid electrode center must lie in an original filled GDS polygon.

    GDS polygons have no holes; source holes are empty regions between their
    filled polygons.  Testing the raw polygons avoids a union round trip and
    accepts a center on an original polygon boundary.
    """
    for path in raw_paths:
        doubled=[(2*x,2*y) for x,y in path]
        if pyclipper.PointInPolygon(center2,doubled)!=0:
            return True
    return False


def _point_in_filled_tree(point,tree):
    crossings=0
    for path,_ in _contours(tree):
        state=pyclipper.PointInPolygon(point,path)
        if state==-1:return True
        crossings+=state==1
    return crossings%2==1


def _verify_width_path(points,metal,electrode,pad,radius_ticks):
    if len(points)<2 or not _point_in_filled_tree(points[0],electrode):
        raise ValueError('Wire width witness does not start in its electrode')
    if not _point_in_filled_tree(points[-1],pad):
        raise ValueError('Wire width witness does not end in its Pad')
    if not _point_in_filled_tree(points[0],metal):
        raise ValueError('Wire width witness starts outside metal')
    boundary=_segments(metal)
    index=_segment_index(boundary)
    segments=[(a,b) for a,b in zip(points,points[1:]) if a!=b]
    clear,checked=_nearby_pairs_clear(segments,boundary,index,radius_ticks)
    if not clear:raise ValueError('Wire width witness has less than minimum radius')
    return checked


def _certified_support_disk(center2,support,radius_ticks):
    """Prove an ideal centered disk stays in the final support polygon."""
    # Work in twice-grid coordinates to accept half-tick electrode centers.
    doubled_center=tuple(center2)
    doubled_paths=[([(2*x,2*y) for x,y in path],hole)
                   for path,hole in _contours(support)]
    crossings=0
    for path,_ in doubled_paths:
        state=pyclipper.PointInPolygon(doubled_center,path)
        if state==-1:
            return False
        crossings += state==1
    if crossings%2!=1:
        return False
    threshold2=(2*radius_ticks)**2
    return all(_point_segment_distance_at_least(
        doubled_center,a,b,threshold2)
        for path,_ in doubled_paths
        for a,b in zip(path,path[1:]+path[:1]))


def _certified_island_envelope(center2,island,radius_ticks):
    """A polygon whose every vertex is in a disk lies in that convex disk."""
    contours=_contours(island)
    if len(contours)!=1 or contours[0][1]:return False
    limit2=(2*radius_ticks)**2
    return all((2*x-center2[0])**2+(2*y-center2[1])**2<=limit2
               for x,y in contours[0][0])
