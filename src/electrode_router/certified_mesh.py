"""Certify a triangle coverage by its oriented boundary, without a mesh union.

Every triangle is nondegenerate and oriented counterclockwise. Interior edges
must occur exactly twice, with opposite directions; the remaining directed
edges must equal the domain's CCW exterior/CW hole edges, without rounding.
The winding number of this positive triangle chain is therefore exactly the
domain indicator away from edges: neither missing nor overlapping area can
be hidden by an area-sum check. This is a coverage certificate, not a claim
that the subsequent finite routing search is complete."""
from dataclasses import dataclass
import math
import time
import numpy as np
import shapely
from .geometry_runtime import CACHE, geometry_key, parallel_geometry_map
from .navigation_simplification import check_deadline


@dataclass(frozen=True)
class TriangleMesh:
    triangles: tuple
    centers: np.ndarray
    neighbors: np.ndarray
    portals: np.ndarray
    weights: np.ndarray
    boundary_owners: dict
    certificate: dict

    def links(self):
        return zip(self.neighbors[:, 0], self.neighbors[:, 1], self.portals, self.weights)

    def estimated_bytes(self):
        return (sum(a.nbytes for a in (self.centers, self.neighbors, self.portals, self.weights))
                + len(self.triangles) * 480 + len(self.boundary_owners) * 320 + 8192)


def _point_rows(points):
    return np.ascontiguousarray(points, dtype=np.float64).view(
        np.dtype([('x', np.float64), ('y', np.float64)])).reshape(-1)


def _domain_edges(domain, vertices):
    oriented = shapely.orient_polygons(domain, exterior_cw=False)
    rings = shapely.get_rings(shapely.get_parts(oriented))
    coordinates, ring_ids = shapely.get_coordinates(rings, return_index=True)
    ids = np.searchsorted(_point_rows(vertices), _point_rows(coordinates))
    if np.any(ids >= len(vertices)) or not np.array_equal(vertices[ids], coordinates):
        raise RuntimeError('Triangle boundary omits an exact domain vertex')
    keep = (ring_ids[:-1] == ring_ids[1:]) & (ids[:-1] != ids[1:])
    return np.column_stack((ids[:-1][keep], ids[1:][keep]))


def certify_triangle_mesh(domain, triangles, *, deadline=None):
    """Return the coverage certificate and the same edge pairing used by routing.

    No coordinate snapping, relaxed clearance or polygon union is involved.
    Unmatched, duplicate, nonmanifold or incorrectly directed edges fail closed.
    """
    started = time.perf_counter()
    check_deadline(deadline, 'triangle boundary certificate')
    triangles = tuple(triangles)
    if not triangles:
        if not domain.is_empty:
            raise RuntimeError('Empty triangle mesh for a nonempty domain')
        return TriangleMesh((), np.empty((0, 2)), np.empty((0, 2), dtype=np.int64),
                            np.empty((0, 2)), np.empty(0), {},
                            {'method': 'oriented_triangle_boundary_v1', 'passed': True,
                             'triangle_count': 0, 'symmetric_difference_um2': 0.,
                             'certificate_seconds': time.perf_counter() - started})
    if not domain.is_valid or domain.geom_type not in ('Polygon', 'MultiPolygon'):
        raise RuntimeError('Mesh certificate requires a valid polygonal domain')
    array = np.asarray(triangles, dtype=object)
    if (np.any(shapely.get_type_id(array) != 3) or
            np.any(shapely.get_num_coordinates(array) != 4) or
            np.any(shapely.get_num_interior_rings(array) != 0)):
        raise RuntimeError('Mesh contains a non-triangle')

    blocks = [array[start:start + 8192] for start in range(0, len(array), 8192)]
    def validate(block):
        return (bool(np.all(shapely.is_valid(block))) and bool(np.all(shapely.area(block) > 0)),
                shapely.is_ccw(shapely.get_exterior_ring(block)))
    checks = parallel_geometry_map(validate, blocks, bytes_per_task=8192 * 128)
    if not all(valid for valid, _ in checks):
        raise RuntimeError('Mesh contains a degenerate or invalid triangle')
    ccw = np.concatenate([orientation for _, orientation in checks])
    corners = shapely.get_coordinates(array).reshape(-1, 4, 2)[:, :3].copy()
    if not np.all(np.isfinite(corners)):
        raise RuntimeError('Mesh contains nonfinite coordinates')
    corners[~ccw] = corners[~ccw][:, [0, 2, 1]]
    vertices, inverse = np.unique(corners.reshape(-1, 2), axis=0, return_inverse=True)
    vertex_ids = inverse.reshape(-1, 3)
    directed = np.stack((vertex_ids, np.roll(vertex_ids, -1, axis=1)), axis=-1).reshape(-1, 2)
    canonical = np.sort(directed, axis=1)
    order = np.lexsort((canonical[:, 1], canonical[:, 0]))
    sorted_edges = canonical[order]
    starts = np.r_[0, np.flatnonzero(np.any(sorted_edges[1:] != sorted_edges[:-1], axis=1)) + 1]
    counts = np.diff(np.r_[starts, len(order)])
    if np.any(counts > 2) or np.any(canonical[:, 0] == canonical[:, 1]):
        raise RuntimeError('Mesh contains a nonmanifold or zero-length edge')
    boundary_indices = order[starts[counts == 1]]
    paired = np.column_stack((order[starts[counts == 2]], order[starts[counts == 2] + 1]))
    direction = np.where(directed[:, 0] < directed[:, 1], 1, -1)
    if np.any(direction[paired[:, 0]] + direction[paired[:, 1]] != 0):
        raise RuntimeError('Triangle interiors overlap or a duplicate triangle is present')
    boundary = directed[boundary_indices]
    expected = _domain_edges(domain, vertices)
    actual_order = np.lexsort((boundary[:, 1], boundary[:, 0]))
    expected_order = np.lexsort((expected[:, 1], expected[:, 0]))
    if not np.array_equal(boundary[actual_order], expected[expected_order]):
        raise RuntimeError('Triangle mesh oriented boundary differs from routing domain')
    triangle_area = math.fsum(map(float, shapely.area(array)))
    area_error = abs(triangle_area - domain.area)
    if area_error > 1e-8 * max(1., domain.area):
        raise RuntimeError('Triangle mesh area arithmetic is inconsistent with its boundary')
    check_deadline(deadline, 'triangle boundary certificate completed')
    centers = corners.mean(axis=1)
    neighbors = paired // 3
    endpoints = canonical[paired[:, 0]]
    portals = vertices[endpoints].mean(axis=1)
    weights = (np.linalg.norm(centers[neighbors[:, 0]] - portals, axis=1) +
               np.linalg.norm(centers[neighbors[:, 1]] - portals, axis=1))
    boundary_owners = {tuple(map(tuple, vertices[canonical[index]])): int(index // 3)
                       for index in boundary_indices}
    for item in (centers, neighbors, portals, weights):
        item.flags.writeable = False
    certificate = {'method': 'oriented_triangle_boundary_v1', 'passed': True,
                   'triangle_count': len(triangles), 'boundary_edge_count': len(boundary),
                   'interior_edge_count': len(paired), 'coordinates_compared_exactly': True,
                   'positive_triangle_orientation_verified': True,
                   'opposite_internal_edges_verified': True, 'domain_boundary_verified': True,
                   'symmetric_difference_um2': 0., 'area_sum_roundoff_um2': area_error,
                   'certificate_seconds': time.perf_counter() - started}
    return TriangleMesh(triangles, centers, neighbors, portals, weights, boundary_owners, certificate)


def build_triangle_mesh(domain, *, deadline=None):
    started = time.perf_counter()
    check_deadline(deadline, 'constrained triangulation')
    parts = list(shapely.get_parts(domain)) if not domain.is_empty else []
    collections = parallel_geometry_map(shapely.constrained_delaunay_triangles, parts,
        bytes_per_task=max((int(shapely.get_num_coordinates(p)) * 128 for p in parts), default=0))
    triangles = tuple(t for collection in collections for t in collection.geoms)
    triangulation_seconds = time.perf_counter() - started
    check_deadline(deadline, 'constrained triangulation completed')
    mesh = certify_triangle_mesh(domain, triangles, deadline=deadline)
    mesh.certificate['triangulation_seconds'] = triangulation_seconds
    mesh.certificate['total_build_seconds'] = time.perf_counter() - started
    return mesh


def cached_triangle_mesh(domain, *, deadline=None):
    check_deadline(deadline, 'cached constrained triangulation')
    key = geometry_key('oriented_triangle_mesh_v1', [domain])
    mesh, hit = CACHE.get_or_build(key, lambda: build_triangle_mesh(domain, deadline=deadline),
                                  lambda value: value.estimated_bytes())
    return mesh, hit
