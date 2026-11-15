"""Hard electrode-position symmetry settings, transforms and independent matching metrics."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial.distance import cdist
from shapely.affinity import affine_transform


MODES = ('auto', 'c2', 'c3', 'c4', 'c6', 'c8', 'mirror')


LABELS = {'c2':'Twofold rotation C2', 'c3':'Threefold rotation C3', 'c4':'Fourfold rotation C4',
          'c6':'Sixfold rotation C6', 'c8':'Eightfold rotation C8', 'mirror':'Mirror reflection'}


@dataclass(frozen=True)
class SymmetrySettings:
    enabled: bool = False
    # Only complete position orbits may be selected. Symmetry can reduce the
    # achievable count; no asymmetric fallback or global maximum is promised.
    mode: str = 'auto'
    axis_angle_deg: float = 0.0
    # None uses a numerical reporting tolerance derived from the native grid.
    # A user-specified tolerance is a layout preference, never a process limit.
    tolerance_um: float | None = None

    def validate(self):
        if type(self.enabled) is not bool or self.mode not in MODES:
            raise ValueError('Invalid symmetry switch or mode')
        for key in ('axis_angle_deg', 'tolerance_um'):
            value = getattr(self, key)
            if value is None and key == 'tolerance_um':
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'{key} must be a finite number')
        if self.tolerance_um is not None and self.tolerance_um < 0:
            raise ValueError('Symmetry tolerance must be nonnegative')
        return self


def rotation(angle):
    a = math.radians(angle)
    q = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    q[np.abs(q)<1e-14] = 0
    return q


def matrices(mode, axis_angle_deg=0):
    if mode == 'mirror':
        a = math.radians(axis_angle_deg % 180)
        q = np.array([[math.cos(2*a), math.sin(2*a)],
                      [math.sin(2*a), -math.cos(2*a)]])
        q[np.abs(q)<1e-14] = 0
        return [np.eye(2), q]
    k = int(mode[1:])
    return [rotation(360*j/k) for j in range(k)]


def transform_geometry(geometry, q, origin):
    t = origin - q @ origin
    return affine_transform(geometry, [q[0,0], q[0,1], q[1,0], q[1,1], *t])


def point_metrics(points, q, origin):
    p = np.asarray(points, float).reshape((-1, 2))
    if not len(p):
        return {'electrode_count':0, 'rms_um':None, 'bottleneck_um':None}
    image = (p-origin) @ q.T + origin
    distances = cdist(p, image)
    rows, cols = linear_sum_assignment(distances**2)
    values = np.unique(distances)
    def covers_all(threshold):
        matched = maximum_bipartite_matching(csr_matrix(distances <= threshold),
                                            perm_type='column')
        return np.count_nonzero(matched >= 0) == len(p)
    lo, hi = 0, len(values)-1
    while lo < hi:
        mid = (lo+hi)//2
        if covers_all(values[mid]): hi = mid
        else: lo = mid+1
    return {'electrode_count':len(p),
            'rms_um':float(np.sqrt(np.mean(distances[rows,cols]**2))),
            'bottleneck_um':float(values[lo])}


def group_metrics(points, transforms, origin):
    """Evaluate every nonidentity relation, including all rotation powers."""
    individual=[point_metrics(points,q,origin) for q in transforms[1:]]
    count=individual[0]['electrode_count']
    return {'electrode_count':count,
            'rms_um':float(np.sqrt(np.mean([m['rms_um']**2 for m in individual]))) if count else None,
            'bottleneck_um':max(m['bottleneck_um'] for m in individual) if count else None,
            'transforms':individual}


def _shape_record(support, mode, angle, origin, count):
    transforms = matrices(mode, angle)
    image = transform_geometry(support, transforms[1], origin)
    denominator = support.union(image).area
    mismatch = support.symmetric_difference(image).area / denominator if denominator else 0
    k = len(transforms)
    return {'mode':mode, 'label':LABELS[mode], 'axis_angle_deg':angle % 180,
            'support_area_mismatch':float(mismatch),
            'rotation_count_compatible':mode == 'mirror' or count % k in (0, 1),
            'diagnostic_only':True}


def select_symmetry(support, origin, count, options, grid_um):
    """Rank geometry relations; the ranking is not a routing certificate."""
    if options.mode != 'auto':
        record = _shape_record(support, options.mode, options.axis_angle_deg, origin, count)
        return record, [record]
    axes = {0.0, 45.0, 90.0, 135.0}
    # Principal direction proposes arbitrary axes for rotated long structures.
    import shapely
    coords = shapely.get_coordinates(support)
    if len(coords) > 2:
        sample = coords[::max(1, len(coords)//4096)]
        values, vectors = np.linalg.eigh(np.cov(sample.T))
        direction = vectors[:, int(np.argmax(values))]
        angle = math.degrees(math.atan2(direction[1], direction[0])) % 180
        axes.update((round(angle, 6), round((angle+90) % 180, 6)))
    candidates = [_shape_record(support, mode, 0, origin, count)
                  for mode in ('c2', 'c3', 'c4', 'c6', 'c8')]
    candidates += [_shape_record(support, 'mirror', angle, origin, count)
                   for angle in sorted(axes)]
    # A scale derived from native-grid boundary uncertainty, not a fabrication
    # threshold. Small-area errors do not certify narrow necks or topology.
    band = min(1.0, 4*grid_um*support.boundary.length/max(support.area, grid_um**2))
    compatible = candidates
    near = [r for r in compatible if r['support_area_mismatch'] <= band]
    if near:
        selected = min(near, key=lambda r: (r['mode'] == 'mirror',
                         -len(matrices(r['mode'], r['axis_angle_deg'])),
                         r['support_area_mismatch'], r['axis_angle_deg']))
    else:
        selected = min(compatible, key=lambda r: r['support_area_mismatch'])
    selected = {**selected, 'native_grid_area_diagnostic_band':float(band),
                'geometry_near_relation':bool(near),
                'selection_reason':'native_grid_area_match' if near else 'least_area_mismatch'}
    return selected, candidates
