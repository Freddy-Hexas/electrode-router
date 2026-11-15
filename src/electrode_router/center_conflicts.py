"""Exact compression of equal-position alternatives into at-most-one rows."""
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree


def center_conflict_groups(columns, minimum_distance):
    """Return equivalent clique rows without expanding route-variant pairs.

    Every route at one coordinate is incompatible with every route at a
    coordinate closer than d. Their union is a clique, so a single sum<=1
    replaces the Cartesian product of pair constraints. Source identities
    can describe several different coordinates (e.g. a trimmed flow route);
    grouping by identity alone would therefore be incorrect.
    """
    if minimum_distance <= 0 or not columns:
        return [], {'unique_centers': 0, 'constraint_rows': 0, 'equivalent_pairs': 0}
    centers = np.asarray([c['source_um'] for c in columns], dtype=float)
    unique, inverse = np.unique(centers, axis=0, return_inverse=True)
    positions = defaultdict(list)
    for index, position in enumerate(inverse):
        positions[int(position)].append(index)
    rows = []
    equivalent_pairs = 0

    def add(indices, pairs):
        # The existing source row already imposes this entire clique.
        if len({columns[i]['source_node'] for i in indices}) > 1:
            rows.append(indices)
            return pairs
        return 0

    for indices in positions.values():
        if len(indices) > 1:
            equivalent_pairs += add(indices, len(indices)*(len(indices)-1)//2)
    threshold = max(0.0, minimum_distance-1e-7)
    for left, right in sorted(cKDTree(unique).query_pairs(threshold)):
        a, b = positions[left], positions[right]
        equivalent_pairs += add(a+b, len(a)*len(b))
    return rows, {'unique_centers': len(unique), 'constraint_rows': len(rows),
                  'equivalent_pairs': equivalent_pairs,
                  'column_pairs_materialized': False}
