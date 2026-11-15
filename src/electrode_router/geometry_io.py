"""Vector GDS support loading with hierarchy flattening and native-grid metadata."""
from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import gdstk
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union


def _polygonal(geom):
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    return [p for item in getattr(geom, 'geoms', ()) for p in _polygonal(item)]


def read_support(gds_path: Path, layer: int = 10, datatype: int = 0):
    """Read support as vector union, including GDS paths flattened by gdstk."""
    gds_path = Path(gds_path)
    raw = gds_path.read_bytes()
    # gdstk on this Windows host cannot open a Unicode path directly.
    with TemporaryDirectory(prefix='gds_geometry_') as tmp:
        path = Path(tmp) / 'input.gds'
        path.write_bytes(raw)
        lib = gdstk.read_gds(str(path), unit=1e-6)
    tops = lib.top_level()
    if not tops:
        raise ValueError('GDS has no top-level cell')
    pieces = []
    for cell in tops:
        for item in cell.get_polygons():
            if (item.layer, item.datatype) != (layer, datatype):
                continue
            shape = Polygon(item.points)
            if not shape.is_valid:
                shape = shapely.make_valid(shape)
            pieces.extend(_polygonal(shape))
    if not pieces:
        raise ValueError(f'GDS has no support polygons on {layer}/{datatype}')
    support = unary_union(pieces)
    return support, pieces, {
        'sha256': hashlib.sha256(raw).hexdigest(),
        'gds_native_unit_m': lib.unit,
        'gds_native_precision_m': lib.precision,
        'top_cells': [cell.name for cell in tops],
        'support_layer': [layer, datatype],
        'support_polygon_records': len(pieces),
        'support_components': len(_polygonal(support)),
        'support_holes': sum(len(p.interiors) for p in _polygonal(support)),
        'bbox_um': list(support.bounds),
        'support_area_um2': support.area,
    }
