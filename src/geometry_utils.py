import numpy as np
from shapely import box as grid_boxes, union_all
from shapely.geometry.polygon import orient


def grid_footprints(cells, nx):
    if not len(cells):
        return []
    y, x = np.divmod(cells, nx)
    start = np.r_[0, np.flatnonzero((np.diff(x) != 1) | (np.diff(y) != 0)) + 1]
    end = np.r_[start[1:] - 1, len(cells) - 1]
    geometry = union_all(grid_boxes(x[start], y[start], x[end] + 1, y[start] + 1))
    parts = [geometry] if geometry.geom_type == 'Polygon' else geometry.geoms
    result = [orient(poly.simplify(0, preserve_topology=True), sign=1.0) for poly in parts]
    return sorted(result, key=lambda p: (p.bounds, -p.area))
