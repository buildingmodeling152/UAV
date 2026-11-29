
import numpy as np
import shapely
from scipy import ndimage as ndi
from shapely import affinity

if __package__:
    from .geometry_utils import grid_footprints
else:
    from geometry_utils import grid_footprints


LEAF_CELLS = 4


def _projection_support(projected):

    padded = np.pad(projected, 1)
    support = projected | ndi.binary_closing(padded, structure=np.ones((3, 3), bool))[1:-1, 1:-1]

    regions, count = ndi.label(support, structure=np.ones((3, 3), bool))
    sizes = np.bincount(regions.ravel(), minlength=count + 1)
    core = np.bincount(regions[ndi.binary_erosion(support)], minlength=count + 1)
    thin = core < .15 * sizes
    thin[0] = False
    support |= ndi.binary_fill_holes(thin[regions])
    holes, n = ndi.label(ndi.binary_fill_holes(support) & ~support)
    if n:
        small = np.bincount(holes.ravel()) <= 50
        small[0] = False
        support |= small[holes]
    return support


def _rectangle_frame(mask):

    rows = mask if mask.shape[0] <= mask.shape[1] else mask.T
    i = np.flatnonzero(rows.any(axis=1))
    left = rows[i].argmax(axis=1)
    right = rows.shape[1] - 1 - rows[i, ::-1].argmax(axis=1)
    ends = np.column_stack((np.tile(i, 2), np.r_[left, right]))
    if rows is not mask:
        ends = ends[:, ::-1]
    hull = shapely.get_coordinates(shapely.multipoints(ends).convex_hull)
    corners = np.vstack([hull + d for d in ((0, 0), (1, 0), (0, 1), (1, 1))])
    rect = shapely.multipoints(corners).minimum_rotated_rectangle
    direction = np.diff(np.asarray(rect.exterior.coords)[:2], axis=0)[0]
    angle = (np.arctan2(direction[1], direction[0]) + np.pi/4) % (np.pi/2) - np.pi/4
    c, s = np.cos(angle), np.sin(angle)
    axes = np.array([[c, -s], [s, c]])
    local = corners @ axes
    low, high = local.min(axis=0), local.max(axis=0)
    shape = np.maximum(1, np.ceil(high - low - 1e-8).astype(int))
    return axes * ((high - low) / shape), axes @ low, tuple(shape)


def _bisect(support):

    def integral(mask):
        return np.pad(mask.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32), ((1, 0), (1, 0)))

    occupied = integral(support)

    void_core = ndi.binary_erosion(~support, iterations=2, border_value=1)
    void = integral(ndi.binary_dilation(void_core, iterations=2) & ~support)
    kept = np.zeros_like(support)
    stack = [(0, 0, *support.shape)]
    while stack:
        x, y, end_x, end_y = stack.pop()
        w, h = end_x - x, end_y - y
        count = occupied[end_x, end_y] - occupied[x, end_y] - occupied[end_x, y] + occupied[x, y]
        if count == 0:
            continue
        area = w * h
        if count >= .95 * area:
            gaps = void[end_x, end_y] - void[x, end_y] - void[end_x, y] + void[x, y]
            if count == area or gaps == 0:
                kept[x:end_x, y:end_y] = True
                continue
        if max(w, h) <= LEAF_CELLS:
            tile = support[x:end_x, y:end_y]

            minority = tile if count <= area / 2 else ~tile
            i, j = np.where(minority)
            if (i.max()-i.min()+1) * (j.max()-j.min()+1) == len(i):
                kept[x:end_x, y:end_y] = tile
            elif count * 2 >= area:
                kept[x:end_x, y:end_y] = True
        elif w >= h:
            mid = x + w // 2
            stack.extend(((x, y, mid, end_y), (mid, y, end_x, end_y)))
        else:
            mid = y + h // 2
            stack.extend(((x, y, end_x, mid), (x, mid, end_x, end_y)))
    return kept


def fit_projection(projected):
    if not projected.any():
        return shapely.Polygon()
    matrix, origin, shape = _rectangle_frame(projected)
    support = ndi.affine_transform(_projection_support(projected), matrix,
                                   offset=origin + matrix @ [.5, .5] - .5, output_shape=shape,
                                   order=0, mode='grid-constant', prefilter=False)
    kept = _bisect(support)
    parts = grid_footprints(np.flatnonzero(kept.T), kept.shape[0])

    geometry = shapely.union_all([shapely.Polygon(p.exterior) for p in parts]).normalize().simplify(0)
    return affinity.affine_transform(geometry, [*matrix[0], *matrix[1], *origin])
