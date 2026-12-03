
import copy
import json
import os
from pathlib import Path

import laspy
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import DBSCAN

VOXEL_SIZE = 0.10
COLOR_BATCH_SIZE = 500000
MIN_PCA_NEIGHBORS = 8
FRAGMENT_RADIUS = 0.45
MIN_FRAGMENT_SAMPLES = 5


def green_candidates(colors):

    colors = np.asarray(colors)
    scale = float(np.max(colors)) if colors.size else 0
    if scale <= 1:
        divisor = 1.0
    elif scale <= 255:
        divisor = 255.0
    else:
        divisor = 65535.0
    result = np.zeros(len(colors), dtype=bool)
    for start in range(0, len(colors), COLOR_BATCH_SIZE):
        rgb = np.asarray(colors[start:start + COLOR_BATCH_SIZE], dtype=np.float64) / divisor
        red, green, blue = rgb.T
        maximum, minimum = rgb.max(axis=1), rgb.min(axis=1)
        saturation = (maximum - minimum) / np.maximum(maximum, 1e-12)
        excess_green = (2 * green - red - blue) / np.maximum(rgb.sum(axis=1), 1e-12)
        result[start:start + len(rgb)] = (
            (maximum >= 0.03) & (saturation >= 0.12)
            & (green >= 1.05 * red) & (green >= 1.03 * blue)
            & (excess_green >= 0.08))
    return result


def _surface_features(points, n_jobs):

    tree = cKDTree(points)
    curvature = np.ones((len(points), 2))
    roughness = np.zeros((len(points), 2))
    spread = np.zeros((len(points), 2))
    vertical = np.zeros(len(points))
    local_normals = np.zeros_like(points)
    for start in range(0, len(points), 2048):
        stop = min(len(points), start + 2048)
        distance, ids = tree.query(points[start:stop], k=min(192, len(points)),
                                   distance_upper_bound=0.85 + 1e-8, workers=n_jobs or 1)
        distance = distance.reshape(stop - start, -1)
        ids = ids.reshape(stop - start, -1)
        offset = points[np.minimum(ids, len(points) - 1)] - points[start:stop, None, :]
        for scale, radius in enumerate((0.35, 0.85)):
            weight = (distance <= radius + 1e-8).astype(float)
            count = weight.sum(axis=1)
            divisor = np.maximum(count, 1)
            mean = np.einsum('bki,bk->bi', offset, weight) / divisor[:, None]
            covariance = np.einsum('bki,bkj,bk->bij', offset, offset, weight)
            covariance /= divisor[:, None, None]
            covariance -= mean[:, :, None] * mean[:, None, :]
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            eigenvalues = np.maximum(eigenvalues, 0)
            curvature[start:stop, scale] = np.where(
                count >= MIN_PCA_NEIGHBORS, eigenvalues[:, 0] / np.maximum(eigenvalues.sum(axis=1), 1e-12), 0)
            roughness[start:stop, scale] = np.where(count >= MIN_PCA_NEIGHBORS, np.sqrt(eigenvalues[:, 0]), 0)
            spread[start:stop, scale] = np.where(
                count >= MIN_PCA_NEIGHBORS, eigenvalues[:, 1] / np.maximum(eigenvalues[:, 2], 1e-12), 0)
            if scale == 0:
                local_normals[start:stop] = np.where(
                    count[:, None] >= MIN_PCA_NEIGHBORS, eigenvectors[:, :, 0], 0)
            if scale == 1:
                vertical[start:stop] = np.where(count >= MIN_PCA_NEIGHBORS, np.abs(eigenvectors[:, 2, 2]), 0)


    disorder = np.zeros(len(points))
    for start in range(0, len(points), 2048):
        stop = min(len(points), start + 2048)
        _, ids = tree.query(points[start:stop], k=list(range(1, min(32, len(points)) + 1)),
                            distance_upper_bound=0.45, workers=n_jobs or 1)
        neighborhood = local_normals[np.minimum(ids, len(points) - 1)] * (ids < len(points))[:, :, None]
        scatter = np.einsum('bki,bkj->bij', neighborhood, neighborhood)
        weight = np.trace(scatter, axis1=1, axis2=2)
        disorder[start:stop] = np.where(weight >= 5, np.linalg.eigvalsh(scatter)[:, 0]
                                        / np.maximum(weight, 1), 0)
    return curvature, roughness, spread, vertical, disorder


def _tree_voxels(points, green_fraction, n_jobs):
    curvature, roughness, spread, vertical, disorder = _surface_features(points, n_jobs)

    irregular = ((curvature[:, 0] >= 0.12) & (curvature[:, 1] >= 0.12)
                 & (roughness[:, 0] >= 0.05) & (roughness[:, 1] >= 0.085)
                 & (disorder >= 0.055))


    curved_crown = ((green_fraction >= 0.35) & (curvature[:, 0] >= 0.0035)
                    & (curvature[:, 1] >= 0.018) & (roughness[:, 0] >= 0.013)
                    & (roughness[:, 1] >= 0.05))

    thin_crown = ((green_fraction >= 0.2) & (curvature[:, 0] >= 0.0015)
                  & (curvature[:, 1] >= 0.001) & (roughness[:, 0] >= 0.015)
                  & (roughness[:, 1] >= 0.025))

    leaf_texture = (disorder >= 0.003) | ((curvature[:, 0] >= 0.055) & (curvature[:, 1] >= 0.045))


    ambiguous = np.flatnonzero(thin_crown & ~leaf_texture & (green_fraction >= 0.35)
                               & (roughness[:, 0] >= 0.65 * roughness[:, 1]))
    neutral = np.flatnonzero(green_fraction < 0.2)
    if len(ambiguous) and len(neutral) >= 3:
        distance, _ = cKDTree(points[neutral]).query(points[ambiguous], k=[3],
                                                     distance_upper_bound=0.30, workers=n_jobs or 1)
        leaf_texture[ambiguous] = np.isfinite(distance[:, 0])
    core = np.flatnonzero(irregular | ((thin_crown | curved_crown) & leaf_texture))
    confirmed = np.zeros(len(points), dtype=bool)
    if len(core) < MIN_FRAGMENT_SAMPLES:
        return confirmed

    labels = DBSCAN(eps=FRAGMENT_RADIUS, min_samples=MIN_FRAGMENT_SAMPLES,
                    n_jobs=n_jobs).fit_predict(points[core])
    confirmed[core[labels >= 0]] = True
    if np.any(confirmed):

        distance, _ = cKDTree(points[confirmed]).query(points, distance_upper_bound=FRAGMENT_RADIUS,
                                                      workers=n_jobs or 1)
        near_crown = np.isfinite(distance) & ((green_fraction >= 0.08)
                                              | ((roughness[:, 0] >= 0.025) & (disorder >= 0.018)))
        seed_points = points[confirmed]
        horizontal_distance, closest = cKDTree(seed_points[:, :2]).query(
            points[:, :2], distance_upper_bound=FRAGMENT_RADIUS, workers=n_jobs or 1)

        stems = ((spread[:, 1] <= 0.2) & (vertical >= 0.85)
                 & np.isfinite(horizontal_distance)
                 & (points[:, 2] <= seed_points[np.minimum(closest, len(seed_points) - 1), 2] + 0.1))
        eligible = np.flatnonzero(near_crown | stems)
        edges = cKDTree(points[eligible]).query_pairs(0.25 + 1e-8, output_type='ndarray')
        graph = coo_matrix((np.ones(len(edges), bool), edges.T),
                           shape=(len(eligible), len(eligible)))
        count, labels = connected_components(graph, directed=False)
        attached = np.zeros(count, dtype=bool)
        attached[labels[confirmed[eligible]]] = True
        confirmed[eligible] = attached[labels]
    print(f'Confirmed tree voxels: {confirmed.sum()} (building surface protection disabled)')
    return confirmed


def filter_tree_points(points, colors, n_jobs=1):

    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('points must be an N x 3 array of finite coordinates.')
    keep = np.ones(len(points), dtype=bool)
    if len(points) < MIN_PCA_NEIGHBORS:
        return keep
    green = np.zeros(len(points), dtype=bool)
    if colors is not None:
        colors = np.asarray(colors)
        if colors.shape != points.shape or not np.isfinite(colors).all() or np.any(colors < 0):
            raise ValueError('colors must be an N x 3 RGB array with finite, nonnegative values and one row per point.')
        green = green_candidates(colors)
    print(f'Points with green color evidence: {green.sum()} of {len(points)}. Geometry analysis covers all points.')
    local = np.round(points - points.min(axis=0), 8)
    keys = np.floor(local / VOXEL_SIZE + 1e-7).astype(np.int64)
    _, inverse, count = np.unique(keys, axis=0, return_inverse=True, return_counts=True)

    centers = np.column_stack([
        np.bincount(inverse, weights=local[:, axis], minlength=len(count)) / count
        for axis in range(3)])
    green_fraction = np.bincount(inverse, weights=green, minlength=len(count)) / count
    removed_voxels = _tree_voxels(centers, green_fraction, n_jobs)
    keep = ~removed_voxels[inverse]
    print(f'Tree points removed: {(~keep).sum()}. Points retained: {keep.sum()}.')
    return keep


SOURCE_FILE = 'model_large_cluster.las'
OUTPUT_FILE = 'building_delete_trees.las'
INFO_FILE = 'building_delete_trees_info.json'
CONNECT_RADIUS = 0.25
MAX_FRAGMENT_VOXELS = 100
MAX_FRAGMENT_DIAGONAL = 1.50


def _voxel_centroids(points):

    origin = points.min(axis=0)
    bins = tuple(np.floor((points[:, i] - origin[i]) / VOXEL_SIZE + 1e-8).astype(np.int64)
                 for i in range(3))
    shape = tuple(int(axis.max()) + 1 for axis in bins)
    try:
        keys = np.ravel_multi_index(bins, shape)
    except ValueError:

        keys = np.column_stack(bins)
    del bins
    _, inverse, counts = np.unique(keys, axis=None if keys.ndim == 1 else 0,
                                   return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    centroids = np.column_stack([np.bincount(inverse, weights=points[:, i] - origin[i]) / counts
                                 for i in range(3)])
    return centroids, inverse


def voxel_components(points):

    centers, inverse = _voxel_centroids(points)
    edges = cKDTree(centers).query_pairs(CONNECT_RADIUS + 1e-8, output_type='ndarray')
    graph = coo_matrix((np.ones(len(edges), dtype=bool), edges.T),
                       shape=(len(centers), len(centers))).tocsr()
    del edges
    total, labels = connected_components(graph, directed=False)
    return centers, inverse, labels, np.bincount(labels, minlength=total)


def _filter_with_stats(points):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('points must be an N x 3 array of finite coordinates in metres.')
    stats = dict(occupied_voxels=0, components=0, removed_components=0)
    if not len(points):
        return np.ones(0, dtype=bool), stats

    centers, inverse, labels, sizes = voxel_components(points)
    total = len(sizes)
    lower = np.full((total, 3), np.inf)
    upper = np.full((total, 3), -np.inf)
    np.minimum.at(lower, labels, centers)
    np.maximum.at(upper, labels, centers)
    diagonals = np.linalg.norm(upper - lower, axis=1)


    small = (sizes <= MAX_FRAGMENT_VOXELS) & (diagonals <= MAX_FRAGMENT_DIAGONAL)
    if small.all():

        small[:] = False
    stats.update(occupied_voxels=len(centers), components=int(total),
                 removed_components=int(small.sum()))
    return (~small[labels])[inverse], stats


def filter_building_points(points, n_jobs=1):

    keep, _ = _filter_with_stats(points)
    return keep


def _fingerprint(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def _settings():
    return dict(voxel_size=VOXEL_SIZE, connect_radius=CONNECT_RADIUS,
                max_fragment_voxels=MAX_FRAGMENT_VOXELS,
                max_fragment_diagonal=MAX_FRAGMENT_DIAGONAL)


def is_tree_deletion_current(output_dir):
    root = Path(output_dir)
    try:
        info = json.loads((root / INFO_FILE).read_text(encoding='utf-8'))
        return (info['settings'] == _settings()
                and info['source'] == _fingerprint(root / SOURCE_FILE)
                and info['output'] == _fingerprint(root / OUTPUT_FILE))
    except (OSError, KeyError, TypeError, ValueError):
        return False


def run_delete_trees(las, points, output_dir, n_jobs=1):
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    points = np.asarray(points, dtype=np.float64)
    if len(points) != len(las.points):
        raise ValueError('points must match the LAS point records one for one.')
    dimensions = set(las.point_format.dimension_names)
    colors = None
    if {'red', 'green', 'blue'} <= dimensions:
        colors = np.column_stack((las.red, las.green, las.blue))
    tree_keep = filter_tree_points(points, colors, n_jobs)
    fragment_keep, stats = _filter_with_stats(points[tree_keep])
    keep = np.zeros(len(points), dtype=bool)
    keep[np.flatnonzero(tree_keep)[fragment_keep]] = True
    filtered = laspy.LasData(copy.deepcopy(las.header), points=las.points[keep].copy())
    filtered.evlrs = copy.deepcopy(las.evlrs)
    filtered.update_header()
    temporary = root / 'building_delete_trees.partial.las'
    temporary_info = root / 'building_delete_trees_info.partial.json'
    try:
        filtered.write(temporary)
        source_file = root / SOURCE_FILE
        info = dict(settings=_settings(),
                    source=_fingerprint(source_file) if source_file.is_file() else None,
                    output=_fingerprint(temporary), input_points=len(points),
                    tree_removed_points=int((~tree_keep).sum()),
                    fragment_removed_points=int(tree_keep.sum() - keep.sum()),
                    output_points=int(keep.sum()), **stats)
        temporary_info.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(temporary, root / OUTPUT_FILE)
        os.replace(temporary_info, root / INFO_FILE)
    finally:
        temporary.unlink(missing_ok=True)
        temporary_info.unlink(missing_ok=True)
    print(f"Removed {info['tree_removed_points']} tree points and {info['fragment_removed_points']} isolated fragment points"
          f" → {root / OUTPUT_FILE}")
    return filtered, points[keep], keep
