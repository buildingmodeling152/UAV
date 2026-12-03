import os
import json

import laspy
import numpy as np
from sklearn.cluster import DBSCAN
from scipy.ndimage import binary_fill_holes, binary_dilation, binary_erosion
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

def is_building_extraction_current(output_dir):
    try:
        with open(os.path.join(output_dir, 'model_large_cluster_info.json'), encoding='utf-8') as file:
            info = json.load(file)
        source = os.stat(os.path.join(output_dir, 'model_calibration.las'))
        return (os.path.isfile(os.path.join(output_dir, 'model_large_cluster.las'))
                and info['source'] == [source.st_size, source.st_mtime_ns])
    except (OSError, ValueError, KeyError):
        return False


def normalize_points(points):
    origin = points.min(axis=0)
    return points - origin, origin


def _low_surface_cells(points, grid_size):

    z = points[:, 2]
    xy_origin = points[:, :2].min(axis=0)
    ix = np.floor((points[:, 0] - xy_origin[0]) / grid_size).astype(np.int64)
    iy = np.floor((points[:, 1] - xy_origin[1]) / grid_size).astype(np.int64)
    stride = int(iy.max()) + 1
    keys, inverse, counts = np.unique(ix * stride + iy, return_inverse=True, return_counts=True)
    del ix, iy
    centers = (np.column_stack(np.divmod(keys, stride)) + 0.5) * grid_size + xy_origin
    order = np.lexsort((z, inverse))
    sorted_z = z[order]
    del order

    starts = np.cumsum(counts) - counts
    close = sorted_z[2:] - sorted_z[:-2] <= 0.12
    boundaries = starts[1:]
    for offset in (1, 2):
        crossing = boundaries - offset
        close[crossing[(crossing >= 0) & (crossing < len(close))]] = False
    windows = np.append(np.flatnonzero(close), len(z))
    lowest = windows[np.searchsorted(windows, starts)]
    valid = lowest + 2 < starts + counts
    surface_z = np.full(len(keys), np.nan)
    surface_z[valid] = sorted_z[lowest[valid] + 1]
    return centers, surface_z, inverse


def _ground_patches(xy, z, grid_size):

    edges = cKDTree(xy).query_pairs(grid_size * 1.415, output_type='ndarray')
    left, right = edges.T
    separation = np.linalg.norm(xy[left] - xy[right], axis=1)
    smooth = np.abs(z[left] - z[right]) <= 0.12 + 0.35 * separation
    graph = coo_matrix((np.ones(smooth.sum(), dtype=bool), (left[smooth], right[smooth])),
                       shape=(len(z), len(z)))
    n_patches, labels = connected_components(graph, directed=False)

    supported = np.bincount(labels)[labels] * grid_size**2 >= 2.0
    if not np.any(supported):
        return np.zeros(len(z), dtype=bool)

    offset = xy - np.median(xy[supported], axis=0)
    sector = np.floor((np.arctan2(offset[:, 1], offset[:, 0]) + np.pi)
                      / (np.pi / 4)).astype(int) % 8
    radius = np.linalg.norm(offset, axis=1)
    seed_limit = np.full(8, np.nan)
    for direction in np.unique(sector[supported]):
        cells = supported & (sector == direction)
        outer = cells & (radius >= np.median(radius[cells]))
        seed_limit[direction] = np.quantile(z[outer], 0.10)



    levels = np.sort(seed_limit[np.isfinite(seed_limit)])
    gaps = np.flatnonzero(np.diff(levels) > 3.0)
    if len(gaps):
        seed_limit[seed_limit > levels[gaps[0]]] = np.nan
    seeds = supported & (z <= seed_limit[sector] + 0.25)
    seed_counts = np.bincount(labels[seeds], minlength=n_patches)
    return seed_counts[labels] * grid_size**2 >= 1.0


def remove_local_ground_points(points, grid_size=0.5, height_threshold=0.30):

    centers, surface_z, inverse = _low_surface_cells(points, grid_size)
    valid = np.flatnonzero(np.isfinite(surface_z))
    ground = np.zeros(len(centers), dtype=bool)
    if len(valid):
        ground[valid] = _ground_patches(centers[valid], surface_z[valid], grid_size)
    reference = np.full(len(centers), np.nan)
    reference[ground] = surface_z[ground]


    missing = np.flatnonzero(~ground)
    if np.any(ground) and len(missing):
        distance, adjacent = cKDTree(centers[ground]).query(
            centers[missing], k=[1, 2, 3, 4], distance_upper_bound=2.0 + 1e-9)
        neighbor_z = np.append(surface_z[ground], np.inf)[adjacent]
        enough_support = np.isfinite(distance[:, 2])
        reference[missing[enough_support]] = neighbor_z[enough_support].min(axis=1)
    ground_mask = points[:, 2] <= reference[inverse] + height_threshold
    print(f"Local ground grid spacing: {grid_size:.2f} m. Cells with measured ground: {ground.sum()}. "
          f"Cells estimated from neighbors: {np.isfinite(reference).sum() - ground.sum()}. "
          f"Cells without a ground reference: {np.isnan(reference).sum()}.")
    print(f"Points removed at or within {height_threshold:.2f} m above the local ground: {ground_mask.sum()}")
    return ~ground_mask


def voxelize_points(points, voxel_size):
    voxel_indices_all = np.floor(points / voxel_size).astype(np.int64)
    voxel_indices, inverse_indices = np.unique(voxel_indices_all, axis=0, return_inverse=True)
    voxel_centers = (voxel_indices.astype(np.float64) + 0.5) * voxel_size
    print(f'Voxel count: {len(voxel_centers)}')
    return voxel_centers, inverse_indices


def dbscan_cluster(points, eps, min_samples, n_jobs=-1):
    clustering = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=n_jobs).fit(points)
    labels = clustering.labels_
    cluster_ids = np.unique(labels[labels >= 0])
    print(f'Cluster count: {len(cluster_ids)}')
    print(f'Noise voxel count: {np.sum(labels == -1)}')
    return labels


def find_largest_cluster_label(labels):
    valid_labels = labels[labels >= 0]
    if len(valid_labels) == 0:
        raise RuntimeError('DBSCAN found no valid clusters. Increase dbscan_eps or decrease dbscan_min_samples.')
    cluster_ids, counts = np.unique(valid_labels, return_counts=True)
    largest_label = cluster_ids[np.argmax(counts)]
    print(f'Largest cluster label: {largest_label}')
    print(f'Voxels in the largest cluster: {np.max(counts)}')
    return largest_label


def keep_voxels_by_filled_projection(all_voxel_centers, largest_cluster_voxels,
                                    grid_size=0.1, iterations=10):





    all_xy = np.floor(all_voxel_centers[:, :2] / grid_size + 1e-7).astype(np.int64)
    largest_xy = np.floor(largest_cluster_voxels[:, :2] / grid_size + 1e-7).astype(np.int64)
    pad = iterations + 1
    low = largest_xy.min(axis=0) - pad
    shape = largest_xy.max(axis=0) - low + pad + 1
    mask = np.zeros(tuple(shape), dtype=bool)
    cells = largest_xy - low
    mask[cells[:, 0], cells[:, 1]] = True
    mask = binary_fill_holes(mask)
    structure = np.ones((3, 3), dtype=bool)
    mask = binary_dilation(mask, structure=structure, iterations=iterations)
    mask = binary_erosion(mask, structure=structure, iterations=iterations)
    cells = all_xy - low
    valid = np.all((cells >= 0) & (cells < shape), axis=1)
    keep = np.zeros(len(all_voxel_centers), dtype=bool)
    ids = np.flatnonzero(valid)
    keep[ids] = mask[cells[ids, 0], cells[ids, 1]]
    return keep


def extract_building_points(points, ground_plane=None, n_jobs=-1):

    voxel_size = 0.10
    dbscan_eps = 0.20
    dbscan_min_samples = 10

    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError('points must be a nonempty N x 3 array.')
    non_ground_mask = remove_local_ground_points(points)
    if not np.any(non_ground_mask):
        raise RuntimeError('No points remain after local ground filtering. Check the local ground filter settings.')

    points_local, _ = normalize_points(points)
    non_ground_indices = np.where(non_ground_mask)[0]
    non_ground_local = points_local[non_ground_mask]
    voxel_centers_local, inverse_indices = voxelize_points(non_ground_local, voxel_size)
    voxel_labels = dbscan_cluster(voxel_centers_local, eps=dbscan_eps, min_samples=dbscan_min_samples, n_jobs=n_jobs)
    largest_label = find_largest_cluster_label(voxel_labels)
    voxel_keep_mask = keep_voxels_by_filled_projection(
        voxel_centers_local, voxel_centers_local[voxel_labels == largest_label],
        grid_size=0.1, iterations=10)
    keep_mask = np.zeros(len(points), dtype=bool)
    keep_mask[non_ground_indices] = voxel_keep_mask[inverse_indices]
    if not np.any(keep_mask):
        raise RuntimeError('The extracted building point cloud is empty. Check the DBSCAN, local ground, and projection settings.')

    print(f'Voxels in the largest building cluster: {np.sum(voxel_labels == largest_label)}')
    print(f'Voxels retained after projection hole filling and morphological closing: {np.sum(voxel_keep_mask)}')
    print(f'Building points retained: {np.sum(keep_mask)}')
    print(f'Points removed: {len(keep_mask) - np.sum(keep_mask)}')
    return points[keep_mask].copy(), keep_mask


def run_las_building_extraction(las, points, calibration_info=None, output_dir=None, n_jobs=-1):

    output_dir = os.path.abspath(os.fspath(output_dir))
    os.makedirs(output_dir, exist_ok=True)
    building_points, keep_mask = extract_building_points(points, n_jobs=n_jobs)
    building_las = laspy.LasData(las.header)
    building_las.points = las.points[keep_mask]
    building_las.update_header()
    output_las_path = os.path.join(output_dir, "model_large_cluster.las")
    building_las.write(output_las_path)
    source_path = os.path.join(output_dir, 'model_calibration.las')
    source = os.stat(source_path) if os.path.isfile(source_path) else None
    with open(os.path.join(output_dir, 'model_large_cluster_info.json'), 'w', encoding='utf-8') as file:
        json.dump({'source': [source.st_size, source.st_mtime_ns] if source else None}, file)
    print(f'Extracted building LAS: {output_las_path}')
    return building_las, building_points, keep_mask
