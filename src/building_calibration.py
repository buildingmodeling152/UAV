import os


os.environ.update({
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
})

import json
from typing import Any, Dict, Tuple

import laspy
import numpy as np
import open3d as o3d


def reset_random_seed() -> None:

    np.random.seed(23)
    o3d.utility.random.seed(23)

def sort_xyz_lexicographically(xyz: np.ndarray) -> np.ndarray:

    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f'xyz must be an N x 3 array. Got shape {xyz.shape}.')
    if xyz.shape[0] <= 1:
        return xyz.copy()
    return xyz[np.lexsort((xyz[:, 2], xyz[:, 1], xyz[:, 0]))].copy()

def make_o3d_pcd_from_xyz(xyz: np.ndarray) -> o3d.geometry.PointCloud:

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(xyz, dtype=np.float64))
    return pcd

def normalize_vector(v: np.ndarray) -> np.ndarray:

    v = np.asarray(v, dtype=np.float64)
    return v / (np.linalg.norm(v) + 1e-12)

def plane_tilt_deg_from_model(plane_model) -> float:

    normal = normalize_vector(np.asarray(plane_model[:3], dtype=np.float64))
    return float(np.degrees(np.arccos(np.clip(abs(normal[2]), 0.0, 1.0))))

def rotation_matrix_from_vectors(vec_from: np.ndarray, vec_to: np.ndarray) -> np.ndarray:

    a = normalize_vector(vec_from)
    b = normalize_vector(vec_to)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        if c > 0:
            return np.eye(3, dtype=np.float64)
        axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(a[0]) > 0.9:
            axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        v = normalize_vector(np.cross(a, axis))
        vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
        return np.eye(3, dtype=np.float64) + 2.0 * (vx @ vx)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + vx @ vx * ((1.0 - c) / (s ** 2 + 1e-12))

def apply_rigid_rotation_to_xyz(xyz: np.ndarray, rotation_matrix: np.ndarray, pivot: np.ndarray) -> np.ndarray:

    xyz = np.asarray(xyz, dtype=np.float64)
    rotation_matrix = np.asarray(rotation_matrix, dtype=np.float64)
    pivot = np.asarray(pivot, dtype=np.float64).reshape(1, 3)
    return ((xyz - pivot) @ rotation_matrix.T + pivot).astype(np.float64)

def estimate_ground_height_ransac_plane(pcd: o3d.geometry.PointCloud) -> Tuple[float, Dict[str, Any], o3d.geometry.PointCloud]:

    pts = np.asarray(pcd.points, dtype=np.float64)
    if pts.shape[0] < 200:
        raise RuntimeError('The input point cloud contains too few points to estimate the ground plane.')

    z = pts[:, 2]
    candidate_percentile = 5.0
    candidate_margin = 0.50
    lcc_eps = 2.5
    lcc_min_points = 50
    plane_dist_thresh = 0.20
    plane_ransac_iters = 12000
    min_inlier_ratio = 0.30
    max_valid_tilt_deg = 45.0

    percentile = max(0.0, min(20.0, candidate_percentile))
    z_threshold = float(np.percentile(z, percentile))
    z_keep = z_threshold + candidate_margin
    candidate_indices = np.where(z <= z_keep)[0]
    if candidate_indices.size < 200:
        z_keep = float(np.percentile(z, min(20.0, percentile + 5.0)))
        candidate_indices = np.where(z <= z_keep)[0]
    if candidate_indices.size < 200:
        raise RuntimeError('Too few ground candidate points. Increase candidate_percentile or candidate_margin.')

    candidate_pcd = pcd.select_by_index(candidate_indices)
    fit_pcd = candidate_pcd
    lcc_info = {"enabled": True}

    if len(candidate_pcd.points) >= 200:
        labels = np.asarray(candidate_pcd.cluster_dbscan(
            eps=lcc_eps,
            min_points=lcc_min_points,
            print_progress=False
        ))
        valid = labels >= 0
        if np.any(valid):
            unique_labels, counts = np.unique(labels[valid], return_counts=True)
            main_label = int(unique_labels[np.argmax(counts)])
            main_indices = np.where(labels == main_label)[0]
            if main_indices.size >= 200:
                fit_pcd = candidate_pcd.select_by_index(main_indices)
                lcc_info.update({
                    "picked": True,
                    "clusters": int(len(unique_labels)),
                    "main_cluster_points": int(main_indices.size)
                })
            else:
                lcc_info.update({"picked": False, "note": "Skipped LCC selection because the largest cluster contained too few points."})
        else:
            lcc_info.update({"picked": False, "note": "Skipped LCC selection because all candidate points were classified as noise."})
    else:
        lcc_info.update({
            "picked": False,
            "note": "Skipped LCC selection because there were too few candidate points.",
            "candidate_points": int(len(candidate_pcd.points))
        })

    if len(fit_pcd.points) < 200:
        raise RuntimeError('Ground plane fitting requires at least 200 points. Relax the candidate selection or LCC settings.')

    reset_random_seed()
    plane_model, inliers = fit_pcd.segment_plane(
        distance_threshold=plane_dist_thresh,
        ransac_n=3,
        num_iterations=plane_ransac_iters
    )
    inlier_ratio = len(inliers) / max(1, len(fit_pcd.points))
    tilt_deg = plane_tilt_deg_from_model(plane_model)

    if inlier_ratio < min_inlier_ratio:
        raise RuntimeError(
            f"The RANSAC ground plane inlier ratio is too low: {inlier_ratio:.3f} < {min_inlier_ratio:.2f}.\n"
            "Increase candidate_margin, lcc_eps, or plane_dist_thresh."
        )
    if tilt_deg > max_valid_tilt_deg:
        raise RuntimeError(
            f"The fitted ground plane tilt exceeds the limit: {tilt_deg:.2f}\u00b0 > {max_valid_tilt_deg:.2f}\u00b0.\n"
            "The fit may have captured a building facade. Adjust the ground candidate selection or clustering settings."
        )

    ground_pcd = fit_pcd.select_by_index(inliers)
    ground_z = float(np.median(np.asarray(ground_pcd.points, dtype=np.float64)[:, 2]))
    ground_info = {
        "mode": "ransac_plane",
        "candidate_percentile": candidate_percentile,
        "candidate_margin": candidate_margin,
        "z_threshold": z_threshold,
        "z_keep": z_keep,
        "candidate_points": int(len(candidate_pcd.points)),
        "lcc": lcc_info,
        "plane": [float(value) for value in plane_model],
        "inlier_ratio": float(inlier_ratio),
        "tilt_deg": float(tilt_deg),
        "min_inlier_ratio": min_inlier_ratio,
        "max_valid_tilt_deg": max_valid_tilt_deg,
        "random_seed": 23
    }
    return ground_z, ground_info, ground_pcd

def vertical_calibrate_xyz_by_ground_plane(xyz: np.ndarray, ground_plane_model, ground_inlier_points: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:

    xyz = np.asarray(xyz, dtype=np.float64)
    ground_inlier_points = np.asarray(ground_inlier_points, dtype=np.float64)
    normal = normalize_vector(np.asarray(ground_plane_model[:3], dtype=np.float64))
    if normal[2] < 0:
        normal = -normal

    target_vertical = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    tilt_before_deg = float(np.degrees(np.arccos(np.clip(np.dot(normal, target_vertical), -1.0, 1.0))))
    rotation_matrix = rotation_matrix_from_vectors(normal, target_vertical)
    pivot = np.median(ground_inlier_points, axis=0)
    xyz_rotated = apply_rigid_rotation_to_xyz(xyz, rotation_matrix, pivot)
    ground_before_z = float(np.median(ground_inlier_points[:, 2]))
    ground_rotated = apply_rigid_rotation_to_xyz(ground_inlier_points, rotation_matrix, pivot)
    ground_after_z_before_shift = float(np.median(ground_rotated[:, 2]))
    z_shift = ground_before_z - ground_after_z_before_shift
    xyz_rotated[:, 2] += z_shift
    ground_rotated[:, 2] += z_shift

    normal_after = normalize_vector(rotation_matrix @ normal)
    tilt_after_deg = float(np.degrees(np.arccos(np.clip(np.dot(normal_after, target_vertical), -1.0, 1.0))))
    calibration_info = {
        "enabled": True,
        "applied": True,
        "method": "align_ground_plane_normal_to_global_z",
        "ground_normal_before": [float(value) for value in normal],
        "ground_normal_after": [float(value) for value in normal_after],
        "target_vertical": [0.0, 0.0, 1.0],
        "tilt_before_deg": tilt_before_deg,
        "tilt_after_deg": tilt_after_deg,
        "pivot": [float(value) for value in pivot],
        "rotation_matrix": rotation_matrix.tolist(),
        "preserve_ground_z": True,
        "ground_z_before": ground_before_z,
        "ground_z_after_before_shift": ground_after_z_before_shift,
        "z_shift": float(z_shift),
        "ground_z_after": float(np.median(ground_rotated[:, 2]))
    }
    return xyz_rotated.astype(np.float64), calibration_info

def calibrate_point_cloud_model(points: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:

    reset_random_seed()
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f'points must be an N x 3 array. Got shape {points.shape}.')
    if points.shape[0] == 0:
        raise RuntimeError('Point cloud calibration requires at least one valid input point.')

    voxel_size = 0.10
    remove_outliers = True
    nb_neighbors = 30
    std_ratio = 2.0
    tilt_threshold_deg = 5.0

    calibration_pcd = make_o3d_pcd_from_xyz(points).voxel_down_sample(voxel_size=voxel_size)
    if remove_outliers:
        calibration_pcd, _ = calibration_pcd.remove_statistical_outlier(
            nb_neighbors=nb_neighbors,
            std_ratio=std_ratio
        )

    calibration_points = sort_xyz_lexicographically(np.asarray(calibration_pcd.points, dtype=np.float64))
    calibration_pcd = make_o3d_pcd_from_xyz(calibration_points)
    if len(calibration_pcd.points) < 2000:
        raise RuntimeError('Too few points remain after calibration preprocessing. Reduce voxel_size or disable outlier removal.')

    raw_ground_z, raw_ground_info, raw_ground_pcd = estimate_ground_height_ransac_plane(calibration_pcd)
    overall_tilt_deg = float(raw_ground_info["tilt_deg"])
    calibration_required = overall_tilt_deg > tilt_threshold_deg

    if calibration_required:
        output_points, calibration_info = vertical_calibrate_xyz_by_ground_plane(
            points,
            raw_ground_info["plane"],
            np.asarray(raw_ground_pcd.points, dtype=np.float64)
        )
        ground_z_output = float(calibration_info["ground_z_after"])
        ground_plane_output = [0.0, 0.0, 1.0, -ground_z_output]
        decision = f"Applied vertical calibration because the overall tilt of {overall_tilt_deg:.6f}\u00b0 exceeds {tilt_threshold_deg:.2f}\u00b0."
    else:
        output_points = points.copy()
        ground_z_output = float(raw_ground_z)
        ground_plane_output = [float(value) for value in raw_ground_info["plane"]]
        calibration_info = {
            "enabled": True,
            "applied": False,
            "method": "no_calibration_required",
            "tilt_before_deg": overall_tilt_deg,
            "tilt_after_deg": overall_tilt_deg,
            "rotation_matrix": np.eye(3, dtype=np.float64).tolist(),
            "z_shift": 0.0,
            "preserve_ground_z": True
        }
        decision = f"Skipped vertical calibration because the overall tilt of {overall_tilt_deg:.6f}\u00b0 is at or below {tilt_threshold_deg:.2f}\u00b0."

    calibration_info.update({
        "ground_z": ground_z_output,
        "ground_plane": ground_plane_output,
        "ground_reference_coordinate_system": "output_las",
        "calibration_required": calibration_required,
        "calibration_applied": calibration_required,
        "tilt_threshold_deg": tilt_threshold_deg,
        "overall_tilt_deg": overall_tilt_deg,
        "decision": decision,
        "raw_ground_z_for_calibration": float(raw_ground_z),
        "raw_ground_info_for_calibration": raw_ground_info,
        "input_point_count": int(points.shape[0]),
        "output_point_count": int(output_points.shape[0]),
        "calib_preprocess_point_count": int(len(calibration_pcd.points)),
        "calib_voxel_size": voxel_size,
        "calib_remove_outliers": remove_outliers,
        "calib_nb_neighbors": nb_neighbors,
        "calib_std_ratio": std_ratio,
        "random_seed": 23,
        "deterministic_mode": True
    })
    return output_points, calibration_info


def run_las_building_calibration(input_las_path: str, output_dir: str):

    input_las_path = os.path.abspath(os.fspath(input_las_path))
    output_dir = os.path.abspath(os.fspath(output_dir))
    if not os.path.isfile(input_las_path):
        raise FileNotFoundError(f'Input LAS file not found: {input_las_path}')
    if os.path.splitext(input_las_path)[1].lower() != ".las":
        raise ValueError('The input must be a LAS file.')
    os.makedirs(output_dir, exist_ok=True)

    las = laspy.read(input_las_path)
    points = np.column_stack((
        np.asarray(las.x, dtype=np.float64),
        np.asarray(las.y, dtype=np.float64),
        np.asarray(las.z, dtype=np.float64),
    ))
    calibrated_points, calibration_info = calibrate_point_cloud_model(points)

    las.x = calibrated_points[:, 0]
    las.y = calibrated_points[:, 1]
    las.z = calibrated_points[:, 2]

    output_las_path = os.path.join(output_dir, "model_calibration.las")
    calibration_info_path = os.path.join(output_dir, "model_calibration_info.json")
    las.write(output_las_path)

    output_action = (
        "calibrated_and_saved"
        if calibration_info.get("calibration_applied", False)
        else "copied_without_calibration"
    )
    calibration_info.update({
        "input_las_path": input_las_path,
        "output_las_path": output_las_path,
        "calibration_info_path": calibration_info_path,
        "output_action": output_action,
    })
    with open(calibration_info_path, "w", encoding="utf-8") as file:
        json.dump(calibration_info, file, ensure_ascii=False, indent=2)

    print(f'Calibrated LAS: {output_las_path}')
    print(f'Calibration metadata JSON: {calibration_info_path}')
    return las, calibrated_points, calibration_info
