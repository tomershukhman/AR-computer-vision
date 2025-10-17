import cv2
import numpy as np


def compute_transformation_matrix(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R
    T[:3, 3] = tvec.flatten()
    return T


def get_cv_to_open3d_transform() -> np.ndarray:
    return np.array([
        [1, 0, 0, 0],
        [0, -1, 0, 0],
        [0, 0, -1, 0],
        [0, 0, 0, 1]
    ], dtype=np.float32)


def get_dynamic_correction_transform(detected_corners_2D: np.ndarray) -> np.ndarray:
    corners = detected_corners_2D.reshape(-1, 2)
    vec = corners[1] - corners[0]
    angle = np.arctan2(vec[1], vec[0])
    Rz = np.array([
        [np.cos(angle), -np.sin(angle), 0],
        [np.sin(angle),  np.cos(angle), 0],
        [0, 0, 1]
    ], dtype=np.float32)
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = Rz
    return T


def get_local_x_180_transform() -> np.ndarray:
    Rx = np.array([
        [1, 0, 0],
        [0, -1, 0],
        [0, 0, -1]
    ], dtype=np.float32)
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = Rx
    return T


def calculate_transformation(rvec, tvec, detected_corners_2D, z_offset=0.1):
    T_cv = compute_transformation_matrix(rvec, tvec)
    T_conv = get_cv_to_open3d_transform()
    T_dyn = get_dynamic_correction_transform(detected_corners_2D)
    T_local_x = get_local_x_180_transform()

    # Correct transformation order
    T_full = T_conv @ T_cv @ T_local_x @ T_dyn

    # # Apply Z-offset correction
    # T_full[2, 3] -= z_offset

    return T_full

