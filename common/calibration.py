# ar/calibration.py
import cv2
import numpy as np
from glob import glob
from common.config import Config


def calibrate_camera() -> tuple:
    """Calibrates the camera using chessboard images and returns the camera matrix and distortion coefficients."""
    obj_points, img_points = [], []
    pattern_points = np.zeros((np.prod(Config.PATTERN_SIZE), 3), np.float32)
    pattern_points[:, :2] = np.indices(Config.PATTERN_SIZE).T.reshape(-1, 2)
    pattern_points *= Config.SQUARE_SIZE

    img_names = glob(Config.CALIBRATION_IMAGES_PATH)
    if not img_names:
        raise ValueError(
            f"No calibration images found in {Config.CALIBRATION_IMAGES_PATH}!")
    for fn in img_names:
        img = cv2.imread(fn, cv2.IMREAD_COLOR)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, Config.PATTERN_SIZE)
        if found:
            obj_points.append(pattern_points)
            img_points.append(corners)
    first_img = cv2.imread(img_names[0], cv2.IMREAD_COLOR)
    if first_img is None:
        raise ValueError("Could not read the first calibration image!")
    h, w = first_img.shape[:2]
    ret, camera_matrix, dist_coefs, _, _ = cv2.calibrateCamera(
        obj_points, img_points, (w, h), None, None
    )
    if not ret:
        raise ValueError("Camera calibration failed!")
    return camera_matrix, dist_coefs
