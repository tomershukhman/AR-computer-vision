import cv2
import numpy as np
from common.config import Config
from typing import Tuple, List, Optional


def sift(frame_gray: np.ndarray) -> Tuple[List[cv2.KeyPoint], np.ndarray, List[cv2.KeyPoint], np.ndarray]:
    """
    Detects keypoints and computes descriptors for the template and the input frame using SIFT.

    Args:
        frame_gray (np.ndarray): Grayscale image of the current video frame.

    Returns:
        Tuple containing:
            - template_kp (List[cv2.KeyPoint]): Keypoints from the template image.
            - template_desc (np.ndarray): Descriptors of the template keypoints.
            - frame_kp (List[cv2.KeyPoint]): Keypoints from the frame image.
            - frame_desc (np.ndarray): Descriptors of the frame keypoints.
    """
    template = cv2.imread(Config.TEMPLATE_PATH, cv2.IMREAD_COLOR)
    if template is None or frame_gray is None:
        raise ValueError("Could not read template or scene image!")

    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create()

    template_kp, template_desc = sift.detectAndCompute(template_gray, None)
    frame_kp, frame_desc = sift.detectAndCompute(frame_gray, None)

    return template_kp, template_desc, frame_kp, frame_desc


def match_template(template_kp: List[cv2.KeyPoint], template_desc: np.ndarray,
                   frame_kp: List[cv2.KeyPoint], frame_desc: np.ndarray) -> Tuple[bool, np.ndarray, np.ndarray]:
    """
    Matches template keypoints with frame keypoints using FLANN-based matcher.

    Args:
        template_kp (List[cv2.KeyPoint]): Keypoints from the template image.
        template_desc (np.ndarray): Descriptors of the template keypoints.
        frame_kp (List[cv2.KeyPoint]): Keypoints from the frame image.
        frame_desc (np.ndarray): Descriptors of the frame keypoints.

    Returns:
        Tuple containing:
            - is_valid_match (bool): Indicates if the match is valid based on the threshold.
            - src_pts (np.ndarray): Source points from the template.
            - dst_pts (np.ndarray): Destination points from the frame.
    """
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
    matches = flann.knnMatch(template_desc, frame_desc, k=2)

    good_matches = [m for m, n in matches if m.distance <
                    Config.GOOD_MATCH_RATIO_TEST_THRESHOLD * n.distance]

    src_pts = np.float32(
        [template_kp[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32(
        [frame_kp[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    return len(good_matches) >= Config.MIN_GOOD_MATCH_POINTS, src_pts, dst_pts


def find_homography(src_pts: np.ndarray, dst_pts: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Computes the homography matrix using RANSAC to find the transformation between source and destination points.

    Args:
        src_pts (np.ndarray): Source points from the template.
        dst_pts (np.ndarray): Destination points from the frame.

    Returns:
        Tuple containing:
            - H (np.ndarray): Homography matrix.
            - mask (np.ndarray): Mask indicating inliers and outliers.
    """
    H, mask = cv2.findHomography(
        src_pts, dst_pts, cv2.RANSAC, Config.RANSAC_THRESHOLD)
    return H, mask


def perspective_transform(template_gray: np.ndarray, H: np.ndarray) -> np.ndarray:
    """
    Applies perspective transformation to the corners of the template image.

    Args:
        template_gray (np.ndarray): Grayscale image of the template.
        H (np.ndarray): Homography matrix.

    Returns:
        np.ndarray: Transformed corner points in the frame.
    """
    hT, wT = template_gray.shape
    template_corners_2D = np.array(
        [[0, 0], [wT, 0], [wT, hT], [0, hT]], dtype=np.float32).reshape(-1, 1, 2)
    detected_corners_2D = cv2.perspectiveTransform(template_corners_2D, H)
    return detected_corners_2D


def get_template_corners_2D() -> np.ndarray:
    """
    Retrieves the corner coordinates of the template image in 2D space.

    Returns:
        np.ndarray: 2D coordinates of the template corners.
    """
    template = cv2.imread(Config.TEMPLATE_PATH, cv2.IMREAD_COLOR)
    if template is None:
        raise ValueError("Could not read template image!")

    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    hT, wT = template_gray.shape

    template_corners_2D = np.array([
        [0, 0],
        [wT, 0],
        [wT, hT],
        [0, hT]
    ], dtype=np.float32).reshape(-1, 1, 2)

    return template_corners_2D
