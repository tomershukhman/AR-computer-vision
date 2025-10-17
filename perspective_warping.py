import cv2
import numpy as np
import argparse
from tqdm import tqdm

from perspective_warping_projection.validation import is_rectangle
from common.config import Config as CommonConfig
from perspective_warping_projection.config import Config


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Template Matching with SIFT and Offline Smoothing")
    parser.add_argument('--export', action='store_true',
                        help="Enable export mode without visualization")
    parser.add_argument('--debug-frame', type=int,
                        help="Debug a specific frame by frame number")
    return parser.parse_args()


def smooth_sequence(seq):
    kernel_size = 3
    kernel = np.ones(kernel_size, dtype=np.float32) / kernel_size
    num_frames, num_features = seq.shape
    smoothed = np.zeros_like(seq, dtype=np.float32)
    pad = kernel_size // 2
    seq_padded = np.pad(seq, ((pad, pad), (0, 0)), mode='edge')
    for i in range(num_frames):
        smoothed[i] = np.sum(seq_padded[i:i + kernel_size]
                             * kernel[:, np.newaxis], axis=0)
    return smoothed


def main():
    args = parse_arguments()

    template = cv2.imread(CommonConfig.TEMPLATE_PATH, cv2.IMREAD_GRAYSCALE)
    if template is None:
        raise FileNotFoundError("Template image not found!")

    overlay_image = cv2.imread(Config.OVERLAY_IMAGE_PATH, cv2.IMREAD_UNCHANGED)
    if overlay_image is None:
        raise FileNotFoundError("Overlay image not found!")

    sift = cv2.SIFT_create()
    keypoints_template, descriptors_template = sift.detectAndCompute(
        template, None)

    cap = cv2.VideoCapture(CommonConfig.VIDEO_INPUT)
    if not cap.isOpened():
        raise FileNotFoundError("Input video not found or cannot be opened!")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_rate = int(cap.get(cv2.CAP_PROP_FPS))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames = []
    detected_corners_list = []
    last_good_matrix = None

    h, w = template.shape
    template_corners = np.float32(
        [[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)

    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    with tqdm(total=frame_count, desc="Processing frames") as pbar:
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            frames.append(frame.copy())

            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            keypoints_frame, descriptors_frame = sift.detectAndCompute(
                gray_frame, None)

            corners = None

            if descriptors_frame is not None:
                matches = flann.knnMatch(
                    descriptors_template, descriptors_frame, k=2)
                good_matches = [m for m, n in matches if m.distance <
                                CommonConfig.GOOD_MATCH_RATIO_TEST_THRESHOLD * n.distance]

                if len(good_matches) > 10:
                    src_pts = np.float32(
                        [keypoints_template[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                    dst_pts = np.float32(
                        [keypoints_frame[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                    matrix, mask = cv2.findHomography(
                        src_pts, dst_pts, cv2.RANSAC, CommonConfig.RANSAC_THRESHOLD)
                    if matrix is not None:
                        warped_corners = cv2.perspectiveTransform(
                            template_corners, matrix)
                        if is_rectangle(warped_corners):
                            last_good_matrix = matrix
                            corners = warped_corners.reshape(4, 2)

            if corners is None and last_good_matrix is not None:
                corners = cv2.perspectiveTransform(
                    template_corners, last_good_matrix).reshape(4, 2)

            detected_corners_list.append(corners)
            pbar.update(1)
    cap.release()

    corners_array = np.array([c if c is not None else np.zeros(
        (4, 2), dtype=np.float32) for c in detected_corners_list], dtype=np.float32)
    num_frames = corners_array.shape[0]
    corners_flat = corners_array.reshape(num_frames, 8)

    smoothed_corners_flat = smooth_sequence(corners_flat)
    smoothed_corners = smoothed_corners_flat.reshape(
        num_frames, 4, 2).astype(np.int32)

    out = cv2.VideoWriter(Config.VIDEO_OUTPUT, cv2.VideoWriter_fourcc(
        *'mp4v'), frame_rate, (frame_width, frame_height))

    for i, frame in enumerate(tqdm(frames, desc="Writing frames")):
        pts = smoothed_corners[i].reshape((-1, 1, 2))

        src_pts = np.float32([[0, 0], [overlay_image.shape[1], 0], [
                             overlay_image.shape[1], overlay_image.shape[0]], [0, overlay_image.shape[0]]])
        dst_pts = smoothed_corners[i].astype(np.float32)

        homography_matrix, _ = cv2.findHomography(src_pts, dst_pts)

        warped_overlay = cv2.warpPerspective(
            overlay_image, homography_matrix, (frame.shape[1], frame.shape[0]))

        if warped_overlay.shape[2] == 4:
            alpha_channel = warped_overlay[:, :, 3]
            mask = alpha_channel > 0

            # Apply the overlay only where the mask is True
            frame[mask] = warped_overlay[mask][:, :3]
        else:
            mask = (warped_overlay.sum(axis=2) > 0)
            frame[mask] = warped_overlay[mask]

        if not args.export:
            cv2.imshow('Smoothed Frame', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        out.write(frame)

    out.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()