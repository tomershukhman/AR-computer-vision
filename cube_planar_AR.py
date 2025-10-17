import cv2
import argparse
import traceback
import numpy as np
from collections import deque
from common import calibration, template_matching
from common.config import Config as CommonConfig
from cube_projection.config import Config
from cube_projection import validation
from cube_projection.renderer import draw_cube

def parse_arguments():
    parser = argparse.ArgumentParser(description="Template Matching with SIFT")
    parser.add_argument('--export', action='store_true',
                        help="Enable export mode without visualization")
    parser.add_argument('--debug-frame', type=int,
                        help="Debug a specific frame by frame number")
    parser.add_argument('--trim', action='store_true',
                        help="Use trimmed video")
    return parser.parse_args()

def smooth_sequence(seq, kernel_size=3):  # Reduced from 7 to 5 for weaker smoothing
    """
    Smooths a 2D array (num_frames x features) along the time axis
    using a simple moving-average filter.
    """
    kernel = np.ones(kernel_size, dtype=np.float32) / kernel_size
    num_frames, num_features = seq.shape
    smoothed = np.zeros_like(seq, dtype=np.float32)
    pad = kernel_size // 2
    seq_padded = np.pad(seq, ((pad, pad), (0, 0)), mode='edge')
    for i in range(num_frames):
        smoothed[i] = np.sum(seq_padded[i:i + kernel_size] * kernel[:, np.newaxis], axis=0)
    return smoothed

def initialize_video_capture():
    cap = cv2.VideoCapture(CommonConfig.VIDEO_INPUT)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_rate = int(cap.get(cv2.CAP_PROP_FPS))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(Config.VIDEO_OUTPUT, fourcc,
                          frame_rate, (frame_width, frame_height))

    return cap, out, frame_count, frame_rate

def process_frame(frame, frame_number, camera_matrix, dist_coefs, template_kp, template_desc, imgpts_history, kernel_size=3):
    try:
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, _, frame_kp, frame_desc = template_matching.sift(frame_gray)

        is_valid_match, src_pts, dst_pts = template_matching.match_template(
            template_kp, template_desc, frame_kp, frame_desc)

        if is_valid_match:
            H, _ = template_matching.find_homography(src_pts, dst_pts)
            transformed_points = cv2.perspectiveTransform(
                Config.CORNERS_OFFSET, H)

            if transformed_points.shape[0] >= 4:
                success, rvec, tvec = cv2.solvePnP(
                    Config.CUBE_POINTS[:4],
                    transformed_points[:4].reshape(-1, 2),
                    camera_matrix, dist_coefs,
                    flags=cv2.SOLVEPNP_ITERATIVE
                )

                if success:
                    imgpts, _ = cv2.projectPoints(
                        Config.CUBE_POINTS, rvec, tvec, camera_matrix, dist_coefs)

                    if validation.is_valid_cube(imgpts):
                        imgpts_history.append(imgpts.reshape(-1, 2))

                        # Smooth the sequence if history length exceeds the kernel size
                        if len(imgpts_history) > kernel_size:
                            imgpts_history.popleft()
                        
                        smoothed_seq = smooth_sequence(np.array(imgpts_history).reshape(len(imgpts_history), -1))
                        smoothed_imgpts = smoothed_seq[-1].reshape(-1, 1, 2)
                        return draw_cube(frame, smoothed_imgpts), imgpts_history
                    else:
                        print("Not a valid cube!")
                else:
                    print("PnP failed!")
            else:
                print("Didn't find 4 points")

    except Exception as e:
        print(f"Error in frame {frame_number}: {e}")
        traceback.print_exc()
    
    return draw_cube(frame, imgpts_history[-1] if imgpts_history else None), imgpts_history

def main():
    args = parse_arguments()
    camera_matrix, dist_coefs = calibration.calibrate_camera()

    template_image = cv2.imread(
        CommonConfig.TEMPLATE_PATH, cv2.IMREAD_GRAYSCALE)
    sift = cv2.SIFT_create()
    template_kp, template_desc = sift.detectAndCompute(template_image, None)

    cap, out, _, _ = initialize_video_capture()
    imgpts_history = deque(maxlen=5)  # Store past imgpts for smoothing (reduced length)
    frame_number = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_number += 1
        frame, imgpts_history = process_frame(
            frame, frame_number, camera_matrix, dist_coefs, template_kp, template_desc, imgpts_history)

        if not args.export:
            cv2.putText(frame, f"Frame: {frame_number}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Projection", frame)

            key = cv2.waitKey(1)
            if key == ord(' '):
                while cv2.waitKey(0) != ord(' '):
                    pass
            if key == ord('q'):
                break

        out.write(frame)

    cap.release()
    out.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
