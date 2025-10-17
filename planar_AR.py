import argparse
import cv2
from tqdm import tqdm  # Added tqdm import
from object_projections import renderer, transformations
from object_projections.config import Config
from common.config import Config as CommonConfig
from common import calibration, template_matching


def parse_arguments():
    parser = argparse.ArgumentParser(description="Template Matching with SIFT")
    parser.add_argument('--export', action='store_true',
                        help="Enable export mode without visualization")
    parser.add_argument('--debug-frame', type=int,
                        help="Debug a specific frame by frame number")
    parser.add_argument('--trim', action='store_true',
                        help="Use trimmed video")
    return parser.parse_args()


def initialize_video():
    cap = cv2.VideoCapture(CommonConfig.VIDEO_INPUT)
    out = cv2.VideoWriter(
        Config.VIDEO_OUTPUT,
        cv2.VideoWriter_fourcc(*'mp4v'),
        int(cap.get(cv2.CAP_PROP_FPS)),
        (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
         int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    )
    return cap, out


def process_frame(frame, camera_matrix, dist_coefs):
    try:
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        template_kp, template_desc, frame_kp, frame_desc = template_matching.sift(
            frame_gray)
        is_valid_match, src_pts, dst_pts = template_matching.match_template(
            template_kp, template_desc, frame_kp, frame_desc)

        if is_valid_match:
            H, _ = template_matching.find_homography(src_pts, dst_pts)
            detected_corners_2D = cv2.perspectiveTransform(
                template_matching.get_template_corners_2D(), H)

            success, rvec, tvec = cv2.solvePnP(
                CommonConfig.TEMPLATE_3D_POINTS,
                detected_corners_2D,
                camera_matrix,
                dist_coefs,
                flags=cv2.SOLVEPNP_ITERATIVE
            )

            if success:
                T_full = transformations.calculate_transformation(
                rvec, tvec, detected_corners_2D)


                obj_img_bgr = renderer.render_3d_model(T_full, camera_matrix, frame.shape[:2])
                frame = renderer.overlay_images(
                    frame, obj_img_bgr, detected_corners_2D)

    except Exception as e:
        print(f"Error in frame processing: {e}")

    return frame


def main():
    args = parse_arguments()
    camera_matrix, dist_coefs = calibration.calibrate_camera()
    cap, out = initialize_video()
    frame_number = 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)
                       )  # Total number of frames

    with tqdm(total=total_frames, desc="Processing Frames") as pbar:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_number += 1
            frame = process_frame(frame, camera_matrix, dist_coefs)

            if not args.export:
                cv2.putText(frame, f"Frame: {frame_number}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.imshow("Result", frame)

                key = cv2.waitKey(1)
                if key == ord(' '):
                    while cv2.waitKey(0) != ord(' '):
                        pass
                if key == ord('q'):
                    break

            out.write(frame)
            pbar.update(1)  # Update progress bar

    cap.release()
    out.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
