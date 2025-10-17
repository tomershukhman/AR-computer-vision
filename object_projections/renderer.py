import cv2
import open3d as o3d
import numpy as np
from object_projections.config import Config


import cv2
import open3d as o3d
import numpy as np
from object_projections.config import Config


import cv2
import open3d as o3d
import numpy as np
from object_projections.config import Config


import cv2
import open3d as o3d
import numpy as np
from object_projections.config import Config


def render_3d_model(T_full: np.ndarray, camera_matrix, width: int = 800, height: int = 600, bg_color: tuple = (1.0, 0.0, 1.0), scale: float = 1.0) -> np.ndarray:
    # Load and prepare the mesh
    mesh = o3d.io.read_triangle_mesh(Config.OBJ_PATH)
    if mesh.is_empty():
        raise ValueError(f"Could not load mesh from {Config.OBJ_PATH}")

    mesh.compute_vertex_normals()
    mesh.scale(scale, center=mesh.get_center())
    mesh.transform(T_full)

    # Extract camera intrinsics from the OpenCV matrix
    fx, fy = camera_matrix[0, 0], camera_matrix[1, 1]
    cx, cy = camera_matrix[0, 2], camera_matrix[1, 2]

    # Ensure width and height match the intrinsic dimensions
    width = int(2 * cx)   # Adjust width based on camera center
    height = int(2 * cy)  # Adjust height based on camera center

    intrinsic = o3d.camera.PinholeCameraIntrinsic(
        width, height, fx, fy, cx, cy)

    # Properly initialize PinholeCameraParameters
    cam_params = o3d.camera.PinholeCameraParameters()
    cam_params.intrinsic = intrinsic
    cam_params.extrinsic = T_full

    # Create a window that matches the intrinsic dimensions
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=width, height=height)
    vis.add_geometry(mesh)

    render_opt = vis.get_render_option()
    render_opt.background_color = np.array(bg_color, dtype=np.float32)

    # Apply camera parameters to the view control
    ctr = vis.get_view_control()
    ctr.convert_from_pinhole_camera_parameters(cam_params)

    vis.poll_events()
    vis.update_renderer()

    # Capture the rendered image
    img_float = vis.capture_screen_float_buffer(do_render=True)
    vis.destroy_window()

    img_np = (np.asarray(img_float) * 255).astype(np.uint8)
    return cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)


def overlay_images(frame_color: np.ndarray, obj_img_bgr: np.ndarray, detected_corners_2D: np.ndarray) -> np.ndarray:
    obj_hsv = cv2.cvtColor(obj_img_bgr, cv2.COLOR_BGR2HSV)
    lower_pink = np.array([140, 50, 50], dtype=np.uint8)
    upper_pink = np.array([170, 255, 255], dtype=np.uint8)

    mask_pink = cv2.inRange(obj_hsv, lower_pink, upper_pink)
    mask_object = cv2.bitwise_not(mask_pink)

    obj_no_bg = cv2.bitwise_and(obj_img_bgr, obj_img_bgr, mask=mask_object)

    # Apply homography for perspective-correct overlay
    src_pts = np.array([
        [0, 0],
        [obj_no_bg.shape[1] - 1, 0],
        [obj_no_bg.shape[1] - 1, obj_no_bg.shape[0] - 1],
        [0, obj_no_bg.shape[0] - 1]
    ], dtype=np.float32)

    H, _ = cv2.findHomography(src_pts, detected_corners_2D)
    warped_obj = cv2.warpPerspective(
        obj_no_bg, H, (frame_color.shape[1], frame_color.shape[0]))
    mask_warped = cv2.warpPerspective(
        mask_object, H, (frame_color.shape[1], frame_color.shape[0]))

    # Blend the object with the scene
    bg = cv2.bitwise_and(frame_color, frame_color,
                         mask=cv2.bitwise_not(mask_warped))
    fg = cv2.bitwise_and(warped_obj, warped_obj, mask=mask_warped)
    final_frame = cv2.add(bg, fg)

    return final_frame
