# Planar AR Project

## Team Members
- **Lihu Zur** - ID: 322216151
- **Tomer Shukhman** - ID: 208682971

## Video Demonstrations
- [Part 1 - Perspective Transform](https://www.youtube.com/watch?v=IpKPXFdYUW0)
- [Part 2 - Cube Projection](https://www.youtube.com/watch?v=7PtEGi8is6c)
- [Part 3 - 3D Object Projection](https://www.youtube.com/watch?v=gX5_-4BkRvQ)

## Project Overview

This project implements a planar Augmented Reality (AR) system that recognizes a template image in video frames and projects virtual objects onto it. The system consists of three progressive modules, each building upon the previous one.

### Project Structure

```
AR-computer-vision/
├── common/                         # shared configuration, calibration, template-matching utilities
├── perspective_warping_projection/ # part 1 configuration and validation helpers
├── cube_projection/                # part 2 configuration, rendering, and validation helpers
├── object_projections/             # part 3 configuration, rendering, and model transforms
├── perspective_warping.py          # part 1 entry point: planar overlay
├── cube_planar_AR.py               # part 2 entry point: cube augmentation
├── planar_AR.py                    # part 3 entry point: 3D object augmentation
├── calibration_images/             # chessboard photos for camera calibration
├── template_images/                # template and overlay assets
└── videos/                         # source videos and exported results
```

## Modules

### Part 1: Perspective Warping
**File:** `perspective_warping.py`

Performs perspective transformation of the template onto video frames.

#### Algorithm Flow

1. **Feature Detection**: Apply SIFT to extract features from the template image
2. **Matcher Initialization**: Initialize FLANN-based matcher for better performance
3. **Per-Frame Processing**:
   - Apply SIFT to detect features in current frame
   - Match template features to frame features using `knnMatch`
   - Apply ratio test to filter good matches
   - Extract source and destination points
   - Compute homography matrix using `cv2.findHomography` with RANSAC
   - Transform template corners to frame coordinates using `cv2.perspectiveTransform`
   - Warp overlay image using `cv2.warpPerspective`
   - Apply mask to blend overlay onto frame

#### Optimizations

**Fallback Mechanism**
- Validates detected points form a valid rectangle
- Uses most recent valid points when detection fails
- Assumes small inter-frame changes
- Fixes gaps in non-consecutive bad frames

**Smoothing Mechanism**
- Sliding window averaging over 3 frames (previous, current, next)
- Reduces jitter and creates smoother transitions
- Balances temporal smoothing with minimal delay

#### Results

✅ **Strengths:**
- Accurate template tracking across all frames
- Handles rotation, translation, and scale changes
- No significant disappearances or twisting

⚠️ **Limitations:**
- Minor inaccuracies in some frames due to:
  - Blurry frames
  - Template not perfectly horizontal
  - CV2 function precision limits

---

### Part 2: Cube Projection
**File:** `cube_planar_AR.py`

Projects a 3D cube onto a specific location on the recognized template.

#### Algorithm Flow

1. **Camera Calibration**: Use chessboard calibration to obtain camera matrix and distortion coefficients
2. **Homography Computation**: Follow Part 1 flow (steps 1-3.4) to find homographic projection
3. **Cube Base Projection**: Transform 4 bottom face points (z=0) to frame coordinates
4. **Pose Estimation**: Use `cv2.solvePnP` to compute rotation (r-vector) and translation (t-vector):
   - Input: 3D cube base points, projected 2D points, camera matrix, distortion coefficients
   - Flag: `cv2.SOLVEPNP_ITERATIVE` (Levenberg-Marquardt optimization)
5. **Full Cube Projection**: Use `cv2.projectPoints` to project all 8 cube vertices
6. **Rendering**: Draw cube using custom `draw_cube()` function

#### Optimizations

**Fallback Mechanism**
- Validates detected points form a valid cube
- Uses most recent valid cube when detection fails
- Ensures continuous cube display

**Smoothing Mechanism**
- Averages cube corners over 3-frame sliding window
- Reduces orientation jitter
- Smoother motion tracking

#### Results

✅ **Strengths:**
- Accurate cube placement on template
- Stable tracking despite camera motion
- Handles rotation, translation, and scale changes

⚠️ **Limitations:**
- Minor cube twisting in some frames due to:
  - Blurry frames
  - Template orientation issues
  - Tolerance factors

---

### Part 3: 3D Object Projection
**File:** `planar_AR.py`

Projects a sophisticated 3D object (statue) onto the recognized template.

#### Algorithm Flow

1. **Camera Calibration**: Same as Part 2
2. **Homography Computation**: Follow Parts 1 & 2 (steps 1-3.4)
3. **Template Edge Projection**: Transform template corners to frame coordinates
4. **Pose Estimation**: Use `cv2.solvePnP` with template corners (z=0)
5. **Transformation Matrix Computation**:
   - Compute extrinsic transformation matrix
   - Compute CV to Open3D transformation matrix
   - Compute Z-axis rotation based on detected feature orientation
   - Compute 180° X-axis rotation
   - Multiply all matrices for final transformation
6. **3D Object Rendering** (using Open3D):
   - Load mesh and scale appropriately
   - Apply final transformation matrix
   - Extract focal lengths and principal point
   - Create `PinholeCameraIntrinsic` with camera parameters
   - Render with magenta background (for masking)
   - Apply view control with camera parameters
   - Capture rendered image
7. **Overlay on Frame**:
   - Convert to HSV and detect magenta mask
   - Create binary mask (invert to keep non-magenta pixels)
   - Remove magenta background
   - Compute homography from object corners to target position
   - Apply perspective warp
   - Blend foreground and background

#### Results

✅ **Achievements:**
- Correct object placement on template
- Accurate scaling
- Proper rotation around X and Y axes

⚠️ **Known Issues:**
- Object appears to "lay down" during zoom operations
- Slight position shifting on template

---

## Technical Details

### Perspective-n-Point (PnP) Problem

The PnP problem estimates camera position and orientation from:
- **Input**: n 3D world points and their corresponding 2D image projections
- **Output**: Rotation matrix (R) and translation vector (t)

#### Mathematical Formulation

The relationship between 3D point (Xᵢ, Yᵢ, Zᵢ) and 2D point (xᵢ, yᵢ):

```
[xᵢ]       [X]
[yᵢ] = K [R|t] [Y]
[1 ]       [Z]
           [1]
```

Where:
- **K**: 3×3 camera intrinsic matrix (focal length, optical center)
- **R**: 3×3 rotation matrix (camera orientation)
- **t**: 3×1 translation vector (camera position)
- **[R|t]**: 3×4 extrinsic matrix (world-to-camera transform)

#### Optimization Problem

Minimize reprojection error:
```
argmin Σᵢ ||pᵢ - project(K, R, t, Pᵢ)||²
```

#### Solution Methods

1. **EPnP**: Efficient closed-form solution using reference points
2. **DLS**: Direct Linear Transform (requires ≥6 correspondences)
3. **Levenberg-Marquardt**: Iterative nonlinear optimization ⭐ *Used in this project*
4. **RANSAC-based PnP**: Robust estimation with outlier rejection

#### PnP Variants

- **Classical PnP**: Minimum 4 correspondences, known intrinsics
- **1-Point PnP**: Single correspondence with known focal length
- **Robust PnP**: Includes outlier rejection (RANSAC)
- **Non-central PnP**: For omnidirectional/fisheye cameras
- **Stereo PnP**: For stereo camera systems

**This project uses**: Classical PnP with `cv2.SOLVEPNP_ITERATIVE` flag

---

## Dependencies

- OpenCV (cv2)
- NumPy
- Open3D (Part 3 only)
- Python 3.x

## Key Technologies

- **Feature Detection**: SIFT (Scale-Invariant Feature Transform)
- **Feature Matching**: FLANN-based matcher
- **Homography**: RANSAC-based estimation
- **Camera Calibration**: Chessboard pattern
- **3D Rendering**: Open3D library
- **Pose Estimation**: PnP with Levenberg-Marquardt optimization

## Usage

```bash
# Part 1: Perspective Warping
python perspective_warping.py

# Part 2: Cube Projection
python cube_planar_AR.py

# Part 3: 3D Object Projection
python planar_AR.py
```

## Configuration

Each part has its own configuration module:
- `perspective_warping_projection/` for overlay assets, thresholds, and validation checks
- `cube_projection/` for cube dimensions, rendering utilities, and validation
- `object_projections/` for 3D model paths, rendering settings, and pose transformations
- Shared parameters such as feature-matching thresholds and calibration paths live in `common/config.py`

Common configuration includes:
- RANSAC threshold
- Minimum good match points
- Template and calibration image paths
- Calibration parameters

## Assets

- **template.png**: Target template for recognition
- **overlay.png**: Image to overlay in Part 1
- **Calibration images**: Chessboard patterns for camera calibration
- **3D model**: Statue mesh for Part 3

---

## Performance Notes

### General Performance
- Successfully tracks template through various transformations
- Handles quick changes in rotation, translation, and scale
- Optimizations significantly improve stability and smoothness

### Challenges
- Blurry frames reduce detection accuracy
- Non-horizontal templates introduce minor distortions
- CV2 function precision limits affect accuracy
- Zoom operations in Part 3 cause perspective issues

---

## License

Academic project for computer vision course.

---

## Acknowledgments

Implementation based on classical computer vision techniques including SIFT, FLANN matching, homography estimation, and PnP pose estimation.
