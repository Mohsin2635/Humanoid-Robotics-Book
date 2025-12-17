# Chapter 1: Perception Systems and Computer Vision

## Overview

Robust perception is critical for humanoid robots to operate in unstructured environments. This chapter covers the fundamentals of computer vision specifically applied to robotics, including visual processing pipelines, feature extraction, and real-time object recognition. We'll also explore depth estimation and 3D reconstruction techniques that enable spatial awareness.

## Learning Objectives

By the end of this chapter, you will be able to:
- Implement fundamental computer vision algorithms for robotic applications
- Extract and match features for object recognition and tracking
- Perform depth estimation and 3D reconstruction from visual data
- Design real-time visual processing pipelines for robotics
- Calibrate camera systems and apply geometric transformations

## Visual Processing for Robotic Applications

### Camera Models and Calibration

Understanding camera models is essential for accurate perception in robotics.

```python
import cv2
import numpy as np
from typing import Tuple, List, Optional

class CameraModel:
    def __init__(self, width: int, height: int, fx: float, fy: float, cx: float, cy: float):
        """
        Initialize camera model with intrinsic parameters

        Args:
            width: Image width in pixels
            height: Image height in pixels
            fx, fy: Focal lengths in pixels
            cx, cy: Principal point coordinates
        """
        self.width = width
        self.height = height
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy

        # Camera intrinsic matrix
        self.K = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ])

        # Distortion coefficients (assuming no distortion for simplicity)
        self.dist_coeffs = np.zeros(5)

    def project_3d_to_2d(self, points_3d: np.ndarray) -> np.ndarray:
        """
        Project 3D points to 2D image coordinates
        """
        # Normalize by z-coordinate (for perspective projection)
        points_2d = np.zeros((points_3d.shape[0], 2))

        for i, point in enumerate(points_3d):
            x, y, z = point
            if z != 0:
                points_2d[i, 0] = self.fx * (x / z) + self.cx
                points_2d[i, 1] = self.fy * (y / z) + self.cy
            else:
                points_2d[i, :] = [self.cx, self.cy]  # Principal point for zero depth

        return points_2d

    def project_2d_to_3d(self, points_2d: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """
        Project 2D points to 3D space given depth information
        """
        points_3d = np.zeros((points_2d.shape[0], 3))

        for i, (point, d) in enumerate(zip(points_2d, depth)):
            u, v = point
            points_3d[i, 0] = (u - self.cx) * d / self.fx  # X coordinate
            points_3d[i, 1] = (v - self.cy) * d / self.fy  # Y coordinate
            points_3d[i, 2] = d  # Z coordinate (depth)

        return points_3d

class CameraCalibrator:
    def __init__(self):
        self.camera_matrix = None
        self.dist_coeffs = None

    def calibrate_camera(self, images: List[np.ndarray],
                        pattern_size: Tuple[int, int] = (9, 6),
                        square_size: float = 0.025) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calibrate camera using checkerboard pattern

        Args:
            images: List of images containing checkerboard pattern
            pattern_size: Number of inner corners per a chessboard row and column
            square_size: Size of a square in your defined unit (meter, millimeter, etc.)
        """
        # Prepare object points
        objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
        objp *= square_size  # Scale to real-world units

        # Arrays to store object points and image points from all images
        obj_points = []  # 3D points in real world space
        img_points = []  # 2D points in image plane

        for img in images:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # Find the chess board corners
            ret, corners = cv2.findChessboardCorners(gray, pattern_size, None)

            # If found, add object points and image points
            if ret:
                obj_points.append(objp)
                # Refine corner locations
                corners2 = cv2.cornerSubPix(
                    gray, corners, (11, 11), (-1, -1),
                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                )
                img_points.append(corners2)

        if len(obj_points) > 0:
            # Perform camera calibration
            ret, self.camera_matrix, self.dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
                obj_points, img_points, gray.shape[::-1], None, None
            )

            return self.camera_matrix, self.dist_coeffs
        else:
            raise ValueError("Could not find checkerboard pattern in any of the images")
```

### Image Preprocessing for Robotics

```python
class ImagePreprocessor:
    def __init__(self):
        pass

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for robotic vision applications
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Apply histogram equalization to improve contrast
        equalized = cv2.equalizeHist(blurred)

        return equalized

    def adaptive_threshold(self, image: np.ndarray,
                          block_size: int = 11,
                          C: int = 2) -> np.ndarray:
        """
        Apply adaptive threshold for varying lighting conditions
        """
        return cv2.adaptiveThreshold(
            image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, block_size, C
        )

    def edge_detection(self, image: np.ndarray,
                      low_threshold: int = 50,
                      high_threshold: int = 150) -> np.ndarray:
        """
        Detect edges using Canny edge detector
        """
        return cv2.Canny(image, low_threshold, high_threshold)
```

## Feature Extraction and Object Recognition

### Feature Detection and Description

```python
class FeatureDetector:
    def __init__(self, detector_type: str = 'SIFT'):
        self.detector_type = detector_type
        self.detector = self._initialize_detector(detector_type)

    def _initialize_detector(self, detector_type: str):
        """Initialize feature detector based on type"""
        if detector_type == 'SIFT':
            return cv2.SIFT_create()
        elif detector_type == 'ORB':
            return cv2.ORB_create()
        elif detector_type == 'AKAZE':
            return cv2.AKAZE_create()
        else:
            raise ValueError(f"Unsupported detector type: {detector_type}")

    def detect_and_compute(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect keypoints and compute descriptors
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        keypoints, descriptors = self.detector.detectAndCompute(gray, None)
        return np.array(keypoints), descriptors

    def detect_keypoints(self, image: np.ndarray) -> List[cv2.KeyPoint]:
        """
        Detect keypoints in image
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        keypoints = self.detector.detect(gray, None)
        return keypoints

class FeatureMatcher:
    def __init__(self, matcher_type: str = 'FLANN'):
        self.matcher_type = matcher_type
        if matcher_type == 'FLANN':
            # FLANN matcher for SIFT/SURF features
            FLANN_INDEX_KDTREE = 1
            index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
            search_params = dict(checks=50)
            self.matcher = cv2.FlannBasedMatcher(index_params, search_params)
        else:
            # Brute force matcher
            self.matcher = cv2.BFMatcher()

    def match_features(self, desc1: np.ndarray, desc2: np.ndarray,
                      ratio_threshold: float = 0.7) -> List[cv2.DMatch]:
        """
        Match features between two sets of descriptors
        """
        if desc1 is None or desc2 is None:
            return []

        # Find matches
        matches = self.matcher.knnMatch(desc1, desc2, k=2)

        # Apply Lowe's ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < ratio_threshold * n.distance:
                    good_matches.append(m)

        return good_matches

    def find_homography(self, kp1: List[cv2.KeyPoint], kp2: List[cv2.KeyPoint],
                       matches: List[cv2.DMatch],
                       reprojection_threshold: float = 5.0) -> Optional[np.ndarray]:
        """
        Find homography transformation between matched points
        """
        if len(matches) >= 4:
            # Get matched points
            src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

            # Find homography using RANSAC
            H, mask = cv2.findHomography(
                src_pts, dst_pts,
                cv2.RANSAC, reprojection_threshold,
                maxIters=2000, confidence=0.99
            )

            return H
        else:
            return None
```

### Object Recognition Pipeline

```python
class ObjectRecognizer:
    def __init__(self, feature_detector: FeatureDetector,
                 feature_matcher: FeatureMatcher):
        self.feature_detector = feature_detector
        self.feature_matcher = feature_matcher
        self.object_database = {}  # Store object models

    def add_object_model(self, name: str, image: np.ndarray):
        """
        Add an object model to the database
        """
        keypoints, descriptors = self.feature_detector.detect_and_compute(image)
        self.object_database[name] = {
            'image': image,
            'keypoints': keypoints,
            'descriptors': descriptors
        }

    def recognize_object(self, query_image: np.ndarray,
                        min_matches: int = 10) -> List[Tuple[str, float]]:
        """
        Recognize objects in query image
        """
        query_kp, query_desc = self.feature_detector.detect_and_compute(query_image)
        results = []

        for obj_name, obj_data in self.object_database.items():
            if obj_data['descriptors'] is None or query_desc is None:
                continue

            matches = self.feature_matcher.match_features(
                obj_data['descriptors'], query_desc
            )

            if len(matches) >= min_matches:
                # Calculate match score (higher is better)
                score = len(matches) / max(len(obj_data['descriptors']), len(query_desc))
                results.append((obj_name, score))

        # Sort by score (descending)
        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def localize_object(self, query_image: np.ndarray,
                       object_name: str) -> Optional[np.ndarray]:
        """
        Localize a specific object in the query image
        """
        if object_name not in self.object_database:
            return None

        obj_data = self.object_database[object_name]
        query_kp, query_desc = self.feature_detector.detect_and_compute(query_image)

        matches = self.feature_matcher.match_features(
            obj_data['descriptors'], query_desc
        )

        if len(matches) >= 10:
            # Find homography to get object location
            H = self.feature_matcher.find_homography(
                obj_data['keypoints'], query_kp, matches
            )

            if H is not None:
                # Get object corners from reference image
                h, w = obj_data['image'].shape[:2]
                obj_corners = np.float32([
                    [0, 0], [w, 0], [w, h], [0, h]
                ]).reshape(-1, 1, 2)

                # Transform corners to query image
                img_corners = cv2.perspectiveTransform(obj_corners, H)

                return img_corners.reshape(-1, 2)

        return None
```

## Depth Estimation and 3D Reconstruction

### Stereo Vision

```python
class StereoVision:
    def __init__(self, camera_matrix1: np.ndarray, camera_matrix2: np.ndarray,
                 dist_coeffs1: np.ndarray, dist_coeffs2: np.ndarray,
                 R: np.ndarray, T: np.ndarray):
        """
        Initialize stereo vision system

        Args:
            camera_matrix1, camera_matrix2: Camera intrinsic matrices
            dist_coeffs1, dist_coeffs2: Distortion coefficients
            R: Rotation matrix between cameras
            T: Translation vector between cameras
        """
        self.camera_matrix1 = camera_matrix1
        self.camera_matrix2 = camera_matrix2
        self.dist_coeffs1 = dist_coeffs1
        self.dist_coeffs2 = dist_coeffs2
        self.R = R
        self.T = T

        # Compute stereo rectification
        self.R1, self.R2, self.P1, self.P2, self.Q, self.roi1, self.roi2 = \
            self._compute_rectification()

        # Initialize stereo matcher
        self.stereo_matcher = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=16*10,  # Must be divisible by 16
            blockSize=5,
            P1=8 * 3 * 5**2,
            P2=32 * 3 * 5**2,
            disp12MaxDiff=1,
            uniquenessRatio=15,
            speckleWindowSize=0,
            speckleRange=2,
            preFilterCap=63,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
        )

    def _compute_rectification(self):
        """
        Compute stereo rectification parameters
        """
        size = (640, 480)  # Assuming image size, adjust as needed

        R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
            self.camera_matrix1, self.dist_coeffs1,
            self.camera_matrix2, self.dist_coeffs2,
            size, self.R, self.T,
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=-1,  # No scaling
            newImageSize=size
        )

        return R1, R2, P1, P2, Q, roi1, roi2

    def compute_disparity(self, left_img: np.ndarray,
                         right_img: np.ndarray) -> np.ndarray:
        """
        Compute disparity map from stereo images
        """
        # Rectify images
        map1x, map1y = cv2.initUndistortRectifyMap(
            self.camera_matrix1, self.dist_coeffs1,
            self.R1, self.P1,
            (left_img.shape[1], left_img.shape[0]),
            cv2.CV_32FC1
        )

        map2x, map2y = cv2.initUndistortRectifyMap(
            self.camera_matrix2, self.dist_coeffs2,
            self.R2, self.P2,
            (right_img.shape[1], right_img.shape[0]),
            cv2.CV_32FC1
        )

        left_rectified = cv2.remap(left_img, map1x, map1y, cv2.INTER_LINEAR)
        right_rectified = cv2.remap(right_img, map2x, map2y, cv2.INTER_LINEAR)

        # Convert to grayscale
        if len(left_rectified.shape) == 3:
            left_gray = cv2.cvtColor(left_rectified, cv2.COLOR_BGR2GRAY)
            right_gray = cv2.cvtColor(right_rectified, cv2.COLOR_BGR2GRAY)
        else:
            left_gray = left_rectified
            right_gray = right_rectified

        # Compute disparity
        disparity = self.stereo_matcher.compute(left_gray, right_gray).astype(np.float32)

        # Normalize disparity for visualization
        disparity = disparity / 16.0  # SGBM returns 16-bit fixed point

        return disparity

    def point_cloud_from_disparity(self, disparity: np.ndarray,
                                  left_img: np.ndarray = None) -> np.ndarray:
        """
        Generate 3D point cloud from disparity map
        """
        # Reproject disparity to 3D
        points_3d = cv2.reprojectImageTo3D(disparity, self.Q)

        # Optionally, colorize points with left image
        if left_img is not None:
            # Flatten arrays for easier handling
            points_3d_flat = points_3d.reshape(-1, 3)
            colors_flat = left_img.reshape(-1, 3) if len(left_img.shape) == 3 else \
                         np.repeat(left_img.reshape(-1, 1), 3, axis=1)

            # Remove invalid points (where disparity <= 0)
            valid_mask = disparity.flatten() > 0
            points_3d_filtered = points_3d_flat[valid_mask]
            colors_filtered = colors_flat[valid_mask]

            return points_3d_filtered, colors_filtered

        return points_3d
```

### Structure from Motion (SfM)

```python
class StructureFromMotion:
    def __init__(self):
        self.feature_detector = FeatureDetector('SIFT')
        self.feature_matcher = FeatureMatcher('FLANN')
        self.camera_poses = []  # Store camera poses
        self.points_3d = []     # Store reconstructed 3D points

    def initialize_reconstruction(self, img1: np.ndarray, img2: np.ndarray,
                                 K: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Initialize SfM reconstruction with two images
        """
        # Detect and match features
        kp1, desc1 = self.feature_detector.detect_and_compute(img1)
        kp2, desc2 = self.feature_detector.detect_and_compute(img2)

        matches = self.feature_matcher.match_features(desc1, desc2)

        if len(matches) < 8:
            raise ValueError("Not enough matches to compute fundamental matrix")

        # Get matched points
        pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])

        # Compute fundamental matrix
        F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.RANSAC, 4, 0.999)
        F = F/F[2,2]  # Normalize

        # Compute essential matrix
        E = K.T @ F @ K

        # Decompose essential matrix to get rotation and translation
        _, R, t, _ = cv2.recoverPose(E, pts1, pts2, K)

        # Initialize camera poses
        # First camera at origin looking forward
        self.camera_poses = [
            np.eye(4),  # Identity pose for first camera
        ]

        # Second camera pose
        pose2 = np.eye(4)
        pose2[:3, :3] = R
        pose2[:3, 3] = t.flatten()
        self.camera_poses.append(pose2)

        # Triangulate 3D points
        # Convert to normalized coordinates
        pts1_norm = cv2.undistortPoints(pts1.reshape(-1, 1, 2), K, None)
        pts2_norm = cv2.undistortPoints(pts2.reshape(-1, 1, 2), K, None)

        # Create projection matrices
        P1 = K @ np.hstack((np.eye(3), np.zeros((3, 1))))
        P2 = K @ np.hstack((R, t))

        # Triangulate points
        points_4d = cv2.triangulatePoints(
            P1, P2,
            pts1_norm.reshape(-1, 2).T,
            pts2_norm.reshape(-1, 2).T
        )

        # Convert to 3D
        points_3d = (points_4d[:3] / points_4d[3]).T
        self.points_3d = points_3d

        return R, t

    def add_view(self, new_img: np.ndarray, K: np.ndarray) -> bool:
        """
        Add a new view to the reconstruction
        """
        # Detect features in new image
        new_kp, new_desc = self.feature_detector.detect_and_compute(new_img)

        if new_desc is None:
            return False

        # Match with existing points
        success = False
        for i, (cam_pose, img_desc) in enumerate(zip(self.camera_poses,
                                                     [self.feature_detector.detect_and_compute(img)[1]
                                                      for img in [new_img]])):  # Simplified
            if img_desc is not None:
                matches = self.feature_matcher.match_features(new_desc, img_desc)

                if len(matches) >= 20:  # Sufficient matches
                    # Estimate pose using PnP
                    matched_pts_3d = self.points_3d[[m.trainIdx for m in matches if m.trainIdx < len(self.points_3d)]]
                    matched_pts_2d = np.float32([new_kp[m.queryIdx].pt for m in matches if m.trainIdx < len(self.points_3d)])

                    if len(matched_pts_3d) >= 4:
                        success, rvec, tvec = cv2.solvePnPRansac(
                            matched_pts_3d, matched_pts_2d, K, None
                        )

                        if success:
                            # Convert rotation vector to matrix
                            R, _ = cv2.Rodrigues(rvec)

                            # Create new camera pose
                            new_pose = np.eye(4)
                            new_pose[:3, :3] = R
                            new_pose[:3, 3] = tvec.flatten()

                            self.camera_poses.append(new_pose)
                            break

        return success
```

## Real-Time Processing Constraints

### Optimized Processing Pipeline

```python
import threading
import queue
import time

class RealTimeVisionProcessor:
    def __init__(self, max_queue_size: int = 10):
        self.input_queue = queue.Queue(maxsize=max_queue_size)
        self.output_queue = queue.Queue(maxsize=max_queue_size)
        self.running = False
        self.processing_thread = None

        # Initialize components
        self.feature_detector = FeatureDetector('ORB')  # ORB is faster than SIFT
        self.image_preprocessor = ImagePreprocessor()

        # Processing parameters
        self.frame_skip = 2  # Process every 2nd frame to save computation
        self.frame_count = 0

    def start_processing(self):
        """Start the real-time processing thread"""
        self.running = True
        self.processing_thread = threading.Thread(target=self._processing_loop)
        self.processing_thread.start()

    def stop_processing(self):
        """Stop the real-time processing"""
        self.running = False
        if self.processing_thread:
            self.processing_thread.join()

    def _processing_loop(self):
        """Main processing loop running in separate thread"""
        while self.running:
            try:
                # Get image from input queue
                img = self.input_queue.get(timeout=0.1)

                # Process image
                processed_img = self._process_frame(img)

                # Put result in output queue
                if not self.output_queue.full():
                    self.output_queue.put(processed_img)

                self.input_queue.task_done()

            except queue.Empty:
                continue  # Continue loop even if queue is empty

    def _process_frame(self, img: np.ndarray) -> dict:
        """Process a single frame"""
        start_time = time.time()

        # Preprocess image
        preprocessed = self.image_preprocessor.preprocess_image(img)

        # Detect features
        keypoints, descriptors = self.feature_detector.detect_and_compute(img)

        # Measure processing time
        processing_time = time.time() - start_time

        result = {
            'image': img,
            'preprocessed': preprocessed,
            'keypoints': keypoints,
            'descriptors': descriptors,
            'processing_time': processing_time,
            'frame_time': time.time()
        }

        return result

    def process_image(self, img: np.ndarray) -> Optional[dict]:
        """Process image and return results"""
        if not self.input_queue.full():
            self.input_queue.put(img)

        # Get result if available
        try:
            result = self.output_queue.get_nowait()
            return result
        except queue.Empty:
            return None

    def get_fps_stats(self) -> dict:
        """Get frames per second statistics"""
        # This would be implemented with frame timing
        return {
            'target_fps': 30,
            'actual_fps': 0,  # Would be calculated from timing
            'avg_processing_time': 0.0
        }
```

## Code Implementation/Structure

Here's a complete example of a computer vision system for humanoid robots:

```python
#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
from std_msgs.msg import String
from geometry_msgs.msg import Point

class HumanoidVisionNode(Node):
    def __init__(self):
        super().__init__('humanoid_vision_node')

        # Initialize CV bridge
        self.cv_bridge = CvBridge()

        # Create subscriber for camera images
        self.image_sub = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10
        )

        # Create publishers for vision results
        self.object_pub = self.create_publisher(String, '/detected_objects', 10)
        self.feature_pub = self.create_publisher(String, '/features', 10)
        self.depth_pub = self.create_publisher(Point, '/depth_estimate', 10)

        # Initialize vision components
        self.feature_detector = FeatureDetector('ORB')
        self.object_recognizer = ObjectRecognizer(
            self.feature_detector,
            FeatureMatcher('FLANN')
        )

        # Add some example objects to recognize
        # In practice, these would be loaded from a database
        self.setup_object_database()

        # Processing timer (30 FPS)
        self.process_timer = self.create_timer(0.033, self.process_vision)

        # Current image and processing results
        self.current_image = None
        self.processing_results = None

        self.get_logger().info('Humanoid Vision Node initialized')

    def setup_object_database(self):
        """Setup object recognition database with example objects"""
        # This is a placeholder - in practice, you'd load actual object images
        # For demonstration, we'll create synthetic images
        try:
            # Create example object images (in practice, these would be real images)
            bottle_img = self.create_example_object_image('bottle', (200, 200))
            cup_img = self.create_example_object_image('cup', (200, 200))

            self.object_recognizer.add_object_model('bottle', bottle_img)
            self.object_recognizer.add_object_model('cup', cup_img)

            self.get_logger().info('Object database initialized with example objects')
        except Exception as e:
            self.get_logger().warn(f'Could not initialize object database: {e}')

    def create_example_object_image(self, name: str, size: tuple) -> np.ndarray:
        """Create an example object image for demonstration"""
        img = np.zeros((size[1], size[0], 3), dtype=np.uint8)

        if name == 'bottle':
            # Draw a simple bottle shape
            cv2.rectangle(img, (90, 50), (110, 150), (255, 255, 255), -1)
            cv2.rectangle(img, (80, 150), (120, 170), (255, 255, 255), -1)
        elif name == 'cup':
            # Draw a simple cup shape
            cv2.circle(img, (100, 100), 60, (255, 255, 255), -1)
            cv2.rectangle(img, (140, 70), (160, 130), (255, 255, 255), -1)

        return img

    def image_callback(self, msg: Image):
        """Handle incoming camera images"""
        try:
            # Convert ROS image message to OpenCV format
            cv_image = self.cv_bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

            # Store current image for processing
            self.current_image = cv_image

        except Exception as e:
            self.get_logger().error(f'Error processing image: {e}')

    def process_vision(self):
        """Main vision processing function"""
        if self.current_image is None:
            return

        try:
            # Process the current image
            results = self._process_single_image(self.current_image)

            # Publish results
            self._publish_vision_results(results)

        except Exception as e:
            self.get_logger().error(f'Error in vision processing: {e}')

    def _process_single_image(self, image: np.ndarray) -> dict:
        """Process a single image and return results"""
        results = {}

        # 1. Feature detection
        keypoints, descriptors = self.feature_detector.detect_and_compute(image)
        results['keypoints_count'] = len(keypoints) if keypoints is not None else 0

        # 2. Object recognition
        recognized_objects = self.object_recognizer.recognize_object(image)
        results['recognized_objects'] = recognized_objects

        # 3. Basic image analysis
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        results['edge_density'] = np.sum(edges > 0) / edges.size

        # 4. Color analysis (simplified)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        results['dominant_color'] = self._get_dominant_color(hsv)

        return results

    def _get_dominant_color(self, hsv_image: np.ndarray) -> str:
        """Get dominant color from HSV image"""
        # Simple color quantization for demonstration
        h, s, v = cv2.split(hsv_image)

        # Calculate histogram
        hist, _ = np.histogram(h.flatten(), bins=8, range=(0, 180))

        # Find dominant hue range
        dominant_bin = np.argmax(hist)
        hue_ranges = [
            (0, 15, 'red'),
            (15, 45, 'orange'),
            (45, 75, 'yellow'),
            (75, 105, 'green'),
            (105, 135, 'blue'),
            (135, 165, 'purple'),
            (165, 180, 'red')
        ]

        for h_min, h_max, color_name in hue_ranges:
            if h_min <= dominant_bin * 22.5 < h_max:  # 180/8 = 22.5
                return color_name

        return 'unknown'

    def _publish_vision_results(self, results: dict):
        """Publish vision processing results"""
        # Publish recognized objects
        if results['recognized_objects']:
            obj_str = ', '.join([f"{obj[0]}({obj[1]:.2f})" for obj in results['recognized_objects']])
            obj_msg = String()
            obj_msg.data = f"Objects: {obj_str}"
            self.object_pub.publish(obj_msg)

        # Publish feature information
        feature_msg = String()
        feature_msg.data = f"Features: {results['keypoints_count']}, Dominant color: {results['dominant_color']}"
        self.feature_pub.publish(feature_msg)

        # Publish a sample depth estimate (simplified)
        depth_msg = Point()
        depth_msg.x = 1.0  # Placeholder depth
        depth_msg.y = 0.0
        depth_msg.z = 0.0
        self.depth_pub.publish(depth_msg)

def main(args=None):
    rclpy.init(args=args)
    vision_node = HumanoidVisionNode()

    try:
        rclpy.spin(vision_node)
    except KeyboardInterrupt:
        pass
    finally:
        vision_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
```

## Summary

Computer vision and perception systems are fundamental to humanoid robot operation in real-world environments. This chapter covered essential topics from camera models and calibration to feature detection, object recognition, and 3D reconstruction. We explored techniques for real-time processing under computational constraints and implemented complete vision processing pipelines. The examples demonstrate how these concepts can be applied to create robust perception systems for humanoid robots that enable them to understand and interact with their environment.

## Exercises

1. Implement a real-time object tracking system that can follow multiple objects simultaneously.
2. Design and implement a visual SLAM system using the SfM techniques covered in this chapter.
3. Create a depth estimation system using monocular vision and learnable priors.
4. Implement an optimized feature detection pipeline that can run at 60 FPS on embedded hardware.