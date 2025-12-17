# Chapter 2: Sensor Systems and Perception

## Overview

Humanoid robots rely on a sophisticated array of sensors to perceive and understand their environment. This chapter explores the various sensor modalities used in humanoid robotics, including vision systems, inertial measurement units (IMUs), force/torque sensors, and tactile sensors. We'll examine how these sensors work together to create a comprehensive understanding of the robot's surroundings.

## Learning Objectives

By the end of this chapter, you will be able to:
- Identify and describe different types of sensors used in humanoid robots
- Understand sensor fusion techniques for environmental awareness
- Implement basic perception algorithms for object detection and recognition
- Explain the importance of calibration and sensor accuracy in robotic systems

## Types of Sensors in Humanoid Robots

### Vision Systems
Vision systems are crucial for humanoid robots to perceive their environment:

#### Cameras
- **RGB cameras**: Provide color information for object recognition
- **Stereo cameras**: Enable depth perception through triangulation
- **Infrared cameras**: Allow operation in low-light conditions
- **Event-based cameras**: Capture fast motion with minimal latency

#### Camera Specifications for Robotics
- Resolution: Typically 640x480 to 1920x1080 pixels
- Frame rate: 30-60 FPS for real-time processing
- Field of view: 60-120 degrees depending on application
- Dynamic range: Important for varying lighting conditions

### Inertial Measurement Units (IMUs)
IMUs provide critical information about the robot's orientation and motion:

#### Components of an IMU
- **Accelerometer**: Measures linear acceleration
- **Gyroscope**: Measures angular velocity
- **Magnetometer**: Measures magnetic field (compass function)

#### IMU Applications in Humanoid Robots
- Balance and posture control
- Motion tracking
- Orientation estimation
- Fall detection

### Force/Torque Sensors
These sensors measure forces and torques applied to the robot:

#### Applications
- Joint torque sensing for compliant control
- Foot force sensing for balance
- Hand force sensing for manipulation
- Collision detection

### Tactile Sensors
Tactile sensors provide information about touch and contact:

#### Types
- Pressure sensors
- Temperature sensors
- Texture sensors
- Slip detection sensors

## Sensor Fusion Techniques

Sensor fusion combines data from multiple sensors to create a more accurate and robust perception of the environment.

### Kalman Filtering
The Kalman filter is a common technique for sensor fusion:

```python
import numpy as np

class KalmanFilter:
    def __init__(self, initial_state, initial_uncertainty, process_noise, measurement_noise):
        self.state = initial_state  # [position, velocity]
        self.uncertainty = initial_uncertainty  # Covariance matrix
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise

    def predict(self, dt):
        """Predict next state based on motion model"""
        # State transition matrix for constant velocity model
        F = np.array([[1, dt],
                      [0, 1]])

        # Process noise covariance
        Q = np.array([[dt**4/4, dt**3/2],
                      [dt**3/2, dt**2]])
        Q = Q * self.process_noise

        # Predict state and uncertainty
        self.state = F @ self.state
        self.uncertainty = F @ self.uncertainty @ F.T + Q

    def update(self, measurement):
        """Update state based on measurement"""
        # Measurement matrix (we can only observe position)
        H = np.array([[1, 0]])

        # Innovation (measurement prediction error)
        innovation = measurement - H @ self.state
        innovation_covariance = H @ self.uncertainty @ H.T + self.measurement_noise

        # Kalman gain
        K = self.uncertainty @ H.T @ np.linalg.inv(innovation_covariance)

        # Update state and uncertainty
        self.state = self.state + K @ innovation
        I = np.eye(len(self.state))
        self.uncertainty = (I - K @ H) @ self.uncertainty
```

### Particle Filtering
Particle filters are useful for non-linear, non-Gaussian systems:

```python
import numpy as np

class ParticleFilter:
    def __init__(self, num_particles, state_dim, process_noise, measurement_noise):
        self.num_particles = num_particles
        self.state_dim = state_dim
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise

        # Initialize particles
        self.particles = np.random.randn(num_particles, state_dim)
        self.weights = np.ones(num_particles) / num_particles

    def predict(self, control_input, dt):
        """Predict particle states based on control input"""
        # Add process noise to particles
        noise = np.random.normal(0, self.process_noise, self.particles.shape)
        self.particles += noise

        # Apply motion model (simplified)
        self.particles[:, 1] += control_input * dt  # Update velocity

    def update(self, measurement):
        """Update particle weights based on measurement"""
        # Calculate likelihood of each particle given measurement
        diff = self.particles[:, 0] - measurement  # Assuming we measure first state
        likelihood = np.exp(-0.5 * (diff**2) / self.measurement_noise**2)

        # Update weights
        self.weights *= likelihood
        self.weights += 1e-300  # Avoid zero weights
        self.weights /= np.sum(self.weights)  # Normalize

    def resample(self):
        """Resample particles based on weights"""
        indices = np.random.choice(
            self.num_particles,
            size=self.num_particles,
            p=self.weights
        )
        self.particles = self.particles[indices]
        self.weights.fill(1.0 / self.num_particles)

    def estimate(self):
        """Get state estimate as weighted average of particles"""
        return np.average(self.particles, axis=0, weights=self.weights)
```

## Perception Algorithms

### Object Detection and Recognition

#### Feature-Based Detection
Feature-based methods identify objects by their distinctive features:

```python
import cv2
import numpy as np

def detect_objects_with_features(image):
    """Detect objects using feature-based approach"""
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Initialize SIFT detector
    sift = cv2.SIFT_create()

    # Find keypoints and descriptors
    keypoints, descriptors = sift.detectAndCompute(gray, None)

    # Draw keypoints
    img_with_keypoints = cv2.drawKeypoints(
        image, keypoints, None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )

    return img_with_keypoints, keypoints, descriptors

def match_features(desc1, desc2):
    """Match features between two images"""
    # Create BFMatcher object
    bf = cv2.BFMatcher()

    # Match descriptors
    matches = bf.knnMatch(desc1, desc2, k=2)

    # Apply ratio test
    good_matches = []
    for match_pair in matches:
        if len(match_pair) == 2:
            m, n = match_pair
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)

    return good_matches
```

#### Deep Learning-Based Detection
Modern approaches use deep neural networks:

```python
import torch
import torchvision
from torchvision import transforms

class ObjectDetectionModel:
    def __init__(self, model_name='fasterrcnn_resnet50_fpn'):
        """Initialize pre-trained object detection model"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
            pretrained=True
        )
        self.model = self.model.to(self.device)
        self.model.eval()

        self.transforms = transforms.Compose([
            transforms.ToTensor()
        ])

    def detect_objects(self, image):
        """Detect objects in image using deep learning model"""
        # Apply transforms
        image_tensor = self.transforms(image).unsqueeze(0).to(self.device)

        # Perform inference
        with torch.no_grad():
            predictions = self.model(image_tensor)

        # Process predictions
        boxes = predictions[0]['boxes'].cpu().numpy()
        labels = predictions[0]['labels'].cpu().numpy()
        scores = predictions[0]['scores'].cpu().numpy()

        # Filter by confidence threshold
        threshold = 0.5
        valid_indices = scores > threshold

        return {
            'boxes': boxes[valid_indices],
            'labels': labels[valid_indices],
            'scores': scores[valid_indices]
        }
```

## Multi-Modal Perception Systems

### Integration Framework
A multi-modal perception system combines different sensor modalities:

```python
class MultiModalPerception:
    def __init__(self):
        self.camera = self.initialize_camera()
        self.imu = self.initialize_imu()
        self.lidar = self.initialize_lidar()
        self.object_detector = ObjectDetectionModel()
        self.kalman_filter = KalmanFilter(
            initial_state=np.array([0, 0]),
            initial_uncertainty=np.eye(2),
            process_noise=0.1,
            measurement_noise=0.1
        )

    def initialize_camera(self):
        """Initialize camera system"""
        # In practice, this would initialize actual camera
        return {"resolution": (640, 480), "fps": 30}

    def initialize_imu(self):
        """Initialize IMU system"""
        # In practice, this would initialize actual IMU
        return {"gyro_range": 2000, "accel_range": 16}

    def initialize_lidar(self):
        """Initialize LIDAR system"""
        # In practice, this would initialize actual LIDAR
        return {"range": 10.0, "resolution": 0.5}

    def process_sensor_data(self, camera_data, imu_data, lidar_data):
        """Process and fuse sensor data"""
        # Process visual data
        visual_objects = self.object_detector.detect_objects(camera_data)

        # Process IMU data for orientation
        orientation = self.process_imu_data(imu_data)

        # Process LIDAR data for distance measurements
        distances = self.process_lidar_data(lidar_data)

        # Fuse data using Kalman filter
        fused_data = self.fuse_sensor_data(visual_objects, orientation, distances)

        return fused_data

    def process_imu_data(self, imu_data):
        """Process IMU data for orientation estimation"""
        # This would implement sensor fusion for orientation
        # using accelerometer and gyroscope data
        return {
            "roll": imu_data.get("roll", 0),
            "pitch": imu_data.get("pitch", 0),
            "yaw": imu_data.get("yaw", 0)
        }

    def process_lidar_data(self, lidar_data):
        """Process LIDAR data for distance measurements"""
        # This would convert raw LIDAR data to distance measurements
        return lidar_data.get("distances", [])

    def fuse_sensor_data(self, visual_objects, orientation, distances):
        """Fuse data from multiple sensors"""
        # Combine all sensor information into a coherent perception
        fused_result = {
            "objects": visual_objects,
            "orientation": orientation,
            "distances": distances,
            "timestamp": self.get_current_time()
        }

        return fused_result

    def get_current_time(self):
        """Get current timestamp"""
        import time
        return time.time()
```

## Calibration and Accuracy Considerations

### Camera Calibration
Camera calibration is essential for accurate perception:

```python
import cv2
import numpy as np

def calibrate_camera(images, pattern_size=(9, 6)):
    """Calibrate camera using checkerboard pattern"""
    # Prepare object points
    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)

    # Arrays to store object points and image points
    obj_points = []  # 3D points in real world space
    img_points = []  # 2D points in image plane

    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Find chessboard corners
        ret, corners = cv2.findChessboardCorners(gray, pattern_size, None)

        if ret:
            obj_points.append(objp)
            img_points.append(corners)

    if len(obj_points) > 0:
        # Perform calibration
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
            obj_points, img_points, gray.shape[::-1], None, None
        )

        return {
            "camera_matrix": mtx,
            "distortion_coefficients": dist,
            "rotation_vectors": rvecs,
            "translation_vectors": tvecs
        }

    return None
```

## Real-Time Perception Challenges

### Processing Constraints
Real-time perception systems must address several challenges:

1. **Latency**: Minimize delay between sensing and action
2. **Throughput**: Process sensor data at required frame rates
3. **Accuracy**: Maintain sufficient precision for robot tasks
4. **Robustness**: Handle varying environmental conditions

### Optimization Strategies
- **Parallel processing**: Use multi-threading for sensor data processing
- **Hardware acceleration**: Leverage GPUs for deep learning inference
- **Algorithm optimization**: Use efficient algorithms tailored for robotics
- **Sensor scheduling**: Prioritize critical sensors for real-time performance

## Code Implementation/Structure

Here's a complete example of a sensor fusion system for humanoid robot perception:

```python
#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, Imu, PointCloud2, CameraInfo
from cv_bridge import CvBridge
import cv2
import numpy as np

class SensorFusionNode(Node):
    def __init__(self):
        super().__init__('sensor_fusion_node')

        # Initialize CV bridge
        self.cv_bridge = CvBridge()

        # Create subscribers for different sensors
        self.image_sub = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10
        )

        self.imu_sub = self.create_subscription(
            Imu,
            '/imu/data',
            self.imu_callback,
            10
        )

        self.lidar_sub = self.create_subscription(
            PointCloud2,
            '/lidar/points',
            self.lidar_callback,
            10
        )

        # Timer for fusion processing
        self.fusion_timer = self.create_timer(0.033, self.process_fusion)  # ~30Hz

        # Storage for sensor data
        self.latest_image = None
        self.latest_imu = None
        self.latest_lidar = None

        # Initialize perception components
        self.object_detector = ObjectDetectionModel()

        self.get_logger().info('Sensor Fusion Node initialized')

    def image_callback(self, msg):
        """Handle incoming image data"""
        try:
            # Convert ROS image message to OpenCV format
            cv_image = self.cv_bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.latest_image = cv_image
        except Exception as e:
            self.get_logger().error(f'Error processing image: {e}')

    def imu_callback(self, msg):
        """Handle incoming IMU data"""
        self.latest_imu = {
            'orientation': [msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w],
            'angular_velocity': [msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z],
            'linear_acceleration': [msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z]
        }

    def lidar_callback(self, msg):
        """Handle incoming LIDAR data"""
        # Process LIDAR point cloud data
        self.latest_lidar = msg

    def process_fusion(self):
        """Process and fuse sensor data"""
        if self.latest_image is not None and self.latest_imu is not None:
            try:
                # Perform object detection on image
                objects = self.object_detector.detect_objects(self.latest_image)

                # Combine with IMU data for spatial context
                fused_data = {
                    'objects': objects,
                    'orientation': self.latest_imu['orientation'],
                    'timestamp': self.get_clock().now().nanoseconds
                }

                # Log detected objects
                if len(objects['boxes']) > 0:
                    self.get_logger().info(f'Detected {len(objects["boxes"])} objects')

            except Exception as e:
                self.get_logger().error(f'Error in fusion processing: {e}')

def main(args=None):
    rclpy.init(args=args)
    sensor_fusion_node = SensorFusionNode()

    try:
        rclpy.spin(sensor_fusion_node)
    except KeyboardInterrupt:
        pass
    finally:
        sensor_fusion_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
```

## Summary

Sensor systems form the foundation of humanoid robot perception, enabling these machines to understand and interact with their environment. By combining multiple sensor modalities through sensor fusion techniques, humanoid robots can achieve robust and accurate perception capabilities. The integration of vision, inertial, and other sensors through algorithms like Kalman filtering and particle filtering enables robots to operate effectively in complex, dynamic environments.

## Exercises

1. Implement a simple sensor fusion algorithm that combines data from an IMU and a camera to estimate object positions in 3D space.
2. Research and compare the specifications of different camera systems used in humanoid robotics, focusing on their advantages and limitations.
3. Design a calibration procedure for a multi-sensor system and implement the mathematical framework for correcting sensor errors.