# Chapter 2: Simultaneous Localization and Mapping (SLAM)

## Overview

SLAM is fundamental to autonomous robotics, enabling robots to build maps of unknown environments while simultaneously localizing themselves within those maps. This chapter covers various SLAM approaches including visual SLAM, LiDAR SLAM, and multi-sensor fusion techniques. We'll explore the challenges of real-time SLAM in dynamic environments.

## Learning Objectives

By the end of this chapter, you will be able to:
- Understand the fundamental concepts and mathematical foundations of SLAM
- Implement visual and LiDAR-based SLAM algorithms
- Apply filter-based and optimization-based SLAM approaches
- Handle loop closure detection and map optimization
- Design real-time SLAM systems for dynamic environments

## Mathematical Foundations of SLAM

### SLAM Problem Formulation

The SLAM problem can be formulated as estimating the robot's trajectory and the map of landmarks simultaneously:

```
P(x_0:t, m | z_1:t, u_1:t)
```

Where:
- x_0:t: Robot poses from time 0 to t
- m: Map of landmarks
- z_1:t: Observations
- u_1:t: Control inputs

```python
import numpy as np
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional
import copy

class SLAMState:
    def __init__(self, robot_pose: np.ndarray, landmarks: List[np.ndarray]):
        """
        Initialize SLAM state

        Args:
            robot_pose: [x, y, theta] representing robot pose
            landmarks: List of landmark positions [x, y]
        """
        self.robot_pose = robot_pose  # [x, y, theta]
        self.landmarks = landmarks    # List of [x, y] positions
        self.covariance = np.eye(len(robot_pose) + 2*len(landmarks))  # State covariance

    def get_robot_state_size(self) -> int:
        """Get size of robot state vector"""
        return 3  # x, y, theta

    def get_total_state_size(self) -> int:
        """Get total size of state vector (robot + landmarks)"""
        return self.get_robot_state_size() + 2 * len(self.landmarks)

    def get_robot_covariance(self) -> np.ndarray:
        """Get covariance block for robot state"""
        return self.covariance[:3, :3]

    def get_landmark_covariance(self, landmark_idx: int) -> np.ndarray:
        """Get covariance block for specific landmark"""
        start_idx = 3 + 2 * landmark_idx
        return self.covariance[start_idx:start_idx+2, start_idx:start_idx+2]

class MotionModel:
    def __init__(self, process_noise: np.ndarray = None):
        """
        Initialize motion model for SLAM

        Args:
            process_noise: Process noise covariance matrix (3x3 for 2D motion + rotation)
        """
        if process_noise is None:
            # Default process noise: higher for rotation than translation
            self.process_noise = np.diag([0.1, 0.1, 0.05])  # [x, y, theta]
        else:
            self.process_noise = process_noise

    def predict(self, state: SLAMState, control: np.ndarray, dt: float = 1.0) -> SLAMState:
        """
        Predict robot state based on control input

        Args:
            state: Current SLAM state
            control: Control input [v, omega] where v is linear velocity, omega is angular velocity
            dt: Time step

        Returns:
            Predicted state
        """
        # Unpack current state
        x, y, theta = state.robot_pose
        v, omega = control

        # Motion model: differential drive
        if abs(omega) < 1e-6:  # Straight line motion
            new_x = x + v * dt * np.cos(theta)
            new_y = y + v * dt * np.sin(theta)
            new_theta = theta
        else:  # Circular motion
            radius = v / omega
            new_x = x + radius * (np.sin(theta + omega * dt) - np.sin(theta))
            new_y = y + radius * (np.cos(theta) - np.cos(theta + omega * dt))
            new_theta = theta + omega * dt

        # Normalize angle
        new_theta = np.arctan2(np.sin(new_theta), np.cos(new_theta))

        # Create new state
        new_robot_pose = np.array([new_x, new_y, new_theta])
        new_state = SLAMState(new_robot_pose, state.landmarks.copy())

        # Update covariance using Jacobian
        F = self._get_motion_jacobian(state.robot_pose, control, dt)
        new_state.covariance = F @ state.covariance @ F.T + self._get_process_noise_jacobian(state, dt)

        return new_state

    def _get_motion_jacobian(self, pose: np.ndarray, control: np.ndarray, dt: float) -> np.ndarray:
        """
        Get Jacobian of motion model with respect to state
        """
        x, y, theta = pose
        v, omega = control

        F = np.eye(3)  # Only robot state part of Jacobian

        if abs(omega) < 1e-6:  # Straight line motion
            F[0, 2] = -v * dt * np.sin(theta)
            F[1, 2] = v * dt * np.cos(theta)
        else:  # Circular motion
            radius = v / omega
            F[0, 2] = radius * (np.cos(theta + omega * dt) - np.cos(theta))
            F[1, 2] = radius * (np.sin(theta) - np.sin(theta + omega * dt))

        return F

    def _get_process_noise_jacobian(self, state: SLAMState, dt: float) -> np.ndarray:
        """
        Get process noise Jacobian for covariance propagation
        """
        Q = np.zeros_like(state.covariance)
        Q[:3, :3] = self.process_noise * dt
        return Q
```

### Observation Model

```python
class ObservationModel:
    def __init__(self, sensor_noise: np.ndarray = None):
        """
        Initialize observation model for SLAM

        Args:
            sensor_noise: Sensor noise covariance matrix (2x2 for range + bearing)
        """
        if sensor_noise is None:
            # Default sensor noise: 0.1m for range, 0.01rad for bearing
            self.sensor_noise = np.diag([0.1, 0.01])
        else:
            self.sensor_noise = sensor_noise

    def predict_observation(self, state: SLAMState, landmark_idx: int) -> np.ndarray:
        """
        Predict observation of a landmark from current robot pose

        Args:
            state: Current SLAM state
            landmark_idx: Index of landmark to observe

        Returns:
            Predicted observation [range, bearing]
        """
        if landmark_idx >= len(state.landmarks):
            raise ValueError("Landmark index out of bounds")

        # Robot pose
        rx, ry, rtheta = state.robot_pose

        # Landmark position
        lx, ly = state.landmarks[landmark_idx]

        # Calculate range and bearing
        dx = lx - rx
        dy = ly - ry
        range_pred = np.sqrt(dx**2 + dy**2)
        bearing_pred = np.arctan2(dy, dx) - rtheta

        # Normalize bearing
        bearing_pred = np.arctan2(np.sin(bearing_pred), np.cos(bearing_pred))

        return np.array([range_pred, bearing_pred])

    def observation_jacobian(self, state: SLAMState, landmark_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get Jacobians of observation model with respect to robot state and landmark

        Returns:
            Tuple of (H_robot, H_landmark) where:
            - H_robot: Jacobian w.r.t. robot state [range, bearing] / [x, y, theta]
            - H_landmark: Jacobian w.r.t. landmark [range, bearing] / [lx, ly]
        """
        rx, ry, rtheta = state.robot_pose
        lx, ly = state.landmarks[landmark_idx]

        dx = lx - rx
        dy = ly - ry
        q = dx**2 + dy**2
        sqrt_q = np.sqrt(q)

        # Jacobian w.r.t. robot state
        H_robot = np.zeros((2, 3))
        H_robot[0, 0] = -dx / sqrt_q  # dr/dx
        H_robot[0, 1] = -dy / sqrt_q  # dr/dy
        H_robot[0, 2] = 0             # dr/dtheta

        H_robot[1, 0] = dy / q        # dtheta/dx
        H_robot[1, 1] = -dx / q       # dtheta/dy
        H_robot[1, 2] = -1            # dtheta/dtheta

        # Jacobian w.r.t. landmark
        H_landmark = np.zeros((2, 2))
        H_landmark[0, 0] = dx / sqrt_q  # dr/dlx
        H_landmark[0, 1] = dy / sqrt_q  # dr/dly

        H_landmark[1, 0] = -dy / q      # dtheta/dlx
        H_landmark[1, 1] = dx / q       # dtheta/dly

        return H_robot, H_landmark

    def add_landmark(self, state: SLAMState, observation: np.ndarray) -> SLAMState:
        """
        Add a new landmark to the map based on observation

        Args:
            state: Current SLAM state
            observation: [range, bearing] from robot to landmark

        Returns:
            Updated state with new landmark
        """
        r, bearing = observation
        rx, ry, rtheta = state.robot_pose

        # Convert to global coordinates
        landmark_x = rx + r * np.cos(rtheta + bearing)
        landmark_y = ry + r * np.sin(rtheta + bearing)

        # Create new landmark
        new_landmark = np.array([landmark_x, landmark_y])

        # Update state
        new_landmarks = state.landmarks + [new_landmark]
        new_state = SLAMState(state.robot_pose, new_landmarks)

        # Expand covariance matrix
        old_size = state.covariance.shape[0]
        new_size = old_size + 2
        new_cov = np.zeros((new_size, new_size))

        # Copy old covariance
        new_cov[:old_size, :old_size] = state.covariance

        # Initialize new landmark uncertainty (high initially)
        new_cov[old_size:, old_size:] = np.eye(2) * 1000

        new_state.covariance = new_cov
        return new_state
```

## Filter-Based SLAM

### Extended Kalman Filter (EKF) SLAM

```python
class EKFSLAM:
    def __init__(self, motion_model: MotionModel, observation_model: ObservationModel):
        self.motion_model = motion_model
        self.observation_model = observation_model

    def initialize_state(self, initial_pose: np.ndarray) -> SLAMState:
        """
        Initialize SLAM state with robot pose and empty landmark list
        """
        return SLAMState(initial_pose, [])

    def predict(self, state: SLAMState, control: np.ndarray, dt: float = 1.0) -> SLAMState:
        """
        Prediction step: predict next state based on control input
        """
        return self.motion_model.predict(state, control, dt)

    def update(self, state: SLAMState, observations: List[Tuple[int, np.ndarray]]) -> SLAMState:
        """
        Update step: incorporate observations into state estimate

        Args:
            state: Current SLAM state
            observations: List of (landmark_id, [range, bearing]) tuples
                         Use -1 for new landmarks
        """
        if not observations:
            return state

        new_state = copy.deepcopy(state)

        for obs_landmark_id, obs in observations:
            if obs_landmark_id == -1:  # New landmark
                # Add new landmark to state
                new_state = self.observation_model.add_landmark(new_state, obs)

                # Get the ID of the newly added landmark
                new_landmark_id = len(new_state.landmarks) - 1

                # Continue with data association and update for new landmark
                self._update_existing_landmark(new_state, new_landmark_id, obs)
            else:  # Existing landmark
                self._update_existing_landmark(new_state, obs_landmark_id, obs)

        return new_state

    def _update_existing_landmark(self, state: SLAMState, landmark_id: int, observation: np.ndarray):
        """
        Update state based on observation of existing landmark
        """
        # Predict observation
        z_pred = self.observation_model.predict_observation(state, landmark_id)

        # Get Jacobians
        H_robot, H_landmark = self.observation_model.observation_jacobian(state, landmark_id)

        # Innovation
        innovation = observation - z_pred

        # Normalize bearing innovation
        innovation[1] = np.arctan2(np.sin(innovation[1]), np.cos(innovation[1]))

        # Calculate innovation covariance
        robot_size = 3
        landmark_start = robot_size + 2 * landmark_id
        P_robot = state.covariance[:robot_size, :robot_size]
        P_robot_landmark = state.covariance[:robot_size, landmark_start:landmark_start+2]
        P_landmark_robot = state.covariance[landmark_start:landmark_start+2, :robot_size]
        P_landmark = state.covariance[landmark_start:landmark_start+2, landmark_start:landmark_start+2]

        # Combined state Jacobian
        H_combined = np.zeros((2, state.get_total_state_size()))
        H_combined[:, :robot_size] = H_robot
        H_combined[:, landmark_start:landmark_start+2] = H_landmark

        # Innovation covariance
        S = H_combined @ state.covariance @ H_combined.T + self.observation_model.sensor_noise

        # Kalman gain
        K = state.covariance @ H_combined.T @ np.linalg.inv(S)

        # Update state
        state.robot_pose += K[:robot_size, :] @ innovation

        # Update landmark position
        landmark_update = K[landmark_start:landmark_start+2, :] @ innovation
        state.landmarks[landmark_id] += landmark_update

        # Update covariance
        state.covariance = (np.eye(state.get_total_state_size()) - K @ H_combined) @ state.covariance
```

### Particle Filter SLAM (FastSLAM)

```python
class Particle:
    def __init__(self, pose: np.ndarray, weight: float = 1.0):
        """
        Initialize a particle for FastSLAM

        Args:
            pose: [x, y, theta] particle pose
            weight: Particle weight
        """
        self.pose = pose
        self.weight = weight
        self.landmarks = {}  # Dictionary mapping landmark ID to (mean, covariance)
        self.associations = {}  # Track which observations correspond to which landmarks

class FastSLAM:
    def __init__(self, num_particles: int, initial_pose: np.ndarray,
                 motion_model: MotionModel, observation_model: ObservationModel):
        self.num_particles = num_particles
        self.motion_model = motion_model
        self.observation_model = observation_model

        # Initialize particles
        self.particles = []
        for _ in range(num_particles):
            # Add small noise to initial pose
            noise = np.random.normal(0, 0.1, 3)
            noisy_pose = initial_pose + noise
            particle = Particle(noisy_pose)
            self.particles.append(particle)

        self.resample_threshold = num_particles / 2

    def predict(self, control: np.ndarray, dt: float = 1.0):
        """
        Prediction step: move particles based on control input
        """
        for particle in self.particles:
            # Add noise to control for particle diversity
            control_noise = np.random.normal(0, [0.05, 0.01], 2)  # [v_noise, omega_noise]
            noisy_control = control + control_noise

            # Update particle pose using motion model
            x, y, theta = particle.pose
            v, omega = noisy_control

            if abs(omega) < 1e-6:  # Straight line motion
                new_x = x + v * dt * np.cos(theta)
                new_y = y + v * dt * np.sin(theta)
                new_theta = theta
            else:  # Circular motion
                radius = v / omega
                new_x = x + radius * (np.sin(theta + omega * dt) - np.sin(theta))
                new_y = y + radius * (np.cos(theta) - np.cos(theta + omega * dt))
                new_theta = theta + omega * dt

            # Normalize angle
            new_theta = np.arctan2(np.sin(new_theta), np.cos(new_theta))

            particle.pose = np.array([new_x, new_y, new_theta])

    def update(self, observations: List[np.ndarray]):
        """
        Update step: incorporate observations into particle weights

        Args:
            observations: List of [range, bearing] observations
        """
        for particle in self.particles:
            particle_weight = 1.0

            for obs in observations:
                # For each observation, find most likely landmark association
                best_likelihood = 0
                best_landmark_id = None

                # Try to associate with existing landmarks
                for landmark_id, (landmark_mean, landmark_cov) in particle.landmarks.items():
                    # Predict observation for this landmark
                    predicted_obs = self._predict_observation(particle.pose, landmark_mean)

                    # Calculate innovation
                    innovation = obs - predicted_obs
                    innovation[1] = np.arctan2(np.sin(innovation[1]), np.cos(innovation[1]))

                    # Calculate innovation covariance
                    H = self._get_observation_jacobian(particle.pose, landmark_mean)
                    S = H @ landmark_cov @ H.T + self.observation_model.sensor_noise

                    # Calculate likelihood
                    likelihood = self._gaussian_likelihood(innovation, S)

                    if likelihood > best_likelihood:
                        best_likelihood = likelihood
                        best_landmark_id = landmark_id

                # If no good association found, create new landmark
                if best_likelihood < 0.1:  # Threshold for new landmark
                    new_landmark_id = len(particle.landmarks)
                    new_landmark = self._init_new_landmark(particle.pose, obs)
                    particle.landmarks[new_landmark_id] = new_landmark
                    particle.associations[len(particle.associations)] = new_landmark_id
                else:
                    # Update existing landmark
                    self._update_landmark(particle, best_landmark_id, obs)

                # Update particle weight
                particle_weight *= max(best_likelihood, 0.01)  # Avoid zero weight

            particle.weight = particle_weight

        # Normalize weights
        total_weight = sum(p.weight for p in self.particles)
        if total_weight > 0:
            for p in self.particles:
                p.weight /= total_weight

    def _predict_observation(self, robot_pose: np.ndarray, landmark_pos: np.ndarray) -> np.ndarray:
        """
        Predict observation of landmark from robot pose
        """
        rx, ry, rtheta = robot_pose
        lx, ly = landmark_pos

        dx = lx - rx
        dy = ly - ry
        range_pred = np.sqrt(dx**2 + dy**2)
        bearing_pred = np.arctan2(dy, dx) - rtheta

        # Normalize bearing
        bearing_pred = np.arctan2(np.sin(bearing_pred), np.cos(bearing_pred))

        return np.array([range_pred, bearing_pred])

    def _get_observation_jacobian(self, robot_pose: np.ndarray, landmark_pos: np.ndarray) -> np.ndarray:
        """
        Get Jacobian of observation model w.r.t. landmark position
        """
        rx, ry, rtheta = robot_pose
        lx, ly = landmark_pos

        dx = lx - rx
        dy = ly - ry
        q = dx**2 + dy**2

        H = np.zeros((2, 2))
        H[0, 0] = dx / np.sqrt(q)  # dr/dlx
        H[0, 1] = dy / np.sqrt(q)  # dr/dly

        H[1, 0] = -dy / q          # dtheta/dlx
        H[1, 1] = dx / q           # dtheta/dly

        return H

    def _gaussian_likelihood(self, innovation: np.ndarray, covariance: np.ndarray) -> float:
        """
        Calculate likelihood of innovation under Gaussian distribution
        """
        try:
            inv_cov = np.linalg.inv(covariance)
            exponent = -0.5 * innovation.T @ inv_cov @ innovation
            normalization = 1.0 / np.sqrt((2 * np.pi)**2 * np.linalg.det(covariance))
            return normalization * np.exp(exponent)
        except np.linalg.LinAlgError:
            return 0.0

    def _init_new_landmark(self, robot_pose: np.ndarray, observation: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Initialize a new landmark based on observation
        """
        r, bearing = observation
        rx, ry, rtheta = robot_pose

        # Convert to global coordinates
        landmark_x = rx + r * np.cos(rtheta + bearing)
        landmark_y = ry + r * np.sin(rtheta + bearing)

        landmark_mean = np.array([landmark_x, landmark_y])

        # Initialize with high uncertainty
        landmark_cov = np.eye(2) * 100

        return landmark_mean, landmark_cov

    def _update_landmark(self, particle: Particle, landmark_id: int, observation: np.ndarray):
        """
        Update landmark estimate using EKF update step
        """
        landmark_mean, landmark_cov = particle.landmarks[landmark_id]

        # Predict observation
        predicted_obs = self._predict_observation(particle.pose, landmark_mean)

        # Calculate innovation
        innovation = observation - predicted_obs
        innovation[1] = np.arctan2(np.sin(innovation[1]), np.cos(innovation[1]))

        # Get Jacobian
        H = self._get_observation_jacobian(particle.pose, landmark_mean)

        # Innovation covariance
        S = H @ landmark_cov @ H.T + self.observation_model.sensor_noise

        # Kalman gain
        K = landmark_cov @ H.T @ np.linalg.inv(S)

        # Update landmark
        particle.landmarks[landmark_id] = (
            landmark_mean + K @ innovation,
            (np.eye(2) - K @ H) @ landmark_cov
        )

    def resample(self):
        """
        Resample particles based on their weights
        """
        weights = np.array([p.weight for p in self.particles])
        weights = weights / np.sum(weights)  # Normalize

        # Resampling using systematic resampling
        new_particles = []
        step = 1.0 / self.num_particles
        start = np.random.uniform(0, step)

        cumulative_sum = 0.0
        current_particle_idx = 0

        for i in range(self.num_particles):
            threshold = start + i * step

            while cumulative_sum < threshold and current_particle_idx < len(weights):
                cumulative_sum += weights[current_particle_idx]
                current_particle_idx += 1

            # Add particle at current_particle_idx - 1
            if current_particle_idx > 0:
                source_particle = self.particles[current_particle_idx - 1]
                new_particle = Particle(
                    pose=source_particle.pose.copy(),
                    weight=1.0 / self.num_particles
                )
                new_particle.landmarks = copy.deepcopy(source_particle.landmarks)
                new_particle.associations = source_particle.associations.copy()
                new_particles.append(new_particle)

        # If we didn't fill all particles, fill with the last one
        while len(new_particles) < self.num_particles:
            new_particles.append(copy.deepcopy(new_particles[-1]))
            new_particles[-1].weight = 1.0 / self.num_particles

        self.particles = new_particles

    def get_estimate(self) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        Get best estimate of robot pose and map

        Returns:
            Tuple of (estimated_pose, estimated_landmarks)
        """
        # Find particle with highest weight
        best_particle = max(self.particles, key=lambda p: p.weight)

        # Get landmark estimates
        estimated_landmarks = []
        for landmark_mean, _ in best_particle.landmarks.values():
            estimated_landmarks.append(landmark_mean)

        return best_particle.pose, estimated_landmarks
```

## Optimization-Based SLAM

### GraphSLAM Implementation

```python
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
import scipy.optimize

class GraphSLAM:
    def __init__(self, initial_pose: np.ndarray):
        self.poses = [initial_pose]  # List of [x, y, theta] poses
        self.landmarks = {}          # Dict mapping landmark_id to [x, y] position
        self.constraints = []        # List of constraints (pose-pose and pose-landmark)

    def add_pose(self, pose: np.ndarray):
        """
        Add a new robot pose to the graph
        """
        self.poses.append(pose)

    def add_landmark_constraint(self, pose_idx: int, landmark_id: int,
                              observation: np.ndarray, information: np.ndarray = None):
        """
        Add a pose-landmark constraint to the graph

        Args:
            pose_idx: Index of the robot pose
            landmark_id: ID of the landmark
            observation: [range, bearing] observation
            information: Information matrix (inverse covariance) of the observation
        """
        if information is None:
            # Default information matrix (high confidence in range, lower in bearing)
            information = np.diag([1.0, 10.0])  # [range, bearing]

        constraint = {
            'type': 'pose_landmark',
            'pose_idx': pose_idx,
            'landmark_id': landmark_id,
            'observation': observation,
            'information': information
        }
        self.constraints.append(constraint)

        # Add landmark if it doesn't exist
        if landmark_id not in self.landmarks:
            # Initialize landmark position based on observation
            pose = self.poses[pose_idx]
            r, bearing = observation
            x, y, theta = pose
            landmark_x = x + r * np.cos(theta + bearing)
            landmark_y = y + r * np.sin(theta + bearing)
            self.landmarks[landmark_id] = np.array([landmark_x, landmark_y])

    def add_pose_constraint(self, pose1_idx: int, pose2_idx: int,
                          relative_transform: np.ndarray, information: np.ndarray = None):
        """
        Add a pose-pose constraint (odometry) to the graph

        Args:
            pose1_idx: Index of first pose
            pose2_idx: Index of second pose
            relative_transform: [dx, dy, dtheta] relative transform
            information: Information matrix of the constraint
        """
        if information is None:
            # Default information matrix for odometry
            information = np.diag([1.0, 1.0, 1.0])  # [x, y, theta]

        constraint = {
            'type': 'pose_pose',
            'pose1_idx': pose1_idx,
            'pose2_idx': pose2_idx,
            'relative_transform': relative_transform,
            'information': information
        }
        self.constraints.append(constraint)

    def optimize(self, max_iterations: int = 100, tolerance: float = 1e-6):
        """
        Optimize the graph using Gauss-Newton method
        """
        # Create initial state vector [poses, landmarks]
        initial_state = self._create_state_vector()

        # Optimize using scipy
        result = scipy.optimize.minimize(
            self._compute_error,
            initial_state,
            method='trust-constr',
            options={'maxiter': max_iterations, 'gtol': tolerance}
        )

        # Update poses and landmarks from optimized result
        self._update_from_state_vector(result.x)

    def _create_state_vector(self) -> np.ndarray:
        """
        Create a state vector from current poses and landmarks
        """
        state = []

        # Add poses
        for pose in self.poses:
            state.extend(pose)

        # Add landmarks
        for landmark_id in sorted(self.landmarks.keys()):
            landmark = self.landmarks[landmark_id]
            state.extend(landmark)

        return np.array(state)

    def _update_from_state_vector(self, state: np.ndarray):
        """
        Update poses and landmarks from state vector
        """
        pose_size = 3
        num_poses = len(self.poses)

        # Update poses
        for i in range(num_poses):
            start_idx = i * pose_size
            self.poses[i] = state[start_idx:start_idx + pose_size]

        # Update landmarks
        landmark_start = num_poses * pose_size
        landmark_ids = sorted(self.landmarks.keys())

        for i, landmark_id in enumerate(landmark_ids):
            start_idx = landmark_start + i * 2
            self.landmarks[landmark_id] = state[start_idx:start_idx + 2]

    def _compute_error(self, state: np.ndarray) -> float:
        """
        Compute total error of the graph
        """
        # Temporarily update from state vector for error calculation
        temp_poses = []
        temp_landmarks = {}

        pose_size = 3
        num_poses = len(self.poses)

        # Extract poses
        for i in range(num_poses):
            start_idx = i * pose_size
            temp_poses.append(state[start_idx:start_idx + pose_size])

        # Extract landmarks
        landmark_start = num_poses * pose_size
        landmark_ids = sorted(self.landmarks.keys())

        for i, landmark_id in enumerate(landmark_ids):
            start_idx = landmark_start + i * 2
            temp_landmarks[landmark_id] = state[start_idx:start_idx + 2]

        total_error = 0.0

        # Compute error for each constraint
        for constraint in self.constraints:
            if constraint['type'] == 'pose_landmark':
                pose_idx = constraint['pose_idx']
                landmark_id = constraint['landmark_id']
                observation = constraint['observation']
                information = constraint['information']

                pose = temp_poses[pose_idx]
                landmark = temp_landmarks[landmark_id]

                # Predict observation
                dx = landmark[0] - pose[0]
                dy = landmark[1] - pose[1]
                predicted_range = np.sqrt(dx**2 + dy**2)
                predicted_bearing = np.arctan2(dy, dx) - pose[2]
                predicted_bearing = np.arctan2(np.sin(predicted_bearing), np.cos(predicted_bearing))

                predicted = np.array([predicted_range, predicted_bearing])

                # Compute innovation
                innovation = observation - predicted
                innovation[1] = np.arctan2(np.sin(innovation[1]), np.cos(innovation[1]))

                # Compute error
                error = innovation.T @ information @ innovation
                total_error += error

            elif constraint['type'] == 'pose_pose':
                pose1_idx = constraint['pose1_idx']
                pose2_idx = constraint['pose2_idx']
                relative_transform = constraint['relative_transform']
                information = constraint['information']

                pose1 = temp_poses[pose1_idx]
                pose2 = temp_poses[pose2_idx]

                # Compute relative transform between poses
                dx = pose2[0] - pose1[0]
                dy = pose2[1] - pose1[1]
                dtheta = pose2[2] - pose1[2]
                dtheta = np.arctan2(np.sin(dtheta), np.cos(dtheta))

                computed_transform = np.array([dx, dy, dtheta])

                # Compute innovation
                innovation = relative_transform - computed_transform
                innovation[2] = np.arctan2(np.sin(innovation[2]), np.cos(innovation[2]))

                # Compute error
                error = innovation.T @ information @ innovation
                total_error += error

        return total_error
```

## Loop Closure Detection and Map Optimization

### Loop Closure Detection

```python
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity
import cv2

class LoopClosureDetector:
    def __init__(self, descriptor_size: int = 128,
                 similarity_threshold: float = 0.7,
                 spatial_threshold: float = 2.0):
        self.descriptor_size = descriptor_size
        self.similarity_threshold = similarity_threshold
        self.spatial_threshold = spatial_threshold

        # Store descriptors and poses for loop closure detection
        self.keyframe_descriptors = []
        self.keyframe_poses = []
        self.keyframe_timestamps = []

    def add_keyframe(self, descriptor: np.ndarray, pose: np.ndarray, timestamp: float):
        """
        Add a keyframe for loop closure detection
        """
        self.keyframe_descriptors.append(descriptor)
        self.keyframe_poses.append(pose)
        self.keyframe_timestamps.append(timestamp)

    def detect_loop_closure(self, current_descriptor: np.ndarray,
                           current_pose: np.ndarray) -> Optional[Tuple[int, float]]:
        """
        Detect if current view matches a previous view (loop closure)

        Returns:
            Tuple of (keyframe_index, similarity_score) if loop closure detected, else None
        """
        if len(self.keyframe_descriptors) < 10:  # Need enough keyframes
            return None

        best_match_idx = -1
        best_similarity = 0.0

        for i, (desc, pose) in enumerate(zip(self.keyframe_descriptors, self.keyframe_poses)):
            # Check spatial distance first (to avoid false matches from far locations)
            spatial_dist = np.linalg.norm(current_pose[:2] - pose[:2])
            if spatial_dist > self.spatial_threshold:
                continue

            # Compute similarity between descriptors
            similarity = self._compute_descriptor_similarity(current_descriptor, desc)

            if similarity > self.similarity_threshold and similarity > best_similarity:
                best_similarity = similarity
                best_match_idx = i

        if best_match_idx >= 0:
            return best_match_idx, best_similarity

        return None

    def _compute_descriptor_similarity(self, desc1: np.ndarray, desc2: np.ndarray) -> float:
        """
        Compute similarity between two descriptors
        """
        # Normalize descriptors
        desc1_norm = desc1 / (np.linalg.norm(desc1) + 1e-8)
        desc2_norm = desc2 / (np.linalg.norm(desc2) + 1e-8)

        # Compute cosine similarity
        similarity = np.dot(desc1_norm, desc2_norm)

        return similarity

    def find_candidates_for_optimization(self) -> List[Tuple[int, int, float]]:
        """
        Find all potential loop closure candidates for map optimization
        """
        candidates = []

        # Compare all pairs of keyframes
        for i in range(len(self.keyframe_descriptors)):
            for j in range(i + 10, len(self.keyframe_descriptors)):  # Skip recent frames
                # Check spatial distance
                pose_i = self.keyframe_poses[i]
                pose_j = self.keyframe_poses[j]
                spatial_dist = np.linalg.norm(pose_i[:2] - pose_j[:2])

                if spatial_dist < self.spatial_threshold:
                    # Compute descriptor similarity
                    similarity = self._compute_descriptor_similarity(
                        self.keyframe_descriptors[i],
                        self.keyframe_descriptors[j]
                    )

                    if similarity > self.similarity_threshold:
                        candidates.append((i, j, similarity))

        return candidates
```

### Map Optimization with Loop Closure

```python
class SLAMWithLoopClosure:
    def __init__(self, initial_pose: np.ndarray):
        self.graph_slam = GraphSLAM(initial_pose)
        self.loop_detector = LoopClosureDetector()
        self.is_optimized = False

    def process_frame(self, pose: np.ndarray, descriptor: np.ndarray,
                     landmarks: List[Tuple[int, np.ndarray]]):
        """
        Process a new frame with pose, descriptor, and landmark observations
        """
        # Add current pose to graph
        current_pose_idx = len(self.graph_slam.poses) - 1  # Last pose was added during init
        self.graph_slam.add_pose(pose)

        # Add landmark constraints
        for landmark_id, observation in landmarks:
            self.graph_slam.add_landmark_constraint(
                current_pose_idx, landmark_id, observation
            )

        # Add keyframe for loop closure detection
        self.loop_detector.add_keyframe(descriptor, pose, 0)  # Placeholder timestamp

        # Check for loop closures
        loop_result = self.loop_detector.detect_loop_closure(descriptor, pose)
        if loop_result:
            match_idx, similarity = loop_result
            self._handle_loop_closure(current_pose_idx, match_idx, similarity)

    def _handle_loop_closure(self, current_idx: int, match_idx: int, similarity: float):
        """
        Handle detected loop closure by adding constraints and optimizing
        """
        print(f"Loop closure detected between poses {match_idx} and {current_idx} (similarity: {similarity:.3f})")

        # Add pose-pose constraint for loop closure
        # For simplicity, we'll use the difference between current and matched poses
        pose1 = self.graph_slam.poses[match_idx]
        pose2 = self.graph_slam.poses[-1]  # Current pose

        # Compute relative transform
        dx = pose2[0] - pose1[0]
        dy = pose2[1] - pose1[1]
        dtheta = pose2[2] - pose1[2]
        dtheta = np.arctan2(np.sin(dtheta), np.cos(dtheta))

        relative_transform = np.array([dx, dy, dtheta])

        # Add constraint with high information (since it's a loop closure)
        information = np.diag([10.0, 10.0, 5.0])  # High confidence for loop closure

        self.graph_slam.add_pose_constraint(
            match_idx, len(self.graph_slam.poses) - 1,
            relative_transform, information
        )

        # Optimize the graph
        self.optimize_map()

    def optimize_map(self):
        """
        Optimize the entire map graph
        """
        self.graph_slam.optimize()
        self.is_optimized = True

    def get_map_estimate(self) -> Tuple[List[np.ndarray], dict]:
        """
        Get the optimized map estimate
        """
        return self.graph_slam.poses, self.graph_slam.landmarks
```

## Visual SLAM Implementation

### Direct Methods (LSD-SLAM)

```python
class DirectSLAM:
    def __init__(self, camera_intrinsics: np.ndarray, image_size: Tuple[int, int]):
        self.K = camera_intrinsics  # Camera intrinsic matrix
        self.img_size = image_size
        self.reference_frame = None
        self.current_frame = None
        self.poses = []  # Estimated poses
        self.points = []  # 3D points

    def track_frame(self, image: np.ndarray, initial_pose: np.ndarray = None) -> np.ndarray:
        """
        Track the current frame and estimate pose
        """
        # Preprocess image
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

        # Initialize if first frame
        if self.reference_frame is None:
            self.reference_frame = {
                'image': gray,
                'pose': np.eye(4) if initial_pose is None else self._to_homogeneous(initial_pose),
                'points': self._extract_dense_points(gray)
            }
            self.poses.append(self.reference_frame['pose'][:3, :])
            return self.reference_frame['pose'][:3, :]

        # Set current frame
        self.current_frame = {
            'image': gray,
            'pose': self.reference_frame['pose'] if initial_pose is None else self._to_homogeneous(initial_pose),
            'points': self._extract_dense_points(gray)
        }

        # Estimate motion using direct method
        estimated_pose = self._estimate_motion_direct()

        # Update reference frame
        self.reference_frame = self.current_frame
        self.reference_frame['pose'] = estimated_pose

        # Add to pose history
        self.poses.append(estimated_pose[:3, :])

        return estimated_pose[:3, :3], estimated_pose[:3, 3]

    def _extract_dense_points(self, image: np.ndarray, density: int = 10) -> np.ndarray:
        """
        Extract dense point grid for direct tracking
        """
        h, w = image.shape
        y_coords, x_coords = np.mgrid[::density, ::density]
        points = np.stack([x_coords.ravel(), y_coords.ravel()], axis=1)
        return points

    def _estimate_motion_direct(self) -> np.ndarray:
        """
        Estimate motion using direct image alignment
        """
        # This is a simplified version - in practice, this would involve:
        # 1. Warp reference image to current frame using current pose estimate
        # 2. Compute photometric error
        # 3. Optimize pose to minimize error

        # For demonstration, we'll use a simple approach
        ref_img = self.reference_frame['image']
        curr_img = self.current_frame['image']

        # Use Lucas-Kanade optical flow for a few points as a simple direct method
        ref_points = self.reference_frame['points']

        # Track points using optical flow
        next_points, status, error = cv2.calcOpticalFlowPyrLK(
            ref_img, curr_img, ref_points.astype(np.float32),
            None, winSize=(21, 21), maxLevel=3
        )

        # Filter valid points
        valid_mask = status.ravel() == 1
        ref_valid = ref_points[valid_mask]
        curr_valid = next_points[valid_mask]

        if len(ref_valid) > 10:  # Need enough points
            # Estimate motion using essential matrix
            E, mask = cv2.findEssentialMat(
                ref_valid, curr_valid, self.K,
                method=cv2.RANSAC, threshold=1.0
            )

            if E is not None:
                # Recover pose
                _, R, t, _ = cv2.recoverPose(E, ref_valid, curr_valid, self.K)

                # Update current frame pose
                motion = np.eye(4)
                motion[:3, :3] = R
                motion[:3, 3] = t.ravel()

                return self.reference_frame['pose'] @ motion

        # If tracking fails, return previous pose
        return self.reference_frame['pose']

    def _to_homogeneous(self, pose_3d: np.ndarray) -> np.ndarray:
        """
        Convert 3D pose [x, y, theta] to 4x4 homogeneous transformation
        """
        x, y, theta = pose_3d
        R = np.array([[np.cos(theta), -np.sin(theta), 0],
                      [np.sin(theta),  np.cos(theta), 0],
                      [0,             0,             1]])
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = [x, y, 0]
        return T
```

## Code Implementation/Structure

Here's a complete example of a SLAM system for humanoid robots:

```python
#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2
from geometry_msgs.msg import PoseStamped, Point
from std_msgs.msg import String
from cv_bridge import CvBridge
import numpy as np
import cv2

class HumanoidSLAMNode(Node):
    def __init__(self):
        super().__init__('humanoid_slam_node')

        # Initialize CV bridge
        self.cv_bridge = CvBridge()

        # Create subscribers
        self.image_sub = self.create_subscription(
            Image, '/camera/image_raw', self.image_callback, 10)

        self.lidar_sub = self.create_subscription(
            PointCloud2, '/lidar/points', self.lidar_callback, 10)

        # Create publishers
        self.map_pub = self.create_publisher(PoseStamped, '/slam_map', 10)
        self.pose_pub = self.create_publisher(PoseStamped, '/slam_pose', 10)
        self.status_pub = self.create_publisher(String, '/slam_status', 10)

        # Initialize SLAM components
        self.slam_system = SLAMWithLoopClosure(np.array([0.0, 0.0, 0.0]))
        self.feature_detector = cv2.ORB_create(nfeatures=500)

        # Robot state
        self.current_pose = np.array([0.0, 0.0, 0.0])
        self.current_image = None
        self.current_landmarks = []

        # Processing timer
        self.slam_timer = self.create_timer(0.1, self.slam_processing)

        self.get_logger().info('Humanoid SLAM Node initialized')

    def image_callback(self, msg: Image):
        """Handle incoming camera images"""
        try:
            cv_image = self.cv_bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.current_image = cv_image

            # Extract features for loop closure detection
            gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
            kp, desc = self.feature_detector.detectAndCompute(gray, None)

            if desc is not None and len(desc) > 0:
                # Use first descriptor as simplified representation for loop closure
                self.current_descriptor = desc[0] if desc.shape[0] > 0 else np.zeros(32)
            else:
                self.current_descriptor = np.zeros(32)

        except Exception as e:
            self.get_logger().error(f'Error processing image: {e}')

    def lidar_callback(self, msg: PointCloud2):
        """Handle incoming LiDAR data (simplified)"""
        # In practice, this would process the actual point cloud
        # For this example, we'll simulate landmark detection
        self.current_landmarks = self._simulate_landmark_detection()

    def _simulate_landmark_detection(self) -> List[Tuple[int, np.ndarray]]:
        """Simulate landmark detection from sensor data"""
        # This is a simulation - in practice, this would come from actual perception
        landmarks = []

        # Simulate detecting some landmarks relative to robot
        for i in range(3):  # Simulate 3 landmarks
            range_bearing = np.array([
                1.0 + i * 0.5,  # Range
                i * 0.5 - 0.5   # Bearing (in radians)
            ])
            landmarks.append((i, range_bearing))

        return landmarks

    def slam_processing(self):
        """Main SLAM processing loop"""
        if self.current_image is None:
            return

        try:
            # Simulate pose estimation (in practice, this would come from odometry/IMU)
            # For this example, we'll simulate a simple motion
            dt = 0.1  # Time step
            v = 0.1   # Linear velocity (m/s)
            omega = 0.05  # Angular velocity (rad/s)

            # Update pose using simple motion model
            x, y, theta = self.current_pose
            new_x = x + v * dt * np.cos(theta)
            new_y = y + v * dt * np.sin(theta)
            new_theta = theta + omega * dt
            new_pose = np.array([new_x, new_y, new_theta])

            # Process frame with SLAM system
            self.slam_system.process_frame(
                new_pose,
                self.current_descriptor,
                self.current_landmarks
            )

            # Update current pose
            self.current_pose = new_pose

            # Publish results
            self._publish_slam_results()

        except Exception as e:
            self.get_logger().error(f'Error in SLAM processing: {e}')

    def _publish_slam_results(self):
        """Publish SLAM results"""
        # Publish estimated pose
        pose_msg = PoseStamped()
        pose_msg.header.stamp = self.get_clock().now().to_msg()
        pose_msg.header.frame_id = 'map'
        pose_msg.pose.position.x = self.current_pose[0]
        pose_msg.pose.position.y = self.current_pose[1]
        pose_msg.pose.position.z = 0.0

        # Convert theta to quaternion
        from tf_transformations import quaternion_from_euler
        quat = quaternion_from_euler(0, 0, self.current_pose[2])
        pose_msg.pose.orientation.x = quat[0]
        pose_msg.pose.orientation.y = quat[1]
        pose_msg.pose.orientation.z = quat[2]
        pose_msg.pose.orientation.w = quat[3]

        self.pose_pub.publish(pose_msg)

        # Publish status
        status_msg = String()
        status_msg.data = f"SLAM Active - Poses: {len(self.slam_system.graph_slam.poses)}, Landmarks: {len(self.slam_system.graph_slam.landmarks)}"
        self.status_pub.publish(status_msg)

def main(args=None):
    rclpy.init(args=args)
    slam_node = HumanoidSLAMNode()

    try:
        rclpy.spin(slam_node)
    except KeyboardInterrupt:
        pass
    finally:
        slam_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
```

## Summary

Simultaneous Localization and Mapping (SLAM) is a fundamental capability for autonomous humanoid robots. This chapter covered the mathematical foundations of SLAM, including filter-based approaches like EKF SLAM and FastSLAM, as well as optimization-based methods like GraphSLAM. We explored loop closure detection and map optimization techniques essential for long-term operation. The implementation examples demonstrate how these concepts can be applied to create robust SLAM systems for humanoid robots that enable them to navigate and map unknown environments autonomously.

## Exercises

1. Implement a real-time visual SLAM system using keyframe-based approach with bundle adjustment.
2. Design and implement a multi-session map merging algorithm for long-term SLAM.
3. Create a robust loop closure detection system using deep learning features.
4. Implement a sensor fusion SLAM system that combines visual, LiDAR, and IMU data.