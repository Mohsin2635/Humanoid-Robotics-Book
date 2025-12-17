# Chapter 3: Path Following and Trajectory Generation

## Overview

Generating smooth, stable trajectories is essential for humanoid locomotion. This chapter explores techniques for creating and following trajectories that ensure stable movement while respecting robot dynamics and environmental constraints. We'll cover optimization-based trajectory generation and real-time adaptation methods.

## Learning Objectives

By the end of this chapter, you will be able to:
- Generate smooth trajectories for humanoid robot movement
- Implement path following algorithms with stability guarantees
- Understand trajectory optimization techniques
- Design real-time trajectory adaptation systems
- Apply Model Predictive Control (MPC) for trajectory tracking

## Trajectory Generation Techniques

### Polynomial Trajectory Generation

Polynomial trajectories are commonly used for smooth motion between waypoints. They ensure continuous derivatives up to a specified order.

```python
import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt

class PolynomialTrajectory:
    def __init__(self, order=5):
        self.order = order  # Quintic polynomial (5th order) is common

    def generate_trajectory(self, start_pos, start_vel, start_acc,
                           end_pos, end_vel, end_acc, duration):
        """
        Generate polynomial trajectory with specified boundary conditions
        """
        # Time vector
        t = np.linspace(0, duration, 100)

        # Coefficients for quintic polynomial: q(t) = a0 + a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5
        # Boundary conditions:
        # q(0) = start_pos, q'(0) = start_vel, q''(0) = start_acc
        # q(T) = end_pos, q'(T) = end_vel, q''(T) = end_acc

        T = duration
        A = np.array([
            [1, 0, 0, 0, 0, 0],           # q(0) = start_pos
            [0, 1, 0, 0, 0, 0],           # q'(0) = start_vel
            [0, 0, 2, 0, 0, 0],           # q''(0) = start_acc
            [1, T, T**2, T**3, T**4, T**5],  # q(T) = end_pos
            [0, 1, 2*T, 3*T**2, 4*T**3, 5*T**4],  # q'(T) = end_vel
            [0, 0, 2, 6*T, 12*T**2, 20*T**3]     # q''(T) = end_acc
        ])

        b = np.array([start_pos, start_vel, start_acc, end_pos, end_vel, end_acc])

        coeffs = np.linalg.solve(A, b)

        # Evaluate trajectory
        pos = np.polyval(coeffs[::-1], t)

        # Calculate velocity and acceleration
        vel_coeffs = np.polyder(coeffs[::-1])
        vel = np.polyval(vel_coeffs, t)

        acc_coeffs = np.polyder(vel_coeffs)
        acc = np.polyval(acc_coeffs, t)

        return {
            'time': t,
            'position': pos,
            'velocity': vel,
            'acceleration': acc,
            'coefficients': coeffs
        }

    def generate_via_point_trajectory(self, waypoints, durations):
        """
        Generate trajectory through multiple waypoints
        """
        all_time = []
        all_pos = []
        all_vel = []
        all_acc = []

        current_time = 0

        for i in range(len(waypoints) - 1):
            start = waypoints[i]
            end = waypoints[i + 1]
            duration = durations[i]

            # Assume zero velocity and acceleration at start/end of each segment
            start_vel = 0 if i == 0 else None  # Use previous end velocity
            end_vel = 0 if i == len(waypoints) - 2 else None  # Zero at final

            # For simplicity, assume zero acceleration at boundaries
            start_acc = 0
            end_acc = 0

            # Calculate velocity at start (if not first segment)
            if i > 0:
                # Use velocity from previous segment
                start_vel = all_vel[-1] if len(all_vel) > 0 else 0
            else:
                start_vel = 0

            # Calculate velocity at end (if not last segment)
            if i < len(waypoints) - 2:
                # Estimate velocity to next point
                end_vel = 0  # Simplified
            else:
                end_vel = 0  # Zero at end

            traj = self.generate_trajectory(
                start, start_vel, start_acc,
                end, end_vel, end_acc,
                duration
            )

            # Adjust time to be continuous
            traj['time'] = traj['time'] + current_time

            all_time.extend(traj['time'])
            all_pos.extend(traj['position'])
            all_vel.extend(traj['velocity'])
            all_acc.extend(traj['acceleration'])

            current_time += duration

        return {
            'time': np.array(all_time),
            'position': np.array(all_pos),
            'velocity': np.array(all_vel),
            'acceleration': np.array(all_acc)
        }
```

### Spline-Based Trajectory Generation

Splines provide smooth interpolation between waypoints with continuous derivatives.

```python
from scipy.interpolate import CubicSpline, BSpline, splprep, splev

class SplineTrajectory:
    def __init__(self):
        pass

    def generate_2d_spline_trajectory(self, waypoints, num_points=100):
        """
        Generate 2D spline trajectory through waypoints
        """
        x_coords = [p[0] for p in waypoints]
        y_coords = [p[1] for p in waypoints]

        # Parameterize the curve
        t = np.linspace(0, 1, len(waypoints))

        # Create cubic splines
        cs_x = CubicSpline(t, x_coords)
        cs_y = CubicSpline(t, y_coords)

        # Generate smooth trajectory
        t_new = np.linspace(0, 1, num_points)
        x_new = cs_x(t_new)
        y_new = cs_y(t_new)

        # Calculate derivatives for velocity and acceleration
        vx = cs_x.derivative()(t_new)
        vy = cs_y.derivative()(t_new)

        ax = cs_x.derivative(2)(t_new)
        ay = cs_y.derivative(2)(t_new)

        return {
            'x': x_new,
            'y': y_new,
            'vx': vx,
            'vy': vy,
            'ax': ax,
            'ay': ay,
            'time': t_new
        }

    def generate_b_spline_trajectory(self, waypoints, degree=3, num_points=100):
        """
        Generate trajectory using B-splines
        """
        # Parameterize the curve
        x_coords = [p[0] for p in waypoints]
        y_coords = [p[1] for p in waypoints]

        # Create B-spline representation
        tck, u = splprep([x_coords, y_coords], s=0, k=degree)

        # Generate smooth trajectory
        unew = np.linspace(0, 1, num_points)
        out = splev(unew, tck)

        x_new, y_new = out[0], out[1]

        return {
            'x': x_new,
            'y': y_new,
            'time': unew
        }
```

## Model Predictive Control (MPC) for Trajectory Tracking

MPC is a powerful control technique that optimizes control actions over a finite horizon while considering constraints.

```python
import cvxpy as cp

class ModelPredictiveController:
    def __init__(self, horizon=10, dt=0.1, Q=None, R=None, P=None):
        self.horizon = horizon  # Prediction horizon
        self.dt = dt           # Time step
        self.nx = 4            # State dimension [x, y, vx, vy]
        self.nu = 2            # Control dimension [ax, ay]

        # Cost matrices (Q: state, R: control, P: terminal)
        self.Q = Q if Q is not None else np.eye(self.nx) * 10
        self.R = R if R is not None else np.eye(self.nu) * 1
        self.P = P if P is not None else np.eye(self.nx) * 5

        # System matrices (for linearized model)
        self.A = self._get_system_matrix()
        self.B = self._get_input_matrix()

    def _get_system_matrix(self):
        """Get discrete-time system matrix A for [x, y, vx, vy]"""
        A = np.array([
            [1, 0, self.dt, 0],
            [0, 1, 0, self.dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        return A

    def _get_input_matrix(self):
        """Get discrete-time input matrix B for [ax, ay]"""
        B = np.array([
            [0.5 * self.dt**2, 0],
            [0, 0.5 * self.dt**2],
            [self.dt, 0],
            [0, self.dt]
        ])
        return B

    def solve_mpc(self, current_state, reference_trajectory):
        """
        Solve MPC optimization problem
        """
        # Variables
        X = cp.Variable((self.nx, self.horizon + 1))  # State trajectory
        U = cp.Variable((self.nu, self.horizon))      # Control trajectory

        # Cost function
        cost = 0

        # Running cost
        for k in range(self.horizon):
            state_error = X[:, k] - reference_trajectory[k]
            control_effort = U[:, k]
            cost += cp.quad_form(state_error, self.Q) + cp.quad_form(control_effort, self.R)

        # Terminal cost
        terminal_error = X[:, self.horizon] - reference_trajectory[self.horizon]
        cost += cp.quad_form(terminal_error, self.P)

        # Constraints
        constraints = []

        # Initial state
        constraints.append(X[:, 0] == current_state)

        # System dynamics
        for k in range(self.horizon):
            constraints.append(X[:, k+1] == self.A @ X[:, k] + self.B @ U[:, k])

        # Control constraints (limit acceleration)
        for k in range(self.horizon):
            constraints.append(cp.norm(U[:, k], 'inf') <= 2.0)  # Max 2 m/s^2 acceleration

        # State constraints (if any)
        # constraints.append(X[0, :] >= -10)  # Example: x position constraint
        # constraints.append(X[0, :] <= 10)

        # Solve optimization problem
        problem = cp.Problem(cp.Minimize(cost), constraints)
        problem.solve(solver=cp.ECOS)

        if problem.status not in ["infeasible", "unbounded"]:
            # Return optimal control sequence
            return U.value[:, 0]  # Return first control input
        else:
            # Return zero control if optimization failed
            return np.zeros(self.nu)

    def update_reference(self, new_reference):
        """
        Update reference trajectory for MPC
        """
        self.reference_trajectory = new_reference

class TrajectoryTracker:
    def __init__(self):
        self.mpc_controller = ModelPredictiveController()
        self.current_state = np.zeros(4)  # [x, y, vx, vy]
        self.current_time = 0.0

    def track_trajectory(self, reference_trajectory, current_state):
        """
        Track reference trajectory using MPC
        """
        # Get control input from MPC
        control_input = self.mpc_controller.solve_mpc(current_state, reference_trajectory)

        # Apply control input to get next state (simplified dynamics)
        next_state = self._integrate_dynamics(current_state, control_input)

        return next_state, control_input

    def _integrate_dynamics(self, state, control_input, dt=0.1):
        """
        Integrate system dynamics to get next state
        """
        # State: [x, y, vx, vy]
        # Control: [ax, ay]
        x, y, vx, vy = state
        ax, ay = control_input

        # Update state using Euler integration
        new_vx = vx + ax * dt
        new_vy = vy + ay * dt
        new_x = x + new_vx * dt
        new_y = y + new_vy * dt

        return np.array([new_x, new_y, new_vx, new_vy])
```

## Smooth Motion Generation for Humanoid Robots

### Minimum Jerk Trajectory

Minimum jerk trajectories are commonly used in humanoid robotics because they result in smooth, human-like motion.

```python
class MinimumJerkTrajectory:
    def __init__(self):
        pass

    def generate_trajectory(self, start_pos, end_pos, duration, dt=0.01):
        """
        Generate minimum jerk trajectory
        """
        t = np.arange(0, duration + dt, dt)

        # Normalize time to [0, 1]
        t_norm = t / duration

        # Minimum jerk polynomial coefficients
        # For position: q(t) = a0 + a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5
        # With boundary conditions: q(0)=start, q(T)=end, q'(0)=q'(T)=q''(0)=q''(T)=0
        a0 = start_pos
        a1 = 0
        a2 = 0
        a3 = 10 * (end_pos - start_pos) / duration**3
        a4 = -15 * (end_pos - start_pos) / duration**4
        a5 = 6 * (end_pos - start_pos) / duration**5

        # Evaluate trajectory
        pos = a0 + a1*t_norm + a2*t_norm**2 + a3*t_norm**3 + a4*t_norm**4 + a5*t_norm**5
        vel = (a1 + 2*a2*t_norm + 3*a3*t_norm**2 + 4*a4*t_norm**3 + 5*a5*t_norm**4) / duration
        acc = (2*a2 + 6*a3*t_norm + 12*a4*t_norm**2 + 20*a5*t_norm**3) / duration**2
        jerk = (6*a3 + 24*a4*t_norm + 60*a5*t_norm**2) / duration**3

        return {
            'time': t,
            'position': pos * (end_pos - start_pos) + start_pos,
            'velocity': vel * (end_pos - start_pos),
            'acceleration': acc * (end_pos - start_pos),
            'jerk': jerk * (end_pos - start_pos)
        }

    def generate_multi_dof_trajectory(self, start_positions, end_positions, duration, dt=0.01):
        """
        Generate minimum jerk trajectory for multiple degrees of freedom
        """
        trajectories = []

        for start_pos, end_pos in zip(start_positions, end_positions):
            traj = self.generate_trajectory(start_pos, end_pos, duration, dt)
            trajectories.append(traj)

        # Combine into single trajectory
        time = trajectories[0]['time']
        num_dof = len(start_positions)

        result = {
            'time': time,
            'positions': np.zeros((len(time), num_dof)),
            'velocities': np.zeros((len(time), num_dof)),
            'accelerations': np.zeros((len(time), num_dof)),
            'jerks': np.zeros((len(time), num_dof))
        }

        for dof in range(num_dof):
            result['positions'][:, dof] = trajectories[dof]['position']
            result['velocities'][:, dof] = trajectories[dof]['velocity']
            result['accelerations'][:, dof] = trajectories[dof]['acceleration']
            result['jerks'][:, dof] = trajectories[dof]['jerk']

        return result
```

## Real-Time Trajectory Adaptation

### Dynamic Trajectory Replanning

Real-time trajectory adaptation is crucial for humanoid robots operating in dynamic environments.

```python
class DynamicTrajectoryAdapter:
    def __init__(self, replan_threshold=0.5, safety_margin=0.3):
        self.replan_threshold = replan_threshold  # Distance threshold for replanning
        self.safety_margin = safety_margin
        self.current_trajectory = None
        self.current_index = 0

    def update_trajectory(self, robot_pose, goal_pose, obstacles,
                         current_trajectory=None, time_step=0.1):
        """
        Update trajectory based on current situation
        """
        if current_trajectory is None:
            current_trajectory = self.current_trajectory

        # Check if we need to replan
        if current_trajectory is None or self._needs_replanning(
            robot_pose, current_trajectory, obstacles):

            # Generate new trajectory
            new_trajectory = self._generate_safe_trajectory(
                robot_pose, goal_pose, obstacles)
            self.current_trajectory = new_trajectory
            self.current_index = 0
        else:
            # Continue with current trajectory
            new_trajectory = current_trajectory

        # Return next segment of trajectory
        if self.current_index < len(new_trajectory['time']):
            next_waypoint = {
                'position': new_trajectory['position'][self.current_index],
                'velocity': new_trajectory['velocity'][self.current_index],
                'acceleration': new_trajectory['acceleration'][self.current_index]
            }
            self.current_index += 1
            return next_waypoint
        else:
            return None  # End of trajectory

    def _needs_replanning(self, robot_pose, trajectory, obstacles):
        """
        Check if replanning is needed
        """
        # Check if trajectory is blocked by new obstacles
        for obs in obstacles:
            for i in range(min(20, len(trajectory['position']))):  # Check first 20 points
                traj_pos = trajectory['position'][i]
                distance = np.linalg.norm(np.array(traj_pos) - np.array(obs))
                if distance < self.safety_margin:
                    return True

        return False

    def _generate_safe_trajectory(self, start_pose, goal_pose, obstacles):
        """
        Generate trajectory that avoids obstacles
        """
        # For simplicity, we'll use a potential field approach
        # In practice, this would use a path planner like A* or RRT
        trajectory_gen = PolynomialTrajectory()

        # Add virtual obstacles to path planning
        # This is a simplified approach - in practice, use proper path planning
        safe_goal = self._find_safe_goal(goal_pose, obstacles)

        # Generate trajectory to safe goal
        # This is a simplified example - actual implementation would be more complex
        duration = 5.0  # seconds
        traj = trajectory_gen.generate_trajectory(
            start_pos=start_pose[0], start_vel=0, start_acc=0,
            end_pos=safe_goal[0], end_vel=0, end_acc=0,
            duration=duration
        )

        return traj

    def _find_safe_goal(self, goal, obstacles):
        """
        Find a safe goal position considering obstacles
        """
        # Simple approach: if goal is blocked, find alternative
        for obs in obstacles:
            distance = np.linalg.norm(np.array(goal) - np.array(obs))
            if distance < self.safety_margin:
                # Move goal away from obstacle
                direction = np.array(goal) - np.array(obs)
                direction = direction / np.linalg.norm(direction)
                safe_pos = np.array(obs) + direction * self.safety_margin * 1.1
                return safe_pos.tolist()

        return goal
```

## Timing and Synchronization in Multi-Joint Systems

### Synchronized Joint Trajectory Generation

For humanoid robots with multiple joints, proper synchronization is essential for stable movement.

```python
class SynchronizedTrajectoryGenerator:
    def __init__(self):
        self.joint_trajectories = {}
        self.timing_constraints = {}

    def generate_joint_trajectories(self, joint_positions, max_velocities, max_accelerations,
                                   duration, dt=0.01):
        """
        Generate synchronized trajectories for multiple joints
        """
        num_joints = len(joint_positions['start'])
        joint_names = list(range(num_joints))  # Simplified joint names

        trajectories = {}

        for i, joint_name in enumerate(joint_names):
            start_pos = joint_positions['start'][i]
            end_pos = joint_positions['end'][i]

            # Use minimum jerk trajectory for smooth motion
            mj_traj = MinimumJerkTrajectory()
            traj = mj_traj.generate_trajectory(start_pos, end_pos, duration, dt)

            # Apply velocity and acceleration limits
            self._apply_limits(traj, max_velocities[i], max_accelerations[i])

            trajectories[joint_name] = traj

        return trajectories

    def _apply_limits(self, trajectory, max_vel, max_acc):
        """
        Apply velocity and acceleration limits to trajectory
        """
        # Limit velocity
        trajectory['velocity'] = np.clip(trajectory['velocity'], -max_vel, max_vel)

        # Limit acceleration
        # Recalculate acceleration based on limited velocity
        dt = np.diff(trajectory['time'])[0] if len(trajectory['time']) > 1 else 0.01
        acc = np.diff(trajectory['velocity']) / dt
        acc = np.clip(acc, -max_acc, max_acc)

        # Integrate back to get velocity
        vel = np.zeros_like(trajectory['velocity'])
        vel[0] = trajectory['velocity'][0]
        for i in range(1, len(vel)):
            vel[i] = vel[i-1] + acc[i-1] * dt
            vel[i] = np.clip(vel[i], -max_vel, max_vel)

        trajectory['velocity'] = vel

        # Update position by integrating velocity
        pos = np.zeros_like(trajectory['position'])
        pos[0] = trajectory['position'][0]
        for i in range(1, len(pos)):
            pos[i] = pos[i-1] + vel[i-1] * dt

        trajectory['position'] = pos

    def generate_synchronized_walk_cycle(self, step_length, step_height, step_duration):
        """
        Generate synchronized trajectory for walking cycle
        """
        # Define key phases of walking cycle
        phases = {
            'stance': step_duration * 0.6,  # 60% stance phase
            'swing': step_duration * 0.4    # 40% swing phase
        }

        # Generate trajectories for different joints
        # This is a simplified example for leg joints

        # Hip trajectory (controls forward motion)
        hip_traj = self._generate_walk_joint_trajectory(
            start_pos=0, end_pos=step_length/2,
            height=0, duration=step_duration
        )

        # Knee trajectory (controls leg height during swing)
        knee_traj = self._generate_walk_joint_trajectory(
            start_pos=0, end_pos=0,
            height=step_height, duration=phases['swing']
        )

        # Ankle trajectory (controls balance)
        ankle_traj = self._generate_walk_joint_trajectory(
            start_pos=0, end_pos=0,
            height=0, duration=step_duration
        )

        return {
            'hip': hip_traj,
            'knee': knee_traj,
            'ankle': ankle_traj
        }

    def _generate_walk_joint_trajectory(self, start_pos, end_pos, height, duration):
        """
        Generate trajectory for a joint during walking
        """
        # Use minimum jerk trajectory with additional height component
        mj = MinimumJerkTrajectory()

        # Horizontal motion
        horiz_traj = mj.generate_trajectory(start_pos, end_pos, duration)

        # Vertical motion (for swing phase)
        vert_traj = mj.generate_trajectory(0, height, duration/2)

        # Combine horizontal and vertical motion
        combined_pos = np.column_stack([horiz_traj['position'], vert_traj['position']])
        combined_vel = np.column_stack([horiz_traj['velocity'], vert_traj['velocity']])
        combined_acc = np.column_stack([horiz_traj['acceleration'], vert_traj['acceleration']])

        return {
            'position': combined_pos,
            'velocity': combined_vel,
            'acceleration': combined_acc,
            'time': horiz_traj['time']
        }
```

## Stability Analysis of Trajectory Following

### Zero Moment Point (ZMP) Stability

ZMP is critical for bipedal stability in humanoid robots.

```python
class ZMPTrajectoryStability:
    def __init__(self, robot_height=1.0, gravity=9.81):
        self.robot_height = robot_height
        self.gravity = gravity

    def calculate_zmp(self, com_pos, com_vel, com_acc):
        """
        Calculate Zero Moment Point (ZMP) position
        """
        x_com, y_com, z_com = com_pos
        x_com_dot, y_com_dot, z_com_dot = com_vel
        x_com_ddot, y_com_ddot, z_com_ddot = com_acc

        # ZMP calculation (simplified for 2D)
        zmp_x = x_com - self.robot_height * x_com_ddot / self.gravity
        zmp_y = y_com - self.robot_height * y_com_ddot / self.gravity

        return np.array([zmp_x, zmp_y])

    def is_stable(self, zmp, support_polygon):
        """
        Check if ZMP is within support polygon
        """
        zmp_x, zmp_y = zmp

        # Support polygon is defined by its vertices
        # For a simple rectangle: [min_x, max_x, min_y, max_y]
        min_x, max_x, min_y, max_y = support_polygon

        return (min_x <= zmp_x <= max_x) and (min_y <= zmp_y <= max_y)

    def generate_stable_trajectory(self, start_com, goal_com, support_polygon,
                                 duration=5.0, dt=0.01):
        """
        Generate trajectory that maintains ZMP within support polygon
        """
        # Generate initial trajectory
        mj = MinimumJerkTrajectory()
        traj = mj.generate_multi_dof_trajectory(
            start_com, goal_com, duration, dt)

        # Adjust trajectory to maintain stability
        stable_positions = []
        stable_velocities = []
        stable_accelerations = []

        for i, t in enumerate(traj['time']):
            pos = traj['positions'][i]
            vel = traj['velocities'][i]

            # Calculate acceleration for ZMP constraint
            acc = self._adjust_acceleration_for_stability(
                pos, vel, support_polygon)

            stable_positions.append(pos)
            stable_velocities.append(vel)
            stable_accelerations.append(acc)

        return {
            'time': traj['time'],
            'positions': np.array(stable_positions),
            'velocities': np.array(stable_velocities),
            'accelerations': np.array(stable_accelerations)
        }

    def _adjust_acceleration_for_stability(self, com_pos, com_vel, support_polygon):
        """
        Adjust acceleration to keep ZMP within support polygon
        """
        # Calculate maximum allowed acceleration to stay within support polygon
        max_acc_x = self.gravity / self.robot_height * (
            support_polygon[1] - com_pos[0])  # max x acceleration
        min_acc_x = self.gravity / self.robot_height * (
            support_polygon[0] - com_pos[0])  # min x acceleration

        max_acc_y = self.gravity / self.robot_height * (
            support_polygon[3] - com_pos[1])  # max y acceleration
        min_acc_y = self.gravity / self.robot_height * (
            support_polygon[2] - com_pos[1])  # min y acceleration

        # Calculate required acceleration based on trajectory
        # This is a simplified approach - in practice, would use optimization
        req_acc_x = 0  # Would be calculated from trajectory
        req_acc_y = 0  # Would be calculated from trajectory

        # Limit acceleration to maintain stability
        final_acc_x = np.clip(req_acc_x, min_acc_x, max_acc_x)
        final_acc_y = np.clip(req_acc_y, min_acc_y, max_acc_y)

        return np.array([final_acc_x, final_acc_y, 0])
```

## Code Implementation/Structure

Here's a complete example of a trajectory generation and following system for humanoid robots:

```python
#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
from geometry_msgs.msg import PoseStamped, Twist
from sensor_msgs.msg import JointState
import numpy as np

class HumanoidTrajectoryNode(Node):
    def __init__(self):
        super().__init__('humanoid_trajectory_node')

        # Publishers
        self.joint_cmd_pub = self.create_publisher(Float64MultiArray, '/joint_commands', 10)
        self.trajectory_pub = self.create_publisher(Float64MultiArray, '/trajectory_points', 10)

        # Subscribers
        self.joint_state_sub = self.create_subscription(
            JointState, '/joint_states', self.joint_state_callback, 10)

        # Initialize trajectory generators
        self.trajectory_generator = SynchronizedTrajectoryGenerator()
        self.mpc_controller = ModelPredictiveController()
        self.zmp_stability = ZMPTrajectoryStability()

        # Robot state
        self.current_joint_positions = {}
        self.current_joint_velocities = {}

        # Trajectory tracking
        self.current_trajectory = None
        self.trajectory_index = 0
        self.is_executing = False

        # Control timer (100 Hz)
        self.control_timer = self.create_timer(0.01, self.control_loop)

        self.get_logger().info('Humanoid Trajectory Node initialized')

    def joint_state_callback(self, msg):
        """Update current joint states"""
        for i, name in enumerate(msg.name):
            if i < len(msg.position):
                self.current_joint_positions[name] = msg.position[i]
            if i < len(msg.velocity):
                self.current_joint_velocities[name] = msg.velocity[i]

    def generate_trajectory(self, start_positions, end_positions, duration=5.0):
        """Generate trajectory from start to end positions"""
        # Define max velocities and accelerations for each joint
        max_velocities = [2.0] * len(start_positions)  # rad/s
        max_accelerations = [5.0] * len(start_positions)  # rad/s^2

        # Generate synchronized trajectories
        joint_positions = {
            'start': start_positions,
            'end': end_positions
        }

        trajectories = self.trajectory_generator.generate_joint_trajectories(
            joint_positions, max_velocities, max_accelerations, duration)

        # Store trajectory for execution
        self.current_trajectory = trajectories
        self.trajectory_index = 0
        self.is_executing = True

        return trajectories

    def start_walk_cycle(self, step_length=0.3, step_height=0.1, step_duration=1.0):
        """Start a walking cycle"""
        # Generate walking pattern trajectories
        walk_trajectories = self.trajectory_generator.generate_synchronized_walk_cycle(
            step_length, step_height, step_duration)

        self.current_trajectory = walk_trajectories
        self.trajectory_index = 0
        self.is_executing = True

        return walk_trajectories

    def control_loop(self):
        """Main control loop for trajectory following"""
        if not self.is_executing or self.current_trajectory is None:
            return

        # Get current trajectory point
        if self.trajectory_index < len(self.current_trajectory[0]['time']):
            # For multi-joint trajectory, get commands for all joints
            commands = Float64MultiArray()

            for joint_name, traj in self.current_trajectory.items():
                if self.trajectory_index < len(traj['position']):
                    cmd = traj['position'][self.trajectory_index]
                    commands.data.append(cmd)

            # Publish joint commands
            self.joint_cmd_pub.publish(commands)

            # Publish trajectory point for visualization
            self.trajectory_pub.publish(commands)

            self.trajectory_index += 1
        else:
            # Trajectory completed
            self.is_executing = False
            self.get_logger().info('Trajectory execution completed')

    def execute_mpc_trajectory(self, reference_states, current_state):
        """Execute trajectory using MPC controller"""
        # Get control input from MPC
        control_input = self.mpc_controller.solve_mpc(current_state, reference_states)

        # Convert control input to joint commands
        joint_commands = Float64MultiArray()
        joint_commands.data = control_input.tolist()  # Simplified mapping

        # Publish commands
        self.joint_cmd_pub.publish(joint_commands)

        return control_input

def main(args=None):
    rclpy.init(args=args)
    trajectory_node = HumanoidTrajectoryNode()

    # Example: Generate and execute a simple trajectory
    start_pos = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # 6 joints example
    end_pos = [0.5, 0.3, -0.2, 0.1, 0.4, -0.1]

    # Generate trajectory (would normally be called from service or action)
    # trajectory_node.generate_trajectory(start_pos, end_pos)

    try:
        rclpy.spin(trajectory_node)
    except KeyboardInterrupt:
        pass
    finally:
        trajectory_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
```

## Summary

Trajectory generation and path following are fundamental to humanoid robot locomotion. This chapter covered various techniques from polynomial and spline-based trajectory generation to advanced Model Predictive Control methods. We explored how to generate smooth, stable trajectories that respect robot dynamics and environmental constraints. The implementation examples demonstrate how these concepts can be applied to create robust trajectory tracking systems for humanoid robots, with special attention to stability considerations like ZMP for bipedal locomotion.

## Exercises

1. Implement a trajectory optimization algorithm that minimizes energy consumption while following a given path.
2. Design a trajectory replanning system that can handle dynamic obstacles in real-time.
3. Create a walking pattern generator that produces stable gaits for different walking speeds.
4. Implement an MPC controller with obstacle avoidance constraints for humanoid navigation.