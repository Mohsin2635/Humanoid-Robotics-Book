# Chapter 3: Robot Kinematics and Dynamics

## Overview

Understanding robot kinematics and dynamics is crucial for controlling humanoid robots. This chapter covers forward and inverse kinematics for determining the position and movement of robot limbs, as well as dynamic modeling to understand the forces and torques involved in robot motion. We'll explore how these principles apply specifically to humanoid locomotion and balance control.

## Learning Objectives

By the end of this chapter, you will be able to:
- Calculate forward and inverse kinematics for multi-link robotic systems
- Model the dynamic behavior of humanoid robots
- Understand the role of center of mass in balance control
- Implement kinematic and dynamic calculations for humanoid locomotion
- Analyze the stability of humanoid postures and movements

## Robot Kinematics Fundamentals

### Forward Kinematics

Forward kinematics calculates the end-effector position and orientation given the joint angles. For a humanoid robot, this involves calculating the position of hands, feet, and other end-effectors based on the joint angles of the arm or leg.

The forward kinematics problem can be solved using the Denavit-Hartenberg (DH) convention:

```python
import numpy as np

def dh_transform(a, alpha, d, theta):
    """
    Calculate Denavit-Hartenberg transformation matrix
    """
    ct = np.cos(theta)
    st = np.sin(theta)
    ca = np.cos(alpha)
    sa = np.sin(alpha)

    T = np.array([
        [ct, -st*ca, st*sa, a*ct],
        [st, ct*ca, -ct*sa, a*st],
        [0, sa, ca, d],
        [0, 0, 0, 1]
    ])
    return T

def forward_kinematics(joint_angles, dh_params):
    """
    Calculate forward kinematics for a serial chain
    """
    T_total = np.eye(4)

    for i, (a, alpha, d, theta_offset) in enumerate(dh_params):
        theta = theta_offset + joint_angles[i]
        T_link = dh_transform(a, alpha, d, theta)
        T_total = T_total @ T_link

    return T_total
```

### Inverse Kinematics

Inverse kinematics calculates the required joint angles to achieve a desired end-effector position and orientation. This is more complex than forward kinematics and often has multiple solutions or no solution.

```python
class InverseKinematics:
    def __init__(self, dh_params):
        self.dh_params = dh_params

    def jacobian(self, joint_angles):
        """
        Calculate the geometric Jacobian matrix
        """
        n = len(joint_angles)
        J = np.zeros((6, n))  # 6 DoF: 3 for position, 3 for orientation

        T_total = np.eye(4)
        end_effector_pos = np.array([0, 0, 0, 1])  # Position of end-effector

        # Calculate end-effector position using forward kinematics
        for i, (a, alpha, d, theta_offset) in enumerate(self.dh_params):
            theta = theta_offset + joint_angles[i]
            T_link = dh_transform(a, alpha, d, theta)
            T_total = T_total @ T_link

        end_effector_pos = T_total[:3, 3]

        # Calculate Jacobian columns
        T_current = np.eye(4)
        for i in range(n):
            a, alpha, d, theta_offset = self.dh_params[i]
            theta = theta_offset + joint_angles[i]
            T_link = dh_transform(a, alpha, d, theta)

            # Position of joint i
            joint_pos = T_current[:3, 3]

            # Calculate z-axis of joint i in base frame
            z_i = T_current[:3, 2]

            # Linear velocity component
            r = end_effector_pos - joint_pos
            J[:3, i] = np.cross(z_i, r)

            # Angular velocity component
            J[3:, i] = z_i

            T_current = T_current @ T_link

        return J

    def solve_ik(self, target_pose, current_angles, max_iterations=100, tolerance=1e-4):
        """
        Solve inverse kinematics using Jacobian transpose method
        """
        current_pose = forward_kinematics(current_angles, self.dh_params)
        error = target_pose - current_pose

        for i in range(max_iterations):
            # Calculate error
            pos_error = target_pose[:3, 3] - current_pose[:3, 3]
            rot_error = self.rotation_error(target_pose, current_pose)
            total_error = np.concatenate([pos_error, rot_error])

            if np.linalg.norm(total_error) < tolerance:
                break

            # Calculate Jacobian
            J = self.jacobian(current_angles)

            # Update joint angles using Jacobian transpose
            delta_theta = np.linalg.pinv(J) @ total_error
            current_angles += delta_theta

            # Recalculate forward kinematics
            current_pose = forward_kinematics(current_angles, self.dh_params)

        return current_angles

    def rotation_error(self, target_pose, current_pose):
        """
        Calculate rotation error between two poses
        """
        R_error = target_pose[:3, :3] @ current_pose[:3, :3].T
        # Convert rotation matrix to angle-axis representation
        angle = np.arccos(np.clip((np.trace(R_error) - 1) / 2, -1, 1))

        if angle < 1e-6:
            return np.zeros(3)

        axis = np.array([
            R_error[2, 1] - R_error[1, 2],
            R_error[0, 2] - R_error[2, 0],
            R_error[1, 0] - R_error[0, 1]
        ]) / (2 * np.sin(angle))

        return angle * axis
```

## Robot Dynamics

### Rigid Body Dynamics

Robot dynamics involves understanding the forces and torques required to move the robot. For humanoid robots, this includes gravitational forces, Coriolis forces, and centrifugal forces.

The general equation of motion for a robotic manipulator is:

```
M(q)q'' + C(q,q')q' + g(q) = τ
```

Where:
- M(q) is the mass matrix
- C(q,q') contains Coriolis and centrifugal terms
- g(q) is the gravity vector
- τ is the joint torque vector

```python
class RobotDynamics:
    def __init__(self, link_masses, link_lengths, link_coms):
        """
        Initialize robot dynamics model
        link_masses: List of masses for each link
        link_lengths: List of lengths for each link
        link_coms: List of center of mass positions for each link
        """
        self.masses = np.array(link_masses)
        self.lengths = np.array(link_lengths)
        self.coms = np.array(link_coms)
        self.g = 9.81  # Gravity

    def mass_matrix(self, joint_angles):
        """
        Calculate the mass matrix M(q)
        """
        n = len(joint_angles)
        M = np.zeros((n, n))

        # This is a simplified example - in practice, you'd calculate
        # the mass matrix based on the robot's kinematic structure
        for i in range(n):
            for j in range(n):
                M[i, j] = self.calculate_inertia_element(i, j, joint_angles)

        return M

    def calculate_inertia_element(self, i, j, joint_angles):
        """
        Calculate element (i,j) of the mass matrix
        """
        # Simplified calculation - in practice, this would be more complex
        # involving partial derivatives of the kinetic energy
        if i == j:
            # Diagonal element
            return self.masses[i] * self.lengths[i]**2
        else:
            # Off-diagonal element
            return 0.0  # Simplified - in reality, would involve coupling terms

    def coriolis_matrix(self, joint_angles, joint_velocities):
        """
        Calculate Coriolis and centrifugal matrix C(q,q')
        """
        n = len(joint_angles)
        C = np.zeros((n, n))

        # Simplified Coriolis matrix calculation
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    C[i, j] += self.christoffel_symbol(i, j, k, joint_angles) * joint_velocities[k]

        return C

    def christoffel_symbol(self, i, j, k, joint_angles):
        """
        Calculate Christoffel symbol of the first kind
        """
        # Simplified calculation
        return 0.0  # In practice, this would involve partial derivatives of M(q)

    def gravity_vector(self, joint_angles):
        """
        Calculate gravity vector g(q)
        """
        n = len(joint_angles)
        g = np.zeros(n)

        # Calculate gravity effects on each joint
        for i in range(n):
            # Simplified gravity calculation
            g[i] = self.masses[i] * self.g * np.cos(joint_angles[i])

        return g

    def forward_dynamics(self, joint_angles, joint_velocities, joint_torques):
        """
        Calculate joint accelerations given torques
        """
        M = self.mass_matrix(joint_angles)
        C = self.coriolis_matrix(joint_angles, joint_velocities)
        g = self.gravity_vector(joint_angles)

        # Solve: M*q'' = τ - C*q' - g
        joint_accelerations = np.linalg.solve(M, joint_torques - C @ joint_velocities - g)

        return joint_accelerations

    def inverse_dynamics(self, joint_angles, joint_velocities, joint_accelerations):
        """
        Calculate required torques for given motion
        """
        M = self.mass_matrix(joint_angles)
        C = self.coriolis_matrix(joint_angles, joint_velocities)
        g = self.gravity_vector(joint_angles)

        # τ = M*q'' + C*q' + g
        joint_torques = M @ joint_accelerations + C @ joint_velocities + g

        return joint_torques
```

## Humanoid-Specific Kinematics and Dynamics

### Humanoid Leg Kinematics

Humanoid robots typically have legs with 6 or more degrees of freedom. The kinematics of a humanoid leg involve modeling the hip, knee, and ankle joints.

```python
class HumanoidLegKinematics:
    def __init__(self, thigh_length, shank_length, foot_length):
        self.thigh_length = thigh_length
        self.shank_length = shank_length
        self.foot_length = foot_length

    def leg_forward_kinematics(self, hip_angles, knee_angle, ankle_angles):
        """
        Calculate forward kinematics for a humanoid leg
        hip_angles: [hip_yaw, hip_roll, hip_pitch]
        knee_angle: knee pitch
        ankle_angles: [ankle_roll, ankle_pitch]
        """
        # Simplified 3-DOF leg model (hip pitch, knee, ankle pitch)
        hip_pitch, knee, ankle_pitch = hip_angles[2], knee_angle, ankle_angles[1]

        # Calculate foot position using planar 3R model
        x = self.thigh_length * np.sin(hip_pitch) + \
            self.shank_length * np.sin(hip_pitch + knee) + \
            self.foot_length * np.sin(hip_pitch + knee + ankle_pitch)

        z = self.thigh_length * np.cos(hip_pitch) + \
            self.shank_length * np.cos(hip_pitch + knee) + \
            self.foot_length * np.cos(hip_pitch + knee + ankle_pitch)

        return np.array([0, 0, z, x])  # [x, y, z, roll, pitch, yaw]

    def leg_inverse_kinematics(self, target_foot_pos, current_hip_yaw=0):
        """
        Calculate inverse kinematics for humanoid leg
        """
        x, y, z = target_foot_pos[:3]

        # Calculate leg length
        leg_length = np.sqrt(x**2 + z**2)

        # Check if target is reachable
        max_reach = self.thigh_length + self.shank_length + self.foot_length
        if leg_length > max_reach:
            # Scale target to reachable position
            x *= max_reach / leg_length
            z *= max_reach / leg_length
            leg_length = max_reach

        # Calculate knee angle using law of cosines
        cos_knee = (self.thigh_length**2 + self.shank_length**2 - leg_length**2) / \
                   (2 * self.thigh_length * self.shank_length)
        knee_angle = np.pi - np.arccos(np.clip(cos_knee, -1, 1))

        # Calculate hip angle
        alpha = np.arccos(np.clip((self.thigh_length**2 + leg_length**2 - self.shank_length**2) / \
                                 (2 * self.thigh_length * leg_length), -1, 1))
        hip_angle = np.arctan2(x, z) - alpha

        # Calculate ankle angle
        ankle_angle = -hip_angle - knee_angle + np.arctan2(x, z)

        return {
            'hip_pitch': hip_angle,
            'knee': knee_angle,
            'ankle_pitch': ankle_angle
        }
```

### Center of Mass and Balance Control

Balance control in humanoid robots relies heavily on understanding and controlling the center of mass (CoM).

```python
class BalanceController:
    def __init__(self, robot_mass, robot_height):
        self.mass = robot_mass
        self.height = robot_height
        self.g = 9.81

        # Inverted pendulum model parameters
        self.pendulum_length = robot_height  # Simplified as single link

    def calculate_com_position(self, joint_angles, link_masses, link_positions):
        """
        Calculate center of mass position given joint configuration
        """
        total_mass = np.sum(link_masses)
        com_numerator = np.zeros(3)

        for mass, pos in zip(link_masses, link_positions):
            com_numerator += mass * pos

        com_position = com_numerator / total_mass
        return com_position

    def calculate_zmp(self, com_pos, com_vel, com_acc):
        """
        Calculate Zero Moment Point (ZMP)
        """
        x_com, y_com, z_com = com_pos
        x_com_dot, y_com_dot, z_com_dot = com_vel
        x_com_ddot, y_com_ddot, z_com_ddot = com_acc

        # ZMP calculation (simplified)
        zmp_x = x_com - (z_com - 0) * x_com_ddot / self.g  # Assuming foot is at z=0
        zmp_y = y_com - (z_com - 0) * y_com_ddot / self.g

        return np.array([zmp_x, zmp_y, 0])

    def is_stable(self, zmp, support_polygon):
        """
        Check if ZMP is within support polygon
        """
        # Simplified stability check - in practice, would use more sophisticated method
        zmp_x, zmp_y = zmp[0], zmp[1]

        # Support polygon bounds (simplified as rectangle)
        x_min, x_max = support_polygon['x_min'], support_polygon['x_max']
        y_min, y_max = support_polygon['y_min'], support_polygon['y_max']

        return x_min <= zmp_x <= x_max and y_min <= zmp_y <= y_max

    def com_control_law(self, desired_com, current_com, current_com_vel, dt):
        """
        Simple PD control for center of mass tracking
        """
        # Calculate errors
        pos_error = desired_com - current_com
        vel_error = -current_com_vel  # Assuming desired velocity is 0

        # PD control gains
        kp = 10.0  # Position gain
        kd = 2.0   # Velocity gain

        # Control output (acceleration)
        com_acc = kp * pos_error + kd * vel_error

        return com_acc
```

## Applications in Humanoid Locomotion

### Walking Pattern Generation

```python
class WalkingPatternGenerator:
    def __init__(self, step_length, step_height, step_time):
        self.step_length = step_length
        self.step_height = step_height
        self.step_time = step_time

    def generate_foot_trajectory(self, start_pos, end_pos, time):
        """
        Generate smooth foot trajectory for stepping
        """
        # Calculate phase (0 to 1) within the step cycle
        phase = (time % (2 * self.step_time)) / self.step_time

        if phase <= 1:  # Swing phase
            # Generate parabolic trajectory for foot lift
            x = start_pos[0] + (end_pos[0] - start_pos[0]) * phase
            z = start_pos[2] + (end_pos[2] - start_pos[2]) * phase
            y = start_pos[1] + self.step_height * np.sin(np.pi * phase)  # Arc motion
        else:  # Stance phase
            x, y, z = end_pos

        return np.array([x, y, z])

    def generate_com_trajectory(self, start_com, step_count):
        """
        Generate center of mass trajectory for stable walking
        """
        t = np.linspace(0, step_count * self.step_time, int(step_count * self.step_time * 100))

        # Simple periodic CoM motion
        com_x = start_com[0] + np.array([self.step_length/2 * i for i in range(len(t))])
        com_y = start_com[1] + 0.05 * np.sin(2 * np.pi * t / (2 * self.step_time))  # Small lateral sway
        com_z = start_com[2] + 0.02 * np.sin(np.pi * t / self.step_time)  # Small vertical movement

        return np.column_stack([com_x, com_y, com_z])
```

## Code Implementation/Structure

Here's a complete example of a humanoid kinematics and dynamics controller:

```python
#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from geometry_msgs.msg import Point, Pose
from std_msgs.msg import Float64MultiArray
import numpy as np
from scipy.spatial.transform import Rotation as R

class HumanoidKinematicsDynamicsNode(Node):
    def __init__(self):
        super().__init__('humanoid_kinematics_dynamics_node')

        # Subscribers
        self.joint_state_sub = self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_state_callback,
            10
        )

        # Publishers
        self.com_pub = self.create_publisher(Point, '/center_of_mass', 10)
        self.zmp_pub = self.create_publisher(Point, '/zero_moment_point', 10)
        self.joint_cmd_pub = self.create_publisher(Float64MultiArray, '/joint_commands', 10)

        # Initialize kinematics and dynamics models
        self.kinematics_model = self.initialize_kinematics_model()
        self.dynamics_model = self.initialize_dynamics_model()
        self.balance_controller = BalanceController(robot_mass=60.0, robot_height=1.0)

        # Control timer (100 Hz)
        self.control_timer = self.create_timer(0.01, self.control_loop)

        # Robot state
        self.current_joint_positions = {}
        self.current_joint_velocities = {}
        self.current_joint_efforts = {}

        # For velocity and acceleration calculations
        self.previous_joint_positions = {}
        self.previous_time = self.get_clock().now().nanoseconds / 1e9

        self.get_logger().info('Humanoid Kinematics Dynamics Node initialized')

    def initialize_kinematics_model(self):
        """Initialize kinematics models for different limbs"""
        models = {}

        # Example: Leg kinematics model
        models['left_leg'] = HumanoidLegKinematics(
            thigh_length=0.4,   # 40cm thigh
            shank_length=0.4,   # 40cm shank
            foot_length=0.1     # 10cm foot
        )

        models['right_leg'] = HumanoidLegKinematics(
            thigh_length=0.4,
            shank_length=0.4,
            foot_length=0.1
        )

        return models

    def initialize_dynamics_model(self):
        """Initialize dynamics model"""
        # Simplified example with 3 links per leg
        link_masses = [5.0, 4.0, 2.0]  # Thigh, shank, foot
        link_lengths = [0.4, 0.4, 0.1]  # Lengths
        link_coms = [0.2, 0.2, 0.05]   # COM positions along link

        return RobotDynamics(link_masses, link_lengths, link_coms)

    def joint_state_callback(self, msg):
        """Update current joint states"""
        current_time = self.get_clock().now().nanoseconds / 1e9

        for i, name in enumerate(msg.name):
            if i < len(msg.position):
                self.current_joint_positions[name] = msg.position[i]

                # Calculate velocity if we have previous state
                if name in self.previous_joint_positions:
                    dt = current_time - self.previous_time
                    if dt > 0:
                        vel = (msg.position[i] - self.previous_joint_positions[name]) / dt
                        if name not in self.current_joint_velocities:
                            self.current_joint_velocities[name] = 0.0
                        self.current_joint_velocities[name] = vel

            if i < len(msg.velocity):
                self.current_joint_velocities[name] = msg.velocity[i]
            if i < len(msg.effort):
                self.current_joint_efforts[name] = msg.effort[i]

        self.previous_time = current_time
        self.previous_joint_positions = self.current_joint_positions.copy()

    def calculate_center_of_mass(self):
        """Calculate current center of mass position"""
        # Simplified calculation - in practice, would use full kinematic model
        # and actual link masses and positions
        if 'left_hip_pitch' in self.current_joint_positions:
            # Example calculation based on known joint positions
            left_hip_pos = np.array([0.0, 0.1, 0.0])  # Simplified
            right_hip_pos = np.array([0.0, -0.1, 0.0])

            # Calculate CoM based on joint positions
            com_x = 0  # Simplified - would use actual kinematic model
            com_y = 0
            com_z = 0.8  # Approximate height

            return np.array([com_x, com_y, com_z])

        return np.array([0.0, 0.0, 0.8])

    def control_loop(self):
        """Main control loop"""
        # Calculate current center of mass
        current_com = self.calculate_center_of_mass()

        # Publish CoM
        com_msg = Point()
        com_msg.x, com_msg.y, com_msg.z = current_com
        self.com_pub.publish(com_msg)

        # Calculate ZMP (simplified)
        # In practice, would need CoM velocity and acceleration
        zmp_msg = Point()
        zmp_msg.x, zmp_msg.y, zmp_msg.z = current_com[0], current_com[1], 0.0
        self.zmp_pub.publish(zmp_msg)

        # Example: Simple balance control
        if self.balance_controller:
            # Define support polygon (simplified as rectangle under feet)
            support_polygon = {
                'x_min': -0.1, 'x_max': 0.1,
                'y_min': -0.1, 'y_max': 0.1
            }

            # Check stability
            current_zmp = np.array([current_com[0], current_com[1], 0.0])
            is_stable = self.balance_controller.is_stable(current_zmp, support_polygon)

            if not is_stable:
                self.get_logger().warn('Robot is unstable! Adjusting posture...')
                # Implement recovery strategy
                self.execute_balance_recovery()

    def execute_balance_recovery(self):
        """Execute balance recovery strategy"""
        # Send commands to adjust posture for balance
        commands = Float64MultiArray()

        # Simplified: Adjust hip and ankle positions to restore balance
        # In practice, would calculate appropriate joint angles based on CoM/ZMP error
        commands.data = [0.0] * 12  # Example: 12 joints

        self.joint_cmd_pub.publish(commands)

def main(args=None):
    rclpy.init(args=args)
    kinematics_node = HumanoidKinematicsDynamicsNode()

    try:
        rclpy.spin(kinematics_node)
    except KeyboardInterrupt:
        pass
    finally:
        kinematics_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
```

## Summary

Robot kinematics and dynamics form the mathematical foundation for controlling humanoid robots. Forward kinematics allows us to determine end-effector positions from joint angles, while inverse kinematics solves the reverse problem. Dynamic modeling helps us understand the forces and torques required for robot motion, which is essential for balance control and stable locomotion in humanoid systems. The center of mass and Zero Moment Point (ZMP) concepts are particularly important for maintaining balance in bipedal robots.

## Exercises

1. Implement the full inverse kinematics solution for a 6-DOF humanoid leg using the Jacobian pseudoinverse method.
2. Derive the mass matrix for a simplified 2-link planar manipulator and verify its properties.
3. Design a balance controller that uses feedback from IMU and force sensors to maintain stable standing posture.
4. Calculate the reachable workspace for a humanoid arm and visualize it in 3D.