# Chapter 1: Robot Control Fundamentals

## Overview

Control systems form the backbone of humanoid robotics, enabling precise movement and interaction with the environment. This chapter covers classical and modern control techniques specifically tailored for robotic applications. We'll explore feedback control principles, stability analysis, and adaptive control strategies that allow robots to respond appropriately to environmental changes and disturbances.

## Learning Objectives

By the end of this chapter, you will be able to:
- Understand fundamental control theory concepts as applied to robotics
- Design and implement feedback control systems for robotic applications
- Analyze the stability of robotic control systems
- Implement PID controllers for robot joint control
- Understand adaptive and robust control strategies for humanoid robots

## Control Theory Basics for Robotic Systems

### System Modeling

In robotics, we typically model systems using differential equations that describe the relationship between inputs (control commands) and outputs (robot states like position, velocity, or force).

For a simple robotic joint, the dynamics can be described by:
```
I * θ'' + b * θ' + τ_g = τ
```

Where:
- I = moment of inertia
- θ = joint angle
- b = damping coefficient
- τ_g = gravitational torque
- τ = applied torque

### State-Space Representation

For more complex robotic systems, state-space representation is often used:

```
x' = f(x, u, t)
y = h(x, u, t)
```

Where:
- x = state vector (positions, velocities)
- u = control input vector
- y = output vector
- f, h = system functions

## Feedback Control and Stability Analysis

### Proportional-Integral-Derivative (PID) Control

PID controllers are widely used in robotics due to their simplicity and effectiveness:

```python
class PIDController:
    def __init__(self, kp, ki, kd, dt=0.01):
        self.kp = kp  # Proportional gain
        self.ki = ki  # Integral gain
        self.kd = kd  # Derivative gain
        self.dt = dt  # Time step

        self.previous_error = 0
        self.integral = 0

    def compute(self, setpoint, measurement):
        # Calculate error
        error = setpoint - measurement

        # Proportional term
        p_term = self.kp * error

        # Integral term
        self.integral += error * self.dt
        i_term = self.ki * self.integral

        # Derivative term
        derivative = (error - self.previous_error) / self.dt
        d_term = self.kd * derivative

        # Calculate output
        output = p_term + i_term + d_term

        # Store current error for next iteration
        self.previous_error = error

        return output

# Example usage for robot joint control
pid_controller = PIDController(kp=10.0, ki=0.1, kd=0.5, dt=0.01)

def control_joint(target_position, current_position):
    control_output = pid_controller.compute(target_position, current_position)
    return control_output
```

### Stability Analysis

For linear systems, stability can be analyzed using various methods:

#### Routh-Hurwitz Criterion
This method determines stability by examining the coefficients of the characteristic equation.

#### Root Locus Method
Visualizes how poles move as controller gains change.

#### Nyquist Criterion
Analyzes stability in the frequency domain.

### Lyapunov Stability for Nonlinear Systems

For nonlinear robotic systems, Lyapunov's direct method is often used:

```python
import numpy as np

class LyapunovStabilityAnalyzer:
    def __init__(self):
        pass

    def quadratic_lyapunov(self, state, P_matrix):
        """
        V(x) = x^T * P * x
        where P is a positive definite matrix
        """
        V = state.T @ P_matrix @ state
        V_dot = self.compute_lyapunov_derivative(state, P_matrix)

        return V, V_dot

    def compute_lyapunov_derivative(self, state, P_matrix):
        """
        For system x' = f(x), V_dot = grad(V) * f(x)
        """
        # This is a simplified example - in practice, you'd need the system dynamics
        # V_dot = 2 * state.T @ P_matrix @ system_dynamics(state)
        pass
```

## PID Controllers and Their Robotic Applications

### Standard PID Implementation

```python
class RobotPIDController:
    def __init__(self, kp, ki, kd, output_limits=(None, None)):
        self.kp = kp
        self.ki = ki
        self.kd = kd

        self.output_limits = output_limits  # (min, max)

        self.reset()

    def reset(self):
        """Reset the PID controller"""
        self.previous_error = 0.0
        self.integral = 0.0
        self.previous_time = None

    def compute(self, setpoint, measurement, dt=None):
        """
        Compute PID output
        """
        current_time = time.time()

        if self.previous_time is None:
            self.previous_time = current_time
            return 0.0

        # Calculate time step if not provided
        if dt is None:
            dt = current_time - self.previous_time

        # Calculate error
        error = setpoint - measurement

        # Proportional term
        p_term = self.kp * error

        # Integral term (with anti-windup)
        self.integral += error * dt
        i_term = self.ki * self.integral

        # Derivative term
        if dt > 0:
            derivative = (error - self.previous_error) / dt
        else:
            derivative = 0.0
        d_term = self.kd * derivative

        # Calculate output
        output = p_term + i_term + d_term

        # Apply output limits
        if self.output_limits[0] is not None:
            output = max(output, self.output_limits[0])
        if self.output_limits[1] is not None:
            output = min(output, self.output_limits[1])

        # Store values for next iteration
        self.previous_error = error
        self.previous_time = current_time

        return output

# Advanced PID with feedforward
class FeedforwardPIDController:
    def __init__(self, kp, ki, kd, kff_pos=0.0, kff_vel=0.0):
        self.pid = RobotPIDController(kp, ki, kd)
        self.kff_pos = kff_pos  # Feedforward for position
        self.kff_vel = kff_vel  # Feedforward for velocity

    def compute(self, setpoint_pos, setpoint_vel, current_pos, current_vel, dt=None):
        # PID feedback control
        feedback = self.pid.compute(setpoint_pos, current_pos, dt)

        # Feedforward control
        feedforward = self.kff_pos * setpoint_pos + self.kff_vel * setpoint_vel

        # Total control output
        output = feedback + feedforward

        return output
```

### Tuning PID Controllers

```python
class PIDTuner:
    @staticmethod
    def ziegler_nichols_method(system, initial_kp=0.1):
        """
        Ziegler-Nichols tuning method
        """
        # Find ultimate gain (Ku) and oscillation period (Pu)
        ku = PIDTuner.find_ultimate_gain(system, initial_kp)
        pu = PIDTuner.find_oscillation_period(system, ku)

        # Apply Ziegler-Nichols formulas
        kp = 0.6 * ku
        ki = 2 * kp / pu
        kd = kp * pu / 8

        return kp, ki, kd

    @staticmethod
    def find_ultimate_gain(system, initial_kp):
        """
        Find the gain that causes sustained oscillations
        """
        # Implementation would involve gradually increasing gain
        # until sustained oscillations occur
        pass

    @staticmethod
    def find_oscillation_period(system, ku):
        """
        Find the period of oscillations at ultimate gain
        """
        pass

    @staticmethod
    def manual_tuning_advice():
        """
        Provide manual tuning guidance
        """
        advice = {
            "proportional": {
                "increase": "Reduces rise time, increases overshoot",
                "decrease": "Increases rise time, reduces overshoot"
            },
            "integral": {
                "increase": "Reduces steady-state error, may increase overshoot/oscillations",
                "decrease": "Reduces oscillations, may increase steady-state error"
            },
            "derivative": {
                "increase": "Improves stability, reduces overshoot",
                "decrease": "May lead to more oscillations"
            }
        }
        return advice
```

## Adaptive Control and Robust Control Strategies

### Model Reference Adaptive Control (MRAC)

```python
class MRACController:
    def __init__(self, reference_model_params, initial_controller_params):
        self.reference_model = self.create_reference_model(reference_model_params)
        self.controller_params = initial_controller_params
        self.adaptation_gain = 0.01

    def create_reference_model(self, params):
        """
        Create a reference model with desired characteristics
        """
        # This would typically be a second-order system
        # with desired natural frequency and damping ratio
        wn = params.get('natural_frequency', 1.0)
        zeta = params.get('damping_ratio', 0.707)

        # Reference model: s^2 + 2*zeta*wn*s + wn^2
        return {'wn': wn, 'zeta': zeta}

    def update_params(self, tracking_error, regressor):
        """
        Update controller parameters based on tracking error
        """
        # Parameter update law: θ' = γ * φ * e
        # where γ is adaptation gain, φ is regressor, e is error
        param_update = self.adaptation_gain * regressor * tracking_error
        self.controller_params += param_update

        return self.controller_params
```

### Robust Control with Uncertainty Handling

```python
class RobustController:
    def __init__(self, nominal_params, uncertainty_bounds):
        self.nominal_params = nominal_params
        self.uncertainty_bounds = uncertainty_bounds

    def compute_robust_control(self, state, reference, disturbance_estimate=0):
        """
        Compute control with robustness to uncertainties
        """
        # Nominal control (e.g., using LQR)
        nominal_control = self.compute_nominal_control(state, reference)

        # Robust term to handle uncertainties
        robust_term = self.compute_robust_term(state, disturbance_estimate)

        # Total control
        total_control = nominal_control + robust_term

        return total_control

    def compute_robust_term(self, state, disturbance_estimate):
        """
        Compute additional control to handle uncertainties
        """
        # This could implement sliding mode control or other robust techniques
        # For example, a discontinuous term to counteract disturbances
        uncertainty_bound = self.uncertainty_bounds.get('max_disturbance', 1.0)

        # Sliding mode control term
        switching_function = state[0]  # Example: position error
        robust_control = -uncertainty_bound * np.sign(switching_function)

        return robust_control
```

## Control Architectures for Humanoid Robots

### Hierarchical Control Structure

Humanoid robots typically use a hierarchical control architecture:

```python
class HumanoidControlArchitecture:
    def __init__(self):
        # High-level: Task planning and trajectory generation
        self.task_planner = TaskPlanner()

        # Mid-level: Trajectory tracking and balance control
        self.trajectory_tracker = TrajectoryTracker()
        self.balance_controller = BalanceController()

        # Low-level: Joint control
        self.joint_controllers = self.initialize_joint_controllers()

    def control_step(self, desired_task, sensor_data):
        """
        Execute one control cycle
        """
        # High-level planning
        desired_trajectory = self.task_planner.plan(desired_task, sensor_data)

        # Mid-level tracking and balance
        joint_commands = self.trajectory_tracker.track(desired_trajectory, sensor_data)
        balance_compensation = self.balance_controller.maintain_balance(sensor_data)

        # Combine trajectory and balance commands
        final_commands = self.combine_commands(joint_commands, balance_compensation)

        # Low-level joint control
        motor_commands = self.execute_joint_control(final_commands)

        return motor_commands

    def initialize_joint_controllers(self):
        """
        Initialize PID controllers for each joint
        """
        controllers = {}
        joint_names = ['hip_pitch', 'hip_roll', 'knee', 'ankle_pitch', 'ankle_roll']  # Example

        for joint in joint_names:
            controllers[joint] = RobotPIDController(
                kp=100.0, ki=1.0, kd=10.0,
                output_limits=(-100, 100)  # Torque limits
            )

        return controllers

class TaskPlanner:
    def plan(self, task, sensor_data):
        # Plan high-level task trajectory
        pass

class TrajectoryTracker:
    def track(self, trajectory, sensor_data):
        # Track planned trajectory
        pass

class BalanceController:
    def maintain_balance(self, sensor_data):
        # Maintain balance using IMU and force sensors
        pass
```

### Impedance Control for Compliance

```python
class ImpedanceController:
    def __init__(self, mass, damping, stiffness):
        self.M = mass      # Desired inertia
        self.B = damping   # Desired damping
        self.K = stiffness # Desired stiffness

    def compute_impedance_force(self, desired_pos, desired_vel, desired_acc,
                               actual_pos, actual_vel):
        """
        Compute force based on impedance model
        M*v'' + B*v' + K*v = F
        where v is deviation from desired trajectory
        """
        # Position, velocity, and acceleration errors
        pos_error = actual_pos - desired_pos
        vel_error = actual_vel - desired_vel

        # Impedance control law
        # F = M*(xdd_des - xdd_actual) + B*(xd_des - xd_actual) + K*(x_des - x_actual)
        # Since we don't have desired acceleration, we simplify:
        impedance_force = -self.M * desired_acc - self.B * vel_error - self.K * pos_error

        return impedance_force

class HybridPositionForceController:
    def __init__(self, position_gains, force_gains, selection_matrix):
        self.position_controller = RobotPIDController(*position_gains)
        self.force_controller = RobotPIDController(*force_gains)
        self.selection_matrix = selection_matrix  # Defines which DOFs are position/force controlled

    def compute_control(self, desired_pos, actual_pos, desired_force, actual_force):
        """
        Compute control in both position and force domains
        """
        position_cmd = self.position_controller.compute(desired_pos, actual_pos)
        force_cmd = self.force_controller.compute(desired_force, actual_force)

        # Combine position and force control based on selection matrix
        # This is a simplified representation
        combined_cmd = self.selection_matrix * position_cmd + (1 - self.selection_matrix) * force_cmd

        return combined_cmd
```

## Code Implementation/Structure

Here's a complete example of a humanoid joint controller with multiple control strategies:

```python
#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
import numpy as np
import time

class HumanoidJointController(Node):
    def __init__(self):
        super().__init__('humanoid_joint_controller')

        # Subscribers
        self.joint_state_sub = self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_state_callback,
            10
        )

        # Publishers
        self.joint_command_pub = self.create_publisher(
            Float64MultiArray,
            '/joint_commands',
            10
        )

        # Initialize controllers for each joint
        self.joint_controllers = self.initialize_controllers()

        # Trajectory tracking
        self.trajectory_generator = TrajectoryGenerator()

        # Control timer (100 Hz)
        self.control_timer = self.create_timer(0.01, self.control_loop)

        # Robot state
        self.current_positions = {}
        self.current_velocities = {}
        self.current_efforts = {}

        self.get_logger().info('Humanoid Joint Controller initialized')

    def initialize_controllers(self):
        """Initialize controllers for each joint"""
        controllers = {}

        # Example joint names for a humanoid leg
        joint_names = [
            'left_hip_pitch', 'left_hip_roll', 'left_hip_yaw',
            'left_knee', 'left_ankle_pitch', 'left_ankle_roll',
            'right_hip_pitch', 'right_hip_roll', 'right_hip_yaw',
            'right_knee', 'right_ankle_pitch', 'right_ankle_roll'
        ]

        for joint_name in joint_names:
            # Different gains for different joints based on their role
            if 'hip' in joint_name:
                controller = RobotPIDController(kp=200.0, ki=2.0, kd=20.0, output_limits=(-200, 200))
            elif 'knee' in joint_name:
                controller = RobotPIDController(kp=150.0, ki=1.5, kd=15.0, output_limits=(-150, 150))
            else:  # ankle
                controller = RobotPIDController(kp=100.0, ki=1.0, kd=10.0, output_limits=(-100, 100))

            controllers[joint_name] = controller

        return controllers

    def joint_state_callback(self, msg):
        """Update current joint states"""
        for i, name in enumerate(msg.name):
            if i < len(msg.position):
                self.current_positions[name] = msg.position[i]
            if i < len(msg.velocity):
                self.current_velocities[name] = msg.velocity[i]
            if i < len(msg.effort):
                self.current_efforts[name] = msg.effort[i]

    def control_loop(self):
        """Main control loop"""
        # Generate desired trajectory (this would come from higher-level planner)
        desired_trajectory = self.trajectory_generator.generate_current_trajectory()

        # Compute control commands for each joint
        commands = Float64MultiArray()
        commands.data = []

        for joint_name, controller in self.joint_controllers.items():
            if joint_name in self.current_positions:
                current_pos = self.current_positions[joint_name]

                # Get desired position from trajectory
                if joint_name in desired_trajectory:
                    desired_pos = desired_trajectory[joint_name]
                else:
                    # Default to current position if not in trajectory
                    desired_pos = current_pos

                # Compute control output
                control_output = controller.compute(desired_pos, current_pos)

                commands.data.append(control_output)
            else:
                # If joint not available, send zero command
                commands.data.append(0.0)

        # Publish commands
        self.joint_command_pub.publish(commands)

class TrajectoryGenerator:
    def __init__(self):
        self.time = 0.0
        self.trajectory_type = 'standing'  # Default stance

    def generate_current_trajectory(self):
        """Generate current desired joint positions"""
        trajectory = {}

        if self.trajectory_type == 'standing':
            # Standing position - nominal joint angles
            trajectory = {
                'left_hip_pitch': 0.0, 'left_hip_roll': 0.0, 'left_hip_yaw': 0.0,
                'left_knee': 0.0, 'left_ankle_pitch': 0.0, 'left_ankle_roll': 0.0,
                'right_hip_pitch': 0.0, 'right_hip_roll': 0.0, 'right_hip_yaw': 0.0,
                'right_knee': 0.0, 'right_ankle_pitch': 0.0, 'right_ankle_roll': 0.0
            }
        elif self.trajectory_type == 'walking':
            # Simplified walking pattern (would be more complex in reality)
            phase = (self.time * 2) % (2 * np.pi)  # 2 rad/s walking frequency

            # Left leg trajectory
            trajectory['left_hip_pitch'] = 0.2 * np.sin(phase)
            trajectory['left_knee'] = 0.1 * np.sin(phase + np.pi/2)
            trajectory['left_ankle_pitch'] = -0.1 * np.sin(phase)

            # Right leg trajectory (opposite phase)
            trajectory['right_hip_pitch'] = 0.2 * np.sin(phase + np.pi)
            trajectory['right_knee'] = 0.1 * np.sin(phase + np.pi/2 + np.pi)
            trajectory['right_ankle_pitch'] = -0.1 * np.sin(phase + np.pi)

            # Keep other joints at nominal position
            for joint in ['left_hip_roll', 'left_hip_yaw', 'left_ankle_roll',
                         'right_hip_roll', 'right_hip_yaw', 'right_ankle_roll']:
                trajectory[joint] = 0.0

        self.time += 0.01  # Increment time (control loop dt)
        return trajectory

def main(args=None):
    rclpy.init(args=args)
    controller = HumanoidJointController()

    try:
        rclpy.spin(controller)
    except KeyboardInterrupt:
        pass
    finally:
        controller.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
```

## Summary

Control systems are fundamental to humanoid robotics, enabling precise and stable movement. This chapter covered essential control concepts including PID control, stability analysis, adaptive control, and hierarchical control architectures. The implementation examples demonstrate how these theoretical concepts translate into practical code for controlling humanoid robot joints. Understanding these control fundamentals is crucial for developing stable and responsive humanoid robots.

## Exercises

1. Implement a simple PD controller for a single robot joint and analyze its stability using the Routh-Hurwitz criterion.
2. Design a trajectory generator for a simple walking pattern and implement it using the control architecture described.
3. Research and implement a balance controller using IMU feedback for a simulated humanoid robot.
4. Compare the performance of different PID tuning methods (Ziegler-Nichols vs. manual tuning) on a simulated robot joint.