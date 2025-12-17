# Chapter 2: Motion Planning and Navigation

## Overview

Motion planning enables humanoid robots to navigate complex environments safely and efficiently. This chapter covers both global path planning and local obstacle avoidance strategies. We'll examine classical algorithms like A* and RRT (Rapidly-exploring Random Trees), as well as modern approaches implemented in navigation frameworks like ROS 2's Nav2.

## Learning Objectives

By the end of this chapter, you will be able to:
- Implement and compare different path planning algorithms (A*, Dijkstra, RRT)
- Understand configuration space and collision detection in robotics
- Design navigation systems that integrate global and local planning
- Implement obstacle avoidance and dynamic path adjustment
- Evaluate navigation performance in complex environments

## Path Planning Algorithms

### Grid-Based Path Planning

Grid-based algorithms discretize the environment into a grid and search for optimal paths through the grid cells.

#### A* Algorithm

A* is one of the most popular path planning algorithms that uses heuristics to efficiently find optimal paths.

```python
import heapq
import numpy as np

class AStarPlanner:
    def __init__(self, grid_map, resolution=1.0):
        self.grid_map = grid_map  # 2D array where 0 = free, 1 = occupied
        self.resolution = resolution
        self.height, self.width = grid_map.shape

    def heuristic(self, pos1, pos2):
        """Calculate heuristic distance (Manhattan distance)"""
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

    def get_neighbors(self, pos):
        """Get valid neighbors of a position"""
        neighbors = []
        x, y = pos

        # 8-connected neighbors
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue

                nx, ny = x + dx, y + dy

                # Check bounds
                if 0 <= nx < self.width and 0 <= ny < self.height:
                    # Check if cell is free
                    if self.grid_map[ny, nx] == 0:
                        neighbors.append((nx, ny))

        return neighbors

    def plan(self, start, goal):
        """Plan path using A* algorithm"""
        # Convert to grid coordinates
        start = (int(start[0] / self.resolution), int(start[1] / self.resolution))
        goal = (int(goal[0] / self.resolution), int(goal[1] / self.resolution))

        # Priority queue: (f_score, g_score, position)
        open_set = [(0, 0, start)]
        heapq.heapify(open_set)

        # Keep track of best path
        came_from = {}
        g_score = {start: 0}
        f_score = {start: self.heuristic(start, goal)}

        while open_set:
            current_f, current_g, current = heapq.heappop(open_set)

            if current == goal:
                # Reconstruct path
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start)
                path.reverse()

                # Convert back to world coordinates
                world_path = [(x * self.resolution, y * self.resolution) for x, y in path]
                return world_path

            for neighbor in self.get_neighbors(current):
                tentative_g = current_g + 1  # Assuming uniform cost

                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + self.heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score[neighbor], tentative_g, neighbor))

        return None  # No path found
```

#### Dijkstra's Algorithm

Dijkstra's algorithm finds the shortest path without using heuristics, guaranteeing optimality but potentially slower than A*.

```python
class DijkstraPlanner:
    def __init__(self, grid_map, resolution=1.0):
        self.grid_map = grid_map
        self.resolution = resolution
        self.height, self.width = grid_map.shape

    def get_neighbors(self, pos):
        """Get valid neighbors of a position"""
        neighbors = []
        x, y = pos

        # 8-connected neighbors
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue

                nx, ny = x + dx, y + dy

                # Check bounds and if cell is free
                if (0 <= nx < self.width and 0 <= ny < self.height and
                    self.grid_map[ny, nx] == 0):
                    # Calculate cost (diagonal moves cost more)
                    cost = np.sqrt(2) if dx != 0 and dy != 0 else 1.0
                    neighbors.append(((nx, ny), cost))

        return neighbors

    def plan(self, start, goal):
        """Plan path using Dijkstra's algorithm"""
        start = (int(start[0] / self.resolution), int(start[1] / self.resolution))
        goal = (int(goal[0] / self.resolution), int(goal[1] / self.resolution))

        # Priority queue: (distance, position)
        pq = [(0, start)]
        heapq.heapify(pq)

        distances = {start: 0}
        came_from = {}

        while pq:
            current_dist, current = heapq.heappop(pq)

            if current == goal:
                # Reconstruct path
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start)
                path.reverse()

                # Convert back to world coordinates
                world_path = [(x * self.resolution, y * self.resolution) for x, y in path]
                return world_path

            if current_dist > distances.get(current, float('inf')):
                continue

            for neighbor, edge_cost in self.get_neighbors(current):
                new_dist = current_dist + edge_cost

                if neighbor not in distances or new_dist < distances[neighbor]:
                    distances[neighbor] = new_dist
                    came_from[neighbor] = current
                    heapq.heappush(pq, (new_dist, neighbor))

        return None
```

### Sampling-Based Motion Planning

Sampling-based methods are particularly useful for high-dimensional configuration spaces.

#### Rapidly-exploring Random Trees (RRT)

RRT is excellent for finding feasible paths in complex environments quickly, though not necessarily optimal.

```python
import random
from collections import defaultdict

class RRTNode:
    def __init__(self, point, parent=None):
        self.point = point
        self.parent = parent

class RRTPlanner:
    def __init__(self, grid_map, resolution=1.0, step_size=1.0):
        self.grid_map = grid_map
        self.resolution = resolution
        self.step_size = step_size
        self.height, self.width = grid_map.shape

    def is_collision_free(self, point1, point2):
        """Check if path between two points is collision-free"""
        # Simple implementation: check a few points along the line
        steps = max(abs(point2[0] - point1[0]), abs(point2[1] - point1[1]))
        steps = max(1, int(steps))

        for i in range(steps + 1):
            t = i / steps if steps > 0 else 0
            x = int(point1[0] + t * (point2[0] - point1[0]))
            y = int(point1[1] + t * (point2[1] - point1[1]))

            if not (0 <= x < self.width and 0 <= y < self.height):
                return False

            if self.grid_map[y, x] == 1:  # Occupied cell
                return False

        return True

    def plan(self, start, goal, max_iterations=10000):
        """Plan path using RRT algorithm"""
        start = (start[0] / self.resolution, start[1] / self.resolution)
        goal = (goal[0] / self.resolution, goal[1] / self.resolution)

        # Convert to grid coordinates
        start_grid = (int(start[0]), int(start[1]))
        goal_grid = (int(goal[0]), int(goal[1]))

        # Initialize tree with start node
        root = RRTNode(start_grid)
        tree = [root]

        for iteration in range(max_iterations):
            # Sample random point (bias toward goal sometimes)
            if random.random() < 0.1:  # 10% chance to sample goal
                rand_point = goal_grid
            else:
                rand_point = (
                    random.randint(0, self.width - 1),
                    random.randint(0, self.height - 1)
                )

            # Find nearest node in tree
            nearest_node = self.find_nearest_node(tree, rand_point)

            # Create new node in direction of random point
            new_point = self.steer(nearest_node.point, rand_point)

            # Check if path to new point is collision-free
            if self.is_collision_free(nearest_node.point, new_point):
                new_node = RRTNode(new_point, nearest_node)
                tree.append(new_node)

                # Check if we're close to goal
                if self.distance(new_point, goal_grid) < self.step_size:
                    # Found path to goal, reconstruct it
                    path = self.reconstruct_path(new_node)

                    # Convert back to world coordinates
                    world_path = [(x * self.resolution, y * self.resolution) for x, y in path]
                    return world_path

        return None

    def find_nearest_node(self, tree, point):
        """Find the nearest node in the tree to the given point"""
        nearest = tree[0]
        min_dist = self.distance(nearest.point, point)

        for node in tree:
            dist = self.distance(node.point, point)
            if dist < min_dist:
                min_dist = dist
                nearest = node

        return nearest

    def steer(self, from_point, to_point):
        """Steer from from_point toward to_point"""
        dist = self.distance(from_point, to_point)

        if dist <= self.step_size:
            return to_point

        # Calculate direction
        dx = to_point[0] - from_point[0]
        dy = to_point[1] - from_point[1]

        # Normalize and scale to step size
        length = np.sqrt(dx*dx + dy*dy)
        new_x = from_point[0] + (dx / length) * self.step_size
        new_y = from_point[1] + (dy / length) * self.step_size

        return (int(new_x), int(new_y))

    def distance(self, point1, point2):
        """Calculate Euclidean distance between two points"""
        return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

    def reconstruct_path(self, node):
        """Reconstruct path from node to root"""
        path = []
        current = node
        while current is not None:
            path.append(current.point)
            current = current.parent

        path.reverse()
        return path
```

## Configuration Space and Collision Detection

### Configuration Space (C-Space)

The configuration space represents all possible configurations of the robot. For a humanoid robot, this can be very high-dimensional.

```python
class ConfigurationSpace:
    def __init__(self, robot_model, environment):
        self.robot_model = robot_model
        self.environment = environment
        self.obstacles = environment.obstacles

    def is_collision_free(self, configuration):
        """Check if a robot configuration is collision-free"""
        # Get robot link positions based on configuration
        link_positions = self.robot_model.get_link_positions(configuration)

        # Check collision with each obstacle
        for obstacle in self.obstacles:
            for link_pos in link_positions:
                if self.check_collision(link_pos, obstacle):
                    return False

        return True

    def check_collision(self, link_pos, obstacle):
        """Check collision between robot link and obstacle"""
        # Simplified: check distance between link and obstacle
        distance = self.calculate_distance(link_pos, obstacle)
        return distance < obstacle.radius  # Assuming circular obstacles

    def calculate_distance(self, pos1, pos2):
        """Calculate distance between two positions"""
        return np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)
```

### Collision Detection Systems

```python
class CollisionDetector:
    def __init__(self, robot_geometry, environment_map):
        self.robot_geometry = robot_geometry
        self.environment_map = environment_map

    def check_robot_collision(self, robot_config, environment_map=None):
        """Check if robot configuration collides with environment"""
        if environment_map is None:
            environment_map = self.environment_map

        # Calculate all robot link positions
        link_positions = self.calculate_link_positions(robot_config)

        # Check each link against obstacles
        for link in link_positions:
            if self.is_link_in_collision(link, environment_map):
                return True

        return False

    def calculate_link_positions(self, joint_angles):
        """Calculate positions of all robot links given joint angles"""
        # This would use forward kinematics to calculate link positions
        # For simplicity, we'll return a list of positions
        return [(0, 0), (1, 0), (2, 0)]  # Example positions

    def is_link_in_collision(self, link_pos, environment_map):
        """Check if a link is in collision with environment"""
        x, y = int(link_pos[0]), int(link_pos[1])

        # Check bounds
        if x < 0 or x >= environment_map.shape[1] or y < 0 or y >= environment_map.shape[0]:
            return True

        # Check if position is occupied
        return environment_map[y, x] == 1
```

## Global and Local Planners in Navigation Systems

### Navigation Stack Architecture

```python
class NavigationStack:
    def __init__(self, map_resolution=0.05, robot_radius=0.3):
        self.map_resolution = map_resolution
        self.robot_radius = robot_radius

        # Global planner
        self.global_planner = AStarPlanner(None)  # Will be set with map

        # Local planner
        self.local_planner = DWAPlanner(robot_radius=robot_radius)

        # Costmap for obstacle avoidance
        self.global_costmap = Costmap()
        self.local_costmap = Costmap()

        # Current robot state
        self.current_pose = None
        self.current_velocity = None

        # Goal
        self.goal = None

    def set_map(self, occupancy_map):
        """Set the global occupancy map"""
        self.global_planner.grid_map = occupancy_map
        self.global_costmap.set_map(occupancy_map)

    def navigate_to_goal(self, start_pose, goal_pose):
        """Navigate from start to goal"""
        self.current_pose = start_pose
        self.goal = goal_pose

        # Plan global path
        global_path = self.global_planner.plan(
            (start_pose.x, start_pose.y),
            (goal_pose.x, goal_pose.y)
        )

        if global_path is None:
            return False  # No path found

        # Follow path using local planner
        return self.follow_path(global_path)

    def follow_path(self, global_path):
        """Follow global path using local planner"""
        current_path_idx = 0

        while current_path_idx < len(global_path):
            # Update local costmap with current sensor data
            self.local_costmap.update_with_sensors()

            # Get current goal from global path
            current_goal = global_path[current_path_idx]

            # Check if we're close enough to current goal
            distance_to_goal = self.calculate_distance(
                (self.current_pose.x, self.current_pose.y),
                current_goal
            )

            if distance_to_goal < 0.5:  # 0.5m threshold
                current_path_idx += 1
                continue

            # Plan local trajectory
            local_trajectory = self.local_planner.plan(
                self.current_pose,
                self.current_velocity,
                current_goal,
                self.local_costmap
            )

            if local_trajectory is not None:
                # Execute local trajectory
                self.execute_trajectory(local_trajectory)
            else:
                # Local planner failed, re-plan global path
                return False

        return True

    def calculate_distance(self, pos1, pos2):
        """Calculate Euclidean distance between two positions"""
        return np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)

    def execute_trajectory(self, trajectory):
        """Execute the planned trajectory"""
        # Send velocity commands to robot
        for cmd in trajectory:
            # This would send commands to the robot's motion controller
            pass
```

### Dynamic Window Approach (DWA) Local Planner

```python
class DWAPlanner:
    def __init__(self, robot_radius=0.3, max_vel=1.0, min_vel=0.0,
                 max_ang_vel=1.0, min_ang_vel=-1.0, acc_lim=[1.0, 1.0]):
        self.robot_radius = robot_radius
        self.max_vel = max_vel
        self.min_vel = min_vel
        self.max_ang_vel = max_ang_vel
        self.min_ang_vel = min_ang_vel
        self.acc_lim = acc_lim  # [linear_acc, angular_acc]

        # Simulation parameters
        self.sim_time = 1.0  # seconds to simulate
        self.dt = 0.1        # time step
        self.v_samples = 10  # number of velocity samples
        self.w_samples = 10  # number of angular velocity samples

    def plan(self, robot_pose, robot_vel, goal, costmap):
        """Plan local trajectory using DWA"""
        # Generate velocity space
        v_space = self.sample_velocities(robot_vel)

        best_trajectory = None
        best_score = float('-inf')

        for v, w in v_space:
            # Simulate trajectory
            trajectory = self.simulate_trajectory(robot_pose, v, w)

            # Check for collisions
            if self.is_collision_free(trajectory, costmap):
                # Score trajectory
                score = self.score_trajectory(trajectory, goal, v, w)

                if score > best_score:
                    best_score = score
                    best_trajectory = trajectory

        return best_trajectory

    def sample_velocities(self, current_vel):
        """Sample velocities in the valid range"""
        v_samples = np.linspace(self.min_vel, self.max_vel, self.v_samples)
        w_samples = np.linspace(self.min_ang_vel, self.max_ang_vel, self.w_samples)

        # Limit velocities based on acceleration limits
        max_v_change = self.acc_lim[0] * self.dt
        max_w_change = self.acc_lim[1] * self.dt

        valid_vels = []
        for v in v_samples:
            for w in w_samples:
                if (abs(v - current_vel.linear.x) <= max_v_change and
                    abs(w - current_vel.angular.z) <= max_w_change):
                    valid_vels.append((v, w))

        return valid_vels

    def simulate_trajectory(self, start_pose, v, w):
        """Simulate robot trajectory given velocities"""
        trajectory = []
        current_pose = start_pose

        for t in np.arange(0, self.sim_time, self.dt):
            # Simple motion model
            new_x = current_pose.x + v * np.cos(current_pose.theta) * self.dt
            new_y = current_pose.y + v * np.sin(current_pose.theta) * self.dt
            new_theta = current_pose.theta + w * self.dt

            current_pose = type('Pose', (), {
                'x': new_x, 'y': new_y, 'theta': new_theta
            })()

            trajectory.append(current_pose)

        return trajectory

    def is_collision_free(self, trajectory, costmap):
        """Check if trajectory is collision-free"""
        for pose in trajectory:
            if costmap.is_occupied(pose.x, pose.y):
                return False
        return True

    def score_trajectory(self, trajectory, goal, v, w):
        """Score trajectory based on multiple criteria"""
        # Calculate distance to goal
        if trajectory:
            final_pose = trajectory[-1]
            dist_to_goal = np.sqrt((final_pose.x - goal[0])**2 + (final_pose.y - goal[1])**2)
        else:
            dist_to_goal = float('inf')

        # Calculate clearance from obstacles (simplified)
        clearance = 1.0  # This would be calculated from costmap

        # Velocity component (prefer higher velocities)
        vel_component = v

        # Combine scores (weights can be tuned)
        score = -0.8 * dist_to_goal + 0.1 * clearance + 0.1 * vel_component

        return score
```

## Obstacle Avoidance and Dynamic Path Adjustment

### Vector Field Histogram (VFH)

VFH is a local navigation method that creates a polar histogram of free space.

```python
class VFHPlanner:
    def __init__(self, robot_radius=0.3, safety_dist=0.5):
        self.robot_radius = robot_radius
        self.safety_dist = safety_dist
        self.n_sectors = 72  # 5-degree resolution
        self.max_range = 5.0  # Maximum sensor range

    def plan(self, robot_pose, goal, laser_scan):
        """Plan using Vector Field Histogram"""
        # Create polar histogram from laser scan
        histogram = self.create_histogram(laser_scan)

        # Create navigation direction based on goal
        goal_dir = self.calculate_goal_direction(robot_pose, goal)

        # Combine goal direction with obstacle avoidance
        best_dir = self.select_best_direction(histogram, goal_dir)

        # Convert to velocity command
        return self.direction_to_velocity(best_dir)

    def create_histogram(self, laser_scan):
        """Create polar histogram from laser scan data"""
        histogram = np.zeros(self.n_sectors)

        # Convert laser scan to histogram
        for i, range_val in enumerate(laser_scan.ranges):
            if 0 < range_val < self.max_range:
                # Convert to polar sector
                angle = laser_scan.angle_min + i * laser_scan.angle_increment
                sector = int((angle + np.pi) / (2 * np.pi) * self.n_sectors) % self.n_sectors

                # Inverse of range (closer obstacles get higher values)
                histogram[sector] += 1.0 / range_val

        return histogram

    def calculate_goal_direction(self, robot_pose, goal):
        """Calculate direction to goal"""
        dx = goal[0] - robot_pose.x
        dy = goal[1] - robot_pose.y
        return np.arctan2(dy, dx)

    def select_best_direction(self, histogram, goal_dir):
        """Select best direction balancing goal following and obstacle avoidance"""
        # Find sectors with low obstacle density
        free_sectors = np.where(histogram < np.mean(histogram))[0]

        if len(free_sectors) == 0:
            # No clear direction, turn in place
            return robot_pose.theta

        # Find sector closest to goal direction
        goal_sector = int((goal_dir + np.pi) / (2 * np.pi) * self.n_sectors) % self.n_sectors

        best_sector = free_sectors[0]
        min_diff = abs(best_sector - goal_sector)

        for sector in free_sectors:
            diff = min(abs(sector - goal_sector), self.n_sectors - abs(sector - goal_sector))
            if diff < min_diff:
                min_diff = diff
                best_sector = sector

        # Convert sector back to angle
        return (best_sector / self.n_sectors) * 2 * np.pi - np.pi

    def direction_to_velocity(self, direction):
        """Convert direction to velocity command"""
        # This would return a velocity command for the robot
        return {'linear': 0.5, 'angular': direction}
```

## Navigation Systems (Nav2, move_base)

### Costmap Implementation

```python
class Costmap:
    def __init__(self, width=100, height=100, resolution=0.05):
        self.width = width
        self.height = height
        self.resolution = resolution
        self.costmap = np.zeros((height, width), dtype=np.uint8)

        # Cost values
        self.free_space = 0
        self.occupied = 254
        self.unknown = 255

    def set_map(self, occupancy_map):
        """Set the occupancy grid map"""
        self.costmap = occupancy_map.copy()

    def update_with_sensors(self):
        """Update costmap with sensor data"""
        # This would integrate sensor data (laser, depth camera, etc.)
        # into the costmap
        pass

    def is_occupied(self, x, y):
        """Check if cell at (x,y) is occupied"""
        grid_x = int(x / self.resolution)
        grid_y = int(y / self.resolution)

        if (0 <= grid_x < self.width and 0 <= grid_y < self.height):
            return self.costmap[grid_y, grid_x] > 127
        else:
            return True  # Out of bounds is considered occupied

    def get_cost(self, x, y):
        """Get cost value at (x,y)"""
        grid_x = int(x / self.resolution)
        grid_y = int(y / self.resolution)

        if (0 <= grid_x < self.width and 0 <= grid_y < self.height):
            return self.costmap[grid_y, grid_x]
        else:
            return self.occupied  # Out of bounds has high cost

    def inflate_obstacles(self, inflation_radius):
        """Inflate obstacles by given radius"""
        # Create inflation mask
        radius_in_cells = int(inflation_radius / self.resolution)

        for y in range(self.height):
            for x in range(self.width):
                if self.costmap[y, x] == self.occupied:
                    # Inflate around occupied cells
                    for dy in range(-radius_in_cells, radius_in_cells + 1):
                        for dx in range(-radius_in_cells, radius_in_cells + 1):
                            ny, nx = y + dy, x + dx

                            if (0 <= nx < self.width and 0 <= ny < self.height):
                                dist = np.sqrt(dx*dx + dy*dy)
                                if dist <= radius_in_cells:
                                    # Gradually increase cost with distance
                                    cost = int(254 * (1 - dist/radius_in_cells))
                                    if self.costmap[ny, nx] < cost:
                                        self.costmap[ny, nx] = cost
```

## Code Implementation/Structure

Here's a complete example of a navigation system for humanoid robots:

```python
#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Twist
from sensor_msgs.msg import LaserScan, OccupancyGrid
from nav_msgs.msg import Path
import numpy as np
import heapq

class HumanoidNavigationNode(Node):
    def __init__(self):
        super().__init__('humanoid_navigation_node')

        # Subscribers
        self.laser_sub = self.create_subscription(
            LaserScan,
            '/scan',
            self.laser_callback,
            10
        )

        self.map_sub = self.create_subscription(
            OccupancyGrid,
            '/map',
            self.map_callback,
            10
        )

        self.pose_sub = self.create_subscription(
            PoseStamped,
            '/robot_pose',
            self.pose_callback,
            10
        )

        # Publishers
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.global_path_pub = self.create_publisher(Path, '/global_plan', 10)
        self.local_path_pub = self.create_publisher(Path, '/local_plan', 10)

        # Navigation stack
        self.navigation_stack = NavigationStack()
        self.costmap = Costmap()
        self.global_planner = AStarPlanner(None)
        self.local_planner = DWAPlanner()

        # Goal
        self.goal = None
        self.current_pose = None

        # Control timer
        self.navigation_timer = self.create_timer(0.1, self.navigation_loop)

        self.get_logger().info('Humanoid Navigation Node initialized')

    def laser_callback(self, msg):
        """Handle laser scan data"""
        # Update local costmap with laser data
        self.costmap.update_with_sensors()

    def map_callback(self, msg):
        """Handle map data"""
        # Convert OccupancyGrid to numpy array
        width = msg.info.width
        height = msg.info.height
        resolution = msg.info.resolution

        # Reshape the data
        grid_data = np.array(msg.data).reshape((height, width))

        # Set the map for navigation
        self.costmap.set_map(grid_data)
        self.global_planner.grid_map = grid_data

    def pose_callback(self, msg):
        """Handle robot pose updates"""
        self.current_pose = msg.pose

    def set_goal(self, goal_pose):
        """Set navigation goal"""
        self.goal = goal_pose

    def navigation_loop(self):
        """Main navigation loop"""
        if self.current_pose is None or self.goal is None:
            return

        # Check if we reached the goal
        dist_to_goal = self.calculate_distance(self.current_pose, self.goal)
        if dist_to_goal < 0.5:  # 0.5m tolerance
            self.get_logger().info('Goal reached!')
            self.stop_robot()
            return

        # Plan global path if needed
        if not hasattr(self, 'global_path') or len(self.global_path) == 0:
            self.global_path = self.global_planner.plan(
                (self.current_pose.position.x, self.current_pose.position.y),
                (self.goal.position.x, self.goal.position.y)
            )

            if self.global_path:
                # Publish global path
                path_msg = self.create_path_msg(self.global_path)
                self.global_path_pub.publish(path_msg)

        if self.global_path:
            # Get next waypoint from global path
            next_waypoint = self.get_next_waypoint()

            if next_waypoint:
                # Plan local trajectory to next waypoint
                cmd_vel = self.local_planner.plan(
                    self.current_pose,
                    self.get_current_velocity(),
                    next_waypoint,
                    self.costmap
                )

                if cmd_vel:
                    # Publish velocity command
                    twist_msg = Twist()
                    twist_msg.linear.x = cmd_vel.linear
                    twist_msg.angular.z = cmd_vel.angular
                    self.cmd_vel_pub.publish(twist_msg)

    def get_next_waypoint(self):
        """Get the next waypoint from global path"""
        if hasattr(self, 'global_path') and self.global_path:
            # Find the closest point on the path
            min_dist = float('inf')
            closest_idx = 0

            for i, point in enumerate(self.global_path):
                dist = self.calculate_distance_to_point(self.current_pose, point)
                if dist < min_dist:
                    min_dist = dist
                    closest_idx = i

            # Return next point in path
            if closest_idx + 1 < len(self.global_path):
                return self.global_path[closest_idx + 1]
            else:
                return self.global_path[-1]  # Return last point

        return None

    def calculate_distance(self, pose1, pose2):
        """Calculate distance between two poses"""
        dx = pose1.position.x - pose2.position.x
        dy = pose1.position.y - pose2.position.y
        return np.sqrt(dx*dx + dy*dy)

    def calculate_distance_to_point(self, pose, point):
        """Calculate distance between pose and point (x, y)"""
        dx = pose.position.x - point[0]
        dy = pose.position.y - point[1]
        return np.sqrt(dx*dx + dy*dy)

    def get_current_velocity(self):
        """Get current robot velocity (simplified)"""
        # In practice, this would come from odometry or state estimation
        return type('Velocity', (), {
            'linear': type('Linear', (), {'x': 0.0})(),
            'angular': type('Angular', (), {'z': 0.0})()
        })()

    def stop_robot(self):
        """Stop the robot"""
        twist_msg = Twist()
        self.cmd_vel_pub.publish(twist_msg)

    def create_path_msg(self, path_points):
        """Create Path message from list of points"""
        path_msg = Path()
        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.header.frame_id = 'map'

        for point in path_points:
            pose = PoseStamped()
            pose.pose.position.x = point[0]
            pose.pose.position.y = point[1]
            pose.pose.position.z = 0.0
            path_msg.poses.append(pose)

        return path_msg

def main(args=None):
    rclpy.init(args=args)
    navigation_node = HumanoidNavigationNode()

    try:
        rclpy.spin(navigation_node)
    except KeyboardInterrupt:
        pass
    finally:
        navigation_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
```

## Summary

Motion planning and navigation are critical capabilities for humanoid robots to operate in real-world environments. This chapter covered various path planning algorithms from classical grid-based methods like A* to sampling-based approaches like RRT. We explored the architecture of navigation systems including global and local planners, costmap management, and obstacle avoidance techniques. The implementation examples demonstrate how these concepts can be applied to create robust navigation systems for humanoid robots.

## Exercises

1. Implement a hybrid A* planner that considers robot kinematics constraints for non-holonomic motion.
2. Compare the performance of different path planning algorithms (A*, RRT, Dijkstra) on various map types.
3. Design and implement a recovery behavior for navigation when the robot gets stuck in local minima.
4. Create a navigation system that can handle dynamic obstacles using predictive tracking.