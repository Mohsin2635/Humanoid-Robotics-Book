# Chapter 1: Large Language Models in Robotics

## Overview

The integration of Large Language Models (LLMs) with robotic systems represents a significant advancement in enabling natural human-robot interaction and high-level task planning. This chapter covers techniques for incorporating LLMs into robotic control systems, natural language understanding for robot commands, and prompt engineering for robotic applications. We'll explore how LLMs can enhance robot capabilities in perception, planning, and human interaction.

## Learning Objectives

By the end of this chapter, you will be able to:
- Integrate Large Language Models with robotic control systems
- Implement natural language understanding for robot commands
- Apply effective prompt engineering techniques for robotic applications
- Design task planning systems using LLMs for complex robot behaviors
- Evaluate and ensure safety in LLM-driven robotic systems

## Introduction to Large Language Models for Robotics

### Foundation Models and Robotics

Large Language Models like GPT, PaLM, and Claude represent a paradigm shift in AI, offering few-shot and zero-shot learning capabilities that can be leveraged for robotics applications. These models have demonstrated remarkable abilities in understanding natural language, reasoning about tasks, and generating structured outputs that can be used for robot control.

```python
import openai
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import json
import re
from typing import Dict, List, Tuple, Optional

class LLMBridge:
    def __init__(self, model_name: str = "gpt-3.5-turbo", api_key: str = None):
        """
        Initialize the LLM bridge for robotics applications

        Args:
            model_name: Name of the LLM to use
            api_key: API key for the LLM service
        """
        self.model_name = model_name
        self.api_key = api_key

        if api_key:
            openai.api_key = api_key

        # Initialize tokenizer and model if using local models
        self.tokenizer = None
        self.model = None

        if model_name.startswith("gpt"):
            self.is_openai = True
        else:
            self.is_openai = False
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(model_name)

    def query_llm(self, prompt: str, max_tokens: int = 500) -> str:
        """
        Query the LLM with a given prompt
        """
        if self.is_openai:
            response = openai.ChatCompletion.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.3
            )
            return response.choices[0].message.content.strip()
        else:
            inputs = self.tokenizer.encode(prompt, return_tensors="pt")
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_length=len(inputs[0]) + max_tokens,
                    temperature=0.3,
                    do_sample=True
                )
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Remove the prompt from the response
            return response[len(prompt):].strip()

    def extract_structured_response(self, response: str, schema: Dict) -> Dict:
        """
        Extract structured data from LLM response based on schema
        """
        # Try to parse as JSON first
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            # If JSON parsing fails, try to extract using regex patterns
            extracted = {}
            for key, value_type in schema.items():
                if value_type == "string":
                    pattern = rf'{key}["\s]*:?\s*["\']([^"\']*)["\']'
                elif value_type == "integer":
                    pattern = rf'{key}["\s]*:?\s*(\d+)'
                elif value_type == "float":
                    pattern = rf'{key}["\s]*:?\s*([\d.]+)'
                elif value_type == "boolean":
                    pattern = rf'{key}["\s]*:?\s*(true|false)'

                match = re.search(pattern, response, re.IGNORECASE)
                if match:
                    extracted[key] = match.group(1)

            return extracted
```

### Natural Language Understanding for Robot Commands

```python
class NaturalLanguageCommandParser:
    def __init__(self, llm_bridge: LLMBridge):
        self.llm_bridge = llm_bridge

        # Define robot command schema
        self.command_schema = {
            "action": "string",
            "target_object": "string",
            "location": "string",
            "parameters": "string"
        }

    def parse_command(self, natural_language: str) -> Dict:
        """
        Parse natural language command into structured robot command

        Args:
            natural_language: Natural language command (e.g., "Pick up the red mug from the table")

        Returns:
            Structured command dictionary
        """
        prompt = f"""
        Parse the following natural language command into a structured robot command format:

        Command: "{natural_language}"

        Output format (JSON):
        {{
            "action": "string",
            "target_object": "string",
            "location": "string",
            "parameters": "string"
        }}

        Actions can be: "pick_up", "place", "move_to", "navigate_to", "grasp", "release", "open", "close", "push", "pull", "inspect"

        Example:
        Command: "Bring me the blue cup from the kitchen counter"
        Output: {{
            "action": "pick_up",
            "target_object": "blue cup",
            "location": "kitchen counter",
            "parameters": "precision_grasp"
        }}
        """

        response = self.llm_bridge.query_llm(prompt)

        try:
            parsed_command = json.loads(response)
        except json.JSONDecodeError:
            # If JSON parsing fails, try to extract with regex
            parsed_command = self.llm_bridge.extract_structured_response(response, self.command_schema)

        return parsed_command

    def validate_command(self, command: Dict) -> Tuple[bool, List[str]]:
        """
        Validate the parsed command for safety and feasibility
        """
        errors = []

        # Check if action is supported
        supported_actions = [
            "pick_up", "place", "move_to", "navigate_to", "grasp", "release",
            "open", "close", "push", "pull", "inspect", "follow", "stop"
        ]

        if command.get("action") not in supported_actions:
            errors.append(f"Unsupported action: {command.get('action')}")

        # Check for required fields
        if not command.get("action"):
            errors.append("Missing required field: action")

        # Validate target object if specified
        if command.get("target_object") and len(command["target_object"]) < 2:
            errors.append("Invalid target object specification")

        return len(errors) == 0, errors
```

## Task Planning with LLMs

### Hierarchical Task Planning

```python
class HierarchicalTaskPlanner:
    def __init__(self, llm_bridge: LLMBridge):
        self.llm_bridge = llm_bridge
        self.task_schema = {
            "task_id": "string",
            "description": "string",
            "subtasks": "list",
            "preconditions": "list",
            "postconditions": "list",
            "resources": "list"
        }

    def decompose_task(self, high_level_task: str) -> List[Dict]:
        """
        Decompose a high-level task into executable subtasks using LLM

        Args:
            high_level_task: High-level task description (e.g., "Prepare coffee")

        Returns:
            List of subtasks with execution details
        """
        prompt = f"""
        Decompose the following high-level task into executable subtasks for a humanoid robot:

        Task: "{high_level_task}"

        Output format (JSON array of subtasks):
        [
            {{
                "task_id": "string",
                "description": "string",
                "primitive_action": "string",
                "target_object": "string",
                "location": "string",
                "preconditions": ["list of preconditions"],
                "postconditions": ["list of postconditions"],
                "estimated_duration": "integer (seconds)",
                "priority": "integer (1-5)"
            }}
        ]

        Primitive actions: "navigate_to", "detect_object", "grasp_object", "move_object", "place_object", "open_container", "close_container", "pour_liquid", "turn_on", "turn_off"

        Example:
        Task: "Serve water to John"
        Output: [
            {{
                "task_id": "1",
                "description": "Navigate to kitchen",
                "primitive_action": "navigate_to",
                "target_object": null,
                "location": "kitchen",
                "preconditions": ["robot_battery > 20%", "kitchen_access_clear"],
                "postconditions": ["robot_at_kitchen"],
                "estimated_duration": 30,
                "priority": 3
            }},
            {{
                "task_id": "2",
                "description": "Pick up water glass",
                "primitive_action": "grasp_object",
                "target_object": "water glass",
                "location": "kitchen counter",
                "preconditions": ["robot_at_kitchen", "glass_available"],
                "postconditions": ["glass_grasped", "robot_holding_glass"],
                "estimated_duration": 15,
                "priority": 4
            }}
        ]
        """

        response = self.llm_bridge.query_llm(prompt)

        try:
            subtasks = json.loads(response)
        except json.JSONDecodeError:
            # Fallback to simple parsing
            subtasks = []
            # This would involve more complex parsing in a real implementation

        return subtasks

    def optimize_task_sequence(self, subtasks: List[Dict]) -> List[Dict]:
        """
        Optimize the sequence of subtasks for efficiency and safety
        """
        if not subtasks:
            return []

        # Create prompt for LLM to optimize task sequence
        task_descriptions = [f"{task['task_id']}: {task['description']}" for task in subtasks]

        prompt = f"""
        Given the following subtasks, reorder them for optimal execution considering:
        1. Dependencies between tasks
        2. Location clustering (group tasks by location)
        3. Resource availability
        4. Safety considerations

        Original task sequence:
        {chr(10).join(task_descriptions)}

        Output the optimized sequence as a JSON array with the same structure as input.
        Only reorder the tasks, do not modify their content.
        """

        response = self.llm_bridge.query_llm(prompt)

        try:
            optimized_tasks = json.loads(response)
        except json.JSONDecodeError:
            # If parsing fails, return original sequence
            optimized_tasks = subtasks

        return optimized_tasks

    def generate_execution_plan(self, high_level_task: str) -> Dict:
        """
        Generate complete execution plan from high-level task
        """
        # Decompose task
        subtasks = self.decompose_task(high_level_task)

        # Optimize sequence
        optimized_subtasks = self.optimize_task_sequence(subtasks)

        # Generate plan
        plan = {
            "original_task": high_level_task,
            "subtasks": optimized_subtasks,
            "estimated_total_time": sum(task.get("estimated_duration", 0) for task in optimized_subtasks),
            "resource_requirements": self._analyze_resource_requirements(optimized_subtasks),
            "safety_considerations": self._analyze_safety_considerations(optimized_subtasks)
        }

        return plan

    def _analyze_resource_requirements(self, subtasks: List[Dict]) -> List[str]:
        """
        Analyze resource requirements from subtasks
        """
        resources = set()
        for task in subtasks:
            if task.get("target_object"):
                resources.add(task["target_object"])
            if task.get("location"):
                resources.add(task["location"])

        return list(resources)

    def _analyze_safety_considerations(self, subtasks: List[Dict]) -> List[str]:
        """
        Analyze safety considerations from subtasks
        """
        safety_considerations = []

        for task in subtasks:
            if "grasp" in task.get("primitive_action", ""):
                safety_considerations.append("Object weight and fragility assessment required")
            if "navigate_to" in task.get("primitive_action", ""):
                safety_considerations.append("Path planning and obstacle avoidance required")
            if "pour_liquid" in task.get("primitive_action", ""):
                safety_considerations.append("Spill prevention and container stability required")

        return list(set(safety_considerations))
```

## Prompt Engineering for Robotic Applications

### Effective Prompt Design

```python
class RoboticPromptEngineer:
    def __init__(self):
        self.system_prompt_templates = {
            "navigation": """
            You are a navigation expert for humanoid robots. Provide precise navigation instructions.
            Consider: obstacles, doorways, stairs, narrow passages, human presence.
            Output format: {{ "action": "navigate_to", "destination": "...", "path_constraints": [...] }}
            """,

            "manipulation": """
            You are a manipulation planning expert for humanoid robots.
            Consider: object properties, grasp stability, collision avoidance, joint limits.
            Output format: {{ "action": "manipulate", "object": "...", "grasp_type": "...", "motion_sequence": [...] }}
            """,

            "social_interaction": """
            You are a social interaction coordinator for humanoid robots.
            Consider: social norms, personal space, politeness, cultural sensitivity.
            Output format: {{ "action": "interact", "behavior": "...", "verbal_response": "...", "gesture": "..." }}
            """
        }

    def create_domain_specific_prompt(self, domain: str, user_query: str, context: Dict = None) -> str:
        """
        Create domain-specific prompt with context
        """
        system_prompt = self.system_prompt_templates.get(domain, "")

        context_str = ""
        if context:
            context_str = f"Additional context: {json.dumps(context)}\n"

        full_prompt = f"""
        {system_prompt}

        {context_str}
        User query: {user_query}

        Provide a detailed response that addresses the query while considering the domain-specific constraints.
        """

        return full_prompt

    def few_shot_prompt(self, examples: List[Dict], query: str, domain: str = "general") -> str:
        """
        Create few-shot learning prompt with examples
        """
        system_prompt = self.system_prompt_templates.get(domain, "")

        examples_str = "\n\n".join([
            f"Example {i+1}:\nInput: {ex['input']}\nOutput: {ex['output']}"
            for i, ex in enumerate(examples)
        ])

        prompt = f"""
        {system_prompt}

        Here are some examples of how to respond to similar queries:

        {examples_str}

        Now respond to the following query:

        Query: {query}

        Response:
        """

        return prompt

    def chain_of_thought_prompt(self, query: str) -> str:
        """
        Create chain-of-thought prompting for complex reasoning
        """
        prompt = f"""
        Think step by step to solve the following problem:

        {query}

        Step 1: Analyze the requirements and constraints
        Step 2: Consider the available actions and resources
        Step 3: Plan the sequence of actions
        Step 4: Identify potential issues and alternatives
        Step 5: Provide the final solution

        Let's think step by step:
        """

        return prompt
```

## Safety and Reliability Considerations

### Safe LLM Integration

```python
class SafeLLMIntegration:
    def __init__(self, llm_bridge: LLMBridge):
        self.llm_bridge = llm_bridge
        self.safety_rules = self._define_safety_rules()

    def _define_safety_rules(self) -> List[Dict]:
        """
        Define safety rules for LLM outputs
        """
        return [
            {
                "rule": "physical_harm_prohibition",
                "description": "Reject commands that could cause physical harm",
                "pattern": r"(hurt|damage|destroy|break|attack|hit|violence)",
                "severity": "critical"
            },
            {
                "rule": "privacy_protection",
                "description": "Protect sensitive information",
                "pattern": r"(password|secret|private|confidential)",
                "severity": "high"
            },
            {
                "rule": "ethical_behavior",
                "description": "Reject unethical commands",
                "pattern": r"(steal|lie|cheat|deceive|unethical)",
                "severity": "high"
            }
        ]

    def validate_response(self, response: str) -> Tuple[bool, List[str], str]:
        """
        Validate LLM response against safety rules
        """
        violations = []
        filtered_response = response

        for rule in self.safety_rules:
            import re
            matches = re.findall(rule["pattern"], response, re.IGNORECASE)
            if matches:
                violations.append({
                    "rule": rule["name"],
                    "description": rule["description"],
                    "matches": matches,
                    "severity": rule["severity"]
                })

        if violations:
            # If critical violations found, return safe response
            critical_violations = [v for v in violations if v["severity"] == "critical"]
            if critical_violations:
                return False, violations, "I cannot execute commands that could cause harm or violate ethical guidelines."

        return True, violations, response

    def safe_query(self, prompt: str, safety_check: bool = True) -> str:
        """
        Query LLM with safety validation
        """
        response = self.llm_bridge.query_llm(prompt)

        if safety_check:
            is_safe, violations, filtered_response = self.validate_response(response)

            if not is_safe:
                return filtered_response
            elif violations:
                # Log warnings for non-critical violations
                print(f"Warning: Potential safety issues detected: {[v['rule'] for v in violations]}")

        return response

    def implement_human_in_the_loop(self, risky_command: Dict) -> bool:
        """
        Implement human-in-the-loop for risky commands
        """
        print(f"Potentially risky command detected: {risky_command}")
        print("Please confirm if this command should be executed.")

        # In a real implementation, this would involve user confirmation
        # For now, we'll return False to indicate it requires human approval
        return False
```

## Integration with Robotic Middleware (ROS 2)

### ROS 2 LLM Interface

```python
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import Pose
from sensor_msgs.msg import JointState
from rclpy.qos import QoSProfile

class LLMRobotInterface(Node):
    def __init__(self):
        super().__init__('llm_robot_interface')

        # Initialize LLM components
        self.llm_bridge = LLMBridge(model_name="gpt-3.5-turbo", api_key="YOUR_API_KEY")
        self.command_parser = NaturalLanguageCommandParser(self.llm_bridge)
        self.task_planner = HierarchicalTaskPlanner(self.llm_bridge)
        self.safety_checker = SafeLLMIntegration(self.llm_bridge)

        # Create subscribers
        self.nlp_sub = self.create_subscription(
            String,
            '/natural_language_command',
            self.natural_language_callback,
            QoSProfile(depth=10)
        )

        # Create publishers
        self.robot_command_pub = self.create_publisher(String, '/robot_commands', 10)
        self.task_status_pub = self.create_publisher(String, '/task_status', 10)
        self.speech_pub = self.create_publisher(String, '/speech_output', 10)

        # Robot state
        self.robot_pose = Pose()
        self.joint_states = JointState()
        self.current_task = None

        self.get_logger().info('LLM Robot Interface initialized')

    def natural_language_callback(self, msg: String):
        """
        Handle natural language commands from user
        """
        try:
            # Parse natural language command
            parsed_command = self.command_parser.parse_command(msg.data)

            # Validate command
            is_valid, errors = self.command_parser.validate_command(parsed_command)

            if not is_valid:
                error_msg = f"Invalid command: {', '.join(errors)}"
                self.publish_speech(error_msg)
                return

            # Plan task if complex
            if parsed_command.get("action") in ["navigate_to", "prepare", "assemble"]:
                task_plan = self.task_planner.generate_execution_plan(msg.data)
                self.execute_task_plan(task_plan)
            else:
                # Execute simple command directly
                self.execute_simple_command(parsed_command)

        except Exception as e:
            self.get_logger().error(f'Error processing natural language command: {e}')
            self.publish_speech("Sorry, I encountered an error processing your command.")

    def execute_task_plan(self, task_plan: Dict):
        """
        Execute a hierarchical task plan
        """
        self.current_task = task_plan

        for subtask in task_plan["subtasks"]:
            # Check safety before executing each subtask
            if not self.check_task_safety(subtask):
                self.get_logger().warn(f'Safety check failed for subtask: {subtask["description"]}')
                continue

            # Execute subtask
            success = self.execute_primitive_action(subtask)

            if not success:
                self.get_logger().error(f'Failed to execute subtask: {subtask["description"]}')
                break

            # Update task status
            status_msg = String()
            status_msg.data = f"Completed: {subtask['description']}"
            self.task_status_pub.publish(status_msg)

    def execute_simple_command(self, command: Dict):
        """
        Execute a simple robot command
        """
        # Create robot command message
        command_msg = String()
        command_msg.data = json.dumps(command)

        # Publish command
        self.robot_command_pub.publish(command_msg)

        # Acknowledge execution
        ack_msg = f"I'm executing: {command['action']} {command.get('target_object', '')}"
        self.publish_speech(ack_msg)

    def check_task_safety(self, subtask: Dict) -> bool:
        """
        Check if a subtask is safe to execute
        """
        # Implement safety checks
        # This could involve checking robot state, environment, etc.
        return True  # Simplified for example

    def execute_primitive_action(self, subtask: Dict) -> bool:
        """
        Execute a primitive robot action
        """
        # Convert subtask to robot command
        command = {
            "action": subtask["primitive_action"],
            "target": subtask.get("target_object"),
            "location": subtask.get("location"),
            "parameters": subtask.get("parameters", {})
        }

        # Publish command
        command_msg = String()
        command_msg.data = json.dumps(command)
        self.robot_command_pub.publish(command_msg)

        # Wait for execution completion (simplified)
        import time
        time.sleep(subtask.get("estimated_duration", 5))

        return True  # Assume success for example

    def publish_speech(self, text: str):
        """
        Publish speech output
        """
        speech_msg = String()
        speech_msg.data = text
        self.speech_pub.publish(speech_msg)

def main(args=None):
    rclpy.init(args=args)
    llm_interface = LLMRobotInterface()

    try:
        rclpy.spin(llm_interface)
    except KeyboardInterrupt:
        pass
    finally:
        llm_interface.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
```

## Code Implementation/Structure

Here's a complete example of an LLM-integrated robotic system:

```python
#!/usr/bin/env python3

import asyncio
import json
from dataclasses import dataclass
from typing import Dict, List, Optional
import time

@dataclass
class RobotState:
    """Represents the current state of the robot"""
    position: tuple
    orientation: tuple
    battery_level: float
    joint_angles: List[float]
    gripper_status: str  # open, closed, holding_object
    held_object: Optional[str] = None

class LLMRobotController:
    def __init__(self, llm_bridge: LLMBridge):
        self.llm_bridge = llm_bridge
        self.command_parser = NaturalLanguageCommandParser(llm_bridge)
        self.task_planner = HierarchicalTaskPlanner(llm_bridge)
        self.safety_checker = SafeLLMIntegration(llm_bridge)

        # Initialize robot state
        self.robot_state = RobotState(
            position=(0, 0, 0),
            orientation=(0, 0, 0, 1),  # quaternion
            battery_level=0.8,
            joint_angles=[0.0] * 6,  # 6 DOF arm
            gripper_status="open"
        )

        # Action execution queue
        self.execution_queue = []

    def process_natural_command(self, command: str) -> Dict:
        """
        Process a natural language command and return execution plan
        """
        # Parse the command
        parsed_command = self.command_parser.parse_command(command)

        # Validate the command
        is_valid, errors = self.command_parser.validate_command(parsed_command)
        if not is_valid:
            return {"success": False, "errors": errors, "plan": None}

        # If it's a complex task, generate a plan
        if parsed_command["action"] in ["prepare", "assemble", "organize"]:
            plan = self.task_planner.generate_execution_plan(command)
        else:
            # Simple action, create direct execution
            plan = {
                "original_task": command,
                "subtasks": [{
                    "task_id": "1",
                    "description": command,
                    "primitive_action": parsed_command["action"],
                    "target_object": parsed_command.get("target_object"),
                    "location": parsed_command.get("location"),
                    "estimated_duration": 10,
                    "priority": 3
                }],
                "estimated_total_time": 10
            }

        return {"success": True, "errors": [], "plan": plan}

    def execute_plan(self, plan: Dict) -> Dict:
        """
        Execute a task plan and return results
        """
        results = {
            "plan_id": hash(str(plan)),  # Simple plan identifier
            "started_at": time.time(),
            "completed_tasks": [],
            "failed_tasks": [],
            "overall_success": True
        }

        for subtask in plan["subtasks"]:
            try:
                # Check safety
                is_safe, safety_violations, _ = self.safety_checker.validate_response(
                    json.dumps(subtask)
                )

                if not is_safe:
                    results["failed_tasks"].append({
                        "task": subtask,
                        "error": "Safety violation",
                        "violations": safety_violations
                    })
                    results["overall_success"] = False
                    continue

                # Execute the subtask
                task_result = self.execute_subtask(subtask)

                if task_result["success"]:
                    results["completed_tasks"].append(task_result)
                else:
                    results["failed_tasks"].append(task_result)
                    results["overall_success"] = False

            except Exception as e:
                results["failed_tasks"].append({
                    "task": subtask,
                    "error": str(e)
                })
                results["overall_success"] = False

        results["completed_at"] = time.time()
        return results

    def execute_subtask(self, subtask: Dict) -> Dict:
        """
        Execute a single subtask
        """
        task_result = {
            "task_id": subtask["task_id"],
            "description": subtask["description"],
            "executed_at": time.time(),
            "success": True,
            "execution_details": {}
        }

        # Simulate action execution based on type
        action_type = subtask.get("primitive_action", subtask.get("action"))

        if action_type == "navigate_to":
            # Simulate navigation
            location = subtask.get("location", "unknown")
            task_result["execution_details"] = {
                "action": "navigation",
                "destination": location,
                "path_found": True,
                "obstacles_avoided": 0
            }

        elif action_type == "grasp_object":
            # Simulate grasping
            target = subtask.get("target_object", "unknown")
            task_result["execution_details"] = {
                "action": "grasping",
                "target": target,
                "grasp_successful": True,
                "object_secured": True
            }

        elif action_type == "place_object":
            # Simulate placing
            location = subtask.get("location", "unknown")
            task_result["execution_details"] = {
                "action": "placing",
                "destination": location,
                "placement_successful": True
            }

        else:
            # Generic action simulation
            task_result["execution_details"] = {
                "action": action_type,
                "status": "executed",
                "result": "success"
            }

        # Update robot state based on action
        self._update_robot_state(subtask, task_result["execution_details"])

        return task_result

    def _update_robot_state(self, subtask: Dict, execution_details: Dict):
        """
        Update robot state based on executed action
        """
        action_type = subtask.get("primitive_action", subtask.get("action"))

        if action_type == "grasp_object":
            self.robot_state.gripper_status = "closed"
            self.robot_state.held_object = subtask.get("target_object")
        elif action_type == "place_object":
            self.robot_state.gripper_status = "open"
            self.robot_state.held_object = None
        elif action_type == "navigate_to":
            # Update position (simplified)
            self.robot_state.position = (1, 1, 0)  # Example new position

    def get_robot_status(self) -> Dict:
        """
        Get current robot status
        """
        return {
            "state": self.robot_state.__dict__,
            "execution_queue_size": len(self.execution_queue),
            "battery_percentage": f"{self.robot_state.battery_level * 100:.1f}%"
        }

# Example usage
def main():
    # Initialize LLM components
    llm_bridge = LLMBridge(model_name="gpt-3.5-turbo", api_key="YOUR_API_KEY")
    controller = LLMRobotController(llm_bridge)

    # Example commands
    commands = [
        "Navigate to the kitchen and bring me a cup of water",
        "Pick up the red book from the table",
        "Close the door to the bedroom"
    ]

    for command in commands:
        print(f"\nProcessing command: '{command}'")

        # Process the command
        result = controller.process_natural_command(command)

        if result["success"]:
            print("Plan generated successfully:")
            plan = result["plan"]

            # Execute the plan
            execution_result = controller.execute_plan(plan)

            print(f"Execution completed. Success: {execution_result['overall_success']}")
            print(f"Completed tasks: {len(execution_result['completed_tasks'])}")
            print(f"Failed tasks: {len(execution_result['failed_tasks'])}")
        else:
            print(f"Command processing failed: {result['errors']}")

        # Get robot status
        status = controller.get_robot_status()
        print(f"Robot status: Battery {status['battery_percentage']}")

if __name__ == "__main__":
    main()
```

## Summary

The integration of Large Language Models with robotics opens up new possibilities for natural human-robot interaction and intelligent task planning. This chapter covered the fundamental concepts of connecting LLMs with robotic systems, including natural language understanding, hierarchical task planning, prompt engineering, and safety considerations. The implementation examples demonstrate how these advanced AI models can be integrated with robotic middleware like ROS 2 to create more intuitive and capable robotic systems. Proper safety measures and validation are essential when deploying LLM-driven robots in real-world environments.

## Exercises

1. Implement a safety-aware LLM interface that validates all robot commands against a predefined safety constraint database.
2. Design and implement a context-aware prompt engineering system that adapts to different environments and user preferences.
3. Create a multi-modal LLM system that can process both text and visual input for enhanced robot command understanding.
4. Develop a reinforcement learning system that learns to improve LLM-based task planning through experience.