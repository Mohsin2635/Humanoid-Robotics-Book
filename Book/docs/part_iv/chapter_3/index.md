# Chapter 3: Human-Robot Interaction and Social Robotics

## Overview

Human-Robot Interaction (HRI) and social robotics are critical for humanoid robots operating in human environments. This chapter explores the principles of social robotics, including non-verbal communication, social cues, and collaborative interaction patterns. We'll examine how humanoid robots can engage in natural social interactions and work alongside humans effectively.

## Learning Objectives

By the end of this chapter, you will be able to:
- Design social interaction protocols for humanoid robots
- Implement non-verbal communication systems (gestures, facial expressions)
- Create collaborative interaction frameworks for human-robot teams
- Understand and implement social robotics principles
- Evaluate human-robot interaction quality and effectiveness

## Social Robotics Fundamentals

### Theories of Social Robotics

Social robotics draws from multiple disciplines including psychology, sociology, and human-computer interaction. The field aims to create robots that can interact with humans in a socially acceptable and effective manner.

```python
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import math

class SocialInteractionType(Enum):
    COLLABORATIVE = "collaborative"
    ASSISTIVE = "assistive"
    COMANION = "companion"
    INSTRUCTIVE = "instructional"

@dataclass
class SocialSignal:
    """Represents a social signal from human or robot"""
    signal_type: str  # 'gaze', 'gesture', 'posture', 'voice', 'proximity'
    intensity: float  # 0.0 to 1.0
    duration: float   # seconds
    timestamp: float
    confidence: float # 0.0 to 1.0

@dataclass
class InteractionContext:
    """Context information for social interaction"""
    proximity: float  # Distance between human and robot
    gaze_direction: Tuple[float, float, float]  # 3D gaze vector
    engagement_level: float  # 0.0 to 1.0
    cultural_background: str
    personality_traits: Dict[str, float]  # Big Five personality traits
    social_norms: Dict[str, bool]  # Context-appropriate behaviors

class SocialCueDetector:
    def __init__(self):
        # Models for detecting different social cues
        self.gaze_detector = self._build_gaze_detector()
        self.gesture_detector = self._build_gesture_detector()
        self.emotion_detector = self._build_emotion_detector()
        self.posture_analyzer = self._build_posture_analyzer()

    def _build_gaze_detector(self):
        """Build gaze detection model"""
        return nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(64 * 16, 128),
            nn.ReLU(),
            nn.Linear(128, 2)  # x, y gaze direction
        )

    def _build_gesture_detector(self):
        """Build gesture recognition model"""
        return nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(128 * 4, 256),
            nn.ReLU(),
            nn.Linear(256, 10)  # 10 common gestures
        )

    def _build_emotion_detector(self):
        """Build emotion recognition model"""
        return nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(64 * 16, 128),
            nn.ReLU(),
            nn.Linear(128, 7)  # 7 basic emotions
        )

    def _build_posture_analyzer(self):
        """Build posture analysis model"""
        return nn.Sequential(
            nn.Linear(34, 128),  # 17 body joints * 2 (x, y coordinates)
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 5)  # Posture categories
        )

    def detect_social_signals(self, visual_input: np.ndarray,
                            audio_input: Optional[np.ndarray] = None) -> List[SocialSignal]:
        """
        Detect social signals from multi-modal input
        """
        social_signals = []

        # Detect gaze
        gaze_direction = self._detect_gaze(visual_input)
        if gaze_direction:
            social_signals.append(SocialSignal(
                signal_type='gaze',
                intensity=self._calculate_gaze_intensity(gaze_direction),
                duration=0.5,
                timestamp=time.time(),
                confidence=0.8
            ))

        # Detect gestures
        gestures = self._detect_gestures(visual_input)
        for gesture in gestures:
            social_signals.append(SocialSignal(
                signal_type='gesture',
                intensity=gesture['intensity'],
                duration=gesture['duration'],
                timestamp=time.time(),
                confidence=gesture['confidence']
            ))

        # Detect emotions
        emotions = self._detect_emotions(visual_input)
        for emotion in emotions:
            social_signals.append(SocialSignal(
                signal_type='emotion',
                intensity=emotion['intensity'],
                duration=emotion['duration'],
                timestamp=time.time(),
                confidence=emotion['confidence']
            ))

        # Detect postures
        postures = self._analyze_posture(visual_input)
        for posture in postures:
            social_signals.append(SocialSignal(
                signal_type='posture',
                intensity=posture['intensity'],
                duration=posture['duration'],
                timestamp=time.time(),
                confidence=posture['confidence']
            ))

        return social_signals

    def _detect_gaze(self, image: np.ndarray) -> Optional[Tuple[float, float]]:
        """Detect gaze direction from face image"""
        # In practice, this would use a specialized gaze estimation model
        # For this example, we'll simulate gaze detection
        face_region = self._extract_face_region(image)
        if face_region is not None:
            # Simplified gaze estimation
            gaze_x = np.random.uniform(-1, 1)  # Normalized gaze direction
            gaze_y = np.random.uniform(-1, 1)
            return (gaze_x, gaze_y)

        return None

    def _extract_face_region(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Extract face region from image"""
        # This would use face detection in practice
        # For now, returning a placeholder
        return image[100:200, 100:200] if image.shape[0] > 200 and image.shape[1] > 200 else None

    def _detect_gestures(self, image: np.ndarray) -> List[Dict]:
        """Detect gestures from body pose"""
        # This would use pose estimation and gesture recognition
        # For now, returning placeholder gestures
        return [
            {'gesture': 'wave', 'intensity': 0.8, 'duration': 2.0, 'confidence': 0.9},
            {'gesture': 'point', 'intensity': 0.6, 'duration': 1.0, 'confidence': 0.7}
        ]

    def _detect_emotions(self, image: np.ndarray) -> List[Dict]:
        """Detect emotions from facial expressions"""
        # This would use facial expression recognition
        # For now, returning placeholder emotions
        return [
            {'emotion': 'happy', 'intensity': 0.7, 'duration': 3.0, 'confidence': 0.85},
            {'emotion': 'attentive', 'intensity': 0.9, 'duration': 5.0, 'confidence': 0.92}
        ]

    def _analyze_posture(self, image: np.ndarray) -> List[Dict]:
        """Analyze body posture"""
        # This would use full body pose estimation
        # For now, returning placeholder postures
        return [
            {'posture': 'attentive', 'intensity': 0.8, 'duration': 10.0, 'confidence': 0.88}
        ]

class SocialBehaviorGenerator:
    def __init__(self):
        # Behavior models for different social contexts
        self.greeting_model = self._build_greeting_model()
        self.conversation_model = self._build_conversation_model()
        self.collaboration_model = self._build_collaboration_model()
        self.emotional_response_model = self._build_emotional_response_model()

    def _build_greeting_model(self):
        """Build greeting behavior model"""
        return nn.Sequential(
            nn.Linear(10, 64),  # Input: social context features
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 5)  # 5 greeting types: wave, nod, smile, bow, handshake
        )

    def _build_conversation_model(self):
        """Build conversation behavior model"""
        return nn.Sequential(
            nn.Linear(20, 128),  # Input: conversation context + previous utterances
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 8)  # 8 conversation behaviors: listen, speak, nod, gesture, ...
        )

    def _build_collaboration_model(self):
        """Build collaboration behavior model"""
        return nn.Sequential(
            nn.Linear(15, 96),  # Input: task context + human state
            nn.ReLU(),
            nn.Linear(96, 48),
            nn.ReLU(),
            nn.Linear(48, 6)  # 6 collaboration behaviors: assist, wait, lead, follow, ...
        )

    def _build_emotional_response_model(self):
        """Build emotional response model"""
        return nn.Sequential(
            nn.Linear(12, 80),  # Input: detected emotions + context
            nn.ReLU(),
            nn.Linear(80, 40),
            nn.ReLU(),
            nn.Linear(40, 10)  # 10 emotional responses: empathize, comfort, celebrate, ...
        )

    def generate_social_response(self, interaction_context: InteractionContext,
                               detected_signals: List[SocialSignal]) -> Dict:
        """
        Generate appropriate social response based on context and detected signals
        """
        # Encode interaction context
        context_features = self._encode_context(interaction_context)

        # Encode detected signals
        signal_features = self._encode_signals(detected_signals)

        # Combine features
        combined_features = torch.cat([context_features, signal_features], dim=-1)

        # Generate different types of responses
        greeting_probs = torch.softmax(self.greeting_model(combined_features), dim=-1)
        conversation_probs = torch.softmax(self.conversation_model(combined_features), dim=-1)
        collaboration_probs = torch.softmax(self.collaboration_model(combined_features), dim=-1)
        emotional_probs = torch.softmax(self.emotional_response_model(combined_features), dim=-1)

        # Select most probable behaviors
        responses = {
            'greeting': self._select_behavior('greeting', greeting_probs),
            'conversation': self._select_behavior('conversation', conversation_probs),
            'collaboration': self._select_behavior('collaboration', collaboration_probs),
            'emotional': self._select_behavior('emotional', emotional_probs)
        }

        return responses

    def _encode_context(self, context: InteractionContext) -> torch.Tensor:
        """Encode interaction context as features"""
        features = []

        # Proximity
        features.append(min(context.proximity / 2.0, 1.0))  # Normalize to 0-1

        # Gaze direction (flattened)
        features.extend(list(context.gaze_direction))

        # Engagement level
        features.append(context.engagement_level)

        # Personality traits (Big Five)
        for trait in ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']:
            features.append(context.personality_traits.get(trait, 0.5))

        # Social norms (simplified)
        for norm in ['personal_space', 'eye_contact', 'physical_touch', 'vocal_volume']:
            features.append(1.0 if context.social_norms.get(norm, True) else 0.0)

        return torch.tensor(features, dtype=torch.float32).unsqueeze(0)

    def _encode_signals(self, signals: List[SocialSignal]) -> torch.Tensor:
        """Encode social signals as features"""
        if not signals:
            return torch.zeros(20)  # Placeholder for 20 signal features

        # Aggregate signal features
        signal_types = ['gaze', 'gesture', 'emotion', 'posture', 'voice', 'proximity']
        aggregated_features = []

        for sig_type in signal_types:
            type_signals = [s for s in signals if s.signal_type == sig_type]
            if type_signals:
                avg_intensity = np.mean([s.intensity for s in type_signals])
                avg_confidence = np.mean([s.confidence for s in type_signals])
                count = len(type_signals)
            else:
                avg_intensity = 0.0
                avg_confidence = 0.0
                count = 0

            aggregated_features.extend([avg_intensity, avg_confidence, min(count, 5.0) / 5.0])

        # Pad to fixed size if needed
        while len(aggregated_features) < 20:
            aggregated_features.append(0.0)

        return torch.tensor(aggregated_features[:20], dtype=torch.float32).unsqueeze(0)

    def _select_behavior(self, behavior_type: str, probabilities: torch.Tensor) -> Dict:
        """Select behavior based on probabilities"""
        behavior_names = {
            'greeting': ['wave', 'nod', 'smile', 'bow', 'handshake'],
            'conversation': ['listen', 'speak', 'nod', 'gesture', 'maintain_eye_contact',
                           'lean_forward', 'adjust_posture', 'smile'],
            'collaboration': ['assist', 'wait', 'lead', 'follow', 'coordinate', 'support'],
            'emotional': ['empathize', 'comfort', 'celebrate', 'encourage', 'acknowledge',
                         'validate', 'soothe', 'engage', 'attend', 'respond']
        }

        behavior_idx = torch.argmax(probabilities, dim=-1).item()
        behavior_name = behavior_names[behavior_type][behavior_idx] if behavior_idx < len(behavior_names[behavior_type]) else 'idle'

        return {
            'behavior': behavior_name,
            'confidence': probabilities[0, behavior_idx].item(),
            'intensity': min(probabilities[0, behavior_idx].item() * 2.0, 1.0)
        }
```

### Non-Verbal Communication Systems

```python
class NonVerbalCommunicationSystem:
    def __init__(self):
        self.gesture_library = GestureLibrary()
        self.facial_expression_controller = FacialExpressionController()
        self.body_language_generator = BodyLanguageGenerator()
        self.gaze_controller = GazeController()

    def generate_nonverbal_response(self, social_context: InteractionContext,
                                  intention: str) -> Dict:
        """
        Generate appropriate non-verbal response based on social context and intention
        """
        response = {}

        # Generate facial expression
        if intention in ['greeting', 'acknowledgment', 'agreement']:
            response['facial_expression'] = self.facial_expression_controller.generate_smile()
        elif intention in ['confusion', 'uncertainty']:
            response['facial_expression'] = self.facial_expression_controller.generate_puzzled()
        elif intention in ['attention', 'focus']:
            response['facial_expression'] = self.facial_expression_controller.generate_attentive()
        else:
            response['facial_expression'] = self.facial_expression_controller.generate_neutral()

        # Generate gesture
        gesture = self.gesture_library.select_gesture(
            intention, social_context.proximity, social_context.engagement_level
        )
        response['gesture'] = gesture

        # Generate body language
        body_posture = self.body_language_generator.generate_posture(
            intention, social_context.engagement_level
        )
        response['body_posture'] = body_posture

        # Generate gaze behavior
        gaze_behavior = self.gaze_controller.generate_gaze_pattern(
            social_context.gaze_direction, social_context.engagement_level
        )
        response['gaze'] = gaze_behavior

        return response

class GestureLibrary:
    def __init__(self):
        # Define gesture patterns
        self.gestures = {
            'greeting': {
                'wave': {
                    'joint_sequence': [
                        {'arm_r_shoulder_pitch': 0.5, 'arm_r_elbow': 1.5, 'arm_r_wrist': 0.3},
                        {'arm_r_shoulder_pitch': 0.7, 'arm_r_elbow': 1.2, 'arm_r_wrist': 0.5},
                        {'arm_r_shoulder_pitch': 0.5, 'arm_r_elbow': 1.5, 'arm_r_wrist': 0.3}
                    ],
                    'duration': 2.0,
                    'intensity': 0.8,
                    'proximity_range': [0.5, 3.0]
                },
                'nod': {
                    'joint_sequence': [
                        {'neck_pitch': -0.2},
                        {'neck_pitch': 0.0},
                        {'neck_pitch': -0.2},
                        {'neck_pitch': 0.0}
                    ],
                    'duration': 1.0,
                    'intensity': 0.6,
                    'proximity_range': [0.5, 2.0]
                }
            },
            'acknowledgment': {
                'thumbs_up': {
                    'joint_sequence': [
                        {'arm_r_shoulder_pitch': 0.8, 'arm_r_elbow': 1.5, 'arm_r_wrist': -0.5, 'arm_r_thumb': 1.0}
                    ],
                    'duration': 1.5,
                    'intensity': 0.7,
                    'proximity_range': [0.5, 2.5]
                },
                'head_nod': {
                    'joint_sequence': [
                        {'neck_pitch': -0.3},
                        {'neck_pitch': 0.0}
                    ],
                    'duration': 0.8,
                    'intensity': 0.6,
                    'proximity_range': [0.5, 3.0]
                }
            },
            'attention': {
                'pointing': {
                    'joint_sequence': [
                        {'arm_r_shoulder_pitch': 0.5, 'arm_r_shoulder_roll': 0.2, 'arm_r_elbow': 1.0, 'arm_r_wrist': 0.0}
                    ],
                    'duration': 1.0,
                    'intensity': 0.7,
                    'proximity_range': [1.0, 3.0]
                },
                'lean_forward': {
                    'joint_sequence': [
                        {'torso_pitch': 0.1, 'hip_pitch': -0.1}
                    ],
                    'duration': 0.5,
                    'intensity': 0.5,
                    'proximity_range': [0.5, 2.0]
                }
            }
        }

    def select_gesture(self, intention: str, proximity: float, engagement: float) -> Optional[Dict]:
        """Select appropriate gesture based on intention and context"""
        if intention not in self.gestures:
            return None

        available_gestures = self.gestures[intention]

        # Filter gestures based on proximity
        suitable_gestures = []
        for name, gesture_data in available_gestures.items():
            min_dist, max_dist = gesture_data['proximity_range']
            if min_dist <= proximity <= max_dist:
                # Adjust intensity based on engagement
                adjusted_intensity = gesture_data['intensity'] * (0.5 + 0.5 * engagement)
                suitable_gestures.append((name, gesture_data, adjusted_intensity))

        if not suitable_gestures:
            return None

        # Select gesture with highest adjusted intensity
        selected_name, selected_data, intensity = max(suitable_gestures, key=lambda x: x[2])

        return {
            'name': selected_name,
            'sequence': selected_data['joint_sequence'],
            'duration': selected_data['duration'],
            'intensity': intensity
        }

    def execute_gesture(self, gesture_name: str, robot_controller) -> bool:
        """
        Execute a gesture using robot controller
        """
        if gesture_name not in self.all_gestures:
            return False

        gesture_data = self.all_gestures[gesture_name]

        # Execute joint sequence
        for joint_state in gesture_data['joint_sequence']:
            # Send joint commands to robot
            for joint_name, angle in joint_state.items():
                robot_controller.set_joint_position(joint_name, angle)

            # Wait for execution
            time.sleep(0.1)  # Adjust timing based on gesture

        return True

class FacialExpressionController:
    def __init__(self):
        self.expression_params = {
            'neutral': {'eyebrows': 0.0, 'eyes': 0.0, 'mouth': 0.0, 'jaw': 0.0},
            'happy': {'eyebrows': 0.1, 'eyes': 0.3, 'mouth': 0.8, 'jaw': 0.2},
            'sad': {'eyebrows': -0.2, 'eyes': -0.3, 'mouth': -0.5, 'jaw': 0.0},
            'surprised': {'eyebrows': 0.8, 'eyes': 0.7, 'mouth': 0.4, 'jaw': 0.3},
            'angry': {'eyebrows': -0.6, 'eyes': -0.2, 'mouth': -0.3, 'jaw': 0.1},
            'attentive': {'eyebrows': 0.3, 'eyes': 0.5, 'mouth': 0.1, 'jaw': 0.0},
            'puzzled': {'eyebrows': 0.4, 'eyes': 0.2, 'mouth': 0.0, 'jaw': 0.0}
        }

    def generate_expression(self, expression_type: str) -> Dict:
        """Generate facial expression parameters"""
        if expression_type not in self.expression_params:
            expression_type = 'neutral'

        return self.expression_params[expression_type]

    def generate_smile(self) -> Dict:
        """Generate happy/smile expression"""
        return self.generate_expression('happy')

    def generate_puzzled(self) -> Dict:
        """Generate confused/puzzled expression"""
        return self.generate_expression('puzzled')

    def generate_attentive(self) -> Dict:
        """Generate attentive expression"""
        return self.generate_expression('attentive')

    def generate_neutral(self) -> Dict:
        """Generate neutral expression"""
        return self.generate_expression('neutral')

class BodyLanguageGenerator:
    def __init__(self):
        self.posture_library = {
            'open': {
                'arms': 'relaxed',
                'shoulders': 'relaxed',
                'chest': 'open',
                'legs': 'stable',
                'head': 'upright'
            },
            'closed': {
                'arms': 'folded',
                'shoulders': 'tense',
                'chest': 'closed',
                'legs': 'tense',
                'head': 'down'
            },
            'attentive': {
                'arms': 'ready',
                'shoulders': 'relaxed',
                'chest': 'open',
                'legs': 'stable',
                'head': 'tilted_slightly'
            },
            'defensive': {
                'arms': 'protective',
                'shoulders': 'raised',
                'chest': 'protected',
                'legs': 'prepared',
                'head': 'cautious'
            }
        }

    def generate_posture(self, intention: str, engagement_level: float) -> Dict:
        """Generate appropriate body posture based on intention and engagement"""
        if intention in ['greeting', 'acknowledgment']:
            posture_type = 'open' if engagement_level > 0.5 else 'attentive'
        elif intention in ['attention', 'focus']:
            posture_type = 'attentive'
        elif intention in ['uncertainty', 'caution']:
            posture_type = 'defensive' if engagement_level < 0.3 else 'attentive'
        else:
            posture_type = 'neutral'

        return {
            'type': posture_type,
            'parameters': self.posture_library[posture_type],
            'intensity': min(engagement_level * 1.5, 1.0)
        }

class GazeController:
    def __init__(self):
        self.gaze_patterns = {
            'social': {
                'duration': 1.5,  # seconds to look at person
                'offset': 0.1,    # slight offset from eyes
                'frequency': 0.3  # gazes per second
            },
            'attentive': {
                'duration': 2.0,
                'offset': 0.05,
                'frequency': 0.2
            },
            'respectful': {
                'duration': 1.0,
                'offset': 0.2,
                'frequency': 0.4
            },
            'avoidant': {
                'duration': 0.5,
                'offset': 0.3,
                'frequency': 0.6
            }
        }

    def generate_gaze_pattern(self, target_direction: Tuple[float, float, float],
                            engagement_level: float) -> Dict:
        """Generate appropriate gaze pattern"""
        if engagement_level > 0.7:
            pattern_type = 'attentive'
        elif engagement_level > 0.4:
            pattern_type = 'social'
        elif engagement_level > 0.2:
            pattern_type = 'respectful'
        else:
            pattern_type = 'avoidant'

        pattern = self.gaze_patterns[pattern_type].copy()
        pattern['target_direction'] = target_direction

        # Adjust based on engagement
        pattern['intensity'] = engagement_level

        return pattern

    def execute_gaze(self, gaze_pattern: Dict, robot_controller) -> bool:
        """Execute gaze pattern using robot controller"""
        target_dir = gaze_pattern['target_direction']

        # Calculate neck joint angles to look at target
        pitch = math.atan2(target_dir[2], math.sqrt(target_dir[0]**2 + target_dir[1]**2))
        yaw = math.atan2(target_dir[1], target_dir[0])

        # Apply slight offset for natural look
        offset = gaze_pattern.get('offset', 0.0)
        pitch += np.random.uniform(-offset, offset)
        yaw += np.random.uniform(-offset, offset)

        # Set neck joints
        robot_controller.set_joint_position('neck_pitch', pitch)
        robot_controller.set_joint_position('neck_yaw', yaw)

        return True
```

## Social Interaction Protocols

### Turn-Taking and Conversation Management

```python
class ConversationManager:
    def __init__(self):
        self.turn_state = 'idle'  # idle, listening, speaking, waiting
        self.speaking_duration = 0.0
        self.listening_timeout = 5.0  # seconds to wait for response
        self.listening_start_time = 0.0

        # Speech detection
        self.speech_detector = self._build_speech_detector()
        self.silence_threshold = 0.02
        self.speech_threshold = 0.3

    def _build_speech_detector(self):
        """Build simple speech detection model"""
        return nn.Sequential(
            nn.Linear(128, 64),  # Audio features
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2)  # 0: silence, 1: speech
        )

    def process_audio_input(self, audio_data: np.ndarray) -> Dict:
        """
        Process audio input to detect speech and manage turn-taking
        """
        # Detect speech in audio
        speech_prob = torch.softmax(
            self.speech_detector(torch.from_numpy(audio_data).float()),
            dim=-1
        )[0, 1].item()  # Probability of speech

        current_time = time.time()

        if speech_prob > self.speech_threshold:
            # Human is speaking
            if self.turn_state == 'listening':
                # Reset timeout since human is still speaking
                self.listening_start_time = current_time
            elif self.turn_state == 'idle':
                # Transition to listening state
                self.turn_state = 'listening'
                self.listening_start_time = current_time
                return {'event': 'human_started_speaking'}

        elif speech_prob < self.silence_threshold:
            # Silence detected
            if self.turn_state == 'listening':
                # Check if timeout has occurred
                if current_time - self.listening_start_time > self.listening_timeout:
                    self.turn_state = 'waiting'
                    return {'event': 'human_finished_speaking', 'silence_duration': current_time - self.listening_start_time}

        return {'event': 'continue'}

    def generate_response(self, human_utterance: str, context: Dict) -> str:
        """
        Generate appropriate verbal response
        """
        # This would integrate with a language model in practice
        # For now, we'll use simple pattern matching

        human_lower = human_utterance.lower()

        if any(greeting in human_lower for greeting in ['hello', 'hi', 'hey']):
            return "Hello! How can I help you today?"
        elif any(request in human_lower for request in ['please', 'can you', 'could you']):
            return "I'd be happy to help with that."
        elif any(question_word in human_lower for question_word in ['how', 'what', 'where', 'when', 'why']):
            return "That's an interesting question. Let me think about that."
        elif any(positive in human_lower for positive in ['thank', 'thanks', 'great', 'good']):
            return "You're welcome! I'm glad I could help."
        else:
            return "I understand. What else can I do for you?"

    def manage_turn(self, audio_input: np.ndarray, current_context: Dict) -> Dict:
        """
        Manage turn-taking in conversation
        """
        audio_analysis = self.process_audio_input(audio_input)

        if audio_analysis['event'] == 'human_started_speaking':
            return {
                'action': 'listen',
                'response': None,
                'next_state': 'listening'
            }
        elif audio_analysis['event'] == 'human_finished_speaking':
            # Generate response
            response = self.generate_response(
                current_context.get('recent_utterance', ''),
                current_context
            )

            return {
                'action': 'speak',
                'response': response,
                'next_state': 'speaking'
            }
        else:
            return {
                'action': 'wait',
                'response': None,
                'next_state': self.turn_state
            }

class SocialNormsManager:
    def __init__(self):
        # Cultural and contextual social norms
        self.norms_database = {
            'personal_space': {
                'intimate': {'distance': 0.5, 'cultures': ['default']},
                'personal': {'distance': 1.0, 'cultures': ['default']},
                'social': {'distance': 2.0, 'cultures': ['default']},
                'public': {'distance': 4.0, 'cultures': ['default']}
            },
            'eye_contact': {
                'direct': {'duration': 3.0, 'contexts': ['formal', 'attention']},
                'glancing': {'duration': 0.5, 'contexts': ['casual', 'respectful']},
                'avoidant': {'duration': 0.1, 'contexts': ['submissive', 'respectful']}
            },
            'physical_contact': {
                'handshake': {'contexts': ['greeting', 'business'], 'cultures': ['western']},
                'bow': {'contexts': ['greeting', 'respect'], 'cultures': ['east_asian']},
                'wave': {'contexts': ['greeting', 'farewell'], 'cultures': ['universal']}
            }
        }

    def get_appropriate_behavior(self, context: Dict) -> Dict:
        """
        Get culturally and contextually appropriate social behaviors
        """
        cultural_background = context.get('cultural_background', 'default')
        social_context = context.get('social_context', 'casual')
        proximity = context.get('proximity', 1.0)

        appropriate_behaviors = {
            'personal_space': self._determine_personal_space(cultural_background, social_context),
            'eye_contact': self._determine_eye_contact(cultural_background, social_context),
            'physical_contact': self._determine_physical_contact(cultural_background, social_context),
            'greeting_style': self._determine_greeting_style(cultural_background, social_context)
        }

        return appropriate_behaviors

    def _determine_personal_space(self, culture: str, context: str) -> float:
        """Determine appropriate personal space distance"""
        if context == 'intimate':
            return self.norms_database['personal_space']['intimate']['distance']
        elif context == 'personal':
            return self.norms_database['personal_space']['personal']['distance']
        elif context == 'social':
            return self.norms_database['personal_space']['social']['distance']
        else:
            return self.norms_database['personal_space']['public']['distance']

    def _determine_eye_contact(self, culture: str, context: str) -> Dict:
        """Determine appropriate eye contact behavior"""
        if context in ['formal', 'attention']:
            return self.norms_database['eye_contact']['direct']
        elif context in ['casual', 'friendly']:
            return self.norms_database['eye_contact']['glancing']
        else:
            return self.norms_database['eye_contact']['avoidant']

    def _determine_physical_contact(self, culture: str, context: str) -> str:
        """Determine appropriate physical contact"""
        if context == 'greeting':
            if culture in self.norms_database['physical_contact']['bow']['cultures']:
                return 'bow'
            else:
                return 'handshake'
        elif context == 'celebration':
            return 'high_five'
        else:
            return 'none'

    def _determine_greeting_style(self, culture: str, context: str) -> str:
        """Determine appropriate greeting style"""
        if culture in ['japanese', 'korean', 'chinese']:
            return 'bow'
        elif context == 'formal':
            return 'handshake'
        else:
            return 'wave'

class CollaborativeTaskManager:
    def __init__(self):
        self.task_decomposition_engine = TaskDecompositionEngine()
        self.role_assignment_system = RoleAssignmentSystem()
        self.coordination_protocol = CoordinationProtocol()

    def initiate_collaboration(self, task_description: str, human_capabilities: Dict,
                             robot_capabilities: Dict) -> Dict:
        """
        Initiate collaborative task with human
        """
        # Decompose task into subtasks
        subtasks = self.task_decomposition_engine.decompose(task, human_capabilities, robot_capabilities)

        # Assign roles based on capabilities
        role_assignment = self.role_assignment_system.assign_roles(
            subtasks, human_capabilities, robot_capabilities
        )

        # Generate coordination protocol
        coordination_plan = self.coordination_protocol.generate_protocol(
            role_assignment, task_description
        )

        return {
            'subtasks': subtasks,
            'role_assignment': role_assignment,
            'coordination_plan': coordination_plan,
            'collaboration_ready': True
        }

    def monitor_collaboration(self, human_status: Dict, robot_status: Dict,
                            task_progress: Dict) -> Dict:
        """
        Monitor ongoing collaboration and adapt as needed
        """
        # Check for coordination issues
        coordination_issues = self.coordination_protocol.check_issues(
            human_status, robot_status, task_progress
        )

        # Generate adaptive responses
        adaptive_responses = []
        for issue in coordination_issues:
            response = self.coordination_protocol.generate_response(issue)
            adaptive_responses.append(response)

        # Check if role reassignment is needed
        if self.role_assignment_system.needs_reassignment(task_progress, human_status, robot_status):
            new_role_assignment = self.role_assignment_system.reassign_roles(
                task_progress, human_status, robot_status
            )
            adaptive_responses.append({
                'type': 'role_reassignment',
                'new_assignment': new_role_assignment
            })

        return {
            'issues_identified': coordination_issues,
            'adaptive_responses': adaptive_responses,
            'collaboration_continuing': True
        }

class TaskDecompositionEngine:
    def __init__(self):
        self.decomposition_models = {
            'assembly': self._decompose_assembly_task,
            'transportation': self._decompose_transportation_task,
            'inspection': self._decompose_inspection_task,
            'cleaning': self._decompose_cleaning_task
        }

    def decompose_task(self, task_description: str, human_caps: Dict, robot_caps: Dict) -> List[Dict]:
        """
        Decompose task based on capabilities
        """
        # Determine task type
        task_type = self._classify_task(task_description)

        if task_type in self.decomposition_models:
            return self.decomposition_models[task_type](task_description, human_caps, robot_caps)
        else:
            # Default decomposition
            return self._decompose_general_task(task_description, human_caps, robot_caps)

    def _classify_task(self, description: str) -> str:
        """Classify task type from description"""
        description_lower = description.lower()

        if any(keyword in description_lower for keyword in ['assemble', 'build', 'construct']):
            return 'assembly'
        elif any(keyword in description_lower for keyword in ['carry', 'move', 'transport', 'fetch']):
            return 'transportation'
        elif any(keyword in description_lower for keyword in ['inspect', 'check', 'examine', 'look']):
            return 'inspection'
        elif any(keyword in description_lower for keyword in ['clean', 'wipe', 'dust', 'tidy']):
            return 'cleaning'
        else:
            return 'general'

    def _decompose_assembly_task(self, description: str, human_caps: Dict, robot_caps: Dict) -> List[Dict]:
        """Decompose assembly task"""
        # Example: "Assemble the bookshelf"
        return [
            {
                'subtask_id': '1',
                'description': 'Retrieve all parts and tools',
                'estimated_time': 300,  # 5 minutes
                'required_skills': ['manipulation', 'navigation'],
                'suited_agent': 'robot' if robot_caps.get('navigation', 0) > human_caps.get('navigation', 0) else 'human',
                'dependencies': []
            },
            {
                'subtask_id': '2',
                'description': 'Sort and organize parts',
                'estimated_time': 180,  # 3 minutes
                'required_skills': ['perception', 'organization'],
                'suited_agent': 'robot' if robot_caps.get('perception', 0) > human_caps.get('perception', 0) else 'human',
                'dependencies': ['1']
            },
            {
                'subtask_id': '3',
                'description': 'Begin assembly following instructions',
                'estimated_time': 1200,  # 20 minutes
                'required_skills': ['manipulation', 'following_instructions'],
                'suited_agent': 'hybrid',  # Both agents
                'dependencies': ['2']
            }
        ]

    def _decompose_transportation_task(self, description: str, human_caps: Dict, robot_caps: Dict) -> List[Dict]:
        """Decompose transportation task"""
        # Example: "Move boxes from room A to room B"
        return [
            {
                'subtask_id': '1',
                'description': 'Identify and categorize boxes',
                'estimated_time': 120,
                'required_skills': ['perception', 'categorization'],
                'suited_agent': 'robot',
                'dependencies': []
            },
            {
                'subtask_id': '2',
                'description': 'Plan efficient transport route',
                'estimated_time': 60,
                'required_skills': ['navigation', 'planning'],
                'suited_agent': 'robot',
                'dependencies': ['1']
            },
            {
                'subtask_id': '3',
                'description': 'Transport heavy/large boxes',
                'estimated_time': 300,
                'required_skills': ['strength', 'navigation'],
                'suited_agent': 'robot' if robot_caps.get('strength', 0) > human_caps.get('strength', 0) else 'human',
                'dependencies': ['2']
            },
            {
                'subtask_id': '4',
                'description': 'Transport delicate/small boxes',
                'estimated_time': 240,
                'required_skills': ['precision', 'care'],
                'suited_agent': 'human' if human_caps.get('precision', 0) > robot_caps.get('precision', 0) else 'robot',
                'dependencies': ['2']
            }
        ]

    def _decompose_general_task(self, description: str, human_caps: Dict, robot_caps: Dict) -> List[Dict]:
        """Default task decomposition"""
        return [
            {
                'subtask_id': '1',
                'description': f'Understand and analyze: {description}',
                'estimated_time': 60,
                'required_skills': ['understanding'],
                'suited_agent': 'hybrid',
                'dependencies': []
            }
        ]

class RoleAssignmentSystem:
    def __init__(self):
        self.capability_weights = {
            'strength': 0.3,
            'precision': 0.3,
            'navigation': 0.2,
            'communication': 0.1,
            'endurance': 0.1
        }

    def assign_roles(self, subtasks: List[Dict], human_caps: Dict, robot_caps: Dict) -> Dict:
        """
        Assign roles based on capabilities and task requirements
        """
        assignments = {}

        for subtask in subtasks:
            # Calculate suitability scores for each agent
            human_score = self._calculate_suitability_score(subtask, human_caps)
            robot_score = self._calculate_suitability_score(subtask, robot_caps)

            # Assign to most suitable agent
            if human_score > robot_score * 1.1:  # 10% threshold for human advantage
                assignments[subtask['subtask_id']] = 'human'
            elif robot_score > human_score * 1.1:  # 10% threshold for robot advantage
                assignments[subtask['subtask_id']] = 'robot'
            else:
                assignments[subtask['subtask_id']] = 'hybrid'  # Both can do equally well

        return assignments

    def _calculate_suitability_score(self, subtask: Dict, agent_caps: Dict) -> float:
        """
        Calculate how suitable an agent is for a subtask
        """
        score = 0.0

        for skill in subtask['required_skills']:
            if skill in agent_caps:
                # Weight the capability by importance
                weight = self.capability_weights.get(skill, 0.1)
                score += agent_caps[skill] * weight

        return score

    def needs_reassignment(self, task_progress: Dict, human_status: Dict, robot_status: Dict) -> bool:
        """
        Check if role reassignment is needed based on current status
        """
        # Check for capability changes
        if (human_status.get('fatigue', 0) > 0.8 or
            robot_status.get('battery_level', 1.0) < 0.2 or
            human_status.get('injury', False) or
            robot_status.get('malfunction', False)):
            return True

        # Check for task progress issues
        if task_progress.get('efficiency', 1.0) < 0.5:
            return True

        return False

    def reassign_roles(self, task_progress: Dict, human_status: Dict, robot_status: Dict) -> Dict:
        """
        Reassign roles based on current status
        """
        # This would involve recalculating assignments with updated capabilities
        # For now, returning a placeholder
        return {'reassignment_needed': True, 'suggested_changes': []}

class CoordinationProtocol:
    def __init__(self):
        self.communication_signals = {
            'ready': 'green_light',
            'working': 'blue_light',
            'paused': 'yellow_light',
            'finished': 'white_light',
            'help_needed': 'red_light'
        }

    def generate_protocol(self, role_assignment: Dict, task_description: str) -> Dict:
        """
        Generate coordination protocol for the task
        """
        protocol = {
            'task_structure': self._create_task_structure(role_assignment),
            'communication_signals': self.communication_signals,
            'synchronization_points': self._identify_sync_points(role_assignment),
            'failure_modes': self._identify_failure_modes(role_assignment),
            'recovery_procedures': self._create_recovery_procedures(role_assignment)
        }

        return protocol

    def _create_task_structure(self, role_assignment: Dict) -> Dict:
        """Create task structure with role assignments"""
        structure = {
            'timeline': {},
            'dependencies': {},
            'responsibilities': role_assignment
        }

        return structure

    def _identify_sync_points(self, role_assignment: Dict) -> List[Dict]:
        """Identify synchronization points in task"""
        sync_points = [
            {
                'type': 'start',
                'description': 'Both agents start assigned tasks',
                'condition': 'all_agents_ready'
            },
            {
                'type': 'checkpoint',
                'description': 'Check progress and synchronize',
                'condition': 'intermediate_milestone_reached'
            },
            {
                'type': 'completion',
                'description': 'Both agents complete assigned tasks',
                'condition': 'all_subtasks_completed'
            }
        ]

        return sync_points

    def _identify_failure_modes(self, role_assignment: Dict) -> List[Dict]:
        """Identify potential failure modes"""
        failure_modes = [
            {
                'type': 'agent_unavailable',
                'description': 'One agent becomes unavailable',
                'impact': 'task_delay',
                'mitigation': 'reassign tasks to available agent'
            },
            {
                'type': 'miscommunication',
                'description': 'Agents misunderstand coordination signals',
                'impact': 'task_conflict',
                'mitigation': 'implement_clear_signaling_protocol'
            },
            {
                'type': 'capability_exceeded',
                'description': 'Assigned agent lacks required capability',
                'impact': 'task_failure',
                'mitigation': 'reassign_to_suitable_agent'
            }
        ]

        return failure_modes

    def _create_recovery_procedures(self, role_assignment: Dict) -> List[Dict]:
        """Create recovery procedures for failures"""
        procedures = [
            {
                'trigger': 'agent_unavailable',
                'procedure': [
                    'pause_current_task',
                    'reassign_uncompleted_tasks',
                    'notify_remaining_agent',
                    'resume_task_with_new_assignments'
                ]
            },
            {
                'trigger': 'miscommunication_detected',
                'procedure': [
                    'establish_clear_communication_channel',
                    'confirm_current_task_state',
                    'realign_expectations',
                    'resume_coordination'
                ]
            }
        ]

        return procedures

    def check_issues(self, human_status: Dict, robot_status: Dict, task_progress: Dict) -> List[Dict]:
        """
        Check for coordination issues
        """
        issues = []

        # Check for communication issues
        if (human_status.get('last_communication', 0) - time.time() > 30 and  # 30 seconds without communication
            task_progress.get('status', 'active') == 'active'):
            issues.append({
                'type': 'communication_timeout',
                'severity': 'medium',
                'description': 'No communication with human partner for 30 seconds'
            })

        # Check for capability issues
        if robot_status.get('battery_level', 1.0) < 0.2:
            issues.append({
                'type': 'low_battery',
                'severity': 'high',
                'description': 'Robot battery level critically low'
            })

        if human_status.get('fatigue', 0) > 0.8:
            issues.append({
                'type': 'high_fatigue',
                'severity': 'medium',
                'description': 'Human partner showing signs of fatigue'
            })

        # Check for task progress issues
        if task_progress.get('efficiency', 1.0) < 0.3:
            issues.append({
                'type': 'low_efficiency',
                'severity': 'high',
                'description': 'Collaboration efficiency significantly below expected'
            })

        return issues

    def generate_response(self, issue: Dict) -> Dict:
        """
        Generate appropriate response to coordination issue
        """
        response_templates = {
            'communication_timeout': {
                'action': 'request_attention',
                'message': 'I noticed we haven\'t communicated in a while. Are you still available to continue?',
                'behavior': 'wait_for_acknowledgment'
            },
            'low_battery': {
                'action': 'suggest_role_swap',
                'message': 'My battery is getting low. Could you take over the current task while I recharge?',
                'behavior': 'offer_assistance_with_recharge'
            },
            'high_fatigue': {
                'action': 'offer_break',
                'message': 'I can see you might be getting tired. Would you like to take a break?',
                'behavior': 'continue_with_support'
            },
            'low_efficiency': {
                'action': 'request_feedback',
                'message': 'Our efficiency seems low. Is there something I can do differently to help?',
                'behavior': 'adapt_collaboration_style'
            }
        }

        return response_templates.get(issue['type'], {
            'action': 'unknown_issue',
            'message': f'I\'m experiencing an issue: {issue["description"]}',
            'behavior': 'wait_for_human_input'
        })
```

## Cultural Adaptation and Personalization

### Cultural Awareness Module

```python
class CulturalAwarenessModule:
    def __init__(self):
        self.cultural_databases = self._load_cultural_databases()
        self.personalization_engine = PersonalizationEngine()

    def _load_cultural_databases(self) -> Dict:
        """
        Load cultural behavior databases
        """
        return {
            'japanese': {
                'greeting': 'bow',
                'personal_space': 1.2,
                'eye_contact': 'respectful_avoidance',
                'physical_contact': 'minimal',
                'conversation_style': 'formal_polite',
                'time_orientation': 'punctual',
                'hierarchy': 'respectful'
            },
            'american': {
                'greeting': 'handshake',
                'personal_space': 0.9,
                'eye_contact': 'direct',
                'physical_contact': 'moderate',
                'conversation_style': 'informal_direct',
                'time_orientation': 'efficient',
                'hierarchy': 'egalitarian'
            },
            'middle_eastern': {
                'greeting': 'handshake_same_gender_only',
                'personal_space': 1.0,
                'eye_contact': 'respectful',
                'physical_contact': 'gender_considerate',
                'conversation_style': 'warm_respectful',
                'time_orientation': 'flexible',
                'hierarchy': 'respectful'
            }
        }

    def adapt_to_culture(self, cultural_profile: str, current_behavior: Dict) -> Dict:
        """
        Adapt robot behavior to cultural profile
        """
        if cultural_profile not in self.cultural_databases:
            cultural_profile = 'american'  # Default

        cultural_norms = self.cultural_databases[cultural_profile]

        # Adapt greeting
        if current_behavior.get('greeting') != cultural_norms['greeting']:
            current_behavior['greeting'] = cultural_norms['greeting']

        # Adapt personal space
        current_behavior['personal_space'] = cultural_norms['personal_space']

        # Adapt eye contact
        current_behavior['eye_contact_style'] = cultural_norms['eye_contact']

        # Adapt conversation style
        current_behavior['conversation_style'] = cultural_norms['conversation_style']

        return current_behavior

    def personalize_interaction(self, user_id: str, interaction_history: List[Dict]) -> Dict:
        """
        Personalize interaction based on user history
        """
        # Analyze interaction history
        user_preferences = self.personalization_engine.analyze_user_preferences(
            user_id, interaction_history
        )

        # Generate personalized behavior profile
        personalized_behavior = {
            'preferred_greeting': user_preferences.get('greeting_preference', 'neutral'),
            'comfortable_distance': user_preferences.get('personal_space_preference', 1.0),
            'interaction_style': user_preferences.get('interaction_style', 'balanced'),
            'interests': user_preferences.get('interests', []),
            'capabilities': user_preferences.get('capabilities', {})
        }

        return personalized_behavior

class PersonalizationEngine:
    def __init__(self):
        self.user_profiles = {}
        self.preference_learning_model = self._build_preference_model()

    def _build_preference_model(self):
        """Build model for learning user preferences"""
        return nn.Sequential(
            nn.Linear(50, 128),  # Input: interaction features
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 20)  # Output: preference dimensions
        )

    def analyze_user_preferences(self, user_id: str, interaction_history: List[Dict]) -> Dict:
        """
        Analyze user preferences from interaction history
        """
        if user_id in self.user_profiles:
            # Update existing profile
            profile = self.user_profiles[user_id]
        else:
            # Create new profile
            profile = {
                'greeting_preference': 'neutral',
                'personal_space_preference': 1.0,
                'interaction_style': 'balanced',
                'patience_level': 0.5,
                'technical_comfort': 0.5,
                'social_comfort': 0.5,
                'interests': [],
                'capabilities': {}
            }

        # Update profile based on recent interactions
        recent_interactions = interaction_history[-10:]  # Last 10 interactions

        for interaction in recent_interactions:
            # Update greeting preference based on user responses
            if interaction.get('greeting_response') == 'positive':
                if profile['greeting_preference'] == 'neutral':
                    profile['greeting_preference'] = 'friendly'
            elif interaction.get('greeting_response') == 'negative':
                profile['greeting_preference'] = 'reserved'

            # Update personal space based on comfort indicators
            if interaction.get('comfort_indicator') == 'too_close':
                profile['personal_space_preference'] += 0.1
            elif interaction.get('comfort_indicator') == 'too_far':
                profile['personal_space_preference'] -= 0.1

            # Clamp personal space to reasonable range
            profile['personal_space_preference'] = max(0.5, min(2.0, profile['personal_space_preference']))

        # Store updated profile
        self.user_profiles[user_id] = profile

        return profile

    def predict_user_reaction(self, user_id: str, proposed_behavior: Dict) -> Dict:
        """
        Predict how user will react to proposed behavior
        """
        user_profile = self.user_profiles.get(user_id, self._get_default_profile())

        # Simple prediction model (in practice, this would be more sophisticated)
        reaction_prediction = {
            'acceptance_probability': 0.5,
            'comfort_level': 0.5,
            'engagement_expected': 0.5,
            'adjustment_suggestions': []
        }

        # Check compatibility with user preferences
        if proposed_behavior.get('greeting') != user_profile.get('greeting_preference'):
            reaction_prediction['acceptance_probability'] -= 0.2

        distance_diff = abs(
            proposed_behavior.get('distance', 1.0) - user_profile.get('personal_space_preference', 1.0)
        )
        if distance_diff > 0.3:
            reaction_prediction['comfort_level'] -= distance_diff
            reaction_prediction['adjustment_suggestions'].append(
                f"Consider adjusting distance to {user_profile['personal_space_preference']:.1f}m"
            )

        return reaction_prediction

    def _get_default_profile(self) -> Dict:
        """Get default user profile"""
        return {
            'greeting_preference': 'neutral',
            'personal_space_preference': 1.0,
            'interaction_style': 'balanced',
            'patience_level': 0.5,
            'technical_comfort': 0.5,
            'social_comfort': 0.5,
            'interests': [],
            'capabilities': {}
        }

class SocialEvaluationSystem:
    def __init__(self):
        self.evaluation_metrics = {
            'engagement': self._evaluate_engagement,
            'satisfaction': self._evaluate_satisfaction,
            'trust': self._evaluate_trust,
            'effectiveness': self._evaluate_effectiveness,
            'appropriateness': self._evaluate_appropriateness
        }

    def evaluate_interaction(self, interaction_data: Dict) -> Dict:
        """
        Evaluate the quality of human-robot interaction
        """
        evaluation_results = {}

        for metric_name, evaluator_func in self.evaluation_metrics.items():
            evaluation_results[metric_name] = evaluator_func(interaction_data)

        # Overall interaction score
        weights = {
            'engagement': 0.2,
            'satisfaction': 0.3,
            'trust': 0.2,
            'effectiveness': 0.2,
            'appropriateness': 0.1
        }

        overall_score = sum(
            evaluation_results[metric] * weights[metric]
            for metric in weights.keys()
        )

        evaluation_results['overall_score'] = overall_score
        evaluation_results['recommendations'] = self._generate_recommendations(evaluation_results)

        return evaluation_results

    def _evaluate_engagement(self, interaction_data: Dict) -> float:
        """Evaluate user engagement level"""
        metrics = interaction_data.get('engagement_metrics', {})

        # Calculate engagement score based on various indicators
        eye_contact_duration = metrics.get('eye_contact_duration', 0)
        response_time = metrics.get('average_response_time', float('inf'))
        vocal_responses = metrics.get('vocal_responses', 0)
        physical_responses = metrics.get('physical_responses', 0)

        # Normalize and weight metrics
        eye_score = min(eye_contact_duration / 10.0, 1.0)  # 10 seconds max
        response_score = 1.0 if response_time < 5.0 else 0.5 if response_time < 10.0 else 0.0
        interaction_score = min((vocal_responses + physical_responses) / 5.0, 1.0)

        engagement_score = (eye_score * 0.4 + response_score * 0.3 + interaction_score * 0.3)
        return engagement_score

    def _evaluate_satisfaction(self, interaction_data: Dict) -> float:
        """Evaluate user satisfaction"""
        feedback = interaction_data.get('user_feedback', {})
        verbal_indicators = feedback.get('verbal_indicators', [])
        facial_indicators = feedback.get('facial_indicators', [])

        # Positive verbal indicators
        positive_verbal = sum(1 for indicator in verbal_indicators if indicator in ['positive', 'happy', 'satisfied'])
        negative_verbal = sum(1 for indicator in verbal_indicators if indicator in ['negative', 'frustrated', 'unhappy'])

        # Positive facial indicators
        positive_facial = sum(1 for indicator in facial_indicators if indicator in ['smile', 'nod', 'attentive'])
        negative_facial = sum(1 for indicator in facial_indicators if indicator in ['frown', 'shake_head', 'look_away'])

        # Calculate satisfaction score
        total_positive = positive_verbal + positive_facial
        total_negative = negative_verbal + negative_facial
        total_interactions = max(total_positive + total_negative, 1)

        satisfaction_score = max(0.0, min(1.0, total_positive / total_interactions))
        return satisfaction_score

    def _evaluate_trust(self, interaction_data: Dict) -> float:
        """Evaluate trust level"""
        trust_indicators = interaction_data.get('trust_indicators', {})

        compliance_rate = trust_indicators.get('compliance_rate', 0.5)
        physical_proximity = trust_indicators.get('average_proximity', 2.0)
        vulnerability_signs = trust_indicators.get('vulnerability_signs', 0)

        # Normalize metrics
        compliance_score = min(compliance_rate, 1.0)
        proximity_score = max(0.0, min(1.0, 2.0 - physical_proximity))  # Closer = more trust
        vulnerability_score = min(vulnerability_signs / 3.0, 1.0)  # Assuming 0-3 scale

        trust_score = (compliance_score * 0.4 + proximity_score * 0.4 + vulnerability_score * 0.2)
        return trust_score

    def _evaluate_effectiveness(self, interaction_data: Dict) -> float:
        """Evaluate task effectiveness"""
        task_metrics = interaction_data.get('task_metrics', {})

        task_completion_rate = task_metrics.get('completion_rate', 0.0)
        efficiency_ratio = task_metrics.get('efficiency_ratio', 0.0)
        error_rate = task_metrics.get('error_rate', 1.0)

        effectiveness_score = (
            task_completion_rate * 0.5 +
            efficiency_ratio * 0.3 +
            (1.0 - error_rate) * 0.2
        )

        return effectiveness_score

    def _evaluate_appropriateness(self, interaction_data: Dict) -> float:
        """Evaluate social appropriateness"""
        social_metrics = interaction_data.get('social_metrics', {})

        norm_compliance = social_metrics.get('norm_compliance', 0.5)
        cultural_sensitivity = social_metrics.get('cultural_sensitivity', 0.5)
        personal_space_respect = social_metrics.get('personal_space_respect', 0.5)

        appropriateness_score = (norm_compliance + cultural_sensitivity + personal_space_respect) / 3.0
        return appropriateness_score

    def _generate_recommendations(self, evaluation_results: Dict) -> List[str]:
        """Generate recommendations based on evaluation"""
        recommendations = []

        if evaluation_results['engagement'] < 0.5:
            recommendations.append("Increase engagement through more responsive behaviors and appropriate eye contact")

        if evaluation_results['satisfaction'] < 0.6:
            recommendations.append("Adjust interaction style to better match user preferences")

        if evaluation_results['trust'] < 0.6:
            recommendations.append("Build trust through consistent, reliable behavior and appropriate personal space")

        if evaluation_results['effectiveness'] < 0.7:
            recommendations.append("Improve task completion efficiency and reduce errors")

        if evaluation_results['appropriateness'] < 0.7:
            recommendations.append("Enhance cultural sensitivity and social norm compliance")

        return recommendations
```

## Code Implementation/Structure

Here's a complete example of a social interaction system for humanoid robots:

```python
#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from sensor_msgs.msg import Image, LaserScan
from geometry_msgs.msg import PoseStamped, Twist
from audio_common_msgs.msg import AudioData
import numpy as np

class HumanoidSocialInteractionNode(Node):
    def __init__(self):
        super().__init__('humanoid_social_interaction_node')

        # Create subscribers
        self.audio_sub = self.create_subscription(
            AudioData, '/audio/input', self.audio_callback, 10)
        self.image_sub = self.create_subscription(
            Image, '/camera/image_raw', self.image_callback, 10)
        self.laser_sub = self.create_subscription(
            LaserScan, '/scan', self.laser_callback, 10)
        self.pose_sub = self.create_subscription(
            PoseStamped, '/robot_pose', self.pose_callback, 10)

        # Create publishers
        self.speech_pub = self.create_publisher(String, '/speech/output', 10)
        self.gesture_pub = self.create_publisher(String, '/robot/gestures', 10)
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.social_status_pub = self.create_publisher(String, '/social/status', 10)

        # Initialize social components
        self.social_cue_detector = SocialCueDetector()
        self.social_behavior_generator = SocialBehaviorGenerator()
        self.conversation_manager = ConversationManager()
        self.cultural_awareness = CulturalAwarenessModule()
        self.evaluation_system = SocialEvaluationSystem()

        # User tracking
        self.current_users = {}
        self.interaction_context = InteractionContext(
            proximity=1.5,
            gaze_direction=(0.0, 0.0, 1.0),
            engagement_level=0.5,
            cultural_background='default',
            personality_traits={
                'openness': 0.5,
                'conscientiousness': 0.5,
                'extraversion': 0.5,
                'agreeableness': 0.5,
                'neuroticism': 0.5
            },
            social_norms={
                'personal_space': True,
                'eye_contact': True,
                'physical_touch': False,
                'vocal_volume': True
            }
        )

        # Processing timer
        self.social_timer = self.create_timer(0.1, self.social_processing_loop)

        self.get_logger().info('Humanoid Social Interaction Node initialized')

    def audio_callback(self, msg: AudioData):
        """Handle audio input for speech detection"""
        # Process audio for speech detection
        audio_array = np.frombuffer(msg.data, dtype=np.int16).astype(np.float32) / 32768.0
        self.current_audio = audio_array

    def image_callback(self, msg: Image):
        """Handle image input for social cue detection"""
        # Convert image for processing
        cv_image = self.cv_bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self.current_image = cv_image

    def laser_callback(self, msg: LaserScan):
        """Handle laser scan for proximity detection"""
        # Process laser scan for human detection and proximity
        ranges = np.array(msg.ranges)
        valid_ranges = ranges[np.isfinite(ranges)]

        if len(valid_ranges) > 0:
            min_distance = np.min(valid_ranges)
            self.interaction_context.proximity = min_distance

    def pose_callback(self, msg: PoseStamped):
        """Handle robot pose updates"""
        self.current_robot_pose = msg.pose

    def social_processing_loop(self):
        """Main social processing loop"""
        if self.current_image is None or self.current_audio is None:
            return

        try:
            # Detect social cues
            social_signals = self.social_cue_detector.detect_social_signals(
                self.current_image, self.current_audio
            )

            # Update interaction context based on signals
            self._update_interaction_context(social_signals)

            # Generate appropriate social response
            social_response = self.social_behavior_generator.generate_social_response(
                self.interaction_context, social_signals
            )

            # Execute social behaviors
            self._execute_social_behaviors(social_response)

            # Evaluate interaction quality
            interaction_data = {
                'social_signals': social_signals,
                'behaviors_executed': social_response,
                'robot_pose': self.current_robot_pose,
                'engagement_metrics': self._collect_engagement_metrics(),
                'task_metrics': self._collect_task_metrics()
            }

            evaluation = self.evaluation_system.evaluate_interaction(interaction_data)

            # Publish evaluation results
            eval_msg = String()
            eval_msg.data = f"Engagement: {evaluation['engagement']:.2f}, " \
                           f"Satisfaction: {evaluation['satisfaction']:.2f}, " \
                           f"Trust: {evaluation['trust']:.2f}, " \
                           f"Effectiveness: {evaluation['effectiveness']:.2f}"
            self.social_status_pub.publish(eval_msg)

            # Generate recommendations if needed
            if evaluation['overall_score'] < 0.7:
                for recommendation in evaluation['recommendations']:
                    self.get_logger().info(f'Recommendation: {recommendation}')

        except Exception as e:
            self.get_logger().error(f'Error in social processing: {e}')

    def _update_interaction_context(self, social_signals: List[SocialSignal]):
        """Update interaction context based on detected signals"""
        # Update engagement level based on multiple signals
        engagement_contributions = []

        for signal in social_signals:
            if signal.signal_type == 'gaze':
                engagement_contributions.append(signal.intensity * 0.4)
            elif signal.signal_type == 'gesture':
                engagement_contributions.append(signal.intensity * 0.3)
            elif signal.signal_type == 'emotion':
                engagement_contributions.append(signal.intensity * 0.3)

        if engagement_contributions:
            self.interaction_context.engagement_level = np.mean(engagement_contributions)

        # Update gaze direction if available
        gaze_signals = [s for s in social_signals if s.signal_type == 'gaze']
        if gaze_signals:
            # This would update gaze direction based on detected gaze
            pass

    def _execute_social_behaviors(self, social_response: Dict):
        """Execute the generated social behaviors"""
        # Execute facial expressions
        if 'facial_expression' in social_response:
            self._execute_facial_expression(social_response['facial_expression'])

        # Execute gestures
        if 'gesture' in social_response:
            self._execute_gesture(social_response['gesture'])

        # Execute body language
        if 'body_posture' in social_response:
            self._execute_body_posture(social_response['body_posture'])

        # Execute gaze behavior
        if 'gaze' in social_response:
            self._execute_gaze_behavior(social_response['gaze'])

    def _execute_facial_expression(self, expression: Dict):
        """Execute facial expression"""
        # In practice, this would control facial servos/LEDs
        expression_msg = String()
        expression_msg.data = f"face:{expression}"
        self.gesture_pub.publish(expression_msg)

    def _execute_gesture(self, gesture: Dict):
        """Execute gesture"""
        # In practice, this would control arm motors
        gesture_msg = String()
        gesture_msg.data = f"gesture:{gesture['name']}"
        self.gesture_pub.publish(gesture_msg)

    def _execute_body_posture(self, posture: Dict):
        """Execute body posture"""
        # In practice, this would control torso and leg motors
        posture_msg = String()
        posture_msg.data = f"posture:{posture['type']}"
        self.gesture_pub.publish(posture_msg)

    def _execute_gaze_behavior(self, gaze: Dict):
        """Execute gaze behavior"""
        # In practice, this would control neck/head motors
        twist_msg = Twist()
        twist_msg.angular.z = gaze.get('target_direction', [0, 0, 1])[2] * 0.5  # Simplified
        self.cmd_vel_pub.publish(twist_msg)

    def _collect_engagement_metrics(self) -> Dict:
        """Collect engagement metrics"""
        return {
            'eye_contact_duration': 0.0,  # Would be tracked in practice
            'average_response_time': 2.0,  # Would be measured
            'vocal_responses': 1,  # Would be counted
            'physical_responses': 0  # Would be detected
        }

    def _collect_task_metrics(self) -> Dict:
        """Collect task metrics"""
        return {
            'completion_rate': 0.8,  # Would be tracked
            'efficiency_ratio': 0.7,  # Would be calculated
            'error_rate': 0.1  # Would be measured
        }

def main(args=None):
    rclpy.init(args=args)
    social_node = HumanoidSocialInteractionNode()

    try:
        rclpy.spin(social_node)
    except KeyboardInterrupt:
        pass
    finally:
        social_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
```

## Summary

Human-Robot Interaction and Social Robotics are essential for humanoid robots operating in human environments. This chapter covered the fundamental principles of social robotics including non-verbal communication, turn-taking in conversations, cultural adaptation, and collaborative task management. We explored how to implement systems that can detect and respond to social cues, generate appropriate social behaviors, and adapt to different cultural contexts and individual preferences. The implementation examples demonstrate practical approaches to creating robots that can interact naturally and effectively with humans in various social contexts.

## Exercises

1. Implement a social interaction system that can recognize and respond appropriately to different emotional states in humans.
2. Design and implement a cultural adaptation system that adjusts robot behavior based on cultural background detection.
3. Create a collaborative task management system that can dynamically reassign roles based on changing capabilities and performance.
4. Develop a social evaluation system that learns to predict human satisfaction and engagement over time.