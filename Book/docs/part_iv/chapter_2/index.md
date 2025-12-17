# Chapter 2: Vision-Language Models and Multimodal AI

## Overview

Vision-language models bridge the gap between visual perception and linguistic understanding, enabling robots to interpret complex visual scenes through natural language. This chapter explores models like CLIP, BLIP, and others in the context of robotics, covering multimodal perception and decision making, and cross-modal learning in embodied systems. We'll examine how these models can be integrated with robotic perception pipelines.

## Learning Objectives

By the end of this chapter, you will be able to:
- Implement vision-language models for robotic perception and understanding
- Design multimodal fusion architectures for robotics applications
- Apply cross-modal learning techniques in embodied systems
- Integrate vision-language models with robotic action planning
- Evaluate and optimize vision-language models for real-time robotics

## Vision-Language Model Architectures

### Contrastive Language-Image Pre-training (CLIP)

CLIP represents a breakthrough in vision-language understanding by learning visual representations through natural language supervision.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import clip
from transformers import CLIPProcessor, CLIPModel
import numpy as np

class CLIPVisionLanguageModel(nn.Module):
    def __init__(self, model_name="ViT-B/32"):
        super(CLILPVisionLanguageModel, self).__init__()

        # Load pre-trained CLIP model
        self.model, self.preprocess = clip.load(model_name, device='cpu')

        # Vision and text encoders
        self.visual_encoder = self.model.visual
        self.text_encoder = self.model.transformer

        # Temperature parameter for contrastive loss
        self.logit_scale = self.model.logit_scale

    def encode_images(self, images):
        """
        Encode images to feature vectors
        """
        return self.visual_encoder(images)

    def encode_texts(self, texts):
        """
        Encode texts to feature vectors
        """
        text_tokens = clip.tokenize(texts)
        return self.model.encode_text(text_tokens)

    def compute_similarity(self, images, texts):
        """
        Compute similarity between images and texts
        """
        image_features = self.encode_images(images)
        text_features = self.encode_texts(texts)

        # Normalize features
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # Compute cosine similarity
        similarity = (image_features @ text_features.T) * self.logit_scale
        return similarity

class CLIPRoboticsInterface:
    def __init__(self, clip_model: CLIPVisionLanguageModel):
        self.clip_model = clip_model

        # Predefined categories for robotics
        self.robotics_categories = [
            "person", "chair", "table", "cup", "bottle", "phone", "computer",
            "book", "door", "window", "light", "switch", "cabinet", "shelf",
            "sofa", "bed", "pillow", "blanket", "kitchen counter", "refrigerator",
            "microwave", "sink", "stove", "fridge", "couch", "desk", "lamp",
            "plant", "flower", "fruit", "vegetable", "food", "drink", "snack",
            "toy", "tool", "pen", "pencil", "paper", "notebook", "bag", "hat",
            "coat", "shoe", "sock", "glove", "umbrella", "keys", "wallet",
            "watch", "glasses", "mask", "towel", "soap", "toothbrush", "mirror"
        ]

    def identify_objects(self, image):
        """
        Identify objects in image using CLIP
        """
        # Create text prompts for each category
        text_prompts = [f"a photo of {cat}" for cat in self.robotics_categories]

        # Compute similarities
        similarities = self.clip_model.compute_similarity(image, text_prompts)

        # Get probabilities
        probs = similarities.softmax(dim=-1)

        # Get top predictions
        top_probs, top_indices = probs[0].topk(5)

        # Format results
        results = []
        for prob, idx in zip(top_probs, top_indices):
            category = self.robotics_categories[idx]
            results.append((category, prob.item()))

        return results

    def spatial_query(self, image, query):
        """
        Answer spatial queries about the image
        """
        # Example queries: "Where is the cup?", "Is there a chair near the table?"
        text_prompts = [
            query,
            f"No, there is no {query.split()[-1] if len(query.split()) > 0 else 'object'}",
            f"Yes, there is a {query.split()[-1] if len(query.split()) > 0 else 'object'}"
        ]

        similarities = self.clip_model.compute_similarity(image, text_prompts)
        probs = similarities.softmax(dim=-1)

        return probs[0].tolist()
```

### BLIP (Bootstrapping Language-Image Pre-training)

BLIP improves upon CLIP by using captioning and VQA tasks for better vision-language alignment.

```python
from transformers import BlipProcessor, BlipForConditionalGeneration
import torch

class BLIPRoboticsModel:
    def __init__(self, model_name="Salesforce/blip-image-captioning-base"):
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name)

    def generate_caption(self, image, max_length=50):
        """
        Generate caption for an image
        """
        inputs = self.processor(image, return_tensors="pt")

        with torch.no_grad():
            out = self.model.generate(**inputs, max_length=max_length)

        caption = self.processor.decode(out[0], skip_special_tokens=True)
        return caption

    def answer_question(self, image, question, max_length=10):
        """
        Answer visual question about the image
        """
        inputs = self.processor(image, return_tensors="pt")
        text_inputs = self.processor.tokenizer(question, return_tensors="pt")

        # Combine image and text inputs
        inputs["input_ids"] = text_inputs["input_ids"]
        inputs["attention_mask"] = text_inputs["attention_mask"]

        with torch.no_grad():
            out = self.model.generate(**inputs, max_length=max_length)

        answer = self.processor.decode(out[0], skip_special_tokens=True)
        return answer

    def extract_visual_features(self, image):
        """
        Extract visual features from image
        """
        inputs = self.processor(image, return_tensors="pt")

        with torch.no_grad():
            vision_outputs = self.model.vision_model(
                pixel_values=inputs.pixel_values
            )

        return vision_outputs.last_hidden_state
```

## Multimodal Fusion Architectures

### Early vs Late vs Intermediate Fusion

```python
class MultimodalFusion(nn.Module):
    def __init__(self, vision_dim=768, text_dim=768, fusion_dim=1024):
        super(MultimodalFusion, self).__init__()

        self.vision_dim = vision_dim
        self.text_dim = text_dim
        self.fusion_dim = fusion_dim

        # Early fusion: combine features before processing
        self.early_fusion = nn.Sequential(
            nn.Linear(vision_dim + text_dim, fusion_dim),
            nn.ReLU(),
            nn.Linear(fusion_dim, fusion_dim)
        )

        # Late fusion: combine after individual processing
        self.vision_projection = nn.Linear(vision_dim, fusion_dim)
        self.text_projection = nn.Linear(text_dim, fusion_dim)
        self.late_fusion = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.ReLU(),
            nn.Linear(fusion_dim, fusion_dim)
        )

        # Cross-attention fusion
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=fusion_dim, num_heads=8
        )
        self.cross_fusion = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.ReLU(),
            nn.Linear(fusion_dim, fusion_dim)
        )

    def forward(self, vision_features, text_features, fusion_type="cross_attention"):
        """
        Fuse vision and text features
        """
        if fusion_type == "early":
            combined_features = torch.cat([vision_features, text_features], dim=-1)
            fused_features = self.early_fusion(combined_features)
        elif fusion_type == "late":
            vis_proj = self.vision_projection(vision_features)
            text_proj = self.text_projection(text_features)
            combined_features = torch.cat([vis_proj, text_proj], dim=-1)
            fused_features = self.late_fusion(combined_features)
        elif fusion_type == "cross_attention":
            # Cross-attention between vision and text
            vis_attended, _ = self.cross_attention(
                text_features.transpose(0, 1),
                vision_features.transpose(0, 1),
                vision_features.transpose(0, 1)
            )
            text_attended, _ = self.cross_attention(
                vision_features.transpose(0, 1),
                text_features.transpose(0, 1),
                text_features.transpose(0, 1)
            )

            # Combine attended features
            fused_features = self.cross_fusion(
                torch.cat([vis_attended.mean(dim=0), text_attended.mean(dim=0)], dim=-1)
            )
        else:
            raise ValueError(f"Unknown fusion type: {fusion_type}")

        return fused_features

class HierarchicalMultimodalFusion(nn.Module):
    def __init__(self, num_levels=3, base_dim=768):
        super(HierarchicalMultimodalFusion, self).__init__()

        self.num_levels = num_levels
        self.fusion_modules = nn.ModuleList([
            MultimodalFusion(base_dim, base_dim, base_dim)
            for _ in range(num_levels)
        ])

        # Level-specific processing
        self.level_processors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(base_dim, base_dim),
                nn.ReLU(),
                nn.Linear(base_dim, base_dim)
            )
            for _ in range(num_levels)
        ])

    def forward(self, vision_features, text_features):
        """
        Hierarchical fusion across multiple levels
        """
        # Process at each level
        fused_features = []

        for i in range(self.num_levels):
            # At each level, we might have different granularity of features
            level_vision = vision_features  # Could be different for each level
            level_text = text_features

            # Fuse at this level
            level_fused = self.fusion_modules[i](
                level_vision, level_text, "cross_attention"
            )

            # Process the fused features
            level_processed = self.level_processors[i](level_fused)
            fused_features.append(level_processed)

        # Combine all levels
        final_features = torch.stack(fused_features, dim=0).mean(dim=0)
        return final_features
```

### Transformer-Based Multimodal Models

```python
class VisionLanguageTransformer(nn.Module):
    def __init__(self, vocab_size=50000, max_seq_len=77, hidden_dim=768, num_heads=12, num_layers=12):
        super(VisionLanguageTransformer, self).__init__()

        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len

        # Vision and text embeddings
        self.vision_embedding = nn.Linear(512, hidden_dim)  # Vision features -> hidden
        self.text_embedding = nn.Embedding(vocab_size, hidden_dim)
        self.position_embedding = nn.Embedding(max_seq_len, hidden_dim)

        # Modality-specific encoders
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            batch_first=True
        )
        self.vision_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.text_encoder = nn.TransformerEncoder(encoder_layer, num_layers)

        # Cross-modal attention
        self.cross_modal_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads
        )

        # Output layers
        self.classifier = nn.Linear(hidden_dim, 2)  # Binary classification example
        self.caption_generator = nn.Linear(hidden_dim, vocab_size)

    def forward(self, vision_features, text_ids, attention_mask=None):
        """
        Forward pass through vision-language transformer
        """
        batch_size = vision_features.size(0)

        # Process vision features
        vision_embeds = self.vision_embedding(vision_features)
        vision_embeds = vision_embeds + self.position_embedding(
            torch.arange(vision_embeds.size(1)).expand(batch_size, -1)
        )
        vision_encoded = self.vision_encoder(vision_embeds)

        # Process text features
        text_embeds = self.text_embedding(text_ids)
        text_embeds = text_embeds + self.position_embedding(
            torch.arange(text_embeds.size(1)).expand(batch_size, -1)
        )
        text_encoded = self.text_encoder(text_embeds)

        # Cross-modal attention
        vis_to_text, _ = self.cross_modal_attention(
            text_encoded.transpose(0, 1),
            vision_encoded.transpose(0, 1),
            vision_encoded.transpose(0, 1)
        )
        text_to_vis, _ = self.cross_modal_attention(
            vision_encoded.transpose(0, 1),
            text_encoded.transpose(0, 1),
            text_encoded.transpose(0, 1)
        )

        # Combine cross-modal features
        fused_features = vis_to_text.mean(dim=0) + text_to_vis.mean(dim=0)

        # Output tasks
        classification_output = self.classifier(fused_features)
        caption_output = self.caption_generator(fused_features)

        return {
            'classification': classification_output,
            'caption': caption_output,
            'fused_features': fused_features
        }
```

## Cross-Modal Learning in Embodied Systems

### Grounded Language Learning

```python
class GroundedLanguageLearner:
    def __init__(self, vision_model, language_model, action_space):
        self.vision_model = vision_model
        self.language_model = language_model
        self.action_space = action_space

        # Cross-modal alignment module
        self.alignment_module = nn.Sequential(
            nn.Linear(768, 512),
            nn.ReLU(),
            nn.Linear(512, 512)
        )

        # Action prediction head
        self.action_predictor = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, len(action_space))
        )

    def ground_language_in_perception(self, instruction, visual_observation):
        """
        Ground language instruction in visual perception
        """
        # Encode visual observation
        visual_features = self.vision_model(visual_observation)

        # Encode language instruction
        language_features = self.language_model(instruction)

        # Align visual and language features
        aligned_features = self.align_features(visual_features, language_features)

        # Predict actions based on grounded understanding
        action_logits = self.action_predictor(aligned_features)
        action_probs = torch.softmax(action_logits, dim=-1)

        return action_probs

    def align_features(self, visual_features, language_features):
        """
        Align visual and language features using cross-modal attention
        """
        # Project both modalities to same space
        vis_projected = self.alignment_module(visual_features)
        lang_projected = self.alignment_module(language_features)

        # Compute attention weights
        attention_weights = torch.softmax(
            torch.matmul(vis_projected, lang_projected.transpose(-2, -1)) /
            torch.sqrt(torch.tensor(vis_projected.size(-1))),
            dim=-1
        )

        # Apply attention
        aligned_features = torch.matmul(attention_weights, lang_projected)

        return aligned_features

class EmbodiedVisionLanguageModel:
    def __init__(self, clip_model, robot_controller):
        self.clip_model = clip_model
        self.robot_controller = robot_controller

        # Task-specific modules
        self.object_detector = self._build_object_detector()
        self.spatial_reasoner = self._build_spatial_reasoner()
        self.action_planner = self._build_action_planner()

    def _build_object_detector(self):
        """
        Build object detection module using CLIP features
        """
        return nn.Sequential(
            nn.Linear(512, 256),  # CLIP feature dim -> hidden
            nn.ReLU(),
            nn.Linear(256, 80),   # COCO dataset classes
            nn.Softmax(dim=-1)
        )

    def _build_spatial_reasoner(self):
        """
        Build spatial reasoning module
        """
        return nn.Sequential(
            nn.Linear(512 + 256, 256),  # Vision + spatial features
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 4)  # x, y, width, height
        )

    def _build_action_planner(self):
        """
        Build action planning module
        """
        return nn.Sequential(
            nn.Linear(512 + 128, 256),  # Vision + context
            nn.ReLU(),
            nn.Linear(256, 64),         # Action space
            nn.Softmax(dim=-1)
        )

    def perceive_and_act(self, image, instruction):
        """
        Full perception-action cycle using vision-language model
        """
        # 1. Extract visual features using CLIP
        image_features = self.clip_model.encode_images(image)

        # 2. Process instruction using CLIP
        instruction_features = self.clip_model.encode_texts([instruction])

        # 3. Detect objects in the scene
        object_detections = self.object_detector(image_features)

        # 4. Perform spatial reasoning
        spatial_context = self.spatial_reasoner(
            torch.cat([image_features, instruction_features], dim=-1)
        )

        # 5. Plan actions based on perception and instruction
        action_probabilities = self.action_planner(
            torch.cat([image_features, spatial_context], dim=-1)
        )

        # 6. Execute action
        action = torch.argmax(action_probabilities, dim=-1)
        execution_result = self.robot_controller.execute_action(action)

        return {
            'object_detections': object_detections,
            'spatial_context': spatial_context,
            'action_probabilities': action_probabilities,
            'executed_action': action,
            'execution_result': execution_result
        }
```

## Natural Language-Based Scene Understanding

### Scene Description Generation

```python
class SceneDescriptionGenerator:
    def __init__(self, vision_model, language_model):
        self.vision_model = vision_model
        self.language_model = language_model

        # Scene understanding components
        self.object_detector = ObjectDetector()  # From previous chapters
        self.attribute_predictor = AttributePredictor()
        self.relationship_extractor = RelationshipExtractor()

        # Language generation module
        self.description_generator = nn.Sequential(
            nn.Linear(1024, 512),  # Combined features
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )

    def generate_scene_description(self, image):
        """
        Generate natural language description of a scene
        """
        # 1. Detect objects in the scene
        objects = self.object_detector.detect(image)

        # 2. Predict attributes for each object
        object_attributes = []
        for obj in objects:
            attrs = self.attribute_predictor.predict(obj)
            object_attributes.append(attrs)

        # 3. Extract relationships between objects
        relationships = self.relationship_extractor.extract(objects)

        # 4. Combine visual understanding into description
        description = self._synthesize_description(
            objects, object_attributes, relationships
        )

        return description

    def _synthesize_description(self, objects, attributes, relationships):
        """
        Synthesize natural language description from scene understanding
        """
        # Build scene description template
        template_parts = []

        # Objects and their attributes
        for obj, attrs in zip(objects, attributes):
            obj_desc = f"There is a {attrs.get('color', '')} {obj['class']} "
            if attrs.get('size'):
                obj_desc += f"that is {attrs['size']}. "
            else:
                obj_desc += ". "
            template_parts.append(obj_desc)

        # Spatial relationships
        for rel in relationships:
            rel_desc = f"The {rel['subject']} is {rel['relationship']} the {rel['object']}. "
            template_parts.append(rel_desc)

        # Combine into coherent description
        description = " ".join(template_parts)

        # Use language model to refine and make natural
        refined_description = self.language_model.refine_description(description)

        return refined_description

class NaturalLanguageSceneQuery:
    def __init__(self, scene_description_generator):
        self.generator = scene_description_generator
        self.query_understanding = nn.Sequential(
            nn.Linear(768, 512),  # Language features
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 4)  # Output: [x, y, width, height] for localization
        )

    def answer_spatial_query(self, image, query):
        """
        Answer spatial queries about the scene
        """
        # Generate scene description
        scene_desc = self.generator.generate_scene_description(image)

        # Encode query
        query_features = self.encode_query(query)

        # Find relevant objects based on query
        relevant_objects = self._find_relevant_objects(scene_desc, query)

        # Localize objects in image
        localization_result = self._localize_objects(image, relevant_objects)

        return {
            'scene_description': scene_desc,
            'query': query,
            'relevant_objects': relevant_objects,
            'localization': localization_result
        }

    def _find_relevant_objects(self, scene_desc, query):
        """
        Find objects relevant to the query
        """
        # This would involve more sophisticated NLP processing
        # For simplicity, we'll do keyword matching
        query_words = query.lower().split()
        relevant_objects = []

        for obj_desc in scene_desc.split('.'):
            if any(word in obj_desc.lower() for word in query_words):
                # Extract object name from description
                import re
                matches = re.findall(r'\b(\w+)\b', obj_desc)
                for match in matches:
                    if match in ['person', 'chair', 'table', 'cup', 'bottle']:  # Common objects
                        relevant_objects.append(match)

        return list(set(relevant_objects))  # Remove duplicates

    def _localize_objects(self, image, object_names):
        """
        Localize objects in the image
        """
        # In practice, this would use object detection/localization models
        # For now, we'll return placeholder locations
        localization = {}
        for obj_name in object_names:
            # Placeholder: return center of image with some variation
            localization[obj_name] = {
                'bbox': [0.4, 0.4, 0.2, 0.2],  # [x, y, width, height] normalized
                'confidence': 0.8
            }

        return localization
```

## Integration with Robotic Perception Pipelines

### Vision-Language Pipeline for Robotics

```python
class VisionLanguagePipeline:
    def __init__(self, clip_model, blip_model, robot_perception_system):
        self.clip_model = clip_model
        self.blip_model = blip_model
        self.robot_perception = robot_perception_system

        # Pipeline components
        self.scene_analyzer = SceneAnalyzer(clip_model)
        self.instruction_interpreter = InstructionInterpreter(clip_model)
        self.action_selector = ActionSelector(robot_perception_system)

    def process_perception_request(self, image, natural_language_request):
        """
        Process a perception request with natural language
        """
        # 1. Analyze the scene
        scene_analysis = self.scene_analyzer.analyze(image)

        # 2. Interpret the natural language request
        interpreted_request = self.instruction_interpreter.interpret(
            natural_language_request, scene_analysis
        )

        # 3. Select appropriate action based on interpretation
        action = self.action_selector.select_action(interpreted_request)

        return {
            'scene_analysis': scene_analysis,
            'interpreted_request': interpreted_request,
            'selected_action': action
        }

class SceneAnalyzer:
    def __init__(self, clip_model):
        self.clip_model = clip_model
        self.clip_interface = CLIPRoboticsInterface(clip_model)

    def analyze(self, image):
        """
        Analyze scene content using vision-language model
        """
        # Identify objects in the scene
        objects = self.clip_interface.identify_objects(image)

        # Generate scene caption
        caption = self.clip_model.generate_caption(image)

        # Extract spatial relationships
        spatial_info = self._extract_spatial_info(image, objects)

        return {
            'objects': objects,
            'caption': caption,
            'spatial_relationships': spatial_info,
            'image_features': self.clip_model.encode_images(image)
        }

    def _extract_spatial_info(self, image, objects):
        """
        Extract spatial relationships between objects
        """
        # This would involve more sophisticated processing
        # For now, return placeholder information
        spatial_info = {}
        for i, obj1 in enumerate(objects):
            for j, obj2 in enumerate(objects[i+1:], i+1):
                if obj1[0] != obj2[0]:  # Different objects
                    # Placeholder spatial relationship
                    spatial_info[f"{obj1[0]}_{obj2[0]}"] = "nearby"

        return spatial_info

class InstructionInterpreter:
    def __init__(self, clip_model):
        self.clip_model = clip_model
        self.intent_classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 10)  # 10 common robot intents
        )
        self.target_locator = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 4)  # [x, y, width, height] for target
        )

    def interpret(self, instruction, scene_analysis):
        """
        Interpret natural language instruction in context of scene
        """
        # Encode instruction
        instruction_features = self.clip_model.encode_texts([instruction])

        # Classify intent
        intent_logits = self.intent_classifier(instruction_features)
        intent = torch.argmax(intent_logits, dim=-1)

        # Locate target object in scene
        target_location = self.locate_target(instruction, scene_analysis)

        # Extract action parameters
        action_params = self.extract_action_parameters(instruction)

        return {
            'intent': intent,
            'target_location': target_location,
            'action_parameters': action_params,
            'raw_instruction': instruction,
            'encoded_features': instruction_features
        }

    def locate_target(self, instruction, scene_analysis):
        """
        Locate the target object mentioned in the instruction
        """
        # Extract target object from instruction
        import re
        object_patterns = [
            r'bring me the (\w+)',
            r'pick up the (\w+)',
            r'go to the (\w+)',
            r'find the (\w+)'
        ]

        target_object = None
        for pattern in object_patterns:
            match = re.search(pattern, instruction.lower())
            if match:
                target_object = match.group(1)
                break

        if target_object:
            # Find the object in scene analysis
            for obj, confidence in scene_analysis['objects']:
                if target_object in obj:
                    # Return bounding box or spatial location
                    return scene_analysis['spatial_relationships'].get(
                        f"{target_object}_location", "unknown"
                    )

        return "unknown"

    def extract_action_parameters(self, instruction):
        """
        Extract action parameters from instruction
        """
        params = {}

        # Extract destination if present
        if "to" in instruction.lower():
            import re
            destination_match = re.search(r'to (\w+)', instruction.lower())
            if destination_match:
                params['destination'] = destination_match.group(1)

        # Extract manner if present
        if "carefully" in instruction.lower():
            params['manner'] = "careful"
        elif "quickly" in instruction.lower():
            params['manner'] = "fast"

        return params

class ActionSelector:
    def __init__(self, robot_perception_system):
        self.perception = robot_perception_system
        self.action_mapping = {
            0: "navigate_to",
            1: "grasp_object",
            2: "place_object",
            3: "open_container",
            4: "close_container",
            5: "inspect_object",
            6: "follow_person",
            7: "wait",
            8: "report",
            9: "abort"
        }

        self.action_planner = nn.Sequential(
            nn.Linear(1024, 512),  # Combined features
            nn.ReLU(),
            nn.Linear(512, 64),
            nn.ReLU(),
            nn.Linear(64, 10)  # Number of actions
        )

    def select_action(self, interpreted_request):
        """
        Select appropriate robot action based on interpreted request
        """
        # Combine instruction features with scene features
        combined_features = torch.cat([
            interpreted_request['encoded_features'],
            self.perception.get_current_state_features()
        ], dim=-1)

        # Plan action
        action_logits = self.action_planner(combined_features)
        action_idx = torch.argmax(action_logits, dim=-1)

        action_name = self.action_mapping[action_idx.item()]

        return {
            'action': action_name,
            'action_index': action_idx.item(),
            'confidence': torch.softmax(action_logits, dim=-1)[0, action_idx].item(),
            'parameters': interpreted_request['action_parameters']
        }
```

## Code Implementation/Structure

Here's a complete example of a vision-language system for humanoid robots:

```python
#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from geometry_msgs.msg import Pose
from cv_bridge import CvBridge
import torch
import numpy as np
import cv2

class VisionLanguageRobotNode(Node):
    def __init__(self):
        super().__init__('vision_language_robot_node')

        # Initialize CV bridge
        self.cv_bridge = CvBridge()

        # Create subscribers
        self.image_sub = self.create_subscription(
            Image, '/camera/image_raw', self.image_callback, 10)

        self.nlp_sub = self.create_subscription(
            String, '/natural_language_command', self.nlp_callback, 10)

        # Create publishers
        self.action_pub = self.create_publisher(Pose, '/robot_action', 10)
        self.response_pub = self.create_publisher(String, '/vlm_response', 10)
        self.debug_pub = self.create_publisher(String, '/vlm_debug', 10)

        # Initialize vision-language components
        self.clip_model = CLIPVisionLanguageModel(model_name="ViT-B/32")
        self.blip_model = BLIPRoboticsModel()
        self.vlm_pipeline = VisionLanguagePipeline(
            self.clip_model, self.blip_model, self
        )

        # Current state
        self.current_image = None
        self.current_command = None

        # Processing timer
        self.processing_timer = self.create_timer(0.1, self.process_cycle)

        self.get_logger().info('Vision-Language Robot Node initialized')

    def image_callback(self, msg: Image):
        """
        Handle incoming camera images
        """
        try:
            cv_image = self.cv_bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.current_image = cv_image
        except Exception as e:
            self.get_logger().error(f'Error processing image: {e}')

    def nlp_callback(self, msg: String):
        """
        Handle natural language commands
        """
        self.current_command = msg.data

    def process_cycle(self):
        """
        Main processing cycle
        """
        if self.current_image is None or self.current_command is None:
            return

        try:
            # Convert image to tensor
            image_tensor = self._convert_image_to_tensor(self.current_image)

            # Process with vision-language pipeline
            result = self.vlm_pipeline.process_perception_request(
                image_tensor, self.current_command
            )

            # Publish results
            self._publish_results(result)

            # Reset command after processing
            self.current_command = None

        except Exception as e:
            self.get_logger().error(f'Error in processing cycle: {e}')

    def _convert_image_to_tensor(self, image):
        """
        Convert OpenCV image to tensor for vision models
        """
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Resize if needed
        image_resized = cv2.resize(image_rgb, (224, 224))

        # Convert to tensor and normalize
        image_tensor = torch.from_numpy(image_resized).float() / 255.0
        image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0)  # [1, C, H, W]

        return image_tensor

    def _publish_results(self, result):
        """
        Publish vision-language processing results
        """
        # Publish action
        action_result = result['selected_action']
        action_msg = Pose()

        # Convert action to pose (simplified mapping)
        if action_result['action'] == 'navigate_to':
            action_msg.position.x = 1.0  # Move forward
        elif action_result['action'] == 'grasp_object':
            action_msg.position.z = 0.5  # Raise arm
        elif action_result['action'] == 'place_object':
            action_msg.position.z = 0.1  # Lower arm

        self.action_pub.publish(action_msg)

        # Publish response
        response_msg = String()
        response_msg.data = f"Action: {action_result['action']}, Confidence: {action_result['confidence']:.2f}"
        self.response_pub.publish(response_msg)

        # Publish debug info
        debug_msg = String()
        debug_msg.data = f"Scene: {result['scene_analysis']['caption'][:100]}..."
        self.debug_pub.publish(debug_msg)

    def get_current_state_features(self):
        """
        Get current robot state features for action planning
        """
        # Return dummy features for now
        return torch.randn(512).unsqueeze(0)

def main(args=None):
    rclpy.init(args=args)
    vlm_node = VisionLanguageRobotNode()

    try:
        rclpy.spin(vlm_node)
    except KeyboardInterrupt:
        pass
    finally:
        vlm_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
```

## Summary

Vision-language models represent a significant advancement in enabling robots to understand and interact with their environment through natural language. This chapter covered the fundamental architectures like CLIP and BLIP, multimodal fusion techniques, and cross-modal learning approaches for embodied systems. We explored how these models can be integrated with robotic perception pipelines to create systems that can understand complex visual scenes through linguistic descriptions. The implementation examples demonstrate practical approaches to combining visual perception with natural language understanding for robotic applications.

## Exercises

1. Implement a real-time vision-language model that can run on embedded hardware with limited computational resources.
2. Design and implement a multimodal transformer that jointly processes visual, textual, and spatial information for scene understanding.
3. Create a vision-language navigation system that can follow complex natural language instructions in dynamic environments.
4. Develop a cross-modal learning system that improves robot perception through natural language feedback.