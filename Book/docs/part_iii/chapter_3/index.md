# Chapter 3: Object Recognition and Scene Understanding

## Overview

Advanced perception goes beyond simple object detection to include scene understanding and contextual awareness. This chapter explores deep learning approaches for object detection, semantic segmentation, and contextual scene understanding. We'll examine how these cognitive systems integrate with robotic action and decision-making.

## Learning Objectives

By the end of this chapter, you will be able to:
- Implement deep learning models for object detection and recognition
- Apply semantic and instance segmentation techniques to robotic perception
- Understand and implement vision-language models for scene description
- Design contextual scene understanding systems for robotics
- Integrate perception outputs with robotic action planning

## Deep Learning Approaches for Object Detection

### Convolutional Neural Networks for Object Detection

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import numpy as np

class FeatureExtractor(nn.Module):
    def __init__(self, backbone='resnet50'):
        super(FeatureExtractor, self).__init__()

        if backbone == 'resnet50':
            self.backbone = models.resnet50(pretrained=True)
            # Remove the final classification layer
            self.features = nn.Sequential(*list(self.backbone.children())[:-2])
        elif backbone == 'vgg16':
            self.backbone = models.vgg16(pretrained=True)
            self.features = nn.Sequential(*list(self.backbone.children())[:-1])

        # Freeze early layers for transfer learning
        for param in self.features.parameters():
            param.requires_grad = False

    def forward(self, x):
        return self.features(x)

class RegionProposalNetwork(nn.Module):
    def __init__(self, in_channels=2048):
        super(RegionProposalNetwork, self).__init__()

        # 3x3 conv to process feature maps
        self.conv = nn.Conv2d(in_channels, 512, 3, padding=1)

        # Anchor boxes (different scales and aspect ratios)
        self.anchors = self._generate_anchors()

        # Classification and regression heads
        self.cls_conv = nn.Conv2d(512, len(self.anchors) * 2, 1)  # foreground/background
        self.reg_conv = nn.Conv2d(512, len(self.anchors) * 4, 1)  # bbox regression

    def _generate_anchors(self, scales=[128, 256], ratios=[0.5, 1, 2]):
        """Generate anchor boxes at different scales and aspect ratios"""
        anchors = []
        for scale in scales:
            for ratio in ratios:
                w = scale * np.sqrt(ratio)
                h = scale / np.sqrt(ratio)
                anchors.append([-w/2, -h/2, w/2, h/2])
        return torch.tensor(anchors)

    def forward(self, feature_maps):
        x = F.relu(self.conv(feature_maps))

        # Classification scores for each anchor
        cls_scores = self.cls_conv(x)
        # Bounding box regression deltas
        reg_deltas = self.reg_conv(x)

        return cls_scores, reg_deltas

class FasteRCNNHead(nn.Module):
    def __init__(self, in_channels=2048, num_classes=80):
        super(FasteRCNNHead, self).__init__()

        self.avgpool = nn.AdaptiveAvgPool2d(7)
        self.fc_layers = nn.Sequential(
            nn.Linear(in_channels * 7 * 7, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 1024),
            nn.ReLU(inplace=True)
        )

        # Classification and bounding box regression
        self.cls_score = nn.Linear(1024, num_classes)
        self.bbox_pred = nn.Linear(1024, num_classes * 4)

    def forward(self, roi_features):
        x = self.avgpool(roi_features)
        x = torch.flatten(x, 1)
        x = self.fc_layers(x)

        cls_scores = self.cls_score(x)
        bbox_deltas = self.bbox_pred(x)

        return cls_scores, bbox_deltas

class ObjectDetectionModel(nn.Module):
    def __init__(self, num_classes=80, backbone='resnet50'):
        super(ObjectDetectionModel, self).__init__()

        self.feature_extractor = FeatureExtractor(backbone)
        self.rpn = RegionProposalNetwork()
        self.head = FasteRCNNHead(num_classes=num_classes)

    def forward(self, images):
        # Extract features
        features = self.feature_extractor(images)

        # Generate region proposals
        rpn_cls_scores, rpn_reg_deltas = self.rpn(features)

        # Process ROI features and classify
        # (In practice, this would involve ROI pooling and NMS)

        return rpn_cls_scores, rpn_reg_deltas
```

### YOLO (You Only Look Once) Architecture

```python
class YOLOLayer(nn.Module):
    def __init__(self, anchors, num_classes=80):
        super(YOLOLayer, self).__init__()
        self.anchors = anchors
        self.num_classes = num_classes
        self.num_anchors = len(anchors)
        self.grid_size = None

    def forward(self, x, img_size):
        batch_size = x.size(0)
        grid_size = x.size(2)

        # Reshape output: [batch, num_anchors, grid_size, grid_size, 5 + num_classes]
        prediction = x.view(batch_size, self.num_anchors, self.num_classes + 5, grid_size, grid_size)
        prediction = prediction.permute(0, 1, 3, 4, 2).contiguous()

        # Get x, y, w, h, conf, cls
        x = torch.sigmoid(prediction[..., 0])  # Center x
        y = torch.sigmoid(prediction[..., 1])  # Center y
        w = prediction[..., 2]  # Width
        h = prediction[..., 3]  # Height
        conf = torch.sigmoid(prediction[..., 4])  # Confidence
        cls_conf = torch.sigmoid(prediction[..., 5:])  # Class confidence

        # Calculate offsets for each grid
        stride = img_size // grid_size
        grid_x = torch.arange(grid_size).repeat(grid_size, 1).view([1, 1, grid_size, grid_size]).type(torch.FloatTensor)
        grid_y = torch.arange(grid_size).repeat(grid_size, 1).t().view([1, 1, grid_size, grid_size]).type(torch.FloatTensor)

        # Add offsets
        pred_boxes = torch.zeros_like(prediction[..., :4])
        pred_boxes[..., 0] = x.data + grid_x
        pred_boxes[..., 1] = y.data + grid_y
        pred_boxes[..., 2] = torch.exp(w.data) * self.anchors[:, 0].view((1, self.num_anchors, 1, 1))
        pred_boxes[..., 3] = torch.exp(h.data) * self.anchors[:, 1].view((1, self.num_anchors, 1, 1))

        # Scale to image size
        pred_boxes[..., 0] = pred_boxes[..., 0] * stride
        pred_boxes[..., 1] = pred_boxes[..., 1] * stride
        pred_boxes[..., 2] = pred_boxes[..., 2] * stride
        pred_boxes[..., 3] = pred_boxes[..., 3] * stride

        output = torch.cat((
            pred_boxes.view(batch_size, -1, 4) * stride,
            conf.view(batch_size, -1, 1),
            cls_conf.view(batch_size, -1, self.num_classes)
        ), -1)

        return output

class YOLOv3(nn.Module):
    def __init__(self, num_classes=80):
        super(YOLOv3, self).__init__()
        self.num_classes = num_classes

        # Darknet backbone
        self.backbone = self._make_backbone()

        # Feature pyramid network
        self.conv_set_large = self._make_conv_block(1024, 512)
        self.conv_large = nn.Conv2d(512, 3 * (num_classes + 5), 1)

        self.conv_set_medium = self._make_conv_block(768, 256)
        self.conv_medium = nn.Conv2d(256, 3 * (num_classes + 5), 1)

        self.conv_set_small = self._make_conv_block(384, 128)
        self.conv_small = nn.Conv2d(128, 3 * (num_classes + 5), 1)

        # Upsampling layers
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')

    def _make_backbone(self):
        """Create Darknet backbone"""
        layers = []
        # Input: 3 x 416 x 416
        layers += [nn.Conv2d(3, 32, 3, stride=1, padding=1), nn.BatchNorm2d(32), nn.LeakyReLU(0.1)]
        layers += [self._make_residual_block(32, 64, 1)]
        layers += [self._make_residual_block(64, 128, 2)]
        layers += [self._make_residual_block(128, 256, 8)]
        layers += [self._make_residual_block(256, 512, 8)]
        layers += [self._make_residual_block(512, 1024, 4)]

        return nn.Sequential(*layers)

    def _make_residual_block(self, in_channels, out_channels, num_blocks, stride=2):
        """Create residual block"""
        layers = []
        layers += [nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
                  nn.BatchNorm2d(out_channels), nn.LeakyReLU(0.1)]

        for _ in range(num_blocks):
            layers += [
                nn.Conv2d(out_channels, out_channels//2, 1),
                nn.BatchNorm2d(out_channels//2),
                nn.LeakyReLU(0.1),
                nn.Conv2d(out_channels//2, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.LeakyReLU(0.1)
            ]

        return nn.Sequential(*layers)

    def _make_conv_block(self, in_channels, out_channels):
        """Create convolutional block for detection heads"""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1), nn.BatchNorm2d(out_channels), nn.LeakyReLU(0.1),
            nn.Conv2d(out_channels, out_channels*2, 3, padding=1), nn.BatchNorm2d(out_channels*2), nn.LeakyReLU(0.1),
            nn.Conv2d(out_channels*2, out_channels, 1), nn.BatchNorm2d(out_channels), nn.LeakyReLU(0.1),
            nn.Conv2d(out_channels, out_channels*2, 3, padding=1), nn.BatchNorm2d(out_channels*2), nn.LeakyReLU(0.1),
            nn.Conv2d(out_channels*2, out_channels, 1), nn.BatchNorm2d(out_channels), nn.LeakyReLU(0.1)
        )

    def forward(self, x):
        # Forward through backbone
        features = self.backbone(x)  # [batch, 1024, h/32, w/32]

        # Large scale detection (stride 32)
        large_feat = self.conv_set_large(features)
        large_out = self.conv_large(large_feat)

        # Medium scale detection (stride 16)
        medium_up = self.upsample(large_feat)
        # Concatenate with intermediate features (skip connection)
        # (In practice, we'd have intermediate features to concatenate)
        medium_feat = self.conv_set_medium(medium_up)
        medium_out = self.conv_medium(medium_feat)

        # Small scale detection (stride 8)
        small_up = self.upsample(medium_feat)
        # (In practice, concatenate with earlier features)
        small_feat = self.conv_set_small(small_up)
        small_out = self.conv_small(small_feat)

        return [small_out, medium_out, large_out]
```

## Semantic and Instance Segmentation in Robotic Contexts

### Fully Convolutional Networks (FCN)

```python
class FCNHead(nn.Module):
    def __init__(self, in_channels, num_classes, dropout_ratio=0.1):
        super(FCNHead, self).__init__()
        self.dropout = nn.Dropout2d(dropout_ratio)
        self.conv = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def forward(self, features):
        x = self.dropout(features)
        x = self.conv(x)
        return x

class FCN8s(nn.Module):
    def __init__(self, num_classes=21):
        super(FCN8s, self).__init__()
        # Use pre-trained VGG backbone
        vgg = models.vgg16(pretrained=True)

        # Encoder: VGG features
        self.features = vgg.features

        # Decoder: upsampling layers
        # FCN-32s: 32x upsampling
        self.fcn32s = nn.Sequential(
            nn.Conv2d(512, 4096, 7),
            nn.ReLU(inplace=True),
            nn.Dropout2d(),
            nn.Conv2d(4096, 4096, 1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(),
            nn.Conv2d(4096, num_classes, 1)
        )

        # FCN-16s: 16x upsampling with skip connection
        self.upscore2 = nn.ConvTranspose2d(num_classes, num_classes, 4, stride=2, bias=False)
        self.score_pool4 = nn.Conv2d(512, num_classes, 1)  # Pool4 skip connection

        # FCN-8s: 8x upsampling with skip connection
        self.upscore4 = nn.ConvTranspose2d(num_classes, num_classes, 4, stride=2, bias=False)
        self.score_pool3 = nn.Conv2d(256, num_classes, 1)  # Pool3 skip connection

        self.upscore8 = nn.ConvTranspose2d(num_classes, num_classes, 16, stride=8, bias=False)

    def forward(self, x):
        h = x

        # Forward through VGG features
        pool3 = None
        pool4 = None
        for f in self.features:
            h = f(h)
            if h.size()[2] == x.size()[2] // 4 and h.size()[3] == x.size()[3] // 4:
                pool3 = h
            elif h.size()[2] == x.size()[2] // 8 and h.size()[3] == x.size()[3] // 8:
                pool4 = h

        # FCN-32s
        h = self.fcn32s(h)
        upscore2 = self.upscore2(h)  # 2x upsampling

        # Skip connection from pool4 (FCN-16s)
        score_pool4c = self.score_pool4(pool4)
        upscore_pool4 = score_pool4c[:, :, 5:5+upscore2.size()[2], 5:5+upscore2.size()[3]]
        upscore16 = self.upscore4(upscore2 + upscore_pool4)  # 4x upsampling

        # Skip connection from pool3 (FCN-8s)
        score_pool3c = self.score_pool3(pool3)
        upscore_pool3 = score_pool3c[:, :, 9:9+upscore16.size()[2], 9:9+upscore16.size()[3]]
        upscore32 = self.upscore8(upscore16 + upscore_pool3)  # 8x upsampling

        return upscore32

class SegmentationModel(nn.Module):
    def __init__(self, num_classes=21, model_type='fcn8s'):
        super(SegmentationModel, self).__init__()

        if model_type == 'fcn8s':
            self.model = FCN8s(num_classes)
        elif model_type == 'deeplabv3':
            self.model = models.segmentation.deeplabv3_resnet50(pretrained=True)
            # Modify classifier for custom number of classes
            self.model.classifier[4] = nn.Conv2d(256, num_classes, 1)

    def forward(self, x):
        return self.model(x)['out']
```

### Instance Segmentation with Mask R-CNN

```python
class MaskHead(nn.Module):
    def __init__(self, in_channels=256, num_classes=80, resolution=14):
        super(MaskHead, self).__init__()

        self.resolution = resolution
        self.mask_conv = nn.Sequential(
            nn.Conv2d(in_channels, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.mask_predictor = nn.Conv2d(256, num_classes, 1)

    def forward(self, roi_features):
        x = self.mask_conv(roi_features)
        masks = self.mask_predictor(x)
        return masks

class MaskRCNN(nn.Module):
    def __init__(self, num_classes=80):
        super(MaskRCNN, self).__init__()

        # Shared backbone
        self.backbone = models.resnet50(pretrained=True)
        self.backbone_features = nn.Sequential(*list(self.backbone.children())[:-2])

        # Feature Pyramid Network
        self.fpn = FeaturePyramidNetwork([256, 512, 1024, 2048], 256)

        # RPN
        self.rpn = RegionProposalNetwork(in_channels=256)

        # ROI Heads
        self.box_head = FasteRCNNHead(in_channels=256, num_classes=num_classes)
        self.mask_head = MaskHead(in_channels=256, num_classes=num_classes)

    def forward(self, images, targets=None):
        # Extract features
        features = self.backbone_features(images)
        fpn_features = self.fpn(features)

        # Generate proposals
        rpn_cls_scores, rpn_reg_deltas = self.rpn(fpn_features)

        # ROI pooling and classification
        # (In practice, this would involve ROIAlign and NMS)

        return rpn_cls_scores, rpn_reg_deltas

class FeaturePyramidNetwork(nn.Module):
    def __init__(self, in_channels_list, out_channels):
        super(FeaturePyramidNetwork, self).__init__()

        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()

        for in_channels in in_channels_list:
            l_conv = nn.Conv2d(in_channels, out_channels, 1)
            fpn_conv = nn.Conv2d(out_channels, out_channels, 3, padding=1)

            self.lateral_convs.append(l_conv)
            self.fpn_convs.append(fpn_conv)

        self.top_blocks = LastLevelMaxPool()

    def forward(self, x):
        # Bottom-up pathway
        features = []
        for i, lateral_conv in enumerate(self.lateral_convs):
            features.append(lateral_conv(x[i]))

        # Top-down pathway
        for i in range(len(features) - 1, 0, -1):
            features[i-1] += F.interpolate(
                features[i], scale_factor=2, mode="nearest"
            )

        # Conv layers
        results = []
        for feature, conv in zip(features, self.fpn_convs):
            results.append(conv(feature))

        # Add top blocks
        if self.top_blocks is not None:
            for p in self.top_blocks(x[-1]):
                results.append(p)

        return results

class LastLevelMaxPool(nn.Module):
    def forward(self, x):
        return [F.max_pool2d(x, 1, stride=2, ceil_mode=True)]
```

## Vision-Language Models for Scene Description

### CLIP (Contrastive Language-Image Pre-training)

```python
import clip
from PIL import Image
import torch.nn.functional as F

class VisionLanguageModel(nn.Module):
    def __init__(self, model_name='ViT-B/32'):
        super(VisionLanguageModel, self).__init__()

        # Load pre-trained CLIP model
        self.model, self.preprocess = clip.load(model_name, device='cpu')

    def encode_image(self, image):
        """Encode image to feature vector"""
        return self.model.encode_image(image)

    def encode_text(self, text):
        """Encode text to feature vector"""
        return self.model.encode_text(text)

    def compute_similarity(self, image, text):
        """Compute similarity between image and text"""
        image_features = self.encode_image(image)
        text_features = self.encode_text(text)

        # Normalize features
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # Compute cosine similarity
        similarity = (image_features @ text_features.T).squeeze(0)
        return similarity

class SceneDescriber:
    def __init__(self, vl_model):
        self.vl_model = vl_model
        self.object_categories = [
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
            "truck", "boat", "traffic light", "fire hydrant", "stop sign",
            "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
            "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
            "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
            "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
            "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
            "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
            "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
            "couch", "potted plant", "bed", "dining table", "toilet", "tv",
            "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
            "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
            "scissors", "teddy bear", "hair drier", "toothbrush"
        ]

    def describe_scene(self, image_path):
        """Generate scene description for an image"""
        image = self.vl_model.preprocess(Image.open(image_path)).unsqueeze(0)

        # Get object predictions
        object_prompts = [f"a photo of {obj}" for obj in self.object_categories]
        text_tokens = clip.tokenize(object_prompts)

        with torch.no_grad():
            logits_per_image, logits_per_text = self.vl_model.model(image, text_tokens)
            probs = logits_per_image.softmax(dim=-1).cpu().numpy()

        # Get top predictions
        top_indices = np.argsort(probs[0])[::-1][:5]  # Top 5 predictions
        top_objects = [(self.object_categories[i], probs[0][i]) for i in top_indices if probs[0][i] > 0.05]

        # Generate description
        if top_objects:
            objects_str = ", ".join([f"{obj} ({prob:.2f})" for obj, prob in top_objects])
            description = f"The scene contains: {objects_str}"
        else:
            description = "The scene does not contain recognizable objects from the training set."

        return description, top_objects
```

### Vision-and-Language Navigation (VLN)

```python
class VisionLanguageNavigation(nn.Module):
    def __init__(self, vocab_size=10000, hidden_size=512, num_layers=2):
        super(VisionLanguageNavigation, self).__init__()

        # Text encoder
        self.text_encoder = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        # Vision encoder (using CNN features)
        self.vision_encoder = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2),
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        # Fusion module
        self.fusion = nn.MultiheadAttention(embed_dim=hidden_size, num_heads=8)

        # Action prediction head
        self.action_head = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 4)  # forward, left, right, stop
        )

        # Embedding for text
        self.word_embedding = nn.Embedding(vocab_size, hidden_size)

    def forward(self, vision_features, text_features, prev_actions=None):
        # Encode text
        text_embedded = self.word_embedding(text_features)
        text_encoded, _ = self.text_encoder(text_embedded)

        # Encode vision
        vision_encoded = self.vision_encoder(vision_features)
        vision_encoded = vision_encoded.view(vision_encoded.size(0), -1).unsqueeze(1)

        # Attend to relevant text based on vision
        fused_features, _ = self.fusion(
            text_encoded.transpose(0, 1),
            vision_encoded.transpose(0, 1),
            vision_encoded.transpose(0, 1)
        )

        # Average over sequence length
        fused_features = fused_features.mean(dim=0)

        # Concatenate with vision features
        combined_features = torch.cat([fused_features, vision_encoded.squeeze(1)], dim=-1)

        # Predict action
        action_logits = self.action_head(combined_features)

        return action_logits
```

## Contextual Scene Understanding and Reasoning

### Scene Graph Generation

```python
class SceneGraphGenerator(nn.Module):
    def __init__(self, num_object_classes=150, num_relation_classes=50):
        super(SceneGraphGenerator, self).__init__()

        # Object detection backbone
        self.obj_detector = ObjectDetectionModel(num_classes=num_object_classes)

        # Relationship prediction head
        self.rel_classifier = nn.Sequential(
            nn.Linear(2048 * 2, 1024),  # Features from two objects
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, num_relation_classes)
        )

        # Spatial feature extractor
        self.spatial_encoder = nn.Sequential(
            nn.Linear(4, 128),  # bbox coordinates
            nn.ReLU(),
            nn.Linear(128, 256)
        )

    def forward(self, image):
        # Detect objects
        obj_detections = self.obj_detector(image)

        # Extract object features and bounding boxes
        # (In practice, this would involve ROI pooling and NMS)

        # For each pair of objects, predict relationship
        relationships = []
        for i in range(len(obj_detections)):
            for j in range(i + 1, len(obj_detections)):
                obj1_feat = obj_detections[i]['features']
                obj2_feat = obj_detections[j]['features']

                # Combine features
                combined_feat = torch.cat([obj1_feat, obj2_feat], dim=-1)

                # Predict relationship
                rel_logits = self.rel_classifier(combined_feat)

                # Get spatial features
                bbox1 = obj_detections[i]['bbox']
                bbox2 = obj_detections[j]['bbox']
                spatial_feat = self.spatial_encoder(torch.cat([bbox1, bbox2]))

                relationships.append({
                    'subject': i,
                    'object': j,
                    'relation_logits': rel_logits,
                    'spatial_features': spatial_feat
                })

        return {
            'objects': obj_detections,
            'relationships': relationships
        }

class SceneReasoningModule(nn.Module):
    def __init__(self, hidden_size=512):
        super(SceneReasoningModule, self).__init__()

        # Graph neural network for scene reasoning
        self.gnn = nn.ModuleList([
            GraphConvolution(hidden_size, hidden_size) for _ in range(3)
        ])

        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=8
        )

        # Reasoning head
        self.reasoning_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)  # Binary reasoning task
        )

    def forward(self, scene_graph):
        # Extract features from scene graph
        obj_features = scene_graph['objects']['features']  # [num_objects, feat_dim]
        rel_features = scene_graph['relationships']['features']  # [num_rels, feat_dim]

        # Apply GNN layers
        node_features = obj_features
        for gnn_layer in self.gnn:
            node_features = gnn_layer(node_features, scene_graph['adjacency_matrix'])

        # Apply attention
        attended_features, _ = self.attention(
            node_features.unsqueeze(1),
            node_features.unsqueeze(1),
            node_features.unsqueeze(1)
        )
        attended_features = attended_features.squeeze(1)

        # Reasoning prediction
        reasoning_output = self.reasoning_head(attended_features.mean(dim=0, keepdim=True))

        return reasoning_output

class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features):
        super(GraphConvolution, self).__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x, adj_matrix):
        # x: [num_nodes, features]
        # adj_matrix: [num_nodes, num_nodes]
        support = self.linear(x)
        output = torch.spmm(adj_matrix, support)  # Sparse matrix multiplication
        return output
```

## Integration with Robotic Action and Decision Making

### Perception-Action Coupling

```python
class PerceptionActionCoupling:
    def __init__(self, perception_model, action_model):
        self.perception_model = perception_model
        self.action_model = action_model

        # Affordance predictor
        self.affordance_predictor = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 20)  # Common affordances
        )

        # Object affordance mappings
        self.affordance_map = {
            'mug': ['grasp', 'drink', 'wash'],
            'door': ['open', 'close', 'push', 'pull'],
            'chair': ['sit', 'move', 'push'],
            'table': ['place', 'wipe', 'support'],
            'book': ['read', 'take', 'organize']
        }

    def predict_affordances(self, object_features, object_class):
        """Predict possible actions for an object"""
        affordance_logits = self.affordance_predictor(object_features)
        affordance_probs = torch.softmax(affordance_logits, dim=-1)

        # Get affordances based on object class
        possible_affordances = self.affordance_map.get(object_class, [])

        return affordance_probs, possible_affordances

    def select_action(self, perception_output, task_context):
        """Select appropriate action based on perception and task"""
        # Process perception output
        detected_objects = perception_output['objects']
        scene_graph = perception_output['scene_graph']

        # For each detected object, predict affordances
        action_candidates = []
        for obj in detected_objects:
            obj_class = obj['class']
            obj_features = obj['features']

            affordance_probs, possible_affordances = self.predict_affordances(
                obj_features, obj_class
            )

            # Filter affordances based on task context
            task_relevant_affordances = [
                aff for aff in possible_affordances
                if self._is_affordance_relevant(aff, task_context)
            ]

            for affordance in task_relevant_affordances:
                action_candidates.append({
                    'object': obj,
                    'action': affordance,
                    'confidence': affordance_probs[self._get_affordance_idx(affordance)],
                    'task_relevance': self._compute_task_relevance(obj, affordance, task_context)
                })

        # Select best action based on confidence and task relevance
        if action_candidates:
            best_candidate = max(action_candidates,
                               key=lambda x: x['confidence'] * x['task_relevance'])
            return best_candidate
        else:
            return None

    def _is_affordance_relevant(self, affordance, task_context):
        """Check if affordance is relevant to current task"""
        task_keywords = task_context.lower().split()
        affordance_keywords = affordance.lower().split()

        # Simple keyword matching (in practice, use more sophisticated matching)
        for keyword in affordance_keywords:
            if keyword in task_keywords:
                return True

        # Common mappings
        affordance_tasks = {
            'grasp': ['pick', 'take', 'grab'],
            'move': ['move', 'transport', 'carry'],
            'place': ['put', 'place', 'set'],
            'open': ['open', 'access'],
            'close': ['close', 'secure']
        }

        for aff_keyword, task_keywords in affordance_tasks.items():
            if affordance.lower() == aff_keyword and any(tk in task_context.lower() for tk in task_keywords):
                return True

        return False

    def _get_affordance_idx(self, affordance):
        """Get index of affordance in model output"""
        # This would map affordance string to index
        # For simplicity, returning 0
        return 0

    def _compute_task_relevance(self, obj, affordance, task_context):
        """Compute how relevant an affordance is to the current task"""
        # Simple scoring based on object and task compatibility
        score = 0.5  # Base score

        # Increase score if object is relevant to task
        if obj['class'].lower() in task_context.lower():
            score += 0.3

        # Increase score if affordance is relevant to task
        if affordance.lower() in task_context.lower():
            score += 0.2

        return min(score, 1.0)

class RobotPerceptionSystem:
    def __init__(self):
        # Initialize perception components
        self.object_detector = ObjectDetectionModel()
        self.segmentation_model = SegmentationModel()
        self.scene_graph_generator = SceneGraphGenerator()
        self.vision_language_model = VisionLanguageModel()
        self.scene_describer = SceneDescriber(self.vision_language_model)

        # Perception-action coupling
        self.coupling_module = PerceptionActionCoupling(
            perception_model=self,
            action_model=None  # Would be the robot's action planner
        )

    def process_scene(self, image, task_context=""):
        """Process a scene and generate action recommendations"""
        with torch.no_grad():
            # Object detection
            obj_detections = self.object_detector(image)

            # Semantic segmentation
            seg_mask = self.segmentation_model(image)

            # Scene graph generation
            scene_graph = self.scene_graph_generator(image)

            # Scene description
            scene_description, objects_in_scene = self.scene_describer.describe_scene_tensor(image)

            # Integrate all perception outputs
            perception_output = {
                'objects': obj_detections,
                'segmentation': seg_mask,
                'scene_graph': scene_graph,
                'description': scene_description,
                'detected_objects': objects_in_scene
            }

            # Select appropriate action
            recommended_action = self.coupling_module.select_action(
                perception_output, task_context
            )

        return perception_output, recommended_action
```

## Code Implementation/Structure

Here's a complete example of a perception system for humanoid robots:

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

class HumanoidPerceptionNode(Node):
    def __init__(self):
        super().__init__('humanoid_perception_node')

        # Initialize CV bridge
        self.cv_bridge = CvBridge()

        # Create subscribers
        self.image_sub = self.create_subscription(
            Image, '/camera/image_raw', self.image_callback, 10)

        # Create publishers
        self.object_pub = self.create_publisher(String, '/detected_objects', 10)
        self.scene_desc_pub = self.create_publisher(String, '/scene_description', 10)
        self.action_pub = self.create_publisher(Pose, '/recommended_action', 10)

        # Initialize perception system
        self.perception_system = RobotPerceptionSystem()

        # Current image and processing results
        self.current_image = None
        self.current_task_context = "Look for objects to manipulate"

        # Processing timer
        self.perception_timer = self.create_timer(0.5, self.process_perception)

        self.get_logger().info('Humanoid Perception Node initialized')

    def image_callback(self, msg: Image):
        """Handle incoming camera images"""
        try:
            cv_image = self.cv_bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.current_image = cv_image
        except Exception as e:
            self.get_logger().error(f'Error processing image: {e}')

    def process_perception(self):
        """Main perception processing loop"""
        if self.current_image is None:
            return

        try:
            # Convert OpenCV image to tensor
            image_tensor = self._preprocess_image(self.current_image)

            # Process scene
            perception_output, recommended_action = self.perception_system.process_scene(
                image_tensor, self.current_task_context
            )

            # Publish results
            self._publish_perception_results(perception_output, recommended_action)

        except Exception as e:
            self.get_logger().error(f'Error in perception processing: {e}')

    def _preprocess_image(self, image):
        """Preprocess image for deep learning models"""
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Convert to tensor and normalize
        image_tensor = torch.from_numpy(image_rgb).float() / 255.0
        image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0)  # [1, C, H, W]

        return image_tensor

    def _publish_perception_results(self, perception_output, recommended_action):
        """Publish perception processing results"""
        # Publish detected objects
        if perception_output['detected_objects']:
            obj_str = ', '.join([f"{obj[0]}({obj[1]:.2f})" for obj in perception_output['detected_objects']])
            obj_msg = String()
            obj_msg.data = f"Detected: {obj_str}"
            self.object_pub.publish(obj_msg)

        # Publish scene description
        desc_msg = String()
        desc_msg.data = perception_output['description']
        self.scene_desc_pub.publish(desc_msg)

        # Publish recommended action
        if recommended_action:
            action_msg = Pose()
            # In practice, this would contain specific action parameters
            action_msg.position.x = 1.0  # Example: move forward
            action_msg.position.y = 0.0
            action_msg.position.z = 0.0
            self.action_pub.publish(action_msg)

def main(args=None):
    rclpy.init(args=args)
    perception_node = HumanoidPerceptionNode()

    try:
        rclpy.spin(perception_node)
    except KeyboardInterrupt:
        pass
    finally:
        perception_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
```

## Summary

Object recognition and scene understanding represent the cognitive layer of robotic perception systems. This chapter covered advanced deep learning approaches including object detection models like YOLO and Mask R-CNN, semantic and instance segmentation techniques, and vision-language models that enable robots to understand scenes in natural language terms. We explored how these perception systems can be integrated with robotic action planning through affordance prediction and contextual reasoning. The implementation examples demonstrate how these sophisticated perception techniques can be applied to create intelligent robotic systems capable of understanding and interacting with complex real-world environments.

## Exercises

1. Implement a real-time instance segmentation system that can run at 30 FPS on embedded hardware.
2. Design and implement a vision-language model that can answer spatial reasoning questions about a scene.
3. Create a scene graph generation system that can reason about object relationships and affordances.
4. Implement a multimodal transformer that integrates visual, textual, and spatial information for scene understanding.