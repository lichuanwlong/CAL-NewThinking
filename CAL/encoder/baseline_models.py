"""
Simple baseline classifier without CAL-specific components (FFT attention, BNNeck, prototypes).
Used for comparing backbone performance (ResNet vs DINO) with standard cross-entropy loss.
"""

import warnings
import os

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from safetensors.torch import load_file

warnings.filterwarnings("ignore")

# Pretrained weights local path for ResNet50
RESNET_PRETRAINED_PATH = os.path.expanduser('~/.cache/torch/hub/checkpoints/models--timm--resnet50.a1_in1k/snapshots/main/model.safetensors')


class BaselineClassifier(nn.Module):
    """Simple classifier: backbone + global average pooling + linear layer."""
    
    def __init__(self,
                 encoder,
                 num_classes=20,
                 drop_rate=0.2,
                 pretrained=False,
                 **kwargs):
        super().__init__()
        self.num_classes = num_classes
        self.drop_rate = drop_rate
        
        # Create backbone
        backbone_kwargs = {k: v for k, v in kwargs.items() if k != 'img_size'}
        
        # For DINO/timm models, use pretrained=True to load weights automatically
        if pretrained and encoder != 'resnet50':
            self.encoder = timm.create_model(encoder, pretrained=True, **backbone_kwargs)
            logger.info(f'Loaded pretrained {encoder} from timm')
        else:
            self.encoder = timm.create_model(encoder, pretrained=False, **backbone_kwargs)
        
        # Load pretrained weights for ResNet50 from local file
        if pretrained and encoder == 'resnet50' and os.path.exists(RESNET_PRETRAINED_PATH):
            logger.info(f'Loading pretrained ResNet50 weights from {RESNET_PRETRAINED_PATH}')
            state_dict = load_file(RESNET_PRETRAINED_PATH)
            new_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith('encoder.'):
                    new_state_dict[k[8:]] = v
                else:
                    new_state_dict[k] = v
            self.encoder.load_state_dict(new_state_dict, strict=False)
            logger.info('Pretrained weights loaded successfully!')
        elif pretrained and encoder == 'resnet50':
            logger.warning(f'Pretrained weights not found, using random initialization')
        
        # Get feature dimension
        if hasattr(self.encoder, 'get_classifier'):
            self.num_features = self.encoder.get_classifier().in_features
        elif hasattr(self.encoder, 'num_features'):
            self.num_features = self.encoder.num_features
        elif hasattr(self.encoder, 'embed_dim'):
            self.num_features = self.encoder.embed_dim
        else:
            self.num_features = self.encoder.last_channel
        
        # Check if backbone is ViT (uses CLS token, no spatial pooling needed)
        self.is_vit = 'vit' in encoder.lower()
        
        # Simple classifier head
        if not self.is_vit:
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(drop_rate)
        self.fc = nn.Linear(self.num_features, num_classes)
        
        logger.info(f'BaselineClassifier: encoder={encoder}, num_features={self.num_features}, num_classes={num_classes}, is_vit={self.is_vit}')

    def forward_features(self, x):
        """Extract features without classification."""
        featuremap = self.encoder.forward_features(x)
        
        if self.is_vit:
            # ViT: forward_features returns [B, C] (CLS token) or [B, N, C]
            if featuremap.dim() == 3:
                feature = featuremap[:, 0]  # Take CLS token
            else:
                feature = featuremap
        else:
            # CNN: forward_features returns [B, C, H, W]
            feature = self.pool(featuremap).flatten(1)
        
        return feature

    def forward(self, x):
        """Forward pass: features -> dropout -> linear classifier."""
        feature = self.forward_features(x)
        x = self.dropout(feature)
        logits = self.fc(x)
        return logits
