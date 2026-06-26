"""
DINOv2 Classifier for CAL-OWDFA

V1.9: Scene/Identity Disentanglement with Orthogonal Constraint
  - Branch A (Scene): Global background/context features (avg of all patch tokens)
  - Branch B (Identity): Foreground face/local texture features (CLS + attention-weighted)
  - Orthogonal constraint: L_orth = ||feat_A^T · feat_B||_F^2
  - Inference: ONLY use identity branch for classification

V2.0 (Patch-Only): Discard CLS token entirely, use patch tokens as 2D feature map
  - Motivation: CLS token captures global semantics (identity bias), while patch
    tokens retain local spatial information (generator fingerprints, noise patterns)
  - Approach: Reshape patch tokens [B, N, C] → [B, C, H, W] → adaptive pooling
  - This makes ViT behave like a CNN with spatial feature maps
  - Key insight: DINOv2 pretraining already encodes rich local features in patch
    tokens (e.g., DINO features for segmentation), we just need to discard the
    semantic-dominated CLS token
"""

import math
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

from .models import weights_init_kaiming, AdaptiveAvgPool2dCustom

__all__ = ['DINO_Classifier', 'DINO_Patch_Classifier']


# ---------------------------------------------------------------------------
# V1.9: Attention-based Identity Feature Extractor
# ---------------------------------------------------------------------------
class IdentityFeatureExtractor(nn.Module):
    """
    Extract identity-focused features from DINOv2 patch tokens.
    Uses CLS token as query to attend to relevant patches (likely face regions).
    """
    def __init__(self, dim=768, num_heads=8):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads

        # Multi-head attention: CLS token attends to all patches
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)

        self.scale = (dim // num_heads) ** -0.5

        # Output projection
        self.out_proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, patch_tokens, cls_token):
        """
        Args:
            patch_tokens: [B, N, C] - all patch tokens (excluding CLS)
            cls_token: [B, C] - CLS token

        Returns:
            identity_feat: [B, C] - identity-focused features
        """
        B, N, C = patch_tokens.shape

        # CLS token as query
        q = self.query(cls_token).unsqueeze(1)  # [B, 1, C]
        k = self.key(patch_tokens)  # [B, N, C]
        v = self.value(patch_tokens)  # [B, N, C]

        # Attention scores
        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, 1, N]
        attn = F.softmax(attn, dim=-1)

        # Weighted sum of patch tokens
        identity_feat = (attn @ v).squeeze(1)  # [B, C]

        # Output projection
        identity_feat = self.out_proj(identity_feat)

        return identity_feat


# ---------------------------------------------------------------------------
# V1.9: Scene Feature Extractor
# ---------------------------------------------------------------------------
class SceneFeatureExtractor(nn.Module):
    """
    Extract scene/context features from DINOv2 patch tokens.
    Uses mean pooling of all patches to capture global background.
    """
    def __init__(self, dim=768):
        super().__init__()
        self.dim = dim

        # Projection to scene feature space
        self.scene_proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )

    def forward(self, patch_tokens):
        """
        Args:
            patch_tokens: [B, N, C] - all patch tokens (excluding CLS)

        Returns:
            scene_feat: [B, C] - scene/context features
        """
        # Mean pooling of all patches
        scene_feat = patch_tokens.mean(dim=1)  # [B, C]

        # Projection
        scene_feat = self.scene_proj(scene_feat)

        return scene_feat


class DINO_Classifier(nn.Module):
    """
    V1.9: Scene/Identity Disentanglement with Orthogonal Constraint.

    Key design:
    - Both branches extract from DINOv2 features
    - Scene branch: global background (mean pooling)
    - Identity branch: foreground face (CLS + attention)
    - Orthogonal constraint forces independence
    - Inference: ONLY identity branch
    """
    def __init__(self,
                 encoder='vit_base_patch14_dinov2',
                 num_classes=20,
                 drop_rate=0.2,
                 is_feat=False,
                 neck='no',
                 pretrained=False,
                 **kwargs) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.drop_rate = drop_rate
        self.is_feat = is_feat
        self.neck = neck

        img_size = kwargs.pop('img_size', 336)

        # ===================================================================
        # DINOv2 Backbone
        # ===================================================================
        self.encoder = timm.create_model(
            encoder,
            pretrained=pretrained,
            img_size=img_size,
            num_classes=0
        )

        # Handle backbone freezing
        freeze_backbone = kwargs.pop('freeze_backbone', False)
        num_blocks = len(self.encoder.blocks)

        if freeze_backbone:
            # Freeze ENTIRE backbone (all ViT blocks + patch_embed)
            for param in self.encoder.parameters():
                param.requires_grad = False
            logger.info(f'DINO_Classifier V1.9: FROZEN ENTIRE backbone (all {num_blocks} blocks)')
        else:
            # Default: Freeze first 6/12 blocks
            freeze_blocks = num_blocks - 6
            for i in range(freeze_blocks):
                for param in self.encoder.blocks[i].parameters():
                    param.requires_grad = False
            for param in self.encoder.patch_embed.parameters():
                param.requires_grad = False
            logger.info(f'DINO_Classifier V1.9: Frozen first {freeze_blocks}/{num_blocks} ViT blocks + patch_embed')

        self.num_features = self.encoder.num_features  # 768 for ViT-B
        self.img_size = img_size

        # ===================================================================
        # V1.9: Scene/Identity Disentanglement Branches
        # ===================================================================

        # Scene branch: global background features
        self.scene_extractor = SceneFeatureExtractor(dim=self.num_features)

        # Identity branch: foreground face features
        self.identity_extractor = IdentityFeatureExtractor(
            dim=self.num_features,
            num_heads=8
        )

        # ===================================================================
        # BNNeck + Prototypes for each branch
        # ===================================================================
        self.dropout = nn.Dropout(drop_rate)

        if self.neck == 'bnneck':
            # --- Scene BNNeck ---
            self.scene_bottleneck = nn.BatchNorm1d(self.num_features)
            self.scene_bottleneck.bias.requires_grad_(False)

            self.scene_fc = nn.Parameter(torch.empty(num_classes, self.num_features))
            nn.init.normal_(self.scene_fc, std=0.01)
            self.scene_bottleneck.apply(weights_init_kaiming)
            with torch.no_grad():
                self.scene_fc.data = F.normalize(self.scene_fc.data, p=2, dim=1)

            # --- Identity BNNeck ---
            self.identity_bottleneck = nn.BatchNorm1d(self.num_features)
            self.identity_bottleneck.bias.requires_grad_(False)

            self.identity_fc = nn.Parameter(torch.empty(num_classes, self.num_features))
            nn.init.normal_(self.identity_fc, std=0.01)
            self.identity_bottleneck.apply(weights_init_kaiming)
            with torch.no_grad():
                self.identity_fc.data = F.normalize(self.identity_fc.data, p=2, dim=1)

            # --- Shared prototype count ---
            self.valid_proto_num = num_classes

            # --- Logit scales ---
            self.scene_logit_scale = nn.Parameter(torch.ones(1) * 20.0)
            self.identity_logit_scale = nn.Parameter(torch.ones(1) * 20.0)

            logger.info(f'DINO_Classifier V1.9: Scene/Identity disentanglement, '
                       f'dim={self.num_features}, scale=20.0')
        else:
            self.scene_fc = nn.Linear(self.num_features, num_classes)
            self.identity_fc = nn.Linear(self.num_features, num_classes)

        for k, v in kwargs.items():
            setattr(self, k, v)

        logger.info(
            f'DINO_Classifier V1.9: encoder={encoder}, img_size={img_size}, '
            f'dim={self.num_features}, num_classes={num_classes}, neck={neck}, pretrained={pretrained}'
        )

    def forward_features(self, x):
        """
        V1.9: Extract scene and identity features from DINOv2.

        Returns:
            scene_feat: [B, dim] scene features (after BNNeck)
            identity_feat: [B, dim] identity features (after BNNeck)
            raw_scene: [B, dim] raw scene features (before BNNeck, for orth loss)
            raw_identity: [B, dim] raw identity features (before BNNeck, for orth loss)
        """
        # Forward through DINOv2
        features = self.encoder.forward_features(x)

        # Extract CLS token and patch tokens
        cls_token = features[:, 0]  # [B, C]
        patch_tokens = features[:, 1:]  # [B, N, C]

        # =================================================================
        # Scene branch: global background
        # =================================================================
        raw_scene = self.scene_extractor(patch_tokens)  # [B, C]

        # =================================================================
        # Identity branch: foreground face
        # =================================================================
        raw_identity = self.identity_extractor(patch_tokens, cls_token)  # [B, C]

        # =================================================================
        # Apply BNNeck
        # =================================================================
        if self.neck == 'bnneck':
            scene_bn = self.scene_bottleneck(raw_scene)
            scene_bn = F.normalize(scene_bn, p=2, dim=1)

            identity_bn = self.identity_bottleneck(raw_identity)
            identity_bn = F.normalize(identity_bn, p=2, dim=1)

            return scene_bn, identity_bn, raw_scene, raw_identity

        return raw_scene, raw_identity, raw_scene, raw_identity

    def forward(self, x):
        scene_feat, identity_feat, raw_scene, raw_identity = self.forward_features(x)

        # Apply dropout
        scene_feat = self.dropout(scene_feat)
        identity_feat = self.dropout(identity_feat)

        if self.neck == 'bnneck':
            # Scene logits
            scene_protos = self.scene_fc[:self.valid_proto_num]
            scene_protos = F.normalize(scene_protos, p=2, dim=1)
            scene_scale = self.scene_logit_scale.clamp(min=0.01, max=100.0)
            logits_scene = scene_scale * (scene_feat @ scene_protos.t())

            # Identity logits
            identity_protos = self.identity_fc[:self.valid_proto_num]
            identity_protos = F.normalize(identity_protos, p=2, dim=1)
            identity_scale = self.identity_logit_scale.clamp(min=0.01, max=100.0)
            logits_identity = identity_scale * (identity_feat @ identity_protos.t())

            # V1.9: Training uses both branches, inference uses ONLY identity
            if self.training:
                # During training, use identity logits for CAL
                logits = logits_identity
            else:
                # During inference, ONLY use identity branch
                logits = logits_identity

            if self.is_feat:
                # Return identity features for evaluation
                return logits, identity_feat
            return logits
        else:
            logits_scene = self.scene_fc(scene_feat)
            logits_identity = self.identity_fc(identity_feat)

            if self.training:
                logits = logits_identity
            else:
                logits = logits_identity

            if self.is_feat:
                return logits, identity_feat
            return logits

    def get_scene_logits(self, x):
        """Get scene branch logits only (for auxiliary loss)."""
        scene_feat, identity_feat, raw_scene, raw_identity = self.forward_features(x)
        scene_feat = self.dropout(scene_feat)
        if self.neck == 'bnneck':
            scene_protos = self.scene_fc[:self.valid_proto_num]
            scene_protos = F.normalize(scene_protos, p=2, dim=1)
            scene_scale = self.scene_logit_scale.clamp(min=0.01, max=100.0)
            return scene_scale * (scene_feat @ scene_protos.t())
        return self.scene_fc(scene_feat)

    def get_identity_logits(self, x):
        """Get identity branch logits only."""
        scene_feat, identity_feat, raw_scene, raw_identity = self.forward_features(x)
        identity_feat = self.dropout(identity_feat)
        if self.neck == 'bnneck':
            identity_protos = self.identity_fc[:self.valid_proto_num]
            identity_protos = F.normalize(identity_protos, p=2, dim=1)
            identity_scale = self.identity_logit_scale.clamp(min=0.01, max=100.0)
            return identity_scale * (identity_feat @ identity_protos.t())
        return self.identity_fc(identity_feat)

    def get_raw_features(self, x):
        """Get raw features for orthogonal loss computation."""
        scene_feat, identity_feat, raw_scene, raw_identity = self.forward_features(x)
        return raw_scene, raw_identity


# =============================================================================
# V2.0: DINO Patch-Only Classifier
#
# Key idea: Discard CLS token, use patch tokens as 2D spatial feature map.
#
# Why this works for forgery attribution:
#   1. CLS token is trained to capture global semantics (identity, object class)
#      → introduces identity bias, harmful for open-set generator attribution
#   2. Patch tokens retain local spatial features (edges, textures, noise)
#      → generator fingerprints are local patterns, captured by patch tokens
#   3. DINOv2 already encodes strong local features (used successfully for
#      segmentation, depth estimation) → no need for CLS token
#   4. Reshaping to 2D enables CNN-style pooling → spatial invariance
#
# Architecture:
#   RGB image → DINOv2 ViT → patch tokens [B, N, C]
#     → reshape to [B, C, H, W] (2D feature map)
#     → AdaptiveAvgPool2d → BNNeck → prototypes → logits
#
# This is a SINGLE-BRANCH design, simpler than V1.9's dual-branch approach.
# =============================================================================
class DINO_Patch_Classifier(nn.Module):
    """
    V2.0: Discard CLS token, use patch tokens as 2D feature map.

    Patch tokens [B, N, C] → reshape → [B, C, H, W] → pool → BNNeck → classify
    """
    def __init__(self,
                 encoder='vit_base_patch14_dinov2',
                 num_classes=20,
                 drop_rate=0.2,
                 is_feat=False,
                 neck='no',
                 pretrained=False,
                 **kwargs) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.drop_rate = drop_rate
        self.is_feat = is_feat
        self.neck = neck

        img_size = kwargs.pop('img_size', 336)

        # ===================================================================
        # DINOv2 Backbone (outputs all tokens including CLS)
        # ===================================================================
        self.encoder = timm.create_model(
            encoder,
            pretrained=pretrained,
            img_size=img_size,
            num_classes=0
        )

        # Determine patch size from model name
        if 'patch14' in encoder:
            self.patch_size = 14
        elif 'patch16' in encoder:
            self.patch_size = 16
        elif 'patch8' in encoder:
            self.patch_size = 8
        else:
            self.patch_size = 14

        self.grid_size = img_size // self.patch_size  # e.g. 336/14 = 24
        self.num_features = self.encoder.num_features  # 768 for ViT-B
        self.img_size = img_size

        # Handle backbone freezing
        freeze_backbone = kwargs.pop('freeze_backbone', False)
        if freeze_backbone:
            # Freeze ENTIRE backbone
            for param in self.encoder.parameters():
                param.requires_grad = False
            logger.info(f'DINO_Patch_Classifier V2.0: FROZEN ENTIRE backbone (all blocks)')
        else:
            logger.info(f'DINO_Patch_Classifier V2.0: All backbone blocks trainable')

        # ===================================================================
        # Pooling: treat patch tokens as 2D feature map
        # ===================================================================
        self.pool = AdaptiveAvgPool2dCustom((1, 1))

        # ===================================================================
        # BNNeck + Prototypes
        # ===================================================================
        self.dropout = nn.Dropout(drop_rate)

        if self.neck == 'bnneck':
            logger.info('DINO_Patch_Classifier: Using BNNeck')
            self.bottleneck = nn.BatchNorm1d(self.num_features)
            self.bottleneck.bias.requires_grad_(False)
            self.bottleneck.apply(weights_init_kaiming)

            self.fc2 = nn.Parameter(torch.empty(num_classes, self.num_features))
            self.valid_proto_num = num_classes
            nn.init.normal_(self.fc2, std=0.001)
            with torch.no_grad():
                self.fc2.data = F.normalize(self.fc2.data, p=2, dim=1)
        else:
            self.fc2 = nn.Linear(self.num_features, num_classes)

        for k, v in kwargs.items():
            setattr(self, k, v)

        logger.info(
            f'DINO_Patch_Classifier V2.0: encoder={encoder}, img_size={img_size}, '
            f'patch_size={self.patch_size}, grid={self.grid_size}x{self.grid_size}, '
            f'dim={self.num_features}, num_classes={num_classes}, neck={neck}'
        )

    def forward_features(self, x):
        """
        Extract patch-token-only features (discard CLS token).

        Process:
          1. DINOv2 forward → [B, N+1, C] (CLS + N patch tokens)
          2. Drop CLS token → [B, N, C]
          3. Reshape to 2D → [B, C, H, W]
          4. Adaptive pooling → [B, C, 1, 1] → flatten → [B, C]
          5. BNNeck → [B, C]
        """
        # Forward through DINOv2, get all tokens
        features = self.encoder.forward_features(x)  # [B, N+1, C]

        # Discard CLS token, keep only patch tokens
        patch_tokens = features[:, 1:, :]  # [B, N, C]

        # Reshape to 2D feature map: [B, N, C] → [B, C, H, W]
        B, N, C = patch_tokens.shape
        H = W = self.grid_size
        patch_tokens = patch_tokens.transpose(1, 2)  # [B, C, N]
        patch_tokens = patch_tokens.reshape(B, C, H, W)  # [B, C, H, W]

        # Pool to single vector
        feature = self.pool(patch_tokens).flatten(1)  # [B, C]

        # BNNeck
        if self.neck == 'bnneck':
            feature = self.bottleneck(feature)

        return feature

    def forward(self, x):
        feature = self.forward_features(x)
        x = self.dropout(feature)

        if self.neck == 'bnneck':
            feature_norm = F.normalize(feature, p=2, dim=1)
            protos = self.fc2[:self.valid_proto_num]
            protos = F.normalize(protos, p=2, dim=1)
            method = feature_norm @ protos.t()
        else:
            method = self.fc2(x)

        if self.is_feat:
            return method, feature
        return method
