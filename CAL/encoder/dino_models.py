"""
Enhanced DINOv2 Classifier for CAL-OWDFA.

V1.6: Dual-branch architecture (Semantic + Frequency)
  - Semantic branch: DINOv2 ViT → CLS + patch tokens
  - Frequency branch: FFT → lightweight CNN → forensic artifact features
  - Fused features → BNNeck → prototype classification

This addresses the key limitation of V1.5:
  DINOv2 captures semantic consistency but misses generator fingerprints.
  The frequency branch directly extracts forensic artifacts (GAN noise, 
  upsampling traces, JPEG residuals) that are critical for novel generator 
  detection in open-world deepfake attribution.
"""

import math
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

from .models import weights_init_kaiming

__all__ = ['DINO_Classifier']


# ---------------------------------------------------------------------------
# V1.5: ViT Frequency Attention (kept as comment for rollback)
# ---------------------------------------------------------------------------
# class ViTFrequencyAttention(nn.Module):
#     """V1.5: Only used frequency as attention weights, not as features."""
#     def __init__(self, in_channels=3, patch_size=14, img_size=384):
#         super().__init__()
#         self.patch_size = patch_size
#         self.num_patches = (img_size // patch_size) ** 2
#         self.freq_attn = nn.Sequential(
#             nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
#             nn.BatchNorm2d(32),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(32, 16, kernel_size=3, padding=1),
#             nn.BatchNorm2d(16),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(16, 1, kernel_size=3, padding=1),
#             nn.Sigmoid()
#         )
#         self.patch_importance = nn.Parameter(torch.ones(1, 1, self.num_patches))
#     def forward(self, x):
#         B = x.shape[0]
#         from torch_dct import dct_2d, idct_2d
#         dct_feat = dct_2d(x)
#         freq_weight = self.freq_attn(dct_feat)
#         dct_mod = dct_feat * freq_weight
#         attn_spatial = idct_2d(dct_mod)
#         attn_map = attn_spatial.mean(dim=1, keepdim=True)
#         h_grid = x.shape[2] // self.patch_size
#         w_grid = x.shape[3] // self.patch_size
#         attn_map = attn_map.view(B, 1, h_grid, self.patch_size, w_grid, self.patch_size)
#         attn_map = attn_map.mean(dim=(3, 5))
#         patch_weights = attn_map.view(B, -1)
#         patch_weights = patch_weights * self.patch_importance.squeeze(1)
#         patch_weights = torch.sigmoid(patch_weights)
#         return patch_weights


# ---------------------------------------------------------------------------
# V1.6: Independent Frequency Feature Branch
# ---------------------------------------------------------------------------
class FrequencyFeatureBranch(nn.Module):
    """
    Independent frequency-domain feature extractor for forensic artifacts.
    
    Unlike V1.5's ViTFrequencyAttention which only used frequency as 
    attention weights, this branch extracts actual frequency features
    that capture generator fingerprints:
    - GAN upsampling artifacts
    - JPEG compression residuals  
    - Diffusion model noise patterns
    - Color correlation anomalies
    
    Architecture: FFT(magnitude) → lightweight CNN → pooled features
    """
    def __init__(self, in_channels=3, out_dim=256, img_size=336):
        super().__init__()
        self.out_dim = out_dim
        
        # FFT produces 2 channels per input channel (real + imaginary)
        # We use magnitude spectrum: |FFT(x)| which is 1 channel per input
        # Total input channels = in_channels (magnitude of each channel)
        freq_channels = in_channels
        
        # Lightweight CNN on frequency magnitude
        # Input: [B, 3, H, W] frequency magnitude map
        self.freq_encoder = nn.Sequential(
            # Block 1: capture low-freq global patterns
            nn.Conv2d(freq_channels, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(32),
            nn.GELU(),
            
            # Block 2: capture mid-freq artifacts (GAN checkerboard, etc.)
            nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(64),
            nn.GELU(),
            
            # Block 3: capture high-freq noise residuals
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            
            # Block 4: aggregate
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )
        
        # Calculate the spatial size after convolutions
        # img_size=336: 336→168→84→42→21
        final_spatial = img_size // (2 * 2 * 2 * 2)  # 4 stride-2 convs
        
        # Global average pooling + projection
        self.pool = nn.AdaptiveAvgPool1d(1)  # will use reshape+mean for determinism
        self.fc = nn.Sequential(
            nn.Linear(128, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )
        
    def forward(self, x):
        """
        Args:
            x: input image [B, 3, H, W] in [0, 1] or normalized
        Returns:
            freq_feat: [B, out_dim] frequency-domain features
        """
        B, C, H, W = x.shape
        
        # 1. Compute FFT magnitude spectrum
        # torch.fft.rfft2 is deterministic (no adaptive_avg_pool2d issue)
        fft_out = torch.fft.rfft2(x, norm='ortho')
        magnitude = torch.abs(fft_out)  # [B, 3, H, W//2+1]
        
        # 2. Log-scale compression (frequency magnitudes span huge range)
        magnitude = torch.log1p(magnitude)  # log(1 + |F|) for numerical stability
        
        # 3. Resize to square for CNN (rfft2 gives H x W//2+1)
        # Pad to square: H x W
        target_size = (H, H)  # make square
        if magnitude.shape[-1] != H:
            magnitude = F.interpolate(magnitude, size=target_size, mode='bilinear', align_corners=False)
        
        # 4. Extract features through CNN
        feat = self.freq_encoder(magnitude)  # [B, 128, h, w]
        
        # 5. Global average pooling (deterministic: reshape + mean)
        B2, C2, h, w = feat.shape
        feat = feat.reshape(B2, C2, h * w).mean(dim=2)  # [B, 128]
        
        # 6. Project to output dimension
        freq_feat = self.fc(feat)  # [B, out_dim]
        
        return freq_feat


class DINO_Classifier(nn.Module):
    """
    V1.6: Dual-branch DINOv2 classifier for CAL-OWDFA.
    
    Architecture:
        RGB image
          ├── DINOv2 ViT → CLS token + patch tokens → semantic features (768d)
          └── FFT → CNN → frequency features (256d)
                    ↓
              concat → fusion → BNNeck → prototype classification
    
    Key insight: DINOv2 captures "what" (semantic identity) but misses 
    "how" (generator fingerprint). The frequency branch fills this gap.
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
        
        # Extract img_size from kwargs (default 336 for DINOv2, must be multiple of 14)
        img_size = kwargs.pop('img_size', 336)
        
        # ===================================================================
        # Branch 1: DINOv2 Semantic Branch
        # ===================================================================
        self.encoder = timm.create_model(
            encoder, 
            pretrained=pretrained, 
            img_size=img_size,
            num_classes=0
        )
        
        # --- V1.5: Freeze 6/12 blocks ---
        num_blocks = len(self.encoder.blocks)
        freeze_blocks = num_blocks - 6
        for i in range(freeze_blocks):
            for param in self.encoder.blocks[i].parameters():
                param.requires_grad = False
        for param in self.encoder.patch_embed.parameters():
            param.requires_grad = False
        logger.info(f'DINO_Classifier V1.6: Frozen first {freeze_blocks}/{num_blocks} ViT blocks + patch_embed')
        
        self.num_features = self.encoder.num_features  # 768 for ViT-B
        self.img_size = img_size
        
        # ===================================================================
        # Branch 2: Frequency Feature Branch
        # ===================================================================
        self.freq_dim = 256  # frequency feature dimension
        self.freq_branch = FrequencyFeatureBranch(
            in_channels=3,
            out_dim=self.freq_dim,
            img_size=img_size
        )
        
        # ===================================================================
        # Feature Fusion
        # ===================================================================
        # Semantic: 768 (from CLS + patch projection)
        # Frequency: 256
        # Fused: 768 (project back to same dim for BNNeck compatibility)
        self.semantic_projection = nn.Sequential(
            nn.Linear(self.num_features * 2, self.num_features),  # CLS+spatial → 768
            nn.LayerNorm(self.num_features),
            nn.GELU(),
        )
        
        fusion_dim = self.num_features + self.freq_dim  # 768 + 256 = 1024
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, self.num_features),  # 1024 → 768
            nn.LayerNorm(self.num_features),
            nn.GELU(),
            nn.Linear(self.num_features, self.num_features),  # 768 → 768
        )
        
        # Learnable fusion gate: how much to weight semantic vs frequency
        self.fusion_gate = nn.Parameter(torch.tensor(0.5))  # init 0.5 = equal weight
        
        self.dropout = nn.Dropout(drop_rate)
        
        if self.neck == 'bnneck':
            self.bottleneck = nn.BatchNorm1d(self.num_features)
            self.bottleneck.bias.requires_grad_(False)
            
            self.fc2 = nn.Parameter(torch.empty(num_classes, self.num_features))
            self.valid_proto_num = num_classes
            
            nn.init.normal_(self.fc2, std=0.01)
            self.bottleneck.apply(weights_init_kaiming)
            
            with torch.no_grad():
                self.fc2.data = F.normalize(self.fc2.data, p=2, dim=1)
            
            self.logit_scale = nn.Parameter(torch.ones(1) * 20.0)
            
            logger.info(f'DINO_Classifier V1.6: Dual-branch (semantic={self.num_features} + freq={self.freq_dim}) → fused={self.num_features}, logit_scale=20.0')
        else:
            self.fc2 = nn.Linear(self.num_features, num_classes)
            
        for k, v in kwargs.items():
            setattr(self, k, v)
            
        logger.info(
            f'DINO_Classifier V1.6: encoder={encoder}, img_size={img_size}, '
            f'semantic_dim={self.num_features}, freq_dim={self.freq_dim}, '
            f'num_classes={num_classes}, neck={neck}, pretrained={pretrained}'
        )

    def forward_features(self, x):
        """
        V1.6: Dual-branch feature extraction.
        
        1. Semantic branch: DINOv2 → CLS + weighted patch tokens → 768d
        2. Frequency branch: FFT → CNN → 256d forensic features
        3. Fuse: concat → projection → 768d
        """
        B = x.shape[0]
        
        # =================================================================
        # Branch 1: Semantic features from DINOv2
        # =================================================================
        # Get full token sequence via hook
        all_tokens = {}
        def hook_fn(module, inp, out):
            all_tokens['x'] = out
        
        handle = self.encoder.blocks[-1].register_forward_hook(hook_fn)
        self.encoder(x)
        handle.remove()
        
        tokens = all_tokens['x']  # [B, N+1, C]
        cls_token = tokens[:, 0]      # [B, C]
        patch_tokens = tokens[:, 1:]  # [B, N, C]
        
        # Simple mean pooling of patch tokens (no frequency attention in V1.6)
        spatial_feat = patch_tokens.mean(dim=1)  # [B, C]
        
        # Project CLS + spatial → semantic features
        sem_combined = torch.cat([cls_token, spatial_feat], dim=1)  # [B, 2C]
        semantic_feat = self.semantic_projection(sem_combined)  # [B, C]
        
        # =================================================================
        # Branch 2: Frequency features from FFT
        # =================================================================
        freq_feat = self.freq_branch(x)  # [B, 256]
        
        # =================================================================
        # Fusion: semantic + frequency
        # =================================================================
        # Concat and project
        fused = torch.cat([semantic_feat, freq_feat], dim=1)  # [B, 768+256]
        fused_feat = self.fusion(fused)  # [B, 768]
        
        # Gated residual: blend projected fusion with raw semantic
        gate = torch.sigmoid(self.fusion_gate)
        feature = gate * fused_feat + (1 - gate) * semantic_feat
        
        if self.neck == 'bnneck':
            feature = self.bottleneck(feature)
            feature = F.normalize(feature, p=2, dim=1)
        
        return feature

    def forward(self, x):
        feature = self.forward_features(x)
        x = self.dropout(feature)
        
        if self.neck == 'bnneck':
            protos = self.fc2[:self.valid_proto_num]
            protos = F.normalize(protos, p=2, dim=1)
            method = self.logit_scale.clamp(min=0.01, max=100.0) * (x @ protos.t())
        else:
            method = self.fc2(x)
        
        if self.is_feat:
            return method, feature
        return method
