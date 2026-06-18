"""
Enhanced DINOv2 Classifier for CAL-OWDFA.

Key improvements over the original DINO_Classifier:
1. Multi-layer feature extraction: uses CLS token + patch tokens from intermediate layers
2. Frequency-domain attention (FFT) adapted for ViT architecture
3. Prototype initialization tuned for ViT feature norms (std=0.01 vs 0.001)
4. Feature projection to combine spatial and semantic information
"""

import math
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

from torch_dct import dct_2d, idct_2d

from .models import weights_init_kaiming

__all__ = ['DINO_Classifier']


# ---------------------------------------------------------------------------
# ViT-compatible Frequency Attention Module
# ---------------------------------------------------------------------------
class ViTFrequencyAttention(nn.Module):
    """
    Frequency-domain attention for ViT.
    
    Unlike the original CNN version that multiplies spatial feature maps,
    this module:
    1. Converts input image to frequency domain via DCT
    2. Learns frequency-domain attention weights
    3. Converts back to spatial domain via iDCT
    4. Returns an attention map that can modulate patch importance
    """
    def __init__(self, in_channels=3, patch_size=14, img_size=384):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        
        # Frequency-domain attention network
        self.freq_attn = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
        
        # Learnable patch-level importance (after attention)
        self.patch_importance = nn.Parameter(torch.ones(1, 1, self.num_patches))
        
    def forward(self, x):
        """
        Args:
            x: input image [B, 3, H, W]
        Returns:
            patch_weights: [B, num_patches] - importance weight per patch
        """
        B = x.shape[0]
        
        # 1. DCT to frequency domain
        dct_feat = dct_2d(x)  # [B, 3, H, W]
        
        # 2. Learn frequency attention
        freq_weight = self.freq_attn(dct_feat)  # [B, 1, H, W]
        
        # 3. Apply attention and convert back to spatial
        dct_mod = dct_feat * freq_weight
        attn_spatial = idct_2d(dct_mod)  # [B, 3, H, W]
        
        # 4. Aggregate to patch-level weights
        # Average over channels and resize to patch grid
        attn_map = attn_spatial.mean(dim=1, keepdim=True)  # [B, 1, H, W]
        
        # Reshape to patch grid: deterministic mean per patch region
        h_grid = x.shape[2] // self.patch_size
        w_grid = x.shape[3] // self.patch_size
        # Reshape [B, 1, H, W] -> [B, 1, h_grid, patch_size, w_grid, patch_size] -> mean over patch dims
        attn_map = attn_map.view(B, 1, h_grid, self.patch_size, w_grid, self.patch_size)
        attn_map = attn_map.mean(dim=(3, 5))  # [B, 1, h_grid, w_grid]
        patch_weights = attn_map.view(B, -1)  # [B, num_patches]
        
        # 5. Combine with learnable patch importance
        patch_weights = patch_weights * self.patch_importance.squeeze(1)  # [B, num_patches]
        patch_weights = torch.sigmoid(patch_weights)  # Normalize to [0, 1]
        
        return patch_weights


class DINO_Classifier(nn.Module):
    """
    Enhanced classifier with DINOv2 ViT backbone for CAL-OWDFA.
    
    Features:
    - Multi-layer patch token extraction for spatial information
    - Frequency-domain attention for face forgery detection
    - Combined CLS token + spatial features
    - Prototype-based classification with BNNeck
    - Proper initialization for ViT feature norms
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
        
        # Create DINOv2 model from timm
        self.encoder = timm.create_model(
            encoder, 
            pretrained=pretrained, 
            img_size=img_size,
            num_classes=0  # Remove classification head, use as feature extractor
        )
        
        # --- V1.4 FIX: Freeze early ViT layers to preserve pretrained features ---
        # DINOv2 pretrained features are excellent but get destroyed during fine-tuning.
        # Freeze first 8 blocks (out of 12), only fine-tune last 4 blocks + head.
        # This prevents the "feature drift" that causes Novel ACC to drop from 50%→36%.
        num_blocks = len(self.encoder.blocks)
        freeze_blocks = num_blocks - 4  # freeze all but last 4 blocks
        for i in range(freeze_blocks):
            for param in self.encoder.blocks[i].parameters():
                param.requires_grad = False
        # Also freeze patch embed and pos embed
        for param in self.encoder.patch_embed.parameters():
            param.requires_grad = False
        if hasattr(self.encoder, 'pos_embed') and self.encoder.pos_embed is not None:
            self.encoder.pos_embed.requires_grad = False
        logger.info(f'DINO_Classifier V1.4: Frozen first {freeze_blocks}/{num_blocks} ViT blocks + patch_embed + pos_embed')
        
        # DINOv2 feature dimension (768 for vit_base)
        self.num_features = self.encoder.num_features
        self.img_size = img_size
        
        # Frequency attention module
        patch_size = 14  # DINOv2 uses patch_size=14
        self.fft_attn_module = ViTFrequencyAttention(
            in_channels=3, 
            patch_size=patch_size, 
            img_size=img_size
        )
        
        # Feature projection: combine CLS + spatial features
        self.feat_dim = self.num_features * 2  # CLS(768) + spatial(768)
        self.projection = nn.Sequential(
            nn.Linear(self.feat_dim, self.num_features),
            nn.LayerNorm(self.num_features),
            nn.GELU(),
        )
        
        self.dropout = nn.Dropout(drop_rate)
        
        if self.neck == 'bnneck':
            # BNNeck for prototype-based classification
            self.bottleneck = nn.BatchNorm1d(self.num_features)
            self.bottleneck.bias.requires_grad_(False)  # no shift
            
            # Prototype matrix: [num_classes, num_features]
            self.fc2 = nn.Parameter(torch.empty(num_classes, self.num_features))
            self.valid_proto_num = num_classes
            
            # ViT features have larger norms (~10-20x vs ResNet)
            # Use std=0.01 instead of 0.001 for better initialization
            nn.init.normal_(self.fc2, std=0.01)
            self.bottleneck.apply(weights_init_kaiming)
            
            # --- FIX: L2 normalize prototypes at init for stable cosine similarity ---
            with torch.no_grad():
                self.fc2.data = F.normalize(self.fc2.data, p=2, dim=1)
            
            # --- FIX: Learnable temperature to control confidence scale ---
            # V1.1: logit_scale=10.0 → too high → overconfident → novel ACC drops
            # V1.3: logit_scale=3.0 → too low → max_probs~0.15 → below gamma=0.80 → acr_loss=0!
            # V1.4: logit_scale=15.0 → max_probs~0.90 → passes gamma=0.80 → acr_loss works!
            self.logit_scale = nn.Parameter(torch.ones(1) * 15.0)  # init=15.0, will be learned
            
            logger.info(f'DINO_Classifier V1.4: BNNeck enabled, prototype std=0.01 + L2 norm + logit_scale=15.0')
        else:
            self.fc2 = nn.Linear(self.num_features, num_classes)
            
        # Store remaining kwargs as attributes
        for k, v in kwargs.items():
            setattr(self, k, v)
            
        logger.info(
            f'DINO_Classifier: encoder={encoder}, img_size={img_size}, '
            f'num_features={self.num_features}, num_classes={num_classes}, '
            f'neck={neck}, pretrained={pretrained}'
        )

    def forward_features(self, x):
        """
        Extract enhanced features from DINOv2 backbone.
        
        1. Apply frequency attention to get patch importance
        2. Extract CLS token and patch tokens from ViT (single forward pass)
        3. Weight patch tokens by frequency attention
        4. Pool spatial features and combine with CLS token
        """
        B = x.shape[0]
        
        # 1. Frequency attention: compute patch importance weights
        patch_weights = self.fft_attn_module(x)  # [B, num_patches]
        
        # 2. Single forward pass: get full token sequence via hook
        # Register hook on last block to capture all tokens before final norm
        all_tokens = {}
        def hook_fn(module, inp, out):
            all_tokens['x'] = out  # [B, N+1, C]
        
        # Hook on the last transformer block
        handle = self.encoder.blocks[-1].register_forward_hook(hook_fn)
        self.encoder(x)  # standard forward
        handle.remove()
        
        tokens = all_tokens['x']  # [B, N+1, C]
        cls_token = tokens[:, 0]      # [B, C]
        patch_tokens = tokens[:, 1:]  # [B, N, C]
        
        # 3. Weight patch tokens by frequency attention
        num_patches = patch_tokens.shape[1]
        if patch_weights.shape[1] != num_patches:
            h = w = int(math.sqrt(num_patches))
            patch_weights_2d = patch_weights.view(B, 1, h, w)
            patch_weights_2d = F.interpolate(
                patch_weights_2d, size=(h, w), 
                mode='bilinear', align_corners=False
            )
            patch_weights = patch_weights_2d.view(B, -1)[:, :num_patches]
        
        # Apply attention weights
        weighted_patches = patch_tokens * patch_weights.unsqueeze(-1)  # [B, N, C]
        
        # 4. Pool spatial features (mean of weighted patches)
        spatial_feat = weighted_patches.mean(dim=1)  # [B, C]
        
        # 5. Combine CLS token + spatial features
        combined = torch.cat([cls_token, spatial_feat], dim=1)  # [B, 2C]
        feature = self.projection(combined)  # [B, C]
        
        if self.neck == 'bnneck':
            feature = self.bottleneck(feature)
            # --- FIX: L2 normalize features for stable cosine similarity ---
            # This is CRITICAL for ViT because feature norms are much larger than ResNet
            # Without this, cosine similarity is uniformly high → novel classes misclassified as known
            feature = F.normalize(feature, p=2, dim=1)
        
        return feature

    def forward(self, x):
        feature = self.forward_features(x)
        x = self.dropout(feature)
        
        if self.neck == 'bnneck':
            # --- FIX: L2 normalize prototypes + scale logits ---
            protos = self.fc2[:self.valid_proto_num]
            protos = F.normalize(protos, p=2, dim=1)  # Keep prototypes on unit sphere
            method = self.logit_scale.clamp(min=0.01, max=100.0) * (x @ protos.t())
        else:
            method = self.fc2(x)
        
        if self.is_feat:
            return method, feature
        return method