"""
Enhanced DINOv2 Classifier for CAL-OWDFA.

V2.0-Freq: Frequency-Domain Inductive Bias for ViT
- Adds SRM / DCT / High-pass preprocessing BEFORE ViT patch embedding
- Hypothesis: ViT's patch embedding discards high-freq info (generator fingerprints,
  interpolation artifacts, local noise). CNN's 3x3 conv naturally preserves these.
- By injecting frequency-domain features at input, ViT gets the "CNN inductive bias"
  it needs for deepfake attribution.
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
# Frequency-Domain Preprocessing Modules
# ---------------------------------------------------------------------------

class SRMFilter(nn.Module):
    """
    Spatial Rich Model (SRM) high-pass filters from steganalysis.
    
    SRM uses a set of fixed linear filters to extract noise residuals.
    These residuals are extremely sensitive to:
    - Embedding artifacts (steganography)
    - Generator noise (GAN fingerprints)
    - Interpolation artifacts (deepfake blending)
    
    The 30 SRM filters cover diverse edge/texture patterns at pixel level,
    which is exactly what deepfake attribution needs but ViT's 14x14 patch
    embedding destroys.
    """
    def __init__(self, out_channels=9):
        super().__init__()
        # Core SRM filter kernels (5x5, 3x3) - most important ones
        # 1st-order difference filters (3x3)
        srm_filters = torch.zeros(9, 1, 5, 5)
        
        # Filter 0: horizontal edge (1st order)
        srm_filters[0, 0] = torch.tensor([
            [ 0,  0,  0,  0,  0],
            [ 0,  0,  0,  0,  0],
            [-1,  0,  1,  0,  0],
            [ 0,  0,  0,  0,  0],
            [ 0,  0,  0,  0,  0]
        ]).float()
        
        # Filter 1: vertical edge (1st order)
        srm_filters[1, 0] = torch.tensor([
            [ 0,  0, -1,  0,  0],
            [ 0,  0,  0,  0,  0],
            [ 0,  0,  1,  0,  0],
            [ 0,  0,  0,  0,  0],
            [ 0,  0,  0,  0,  0]
        ]).float()
        
        # Filter 2: diagonal (1st order)
        srm_filters[2, 0] = torch.tensor([
            [-1,  0,  0,  0,  0],
            [ 0,  0,  0,  0,  0],
            [ 0,  0,  1,  0,  0],
            [ 0,  0,  0,  0,  0],
            [ 0,  0,  0,  0,  0]
        ]).float()
        
        # Filter 3: anti-diagonal (1st order)
        srm_filters[3, 0] = torch.tensor([
            [ 0,  0,  0,  0, -1],
            [ 0,  0,  0,  0,  0],
            [ 0,  0,  1,  0,  0],
            [ 0,  0,  0,  0,  0],
            [ 0,  0,  0,  0,  0]
        ]).float()
        
        # Filter 4: Laplacian (2nd order, omnidirectional edge)
        srm_filters[4, 0] = torch.tensor([
            [ 0,  0,  0,  0,  0],
            [ 0, -1, -1, -1,  0],
            [ 0, -1,  4, -1,  0],
            [ 0, -1, -1, -1,  0],
            [ 0,  0,  0,  0,  0]
        ]).float()
        
        # Filter 5: square (2x2 center-surround)
        srm_filters[5, 0] = torch.tensor([
            [ 0,  0,  0,  0,  0],
            [ 0, -1,  1,  0,  0],
            [ 0,  1, -1,  0,  0],
            [ 0,  0,  0,  0,  0],
            [ 0,  0,  0,  0,  0]
        ]).float()
        
        # Filter 6: 3x3 LoG-like (Laplacian of Gaussian approximation)
        srm_filters[6, 0] = torch.tensor([
            [ 0,  0,  0,  0,  0],
            [ 0, -1, -1, -1,  0],
            [ 0, -1,  8, -1,  0],
            [ 0, -1, -1, -1,  0],
            [ 0,  0,  0,  0,  0]
        ]).float()
        
        # Filter 7: horizontal 2nd-order difference
        srm_filters[7, 0] = torch.tensor([
            [ 0,  0,  0,  0,  0],
            [ 0,  0,  0,  0,  0],
            [ 1, -2,  1,  0,  0],
            [ 0,  0,  0,  0,  0],
            [ 0,  0,  0,  0,  0]
        ]).float()
        
        # Filter 8: vertical 2nd-order difference
        srm_filters[8, 0] = torch.tensor([
            [ 0,  0,  1,  0,  0],
            [ 0,  0, -2,  0,  0],
            [ 0,  0,  1,  0,  0],
            [ 0,  0,  0,  0,  0],
            [ 0,  0,  0,  0,  0]
        ]).float()
        
        # Apply same filters to each RGB channel
        self.register_buffer('filters', srm_filters.repeat(1, 3, 1, 1))  # [9, 3, 5, 5]
        self.out_channels = out_channels
        
        # Learnable projection: 9 SRM responses -> out_channels
        self.projection = nn.Sequential(
            nn.Conv2d(9, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        """
        Args:
            x: input image [B, 3, H, W]
        Returns:
            freq_feat: high-frequency residual features [B, out_channels, H, W]
        """
        # Apply SRM filters (fixed, no gradient)
        residuals = F.conv2d(x, self.filters, padding=2)  # [B, 9, H, W]
        # Project to desired channel count
        freq_feat = self.projection(residuals)  # [B, out_channels, H, W]
        return freq_feat


class DCTFrequencyModule(nn.Module):
    """
    DCT-based frequency domain preprocessing.
    
    Converts image to DCT domain, enhances high-frequency components,
    then projects back to spatial domain as additional feature channels.
    This gives the ViT explicit access to frequency information that
    its 14x14 patch embedding would otherwise discard.
    """
    def __init__(self, in_channels=3, out_channels=9, high_ratio=0.5):
        super().__init__()
        self.high_ratio = high_ratio
        
        # Learnable frequency mask: which frequency bands to enhance
        # Initialized to emphasize high frequencies
        self.freq_mask = nn.Parameter(torch.ones(1) * 0.5)
        
        # High-frequency band selector (learnable threshold)
        self.hf_weight = nn.Parameter(torch.tensor(2.0))  # amplify high freq
        
        # Projection from frequency-enhanced features
        self.projection = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        """
        Args:
            x: input image [B, 3, H, W]
        Returns:
            freq_feat: DCT-enhanced features [B, out_channels, H, W]
        """
        B, C, H, W = x.shape
        
        # 1. DCT transform
        dct_feat = dct_2d(x)  # [B, 3, H, W]
        
        # 2. Separate low and high frequency
        # Create frequency mask: high frequencies are in the lower-right of DCT
        h_idx = torch.arange(H, device=x.device).float()
        w_idx = torch.arange(W, device=x.device).float()
        h_dist = (h_idx - H/2).abs() / (H/2)  # 0 at DC, 1 at Nyquist
        w_dist = (w_idx - W/2).abs() / (W/2)
        freq_dist = torch.min(h_dist.unsqueeze(1), w_dist.unsqueeze(0))  # [H, W]
        high_freq_mask = (freq_dist > self.high_ratio).float()
        
        # 3. Enhance high-frequency components
        dct_high = dct_feat * high_freq_mask.unsqueeze(0).unsqueeze(0)  # [B, 3, H, W]
        dct_enhanced = dct_feat + self.hf_weight * dct_high
        
        # 4. iDCT back to spatial domain
        spatial_enhanced = idct_2d(dct_enhanced)  # [B, 3, H, W]
        
        # 5. Also get high-freq residual in spatial domain
        spatial_high = idct_2d(dct_high)  # [B, 3, H, W]
        
        # 6. Concatenate and project
        combined = torch.cat([spatial_enhanced, spatial_high], dim=1)  # [B, 6, H, W]
        freq_feat = self.projection(combined)  # [B, out_channels, H, W]
        
        return freq_feat


class HighPassFilter(nn.Module):
    """
    Learnable high-pass filter that extracts noise residuals.
    
    Uses a fixed Laplacian-like kernel to extract edges/noise,
    plus a learnable 3x3 conv to adapt the filter for deepfake artifacts.
    """
    def __init__(self, in_channels=3, out_channels=9):
        super().__init__()
        
        # Fixed Laplacian high-pass kernel
        laplacian = torch.tensor([
            [0, -1, 0],
            [-1, 4, -1],
            [0, -1, 0]
        ]).float().unsqueeze(0).unsqueeze(0)
        self.register_buffer('laplacian', laplacian.repeat(in_channels, 1, 1, 1))
        
        # Learnable residual filter (initialized near identity minus local mean)
        self.learnable_filter = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        # Initialize to extract high-freq residual
        nn.init.kaiming_normal_(self.learnable_filter.weight)
        
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        """
        Args:
            x: input image [B, 3, H, W]
        Returns:
            freq_feat: high-frequency features [B, out_channels, H, W]
        """
        # Fixed Laplacian residual
        laplacian_residual = F.conv2d(x, self.laplacian, padding=1, groups=3)  # [B, 3, H, W]
        
        # Learnable filter
        learned_feat = self.learnable_filter(x)  # [B, out_channels, H, W]
        
        # Add Laplacian to first 3 channels of learned features
        learned_feat[:, :3] = learned_feat[:, :3] + laplacian_residual
        out = self.relu(self.bn(learned_feat))
        
        return out


class FrequencyPreprocessor(nn.Module):
    """
    Combined frequency-domain preprocessing for ViT.
    
    Takes raw RGB image, extracts frequency-domain features using
    multiple filters (SRM + DCT + HighPass), and fuses them with
    the original RGB before feeding into ViT.
    
    This compensates for ViT's inductive bias mismatch with deepfake
    attribution: patch embedding's 14x14 linear projection destroys
    the high-frequency generator fingerprints that CNN's 3x3 conv
    naturally preserves.
    """
    def __init__(self, in_channels=3, out_channels=3, img_size=336, 
                 use_srm=True, use_dct=True, use_highpass=True):
        super().__init__()
        
        self.use_srm = use_srm
        self.use_dct = use_dct
        self.use_highpass = use_highpass
        
        # Count active modules
        num_modules = sum([use_srm, use_dct, use_highpass])
        assert num_modules > 0, "At least one frequency module must be enabled"
        
        freq_channels = 0
        if use_srm:
            self.srm = SRMFilter(out_channels=9)
            freq_channels += 9
        if use_dct:
            self.dct_module = DCTFrequencyModule(in_channels=in_channels, out_channels=9)
            freq_channels += 9
        if use_highpass:
            self.highpass = HighPassFilter(in_channels=in_channels, out_channels=9)
            freq_channels += 9
        
        # Fusion: combine original RGB + all frequency features -> 3 channels
        # Input: [B, 3 + freq_channels, H, W] -> Output: [B, 3, H, W]
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels + freq_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, out_channels, kernel_size=1),
            nn.Sigmoid()  # Output as attention-like modulation [0, 1]
        )
        
        # Learnable blend factor: how much frequency info to inject
        # Start with 0.1 (10% freq modulation) to not disrupt pretrained features
        self.blend_alpha = nn.Parameter(torch.tensor(0.1))
        
        logger.info(
            f'FrequencyPreprocessor: SRM={use_srm}, DCT={use_dct}, HighPass={use_highpass}, '
            f'freq_channels={freq_channels}, blend_alpha=0.1 (learnable)'
        )
    
    def forward(self, x):
        """
        Args:
            x: input image [B, 3, H, W]
        Returns:
            enhanced_x: frequency-enhanced image [B, 3, H, W]
        """
        freq_feats = []
        
        if self.use_srm:
            freq_feats.append(self.srm(x))
        if self.use_dct:
            freq_feats.append(self.dct_module(x))
        if self.use_highpass:
            freq_feats.append(self.highpass(x))
        
        # Concatenate all frequency features
        all_freq = torch.cat(freq_feats, dim=1)  # [B, freq_channels, H, W]
        
        # Fuse with original RGB
        combined = torch.cat([x, all_freq], dim=1)  # [B, 3+freq_channels, H, W]
        modulation = self.fusion(combined)  # [B, 3, H, W]
        
        # Residual modulation: x * (1 + alpha * modulation)
        # alpha is learnable, starts small (0.1) so pretrained features are preserved
        alpha = torch.sigmoid(self.blend_alpha)  # keep in [0, 1]
        enhanced_x = x * (1.0 + alpha * (modulation - 0.5))  # center modulation around identity
        
        return enhanced_x


# ---------------------------------------------------------------------------
# Legacy ViT-compatible Frequency Attention Module (kept for backward compat)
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
    
    Supports two modes (controlled by `use_input_freq` parameter):
    
    V2.0-Freq (use_input_freq=True): Input-level frequency preprocessing
      Image → FrequencyPreprocessor → ViT → Classifier
      - FrequencyPreprocessor (SRM/DCT/HighPass) BEFORE ViT
      - Only last ViT block trainable
    
    V3.0-DCT (use_input_freq=False): Feature-level DCTAttention (same as ResNet)
      Image → ViT → DCTAttention → Classifier
      - DCTAttention on original image, applied to ViT feature
      - All ViT blocks frozen
    
    Structure comparison:
    - ResNet+DCT: Image → ResNet Backbone → Feature → DCTAttention → Classifier
    - DINO+DCT:   Image → ViT Backbone → Feature → DCTAttention → Classifier
    - DINO+Freq:  Image → FreqPreprocessor → ViT → Classifier
    """
    def __init__(self,
                 encoder='vit_base_patch14_dinov2',
                 num_classes=20,
                 drop_rate=0.2,
                 is_feat=False,
                 neck='no',
                 pretrained=False,
                 use_input_freq=False,  # True: V2.0-Freq, False: V3.0-DCT
                 freeze_all_blocks=True,  # True: freeze all ViT blocks, False: keep last block trainable
                 **kwargs) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.drop_rate = drop_rate
        self.is_feat = is_feat
        self.neck = neck
        self.use_input_freq = use_input_freq
        self.freeze_all_blocks = freeze_all_blocks
        
        # Extract img_size from kwargs (default 336 for DINOv2, must be multiple of 14)
        img_size = kwargs.pop('img_size', 336)
        
        # --- V2.0-Freq: Input-level frequency preprocessing ---
        if self.use_input_freq:
            self.freq_preprocessor = FrequencyPreprocessor(
                in_channels=3, 
                out_channels=3, 
                img_size=img_size,
                use_srm=True,
                use_dct=True,
                use_highpass=True,
            )
            logger.info(f'DINO_Classifier V2.0-Freq: FrequencyPreprocessor on input (SRM+DCT+HighPass)')
        
        # Create DINOv2 model from timm
        self.encoder = timm.create_model(
            encoder, 
            pretrained=pretrained, 
            img_size=img_size,
            num_classes=0  # Remove classification head, use as feature extractor
        )
        
        # --- V3.0-DCT: Feature-level DCTAttention (same as ResNet) ---
        if not self.use_input_freq:
            from CAL.encoder.models import DCTAttention
            self.fft_attn_module = DCTAttention(in_channels=3)
            logger.info(f'DINO_Classifier V3.0-DCT: DCTAttention on ViT feature (same as ResNet)')
        else:
            self.fft_attn_module = None
        
        # Freeze strategy depends on mode
        num_blocks = len(self.encoder.blocks)
        if self.use_input_freq:
            # V2.0-Freq: freeze first 11 blocks, only last block trainable
            freeze_blocks = num_blocks - 1
            for i in range(freeze_blocks):
                for param in self.encoder.blocks[i].parameters():
                    param.requires_grad = False
            # Freeze patch_embed, keep pos_embed trainable
            for param in self.encoder.patch_embed.parameters():
                param.requires_grad = False
            logger.info(f'DINO_Classifier V2.0-Freq: Frozen first {freeze_blocks}/{num_blocks} ViT blocks + patch_embed (last block trainable)')
        else:
            # V3.0-DCT
            if self.freeze_all_blocks:
                # Freeze all ViT blocks
                for i in range(num_blocks):
                    for param in self.encoder.blocks[i].parameters():
                        param.requires_grad = False
                for param in self.encoder.patch_embed.parameters():
                    param.requires_grad = False
                if hasattr(self.encoder, 'pos_embed') and self.encoder.pos_embed is not None:
                    self.encoder.pos_embed.requires_grad = False
                logger.info(f'DINO_Classifier V3.0-DCT: Frozen all {num_blocks} ViT blocks + patch_embed + pos_embed')
            else:
                # V3.0-DCT + last block trainable
                freeze_blocks = num_blocks - 1
                for i in range(freeze_blocks):
                    for param in self.encoder.blocks[i].parameters():
                        param.requires_grad = False
                for param in self.encoder.patch_embed.parameters():
                    param.requires_grad = False
                logger.info(f'DINO_Classifier V3.0-DCT: Frozen first {freeze_blocks}/{num_blocks} ViT blocks + patch_embed (last block trainable + DCTAttention)')
        
        # DINOv2 feature dimension (768 for vit_base)
        self.num_features = self.encoder.num_features
        self.img_size = img_size
        
        # Pooling to reduce spatial dimensions for DCTAttention
        # ViT output: [B, num_patches+1, C] -> reshape to [B, C, H', W']
        self.feat_pool = nn.AdaptiveAvgPool2d((8, 8))  # Match DCTAttention target size
        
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
            
            # logit_scale=20.0 → higher confidence → more pseudo labels pass gamma threshold
            self.logit_scale = nn.Parameter(torch.ones(1) * 20.0)
            
            mode_str = 'V2.0-Freq' if self.use_input_freq else 'V3.0-DCT'
            logger.info(f'DINO_Classifier {mode_str}: BNNeck + L2 norm + logit_scale=20.0')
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
        Extract features from DINOv2 backbone.
        
        Two modes:
        - V2.0-Freq (use_input_freq=True): Image → FreqPreprocessor → ViT → Classifier
        - V3.0-DCT (use_input_freq=False): Image → ViT → DCTAttention → Classifier
          (Uses patch tokens reshaped to spatial feature map, NOT just CLS token)
        """
        x_original = x  # Save original for DCTAttention
        
        # V2.0-Freq: Apply frequency preprocessing before ViT
        if self.use_input_freq and hasattr(self, 'freq_preprocessor'):
            x = self.freq_preprocessor(x)  # [B, 3, H, W] enhanced with freq info
        
        # V3.0-DCT: Need patch tokens for spatial feature reweighting
        if not self.use_input_freq and self.fft_attn_module is not None:
            # Forward through ViT, get all tokens (not just CLS)
            B = x.shape[0]
            tokens = self.encoder.forward_features(x)  # [B, num_patches+1, C]
            
            # Separate CLS token and patch tokens
            cls_token = tokens[:, 0]  # [B, C]
            patch_tokens = tokens[:, 1:]  # [B, num_patches, C]
            
            # Reshape patch tokens to spatial feature map
            num_patches = patch_tokens.shape[1]
            h = w = int(num_patches ** 0.5)  # e.g. 336/14=24 → 24x24
            featuremap = patch_tokens.reshape(B, h, w, -1).permute(0, 3, 1, 2)  # [B, C, h, w]
            
            # Apply DCTAttention (same as ResNet: spatial reweighting)
            fft_attn = self.fft_attn_module(x_original)  # [B, 1, 8, 8]
            if fft_attn.shape[-2:] != featuremap.shape[-2:]:
                fft_attn = F.interpolate(fft_attn, size=featuremap.shape[-2:], mode='bilinear', align_corners=False)
            featuremap = featuremap * fft_attn  # Spatial reweighting (same as ResNet!)
            
            # Pool spatially to get final feature
            feature = featuremap.mean(dim=[2, 3])  # [B, C] - global average pooling
        else:
            # V2.0-Freq: just use CLS token
            feature = self.encoder(x)  # [B, C]
        
        if self.neck == 'bnneck':
            feature = self.bottleneck(feature)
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