"""
Feature Space Visualization for OWDFA-CAL

Two key experiments to verify the hypothesis:
  DINOv2 clusters by IDENTITY (semantic), not by GENERATOR (fingerprint).

Experiment 1: t-SNE Visualization
  - Extract features from ResNet50 and DINOv2 on the same test set
  - Color by generator label
  - If ResNet clusters by generator but DINOv2 clusters by identity,
    this explains Known ACC ↑ but Novel ACC ↓

Experiment 2: Face Masking
  - Mask/blur the face region (keep only background/noise)
  - If DINOv2 accuracy drops dramatically but ResNet stays stable,
    DINOv2 relies on identity semantics, not generator fingerprints
"""

import os
import sys
import argparse
import numpy as np

# Disable deterministic algorithms before importing torch/CAL
# (t-SNE uses non-deterministic operations that segfault with deterministic mode)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from loguru import logger
from PIL import Image

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import CAL modules (may set deterministic algorithms)
from dataset.owdfa_dataset import OWDFADataset, prepare_owdfa_samples
from dataset.owdfa_protocols import get_classes_from_protocol
from CAL.encoder.models import CAL_Classifier
from CAL.encoder.dino_models import DINO_Classifier

# Override deterministic settings that may cause segfault in sklearn
torch.use_deterministic_algorithms(False)
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False


# ===========================================================================
# Feature Extraction
# ===========================================================================
@torch.no_grad()
def extract_features(model, dataloader, device, max_samples=2000):
    """Extract features and labels from a model."""
    model.eval()
    all_features = []
    all_labels = []
    all_paths = []
    count = 0
    
    for batch in dataloader:
        if count >= max_samples:
            break
        
        imgs = batch['image'].to(device)
        labels = batch['target'].cpu().numpy()
        paths = batch.get('img_path', [''] * len(labels))
        
        # Get features
        if hasattr(model, 'forward_features'):
            feats = model.forward_features(imgs)
        else:
            feats = model(imgs)
        
        if isinstance(feats, tuple):
            feats = feats[1]  # (logits, features)
        
        all_features.append(feats.cpu().numpy())
        all_labels.extend(labels)
        if isinstance(paths, (list, tuple)):
            all_paths.extend(paths)
        else:
            all_paths.extend([''] * len(labels))
        count += len(labels)
    
    features = np.concatenate(all_features, axis=0)
    labels = np.array(all_labels[:len(features)])
    paths = all_paths[:len(features)]
    
    return features, labels, paths


# ===========================================================================
# Face Masking Transform
# ===========================================================================
class FaceMaskTransform:
    """Mask the face region with random noise or gray."""
    def __init__(self, mask_ratio=0.5, mask_type='gray'):
        self.mask_ratio = mask_ratio
        self.mask_type = mask_type
    
    def __call__(self, img_tensor):
        """img_tensor: [C, H, W] normalized tensor"""
        C, H, W = img_tensor.shape
        # Create center mask (face is typically in center)
        mask_h = int(H * self.mask_ratio)
        mask_w = int(W * self.mask_ratio)
        top = (H - mask_h) // 2
        left = (W - mask_w) // 2
        
        masked = img_tensor.clone()
        if self.mask_type == 'gray':
            # Fill with gray (0 in normalized space ≈ 0.5 in [0,1])
            masked[:, top:top+mask_h, left:left+mask_w] = 0.0
        elif self.mask_type == 'noise':
            # Fill with random noise
            noise = torch.randn_like(masked[:, top:top+mask_h, left:left+mask_w]) * 0.1
            masked[:, top:top+mask_h, left:left+mask_w] = noise
        elif self.mask_type == 'blur':
            # Simple box blur on face region
            region = masked[:, top:top+mask_h, left:left+mask_w].unsqueeze(0)
            kernel_size = 15
            padding = kernel_size // 2
            blurred = F.avg_pool2d(region, kernel_size, stride=1, padding=padding)
            masked[:, top:top+mask_h, left:left+mask_w] = blurred.squeeze(0)
        
        return masked


# ===========================================================================
# Dataset with Masking
# ===========================================================================
class MaskedDataset(torch.utils.data.Dataset):
    """Wrapper dataset that applies face masking."""
    def __init__(self, base_dataset, mask_transform=None):
        self.base_dataset = base_dataset
        self.mask_transform = mask_transform
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        item = self.base_dataset[idx]
        if self.mask_transform is not None and 'image' in item:
            item['image'] = self.mask_transform(item['image'])
        return item


# ===========================================================================
# Model Loading
# ===========================================================================
def load_resnet_model(ckpt_path, num_classes, device):
    """Load trained ResNet50 + CAL model from checkpoint."""
    # Create model with same config as training
    model = CAL_Classifier(
        encoder='resnet50',
        num_classes=num_classes,
        drop_rate=0.2,
        is_feat=True,
        neck='bnneck',
        pretrained=True,
    )
    
    if ckpt_path and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location='cpu')
        # Handle Lightning checkpoint format
        if 'state_dict' in ckpt:
            state_dict = {}
            for k, v in ckpt['state_dict'].items():
                new_k = k[8:] if k.startswith('encoder.') else k
                state_dict[new_k] = v
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            if missing:
                logger.warning(f"ResNet missing keys: {missing[:5]}...")
            if unexpected:
                logger.warning(f"ResNet unexpected keys: {unexpected[:5]}...")
        else:
            model.load_state_dict(ckpt, strict=False)
        logger.info(f"Loaded ResNet checkpoint from {ckpt_path}")
    else:
        logger.warning(f"ResNet checkpoint not found at {ckpt_path}, using pretrained only")
    
    model = model.to(device)
    model.eval()
    return model


def load_dino_model(ckpt_path, num_classes, device, img_size=336):
    """Load trained DINOv2 + CAL model from checkpoint.
    
    Auto-detects model version from checkpoint keys:
    - V1.5 (has fft_attn_module, projection) → use old architecture
    - V1.6 (has freq_branch, fusion_gate) → use new architecture
    """
    # First, inspect checkpoint to determine model version
    if ckpt_path and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location='cpu')
        state_dict = ckpt.get('state_dict', ckpt)
        has_fft_attn = any('fft_attn_module' in k for k in state_dict.keys())
        has_freq_branch = any('freq_branch' in k for k in state_dict.keys())
        
        if has_fft_attn and not has_freq_branch:
            # V1.5 architecture: use old model structure
            logger.info("Detected V1.5 checkpoint (fft_attn_module + projection)")
            model = _create_dino_v15(num_classes, img_size)
        else:
            # V1.6 architecture: use new model structure
            logger.info("Detected V1.6 checkpoint (freq_branch + fusion)")
            model = DINO_Classifier(
                encoder='vit_base_patch14_dinov2',
                num_classes=num_classes,
                drop_rate=0.2,
                is_feat=True,
                neck='bnneck',
                pretrained=True,
                img_size=img_size,
            )
        
        # Load state dict
        if 'state_dict' in ckpt:
            new_state_dict = {}
            for k, v in ckpt['state_dict'].items():
                new_k = k[8:] if k.startswith('encoder.') else k
                new_state_dict[new_k] = v
            missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
            if missing:
                logger.warning(f"DINO missing keys: {missing[:5]}...")
            if unexpected:
                logger.warning(f"DINO unexpected keys: {unexpected[:5]}...")
        else:
            model.load_state_dict(ckpt, strict=False)
        logger.info(f"Loaded DINO checkpoint from {ckpt_path}")
    else:
        logger.warning(f"DINO checkpoint not found at {ckpt_path}, using pretrained only")
        model = DINO_Classifier(
            encoder='vit_base_patch14_dinov2',
            num_classes=num_classes,
            drop_rate=0.2,
            is_feat=True,
            neck='bnneck',
            pretrained=True,
            img_size=img_size,
        )
    
    model = model.to(device)
    model.eval()
    return model


def _create_dino_v15(num_classes, img_size=336):
    """Create V1.5 DINO_Classifier (fft_attn_module + projection architecture)."""
    import timm
    from CAL.encoder.dino_models import weights_init_kaiming
    from torch_dct import dct_2d, idct_2d
    import torch.nn as nn
    import torch.nn.functional as F
    
    class ViTFrequencyAttention(nn.Module):
        """Frequency-domain attention for ViT patch token weighting (V1.4/V1.5)."""
        def __init__(self, in_channels=3, patch_size=14, img_size=336):
            super().__init__()
            self.patch_size = patch_size
            self.num_patches = (img_size // patch_size) ** 2
            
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
            
            self.patch_importance = nn.Parameter(torch.ones(1, 1, self.num_patches))
        
        def forward(self, x):
            B = x.shape[0]
            dct_feat = dct_2d(x)
            freq_weight = self.freq_attn(dct_feat)
            dct_mod = dct_feat * freq_weight
            attn_spatial = idct_2d(dct_mod)
            attn_map = attn_spatial.mean(dim=1, keepdim=True)
            h_grid = x.shape[2] // self.patch_size
            w_grid = x.shape[3] // self.patch_size
            attn_map = attn_map.view(B, 1, h_grid, self.patch_size, w_grid, self.patch_size)
            attn_map = attn_map.mean(dim=(3, 5))
            patch_weights = attn_map.view(B, -1)
            patch_weights = patch_weights * self.patch_importance.squeeze(1)
            patch_weights = torch.sigmoid(patch_weights)
            return patch_weights
    
    class DINO_Classifier_V15(nn.Module):
        def __init__(self, num_classes, img_size=336):
            super().__init__()
            self.num_classes = num_classes
            self.is_feat = True
            self.neck = 'bnneck'
            self.num_features = 768
            self.img_size = img_size
            
            # DINOv2 encoder
            self.encoder = timm.create_model(
                'vit_base_patch14_dinov2',
                pretrained=True,
                img_size=img_size,
                num_classes=0
            )
            
            # Freeze first 6 blocks
            num_blocks = len(self.encoder.blocks)
            for i in range(num_blocks - 6):
                for param in self.encoder.blocks[i].parameters():
                    param.requires_grad = False
            for param in self.encoder.patch_embed.parameters():
                param.requires_grad = False
            
            # Frequency attention module
            self.fft_attn_module = ViTFrequencyAttention(
                in_channels=3,
                patch_size=14,
                img_size=img_size
            )
            
            # Feature projection
            self.projection = nn.Sequential(
                nn.Linear(self.num_features * 2, self.num_features),
                nn.LayerNorm(self.num_features),
                nn.GELU(),
            )
            
            self.dropout = nn.Dropout(0.2)
            
            # BNNeck
            self.bottleneck = nn.BatchNorm1d(self.num_features)
            self.bottleneck.bias.requires_grad_(False)
            
            self.fc2 = nn.Parameter(torch.empty(num_classes, self.num_features))
            self.valid_proto_num = num_classes
            
            nn.init.normal_(self.fc2, std=0.01)
            self.bottleneck.apply(weights_init_kaiming)
            
            with torch.no_grad():
                self.fc2.data = F.normalize(self.fc2.data, p=2, dim=1)
            
            self.logit_scale = nn.Parameter(torch.ones(1) * 20.0)
        
        def forward_features(self, x):
            B = x.shape[0]
            
            # Get frequency attention weights
            patch_weights = self.fft_attn_module(x)  # [B, num_patches]
            
            # Get DINOv2 features
            all_tokens = {}
            def hook_fn(module, inp, out):
                all_tokens['x'] = out
            handle = self.encoder.blocks[-1].register_forward_hook(hook_fn)
            self.encoder(x)
            handle.remove()
            
            tokens = all_tokens['x']
            cls_token = tokens[:, 0]
            patch_tokens = tokens[:, 1:]
            
            # Apply frequency attention to patch tokens
            if patch_weights.shape[1] == patch_tokens.shape[1]:
                weighted_patches = patch_tokens * patch_weights.unsqueeze(-1)
                spatial_feat = weighted_patches.mean(dim=1)
            else:
                spatial_feat = patch_tokens.mean(dim=1)
            
            # Project combined features
            combined = torch.cat([cls_token, spatial_feat], dim=1)
            feature = self.projection(combined)
            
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
    
    model = DINO_Classifier_V15(num_classes, img_size)
    return model


# ===========================================================================
# t-SNE Visualization
# ===========================================================================
def plot_tsne(features, labels, label_names, title, save_path, perplexity=30):
    """Plot t-SNE visualization colored by generator label."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    # First reduce to 50 dims with PCA (avoids segfault on high-dim t-SNE)
    n_samples = len(features)
    if features.shape[1] > 50:
        logger.info(f"PCA: {features.shape[1]}d → 50d (preprocessing for t-SNE)")
        pca = PCA(n_components=50, random_state=42)
        features_pca = pca.fit_transform(features)
    else:
        features_pca = features
    
    logger.info(f"Computing t-SNE for {n_samples} samples...")
    # Use method='barnes_hut' which is more stable for large datasets
    tsne = TSNE(n_components=2, perplexity=min(perplexity, n_samples // 5), 
                random_state=42, n_iter=1000, method='barnes_hut',
                init='random')  # random init is more stable than pca init
    embedded = tsne.fit_transform(features_pca)
    
    # Get unique labels
    unique_labels = sorted(set(labels))
    n_labels = len(unique_labels)
    
    # Color map
    cmap = plt.cm.get_cmap('tab20', max(n_labels, 20))
    
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    
    for i, lbl in enumerate(unique_labels):
        mask = labels == lbl
        name = label_names.get(lbl, f"Class {lbl}")
        color = cmap(i % 20)
        ax.scatter(embedded[mask, 0], embedded[mask, 1], 
                   c=[color], label=name, s=8, alpha=0.6)
    
    ax.set_title(title, fontsize=14)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved t-SNE plot to {save_path}")


def plot_tsne_by_category(features, labels, label_names, title, save_path, perplexity=30):
    """Plot t-SNE colored by category (Real/Swap/Reenact/Edit/Generate)."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    # First reduce to 50 dims with PCA
    if features.shape[1] > 50:
        logger.info(f"PCA: {features.shape[1]}d → 50d (preprocessing for t-SNE)")
        pca = PCA(n_components=50, random_state=42)
        features_pca = pca.fit_transform(features)
    else:
        features_pca = features
    
    # Define category mapping
    category_map = {
        'Real': [0],
        'Swap': [1, 2, 3, 4, 5, 21, 22, 23, 24, 25],
        'Reenact': [6, 7, 8, 9, 10, 26, 27, 28, 29, 30, 40],
        'Edit': [11, 12, 13, 14, 15, 38, 39],
        'Generate': [16, 17, 18, 19, 20, 32, 33, 34, 35, 36, 37],
    }
    
    # Map each label to its category
    label_to_cat = {}
    for cat, lbls in category_map.items():
        for l in lbls:
            label_to_cat[l] = cat
    
    categories = []
    for l in labels:
        categories.append(label_to_cat.get(l, 'Other'))
    categories = np.array(categories)
    
    logger.info(f"Computing t-SNE for {len(features)} samples (by category)...")
    tsne = TSNE(n_components=2, perplexity=min(perplexity, len(features) // 5), 
                random_state=42, n_iter=1000, method='barnes_hut',
                init='random')
    embedded = tsne.fit_transform(features_pca)
    
    cat_colors = {
        'Real': 'green',
        'Swap': 'red',
        'Reenact': 'orange',
        'Edit': 'blue',
        'Generate': 'purple',
        'Other': 'gray',
    }
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 9))
    
    for cat in ['Real', 'Swap', 'Reenact', 'Edit', 'Generate', 'Other']:
        mask = categories == cat
        if mask.sum() == 0:
            continue
        ax.scatter(embedded[mask, 0], embedded[mask, 1],
                   c=cat_colors.get(cat, 'gray'), label=cat, s=10, alpha=0.6)
    
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved category t-SNE plot to {save_path}")


# ===========================================================================
# Accuracy Evaluation
# ===========================================================================
@torch.no_grad()
def evaluate_accuracy(model, dataloader, device, num_known=None):
    """Evaluate classification accuracy using same metrics as training.
    
    - Known ACC: direct_acc (pred == label)
    - Novel ACC: cluster_acc (Hungarian matching, allows label permutation)
    - All ACC: cluster_acc on all data
    """
    from CAL.utils.eval import direct_acc, cluster_acc
    
    model.eval()
    all_preds = []
    all_labels = []
    
    for batch in dataloader:
        imgs = batch['image'].to(device)
        labels = batch['target'].cpu().numpy()
        
        logits = model(imgs)
        if isinstance(logits, tuple):
            logits = logits[0]
        
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels)
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    if num_known is not None:
        known_mask = all_labels < num_known
        novel_mask = ~known_mask
        
        # Known ACC: direct accuracy (same as training)
        if known_mask.sum() > 0:
            known_acc = direct_acc(all_preds[known_mask], all_labels[known_mask])
        else:
            known_acc = 0.0
        
        # Novel ACC: cluster accuracy (Hungarian matching, same as training)
        if novel_mask.sum() > 0:
            novel_acc = cluster_acc(all_preds[novel_mask], all_labels[novel_mask])
            # Novel reject: fraction of novel samples predicted as novel (pred >= num_known)
            novel_reject = (all_preds[novel_mask] >= num_known).mean()
        else:
            novel_acc = 0.0
            novel_reject = 0.0
        
        # All ACC: cluster accuracy on all data
        all_acc = cluster_acc(all_preds, all_labels)
        
        return {'all_acc': all_acc, 'known_acc': known_acc, 'novel_acc': novel_acc, 'novel_reject': novel_reject}
    else:
        acc = (all_preds == all_labels).mean()
        return {'all_acc': acc}


# ===========================================================================
# Label Name Mapping
# ===========================================================================
def get_label_names():
    """Get mapping from label ID to generator name."""
    return {
        0: 'Real',
        1: 'Swap_Deepfakes', 2: 'Swap_FaceSwap', 3: 'Swap_DeepFaceLab',
        4: 'Swap_FaceShifter', 5: 'Swap_InsSwap', 6: 'Reenact_Face2Face',
        7: 'Reenact_Pix2PixHD', 8: 'Reenact_FOMM', 9: 'Reenact_ATVG-Net',
        10: 'Reenact_TalkingHead', 11: 'Edit_MaskGAN', 12: 'Edit_StarGAN2',
        13: 'Edit_SC-FEGAN', 14: 'Edit_FaceAPP', 15: 'Edit_StarGAN',
        16: 'Generate_StyleGAN2', 17: 'Generate_StyleGAN', 18: 'Generate_PGGAN',
        19: 'Generate_CycleGAN', 20: 'Generate_StyleGAN2_NIR',
        21: 'Swap_BlendFace', 22: 'Swap_UniFace', 23: 'Swap_MobileSwap',
        24: 'Swap_e4s', 25: 'Swap_FaceDancer', 26: 'Reenact_TPSMM',
        27: 'Reenact_NEReenact', 28: 'Reenact_PIRender', 29: 'Reenact_SadTalker',
        30: 'Reenact_DINet', 31: 'Reenact_HyperReenact',
        32: 'Generate_ProjGAN', 33: 'Generate_SD2.1', 34: 'Generate_IF',
        35: 'Generate_DALL-E', 36: 'Generate_DiT-XL', 37: 'Generate_SiT-XL',
        38: 'Edit_e4e', 39: 'Edit_HFGI', 40: 'Reenact_OneShot',
    }


# ===========================================================================
# Main
# ===========================================================================
def main():
    parser = argparse.ArgumentParser(description="Feature Space Visualization")
    parser.add_argument('--dataset_root', type=str, default='/home/lichuanlong/OWDFA-CAL/data')
    parser.add_argument('--predictor_path', type=str, default='/home/lichuanlong/OWDFA-CAL/data/shape_predictor_68_face_landmarks.dat')
    parser.add_argument('--protocol', type=int, default=1)
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--max_samples', type=int, default=2000, help='Max samples for t-SNE')
    parser.add_argument('--output_dir', type=str, default='visualization_results')
    parser.add_argument('--resnet_ckpt', type=str, default='', help='ResNet checkpoint path')
    parser.add_argument('--dino_ckpt', type=str, default='', help='DINO checkpoint path')
    parser.add_argument('--img_size_resnet', type=int, default=224)
    parser.add_argument('--img_size_dino', type=int, default=336)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--mask_ratio', type=float, default=0.5)
    parser.add_argument('--skip_tsne', action='store_true', help='Skip t-SNE (only do mask experiment)')
    parser.add_argument('--skip_mask', action='store_true', help='Skip mask experiment (only do t-SNE)')
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    label_names = get_label_names()
    
    # Get protocol classes
    known_classes, train_classes = get_classes_from_protocol(args.protocol)
    all_classes_in_protocol = sorted(set(train_classes))
    novel_classes = sorted(set(all_classes_in_protocol) - set(known_classes))
    # num_classes should match training config (41 for Protocol 1)
    num_classes = 41  # Fixed: matches training config
    
    # CRITICAL: Apply target_transform to remap labels to contiguous indices,
    # matching what training does (known classes first, then novel classes)
    unlabelled_classes = sorted(set(all_classes_in_protocol) - set(known_classes))
    target_xform_dict = {k: i for i, k in enumerate(list(known_classes) + unlabelled_classes)}
    target_transform = lambda x: target_xform_dict[x]
    num_known = len(known_classes)
    
    logger.info(f"Protocol {args.protocol}: Known={len(known_classes)}, Novel={len(novel_classes)}")
    logger.info(f"Known classes: {known_classes}")
    logger.info(f"Novel classes: {novel_classes}")
    logger.info(f"Target remap: e.g. class 3 -> {target_xform_dict[3]}, class 2 -> {target_xform_dict[2]}")
    
    # =========================================================================
    # Experiment 1: t-SNE Visualization
    # =========================================================================
    if not args.skip_tsne:
        logger.info("=" * 60)
        logger.info("Experiment 1: t-SNE Feature Visualization")
        logger.info("=" * 60)
        
        # --- ResNet50 features ---
        logger.info("Extracting ResNet50 features...")
        resnet_transform = T.Compose([
            T.Resize((args.img_size_resnet, args.img_size_resnet)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        resnet_dataset = OWDFADataset(
            root=args.dataset_root,
            train=False,
            known_classes=known_classes,
            train_classes=train_classes,
            seed=args.seed,
            transform=resnet_transform,
            target_transform=target_transform,
            crop_face=True,
            predictor_path=args.predictor_path,
        )
        
        # Subsample for t-SNE
        indices = np.random.RandomState(42).choice(
            len(resnet_dataset), min(args.max_samples, len(resnet_dataset)), replace=False
        )
        resnet_subset = Subset(resnet_dataset, indices)
        resnet_loader = DataLoader(resnet_subset, batch_size=args.batch_size, shuffle=False, num_workers=4)
        
        resnet_model = load_resnet_model(args.resnet_ckpt, num_classes, device)
        resnet_feats, resnet_labels, _ = extract_features(resnet_model, resnet_loader, device, args.max_samples)
        
        # Save features to file for separate plotting
        np.savez(os.path.join(args.output_dir, 'resnet_features.npz'), 
                 features=resnet_feats, labels=resnet_labels)
        logger.info(f"Saved ResNet features: {resnet_feats.shape}")
        
        # Plot ResNet t-SNE (by generator)
        plot_tsne(
            resnet_feats, resnet_labels, label_names,
            title="ResNet50 Features (colored by Generator)",
            save_path=os.path.join(args.output_dir, "resnet_tsne_generator.png"),
        )
        
        del resnet_model
        torch.cuda.empty_cache()
        
        # --- DINOv2 features ---
        logger.info("Extracting DINOv2 features...")
        dino_transform = T.Compose([
            T.Resize((args.img_size_dino, args.img_size_dino)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        dino_dataset = OWDFADataset(
            root=args.dataset_root,
            train=False,
            known_classes=known_classes,
            train_classes=train_classes,
            seed=args.seed,
            transform=dino_transform,
            target_transform=target_transform,
            crop_face=True,
            predictor_path=args.predictor_path,
        )
        
        dino_subset = Subset(dino_dataset, indices)
        dino_loader = DataLoader(dino_subset, batch_size=args.batch_size, shuffle=False, num_workers=4)
        
        dino_model = load_dino_model(args.dino_ckpt, num_classes, device, args.img_size_dino)
        dino_feats, dino_labels, _ = extract_features(dino_model, dino_loader, device, args.max_samples)
        
        # Save features to file
        np.savez(os.path.join(args.output_dir, 'dino_features.npz'),
                 features=dino_feats, labels=dino_labels)
        logger.info(f"Saved DINO features: {dino_feats.shape}")
        
        # Plot DINOv2 t-SNE (by generator)
        plot_tsne(
            dino_feats, dino_labels, label_names,
            title="DINOv2 Features (colored by Generator)",
            save_path=os.path.join(args.output_dir, "dino_tsne_generator.png"),
        )
        
        del dino_model
        torch.cuda.empty_cache()
        
        # --- Category plots (separate process to avoid segfault) ---
        logger.info("Generating category t-SNE plots...")
        # Reload saved features (clean memory state)
        resnet_data = np.load(os.path.join(args.output_dir, 'resnet_features.npz'))
        plot_tsne_by_category(
            resnet_data['features'], resnet_data['labels'], label_names,
            title="ResNet50 Features (colored by Category)",
            save_path=os.path.join(args.output_dir, "resnet_tsne_category.png"),
        )
        
        dino_data = np.load(os.path.join(args.output_dir, 'dino_features.npz'))
        plot_tsne_by_category(
            dino_data['features'], dino_data['labels'], label_names,
            title="DINOv2 Features (colored by Category)",
            save_path=os.path.join(args.output_dir, "dino_tsne_category.png"),
        )
    
    # =========================================================================
    # Experiment 2: Face Masking
    # =========================================================================
    if not args.skip_mask:
        logger.info("=" * 60)
        logger.info("Experiment 2: Face Masking Verification")
        logger.info("=" * 60)
        
        mask_results = {}
        
        # First, find indices of known-class samples for fair evaluation
        # Use dataset's internal targets list (no need to load images)
        base_dataset_for_index = OWDFADataset(
            root=args.dataset_root,
            train=False,
            known_classes=known_classes,
            train_classes=train_classes,
            seed=args.seed,
            transform=None,  # No transform needed for index collection
            crop_face=False,  # Skip face cropping for speed
            predictor_path=args.predictor_path,
        )
        
        # Collect known/novel indices from targets (fast, no image loading)
        known_set = set(known_classes)
        known_indices = [i for i, t in enumerate(base_dataset_for_index.targets) if t in known_set]
        novel_indices = [i for i, t in enumerate(base_dataset_for_index.targets) if t not in known_set]
        
        # Subsample for manageable evaluation
        rng = np.random.RandomState(42)
        if len(known_indices) > 3000:
            known_indices = rng.choice(known_indices, 3000, replace=False).tolist()
        if len(novel_indices) > 2000:
            novel_indices = rng.choice(novel_indices, 2000, replace=False).tolist()
        
        eval_indices = known_indices + novel_indices
        logger.info(f"Eval: {len(known_indices)} known + {len(novel_indices)} novel = {len(eval_indices)} total")
        
        for mask_type in ['none', 'gray', 'blur', 'noise']:
            logger.info(f"\n--- Mask type: {mask_type} ---")
            
            # --- ResNet50 ---
            resnet_transform = T.Compose([
                T.Resize((args.img_size_resnet, args.img_size_resnet)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            
            resnet_dataset = OWDFADataset(
                root=args.dataset_root,
                train=False,
                known_classes=known_classes,
                train_classes=train_classes,
                seed=args.seed,
                transform=resnet_transform,
                target_transform=target_transform,
                crop_face=True,
                predictor_path=args.predictor_path,
            )
            
            # Apply masking after transform
            if mask_type != 'none':
                mask_transform = FaceMaskTransform(mask_ratio=args.mask_ratio, mask_type=mask_type)
                resnet_dataset = MaskedDataset(resnet_dataset, mask_transform)
            
            resnet_subset = Subset(resnet_dataset, eval_indices)
            resnet_loader = DataLoader(resnet_subset, batch_size=args.batch_size, shuffle=False, num_workers=4)
            
            resnet_model = load_resnet_model(args.resnet_ckpt, num_classes, device)
            resnet_acc = evaluate_accuracy(resnet_model, resnet_loader, device, num_known=num_known)
            del resnet_model
            torch.cuda.empty_cache()
            
            # --- DINOv2 ---
            dino_transform = T.Compose([
                T.Resize((args.img_size_dino, args.img_size_dino)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            
            dino_dataset = OWDFADataset(
                root=args.dataset_root,
                train=False,
                known_classes=known_classes,
                train_classes=train_classes,
                seed=args.seed,
                transform=dino_transform,
                target_transform=target_transform,
                crop_face=True,
                predictor_path=args.predictor_path,
            )
            
            if mask_type != 'none':
                mask_transform = FaceMaskTransform(mask_ratio=args.mask_ratio, mask_type=mask_type)
                dino_dataset = MaskedDataset(dino_dataset, mask_transform)
            
            dino_subset = Subset(dino_dataset, eval_indices)
            dino_loader = DataLoader(dino_subset, batch_size=args.batch_size, shuffle=False, num_workers=4)
            
            dino_model = load_dino_model(args.dino_ckpt, num_classes, device, args.img_size_dino)
            dino_acc = evaluate_accuracy(dino_model, dino_loader, device, num_known=num_known)
            del dino_model
            torch.cuda.empty_cache()
            
            mask_results[mask_type] = {
                'resnet': resnet_acc,
                'dino': dino_acc,
            }
            
            logger.info(f"  ResNet50: Known={resnet_acc.get('known_acc', 0):.4f}, Novel={resnet_acc.get('novel_acc', 0):.4f}")
            logger.info(f"  DINOv2:   Known={dino_acc.get('known_acc', 0):.4f}, Novel={dino_acc.get('novel_acc', 0):.4f}")
        
        # =========================================================================
        # Summary Table
        # =========================================================================
        logger.info("\n" + "=" * 60)
        logger.info("FACE MASKING EXPERIMENT SUMMARY")
        logger.info("=" * 60)
        logger.info(f"{'Mask':<10} {'Model':<10} {'Known ACC':<12} {'Known Drop':<12} {'Novel ACC':<12} {'Novel Rej':<12}")
        logger.info("-" * 68)
        
        baseline_known = {
            'resnet': mask_results['none']['resnet'].get('known_acc', 0),
            'dino': mask_results['none']['dino'].get('known_acc', 0),
        }
        
        for mask_type in ['none', 'gray', 'blur', 'noise']:
            for model_name in ['resnet', 'dino']:
                r = mask_results[mask_type][model_name]
                ka = r.get('known_acc', 0)
                na = r.get('novel_acc', 0)
                nr = r.get('novel_reject', 0)
                drop = baseline_known[model_name] - ka if mask_type != 'none' else 0.0
                logger.info(f"{mask_type:<10} {model_name:<10} {ka:<12.4f} {drop:<12.4f} {na:<12.4f} {nr:<12.4f}")
            logger.info("-" * 68)
        
        # Key finding: relative drop comparison
        if baseline_known['resnet'] > 0 and baseline_known['dino'] > 0:
            logger.info("\n=== KEY FINDING: Known ACC relative drop ===")
            for mask_type in ['gray', 'blur', 'noise']:
                resnet_drop = (baseline_known['resnet'] - mask_results[mask_type]['resnet'].get('known_acc', 0)) / baseline_known['resnet'] * 100
                dino_drop = (baseline_known['dino'] - mask_results[mask_type]['dino'].get('known_acc', 0)) / baseline_known['dino'] * 100
                logger.info(f"  {mask_type}: ResNet drop={resnet_drop:.1f}%, DINO drop={dino_drop:.1f}%")
                if dino_drop > resnet_drop + 10:
                    logger.info(f"  >>> DINO drops MORE → relies on identity/semantic info")
                elif resnet_drop > dino_drop + 10:
                    logger.info(f"  >>> ResNet drops MORE → relies on face region for forensics")
                else:
                    logger.info(f"  >>> Similar drop → both use similar info")
        
        # Save results
        import json
        with open(os.path.join(args.output_dir, 'mask_results.json'), 'w') as f:
            json.dump(mask_results, f, indent=2, default=str)
        logger.info(f"Results saved to {args.output_dir}/mask_results.json")
        
        # Plot comparison bar chart - focus on Known ACC
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            mask_types = ['none', 'gray', 'blur', 'noise']
            
            # Plot 1: Known ACC
            resnet_known = [mask_results[m]['resnet'].get('known_acc', 0) for m in mask_types]
            dino_known = [mask_results[m]['dino'].get('known_acc', 0) for m in mask_types]
            
            x = np.arange(len(mask_types))
            width = 0.35
            
            axes[0].bar(x - width/2, resnet_known, width, label='ResNet50', color='steelblue')
            axes[0].bar(x + width/2, dino_known, width, label='DINOv2', color='coral')
            axes[0].set_xlabel('Mask Type')
            axes[0].set_ylabel('Known ACC')
            axes[0].set_xticks(x)
            axes[0].set_xticklabels(mask_types)
            axes[0].legend()
            axes[0].set_title('Known Class Accuracy')
            
            # Plot 2: Relative drop from baseline
            resnet_drops = [0] + [(baseline_known['resnet'] - mask_results[m]['resnet'].get('known_acc', 0)) / max(baseline_known['resnet'], 1e-6) * 100 for m in mask_types[1:]]
            dino_drops = [0] + [(baseline_known['dino'] - mask_results[m]['dino'].get('known_acc', 0)) / max(baseline_known['dino'], 1e-6) * 100 for m in mask_types[1:]]
            
            axes[1].bar(x - width/2, resnet_drops, width, label='ResNet50', color='steelblue')
            axes[1].bar(x + width/2, dino_drops, width, label='DINOv2', color='coral')
            axes[1].set_xlabel('Mask Type')
            axes[1].set_ylabel('Relative Drop (%)')
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(mask_types)
            axes[1].legend()
            axes[1].set_title('Known ACC Relative Drop')
            
            plt.suptitle('Face Masking: Does DINOv2 Rely on Identity Semantics?', fontsize=14)
            plt.tight_layout()
            plt.savefig(os.path.join(args.output_dir, 'mask_comparison.png'), dpi=150)
            plt.close()
            logger.info(f"Bar chart saved to {args.output_dir}/mask_comparison.png")
        except Exception as e:
            logger.warning(f"Failed to plot bar chart: {e}")


if __name__ == '__main__':
    main()
