#!/bin/bash
# =============================================================================
# DINOv2 Patch-Only + CAL V2.0 Training Script
#
# Key insight:
#   CLS token in ViT captures global semantics (identity bias) → harmful for
#   open-set generator attribution. Patch tokens retain local spatial features
#   (edges, textures, noise patterns) → better for generator fingerprint detection.
#
# V2.0 changes from V1.9:
#   - Discard CLS token entirely
#   - Reshape patch tokens [B, N, C] → [B, C, H, W] (2D feature map)
#   - AdaptiveAvgPool2d → BNNeck → prototypes
#   - Single-branch design (no scene/identity disentanglement)
#   - This makes ViT behave like a CNN with spatial feature maps
#
# Architecture:
#   RGB image → DINOv2 ViT → patch tokens [B, 576, 768]
#     → reshape → [B, 768, 24, 24] → pool → BNNeck → logits
#
# Why this should work:
#   1. DINOv2 patch tokens already encode rich local features (used for
#      segmentation, depth estimation in DINO literature)
#   2. CLS token is the source of semantic/identity bias
#   3. 2D feature map preserves spatial structure → better for local patterns
#   4. CNN-like pipeline (feature map → pool → classify) is proven for forgery
# =============================================================================

source ~/miniconda3/etc/profile.d/conda.sh
conda activate owdfa

export HF_ENDPOINT=https://hf-mirror.com

CONFIG_VALUES=$(python -c "
from config import dataset_root, predictor_path
print(f'--dataset_root={dataset_root}')
print(f'--predictor_path={predictor_path}')
" | tr '\n' ' ')

# =============================================================================
# Protocol 1: Cross-manipulation
# =============================================================================
echo "===== Protocol 1: DINOv2 Patch-Only + CAL V2.0 ====="
CUDA_VISIBLE_DEVICES=3 python train.py \
 --model_name DINO_Patch_Classifier \
 --model_encoder vit_base_patch14_dinov2 \
 --model_pretrained \
 --model_neck bnneck \
 --image_size 336 \
 --batch_size 20 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name DINO_Patch_CAL_Protocol1_seed2025 \
 --teacher_temp 0.15 \
 --student_temp 1.0 \
 --ccr_weight 0.12 \
 --seed 2025 \
 --pseudo_epohcs 2 \
 --gamma 0.75 \
 --model_num_classes 41 \
 --protocol 1 \
 --optimizer_name AdamW \
 --optimizer_lr 5e-5 \
 --optimizer_weight_decay 0.05 \
 --scheduler_name CosineAnnealingLR \
 --scheduler_T_max 50 \
 --scheduler_eta_min 1e-6 \
 --scheduler_warmup_epochs 5 \
 $CONFIG_VALUES

# =============================================================================
# Protocol 2: Cross-dataset
# =============================================================================
echo "===== Protocol 2: DINOv2 Patch-Only + CAL V2.0 ====="
CUDA_VISIBLE_DEVICES=3 python train.py \
 --model_name DINO_Patch_Classifier \
 --model_encoder vit_base_patch14_dinov2 \
 --model_pretrained \
 --model_neck bnneck \
 --image_size 336 \
 --batch_size 20 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name DINO_Patch_CAL_Protocol2_seed2025 \
 --teacher_temp 0.15 \
 --student_temp 1.0 \
 --ccr_weight 0.12 \
 --seed 2025 \
 --pseudo_epohcs 2 \
 --gamma 0.75 \
 --model_num_classes 41 \
 --protocol 2 \
 --optimizer_name AdamW \
 --optimizer_lr 5e-5 \
 --optimizer_weight_decay 0.05 \
 --scheduler_name CosineAnnealingLR \
 --scheduler_T_max 50 \
 --scheduler_eta_min 1e-6 \
 --scheduler_warmup_epochs 5 \
 $CONFIG_VALUES

# =============================================================================
# Protocol 3: Cross-manipulation + Cross-dataset
# =============================================================================
echo "===== Protocol 3: DINOv2 Patch-Only + CAL V2.0 ====="
CUDA_VISIBLE_DEVICES=3 python train.py \
 --model_name DINO_Patch_Classifier \
 --model_encoder vit_base_patch14_dinov2 \
 --model_pretrained \
 --model_neck bnneck \
 --image_size 336 \
 --batch_size 20 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name DINO_Patch_CAL_Protocol3_seed2025 \
 --teacher_temp 0.15 \
 --student_temp 1.0 \
 --ccr_weight 0.12 \
 --seed 2025 \
 --pseudo_epohcs 2 \
 --gamma 0.75 \
 --model_num_classes 41 \
 --protocol 3 \
 --optimizer_name AdamW \
 --optimizer_lr 5e-5 \
 --optimizer_weight_decay 0.05 \
 --scheduler_name CosineAnnealingLR \
 --scheduler_T_max 50 \
 --scheduler_eta_min 1e-6 \
 --scheduler_warmup_epochs 5 \
 $CONFIG_VALUES

echo "===== All DINOv2 Patch-Only + CAL training completed! ====="