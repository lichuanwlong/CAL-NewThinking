#!/bin/bash
# =============================================================================
# DINOv2 + CAL V1.9 Training Script - Scene/Identity Disentanglement
#
# V1.9 key changes from V1.8:
# 1. NEW: Scene/Identity disentanglement (both from DINOv2 features)
#    - Scene branch: global background (mean pooling of patch tokens)
#    - Identity branch: foreground face (CLS + attention-weighted)
# 2. NEW: Orthogonal constraint loss
#    - L_orth = ||feat_scene^T @ feat_identity||_F^2
#    - Forces features to be independent
# 3. NEW: Inference uses ONLY identity branch
#    - Scene branch discarded at inference
#    - Avoids fusion weight issues
# 4. NEW: Scene branch auxiliary loss (weight 0.3)
#
# V1.8 problems that V1.9 fixes:
# - GRL didn't help because DINOv2 features are inherently semantic
# - Fixed alpha=0.5 still had issues
# - Frequency branch was too weak
#
# V1.9 approach:
# - Disentangle within DINOv2 feature space
# - Scene = background context, Identity = face/texture
# - Orthogonal constraint forces independence
# - Only identity branch used for classification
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
echo "===== Protocol 1: DINOv2 + CAL V1.9 (Scene/Identity Disentanglement) ====="
CUDA_VISIBLE_DEVICES=2 python train.py \
 --model_name DINO_Classifier \
 --model_encoder vit_base_patch14_dinov2 \
 --model_pretrained \
 --model_neck bnneck \
 --image_size 336 \
 --batch_size 20 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name DINO_CAL_V19_Protocol1_seed2025 \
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
echo "===== Protocol 2: DINOv2 + CAL V1.9 (Scene/Identity Disentanglement) ====="
CUDA_VISIBLE_DEVICES=2 python train.py \
 --model_name DINO_Classifier \
 --model_encoder vit_base_patch14_dinov2 \
 --model_pretrained \
 --model_neck bnneck \
 --image_size 336 \
 --batch_size 20 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name DINO_CAL_V19_Protocol2_seed2025 \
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
echo "===== Protocol 3: DINOv2 + CAL V1.9 (Scene/Identity Disentanglement) ====="
CUDA_VISIBLE_DEVICES=2 python train.py \
 --model_name DINO_Classifier \
 --model_encoder vit_base_patch14_dinov2 \
 --model_pretrained \
 --model_neck bnneck \
 --image_size 336 \
 --batch_size 20 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name DINO_CAL_V19_Protocol3_seed2025 \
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

echo "===== All DINOv2 + CAL V1.9 training completed! ====="
