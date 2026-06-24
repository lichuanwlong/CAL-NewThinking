#!/bin/bash
# =============================================================================
# DINOv2 + CAL V1.8 Training Script - Late Fusion + Semantic Disentanglement
#
# V1.8 key changes from V1.7:
# 1. FIXED fusion_alpha=0.5 (V1.7's learnable alpha was pushed to ~1.0)
# 2. freq_logit_scale=15 (V1.7 used 10, too weak)
# 3. Gradient Reversal Layer: forces semantic branch to discard identity info
# 4. Identity Discriminator: adversarial signal for disentanglement
# 5. Freq branch ACR pseudo-label loss: freq branch gets unlabeled gradients
# 6. GRL lambda ramps from 0→1 over first 10 epochs
#
# V1.7 problems that V1.8 fixes:
# - Novel ACC collapsed late (same as V1.6)
# - fusion_alpha learnable → semantic dominated (alpha → 1.0)
# - freq branch had no pseudo-label loss → no unlabeled gradient
# - freq_logit_scale=10 too low → freq signal drowned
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
echo "===== Protocol 1: DINOv2 + CAL V1.8 (Semantic Disentanglement) ====="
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
 --exp_name DINO_CAL_V18_Protocol1_seed2025 \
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
echo "===== Protocol 2: DINOv2 + CAL V1.8 (Semantic Disentanglement) ====="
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
 --exp_name DINO_CAL_V18_Protocol2_seed2025 \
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
echo "===== Protocol 3: DINOv2 + CAL V1.8 (Semantic Disentanglement) ====="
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
 --exp_name DINO_CAL_V18_Protocol3_seed2025 \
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

echo "===== All DINOv2 + CAL V1.8 training completed! ====="
