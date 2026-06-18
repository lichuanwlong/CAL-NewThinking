#!/bin/bash
# =============================================================================
# DINOv2 + CAL Training Script - V1.4 (Freeze + Differential LR + Early Pseudo)
# 
# V1.4 changes from V1.3:
# 1. Freeze first 8 ViT blocks (preserve pretrained features)
# 2. Differential LR: backbone 1e-5, head 5e-5
# 3. pseudo_epohcs 10→2 (start novel class learning much earlier)
# 4. gamma 0.85→0.80 (slightly less strict for known class selection)
# 5. ccr_weight 0.20→0.15 (slightly less consistency constraint)
#
# V1.3 (COMMENTED): logit_scale=3, gamma=0.85, ccr_weight=0.20, pseudo_epohcs=10
# Problem: acr_loss=0 for first 10 epochs → novel ACC drops from 50%→36%
# =============================================================================

source ~/miniconda3/etc/profile.d/conda.sh
conda activate owdfa

# 使用 HuggingFace 国内镜像加速下载
export HF_ENDPOINT=https://hf-mirror.com

CONFIG_VALUES=$(python -c "
from config import dataset_root, predictor_path
print(f'--dataset_root={dataset_root}')
print(f'--predictor_path={predictor_path}')
" | tr '\n' ' ')

# =============================================================================
# Protocol 1: Cross-manipulation
# =============================================================================
echo "===== Protocol 1: DINOv2 + CAL V1.4 ====="
CUDA_VISIBLE_DEVICES=0 python train.py \
 --model_name DINO_Classifier \
 --model_encoder vit_base_patch14_dinov2 \
 --model_pretrained \
 --model_neck bnneck \
 --image_size 336 \
 --batch_size 32 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name DINO_CAL_V14_Protocol1_seed2025 \
 --teacher_temp 0.15 \
 --student_temp 1.0 \
 --ccr_weight 0.15 \
 --seed 2025 \
 --pseudo_epohcs 2 \
 --gamma 0.80 \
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
echo "===== Protocol 2: DINOv2 + CAL V1.4 ====="
CUDA_VISIBLE_DEVICES=0 python train.py \
 --model_name DINO_Classifier \
 --model_encoder vit_base_patch14_dinov2 \
 --model_pretrained \
 --model_neck bnneck \
 --image_size 336 \
 --batch_size 32 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name DINO_CAL_V14_Protocol2_seed2025 \
 --teacher_temp 0.15 \
 --student_temp 1.0 \
 --ccr_weight 0.15 \
 --seed 2025 \
 --pseudo_epohcs 2 \
 --gamma 0.80 \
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
echo "===== Protocol 3: DINOv2 + CAL V1.4 ====="
CUDA_VISIBLE_DEVICES=0 python train.py \
 --model_name DINO_Classifier \
 --model_encoder vit_base_patch14_dinov2 \
 --model_pretrained \
 --model_neck bnneck \
 --image_size 336 \
 --batch_size 32 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name DINO_CAL_V14_Protocol3_seed2025 \
 --teacher_temp 0.15 \
 --student_temp 1.0 \
 --ccr_weight 0.15 \
 --seed 2025 \
 --pseudo_epohcs 2 \
 --gamma 0.80 \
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

echo "===== All DINOv2 + CAL V1.4 training completed! ====="
