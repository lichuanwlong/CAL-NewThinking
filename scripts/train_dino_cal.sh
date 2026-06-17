#!/bin/bash
# =============================================================================
# DINOv2 + CAL Training Script
# 
# Key differences from ResNet+CAL (train.sh):
# 1. Backbone: vit_base_patch14_dinov2 (pretrained DINOv2)
# 2. Image size: 384 (DINOv2 recommended, better than 224)
# 3. Optimizer: AdamW (lr=5e-5, weight_decay=0.05) - ViT standard
# 4. Scheduler: CosineAnnealingLR + 5-epoch warmup
# 5. Model: DINO_Classifier (patch tokens + frequency attention + CLS token)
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
# Protocol 1: Cross-manipulation (已知操作方法, 未知操作方法)
# Known classes: 19, Unknown classes: 22
# =============================================================================
echo "===== Protocol 1: DINOv2 + CAL ====="
CUDA_VISIBLE_DEVICES=2 python train.py \
 --model_name DINO_Classifier \
 --model_encoder vit_base_patch14_dinov2 \
 --model_pretrained \
 --model_neck bnneck \
 --image_size 336 \
 --batch_size 32 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name DINO_CAL_Protocol1_seed2025 \
 --teacher_temp 0.1 \
 --student_temp 1.0 \
 --ccr_weight 0.10 \
 --seed 2025 \
 --pseudo_epohcs 5 \
 --gamma 0.7 \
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
# Protocol 2: Cross-dataset (已知数据集, 未知数据集)
# =============================================================================
echo "===== Protocol 2: DINOv2 + CAL ====="
CUDA_VISIBLE_DEVICES=2 python train.py \
 --model_name DINO_Classifier \
 --model_encoder vit_base_patch14_dinov2 \
 --model_pretrained \
 --model_neck bnneck \
 --image_size 336 \
 --batch_size 32 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name DINO_CAL_Protocol2_seed2025 \
 --teacher_temp 0.1 \
 --student_temp 1.0 \
 --ccr_weight 0.10 \
 --seed 2025 \
 --pseudo_epohcs 5 \
 --gamma 0.7 \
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
echo "===== Protocol 3: DINOv2 + CAL ====="
CUDA_VISIBLE_DEVICES=2 python train.py \
 --model_name DINO_Classifier \
 --model_encoder vit_base_patch14_dinov2 \
 --model_pretrained \
 --model_neck bnneck \
 --image_size 336 \
 --batch_size 32 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name DINO_CAL_Protocol3_seed2025 \
 --teacher_temp 0.1 \
 --student_temp 1.0 \
 --ccr_weight 0.10 \
 --seed 2025 \
 --pseudo_epohcs 5 \
 --gamma 0.7 \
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

echo "===== All DINOv2 + CAL training completed! ====="