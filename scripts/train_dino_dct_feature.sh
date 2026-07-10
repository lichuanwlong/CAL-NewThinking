#!/bin/bash
# =============================================================================
# DINOv2 + CAL V3.0-DCT 实验
#
# 科学问题：验证 Feature-level DCTAttention 是否具有普适性
#
# 实验设计：
#   DINO + Feature-level DCTAttention = 和 ResNet 完全相同的结构
#   - ResNet+DCT: Image → ResNet Backbone → Feature → DCTAttention → Classifier
#   - DINO+DCT:   Image → ViT Backbone → Feature → DCTAttention → Classifier
#
# 如果 DINO+DCT 能显著提升 → 说明 DCTAttention 是通用模块
# 如果 DINO+DCT 效果有限 → 说明 DCTAttention 与 ResNet 特征有协同效应
# =============================================================================

source ~/miniconda3/etc/profile.d/conda.sh
conda activate owdfa

export HF_ENDPOINT=https://hf-mirror.com

CONFIG_VALUES=$(python -c "
from config import dataset_root, predictor_path
print(f'--dataset_root={dataset_root}')
print(f'--predictor_path={predictor_path}')
" | tr '\n' ' ')

echo "===== Protocol 1: DINOv2 + Feature-level DCTAttention ====="
echo "验证: DCTAttention 是否具有 backbone 无关的普适性"
CUDA_VISIBLE_DEVICES=3 python train.py \
 --model_name DINO_Classifier \
 --model_encoder vit_base_patch14_dinov2 \
 --model_pretrained \
 --model_neck bnneck \
 --image_size 336 \
 --batch_size 32 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name DINO_V3_DCT_Protocol1_seed2025 \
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
