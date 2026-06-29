#!/bin/bash
# =============================================================================
# DINOv2 + CAL Training Script - V2.0-Freq (Frequency Domain Preprocessing)
#
# KEY HYPOTHESIS:
#   ViT's 14x14 patch embedding discards high-frequency info (generator fingerprints,
#   interpolation artifacts). CNN's 3x3 conv naturally preserves these.
#   By injecting SRM/DCT/HighPass filters BEFORE the ViT, we give the ViT
#   the "CNN inductive bias" it needs for deepfake attribution.
#
# V2.0-Freq changes from V1.5:
# 1. Added FrequencyPreprocessor (SRM + DCT + HighPass) BEFORE ViT patch embedding
# 2. Removed old ViTFrequencyAttention (post-ViT patch-level attention)
# 3. Simplified feature extraction: CLS token only (freq info now baked into input)
# 4. Learnable blend_alpha: starts at 0.1 (10% freq modulation) to preserve pretrained features
#
# Expected result: 0.56 (V15) -> 0.62+ (if frequency inductive bias is the key)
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
echo "===== Protocol 1: DINOv2 + CAL V2.0-Freq ====="
CUDA_VISIBLE_DEVICES=1 python train.py \
 --model_name DINO_Classifier \
 --model_encoder vit_base_patch14_dinov2 \
 --model_pretrained \
 --model_neck bnneck \
 --image_size 336 \
 --batch_size 32 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name DINO_Freq_V20_Protocol1_seed2025 \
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

echo "===== DINOv2 + CAL V2.0-Freq training completed! ====="
