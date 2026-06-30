#!/bin/bash
# =============================================================================
# DINOv2 + CAL V2.1-Freq-Freeze
#
# KEY HYPOTHESIS:
#   V2.0-Freq (freeze 6/12 blocks) still gets Novel ACC=0.56.
#   Hypothesis: fine-tuning 6 blocks is "over-training" that DESTROYS DINOv2's
#   excellent pretrained features. DINOv2 already knows how to extract good features;
#   we just need:
#   1. Freq preprocessor (SRM/DCT/HighPass) to inject CNN-like frequency bias
#   2. Only the LAST ViT block for light adaptation
#   3. The projection + BNNeck head for classification
#
# V2.1-Freq-Freeze changes from V2.0-Freq:
# - Freeze 11/12 ViT blocks (was 6/12)
# - Freeze pos_embed too (was trainable)
# - Only last block + freq_preprocessor + head are trainable
# - Trainable params: 7.7M (was 43.6M) → much less overfitting risk
#
# Expected: if DINOv2 features are already good, lighter fine-tuning should
# preserve them better → Novel ACC should improve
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
echo "===== Protocol 1: DINOv2 + CAL V2.1-Freq-Freeze ====="
CUDA_VISIBLE_DEVICES=4 python train.py \
 --model_name DINO_Classifier \
 --model_encoder vit_base_patch14_dinov2 \
 --model_pretrained \
 --model_neck bnneck \
 --image_size 336 \
 --batch_size 16 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name DINO_Freq_Freeze_V21_Protocol1_seed2025 \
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

echo "===== DINOv2 + CAL V2.1-Freq-Freeze training completed! ====="
