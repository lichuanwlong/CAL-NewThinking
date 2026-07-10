#!/bin/bash
# =============================================================================
# DINOv2 + CAL V2.0-Freq - Only Last Block Trainable
#
# Hypothesis: DINOv2 pretrained features are already excellent.
# We should freeze ALL ViT blocks EXCEPT the LAST ONE to preserve
# pretrained representations while allowing minimal adaptation.
# =============================================================================

source ~/miniconda3/etc/profile.d/conda.sh
conda activate owdfa

export HF_ENDPOINT=https://hf-mirror.com

CONFIG_VALUES=$(python -c "
from config import dataset_root, predictor_path
print(f'--dataset_root={dataset_root}')
print(f'--predictor_path={predictor_path}')
" | tr '\n' ' ')

echo "===== DINOv2 + CAL V2.0-Freq (Last Block Only) ====="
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
 --exp_name DINO_Freq_V20_LastLayer_Protocol1_seed2025 \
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
