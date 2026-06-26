#!/bin/bash
# ============================================================================
# Experiment 1: Freeze DINOv2 Backbone, Only Train Head
#
# Purpose: Diagnose whether representation drift causes Novel ACC collapse.
#
# Expected outcomes:
#   Case A: Novel ACC stays stable (e.g., Ep5: 0.57, Ep49: 0.54)
#     → Representation drift is the root cause
#     → Need EMA teacher / soft teacher / stop-grad prototype
#
#   Case B: Novel ACC still collapses (e.g., Ep5: 0.57, Ep49: 0.30)
#     → CAL's loss mechanism itself fails on ViT features
#     → Need to fix teacher_temp / known_conf / ACR
#
# Control: DINO V15 (Best Novel: 0.57 Ep5 → Final: 0.46 Ep15)
# ============================================================================

# Common config values for all protocols
CONFIG_VALUES="
--dataset_root /home/lichuanlong/OWDFA-CAL/data
--predictor_path /home/lichuanlong/OWDFA-CAL/data/shape_predictor_68_face_landmarks.dat
"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate owdfa
export HF_ENDPOINT=https://hf-mirror.com

# ============================================================================
# Protocol 1: Cross-manipulation
# ============================================================================
echo "===== Protocol 1: DINO V15 + Freeze Backbone ====="
CUDA_VISIBLE_DEVICES=3 python train.py \
 --model_name DINO_Classifier \
 --model_encoder vit_base_patch14_dinov2 \
 --model_pretrained \
 --model_neck bnneck \
 --image_size 336 \
 --freeze_backbone \
 --batch_size 20 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name DINO_Freeze_Protocol1_seed2025 \
 --teacher_temp 0.15 --student_temp 1.0 --ccr_weight 0.12 \
 --seed 2025 --pseudo_epohcs 2 --gamma 0.75 \
 --model_num_classes 41 --protocol 1 \
 --optimizer_name AdamW --optimizer_lr 5e-5 --optimizer_weight_decay 0.05 \
 --scheduler_name CosineAnnealingLR --scheduler_T_max 50 --scheduler_eta_min 1e-6 \
 --scheduler_warmup_epochs 5 \
 $CONFIG_VALUES
