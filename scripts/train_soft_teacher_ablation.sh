#!/bin/bash
# V2.1: Soft Teacher + EMA Prototype Ablation Study
#
# Freeze experiment proved: representation drift is NOT the main cause.
# The real problem: CAL's confidence assumptions fail on ViT features.
#   - Known and Novel confidence distributions nearly overlap
#   - Novel samples get wrong high-confidence pseudo-labels
#   - Error accumulates → Novel collapse
#
# Three fixes (ablated separately):
#   Fix 1: Soft Teacher — teacher_temp schedule 0.5→0.15
#   Fix 2: Higher known_conf — 0.90 (filter out uncertain pseudo-labels)
#   Fix 3: EMA Prototype — momentum 0.99 (slow prototype update)
#
# Usage:
#   bash scripts/train_soft_teacher_ablation.sh [experiment_number]
#   1 = Soft Teacher only
#   2 = Soft Teacher + High known_conf
#   3 = Soft Teacher + High known_conf + EMA Prototype (full V2.1)

EXP=${1:-3}

# Common settings
COMMON_ARGS="
 --model_name CAL_Classifier \
 --model_encoder vit_base_patch14_dinov2 \
 --model_pretrained \
 --model_neck bnneck \
 --image_size 336 \
 --batch_size 20 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --seed 2025 \
 --model_num_classes 41 \
 --protocol 1 \
 --optimizer_name AdamW \
 --optimizer_lr 5e-5 \
 --optimizer_weight_decay 0.05 \
 --scheduler_name CosineAnnealingLR \
 --scheduler_T_max 50 \
 --scheduler_eta_min 1e-6 \
 --scheduler_warmup_epochs 5 \
 --student_temp 1.0 \
 --teacher_temp 0.15 \
 --ccr_weight 0.12 \
 --pseudo_epohcs 2 \
 --dataset_root /home/lichuanlong/OWDFA-CAL/data \
 --predictor_path /home/lichuanlong/OWDFA-CAL/data/shape_predictor_68_face_landmarks.dat"

cd /home/lichuanlong/OWDFA-CAL
source ~/miniconda3/etc/profile.d/conda.sh
conda activate owdfa
export HF_ENDPOINT=https://hf-mirror.com

if [ "$EXP" = "1" ]; then
    echo "===== Experiment 1: Soft Teacher only (teacher_temp 0.5→0.15) ====="
    CUDA_VISIBLE_DEVICES=0 python train.py \
        $COMMON_ARGS \
        --gamma 0.75 \
        --ema_proto_momentum 0.0 \
        --teacher_temp_start 0.5 \
        --exp_name DINO_SoftTeacher_Protocol1_seed2025

elif [ "$EXP" = "2" ]; then
    echo "===== Experiment 2: Soft Teacher + Higher known_conf (0.90) ====="
    CUDA_VISIBLE_DEVICES=0 python train.py \
        $COMMON_ARGS \
        --gamma 0.90 \
        --ema_proto_momentum 0.0 \
        --teacher_temp_start 0.5 \
        --exp_name DINO_SoftTeacher_HighConf_Protocol1_seed2025

elif [ "$EXP" = "3" ]; then
    echo "===== Experiment 3: Full V2.1 (Soft Teacher + High Conf + EMA Proto) ====="
    CUDA_VISIBLE_DEVICES=0 python train.py \
        $COMMON_ARGS \
        --gamma 0.90 \
        --ema_proto_momentum 0.99 \
        --teacher_temp_start 0.5 \
        --exp_name DINO_V21_Full_Protocol1_seed2025
else
    echo "Unknown experiment: $EXP"
    echo "Usage: bash scripts/train_soft_teacher_ablation.sh [1|2|3]"
    exit 1
fi
