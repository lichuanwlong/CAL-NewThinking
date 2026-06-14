#!/bin/bash

# Evaluate baseline model (ResNet or DINO)

CONFIG_VALUES=$(python -c "
from config import dataset_root, predictor_path
print(f'--dataset_root={dataset_root}')
print(f'--predictor_path={predictor_path}')
" | tr '\n' ' ')

# DINO baseline
CUDA_VISIBLE_DEVICES=3 python train_baseline.py \
 --model_encoder vit_base_patch14_dinov2 \
 --model_pretrained \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name Baseline_DINO_Protocol1_seed2025_optimized \
 --seed 2025 \
 --batch_size 32 \
 --epochs 1 \
 --image_size 384 \
 --model_num_classes 41 \
 --protocol 1 \
 --eval_only \
 --eval_ckpt "exp/OWDFA_CAL/Baseline_DINO_Protocol1_seed2025_optimized_(12.06.2026_|_05.938)/checkpoints/best.ckpt" \
 $CONFIG_VALUES
