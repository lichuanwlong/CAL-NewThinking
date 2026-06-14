#!/bin/bash

source ~/miniconda3/etc/profile.d/conda.sh
conda activate owdfa

CONFIG_VALUES=$(python -c "
from config import dataset_root, predictor_path
print(f'--dataset_root={dataset_root}')
print(f'--predictor_path={predictor_path}')
" | tr '\n' ' ')

# Protocol 1: ResNet50 baseline
CUDA_VISIBLE_DEVICES=3 python train_baseline.py \
 --model_encoder resnet50 \
 --model_pretrained \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name Baseline_ResNet_Protocol1_seed2025 \
 --seed 2025 \
 --batch_size 128 \
 --epochs 50 \
 --model_num_classes 41 \
 --protocol 1 \
 $CONFIG_VALUES \

# Protocol 1: DINO ViT baseline (optimized)
# - Image size 518 (DINOv2 original training size)
# - AdamW + cosine annealing with warmup
# - LayerNorm for feature normalization
# - Lower learning rate for fine-tuning
CUDA_VISIBLE_DEVICES=3 python train_baseline.py \
 --model_encoder vit_base_patch14_dinov2 \
 --model_pretrained \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name Baseline_DINO_Protocol1_seed2025_optimized \
 --seed 2025 \
 --batch_size 16 \
 --epochs 50 \
 --image_size 518 \
 --model_num_classes 41 \
 --protocol 1 \
 $CONFIG_VALUES \
