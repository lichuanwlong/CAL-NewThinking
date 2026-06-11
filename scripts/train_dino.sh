#!/bin/bash

source ~/miniconda3/etc/profile.d/conda.sh
conda activate owdfa

# 使用 HuggingFace 国内镜像
export HF_ENDPOINT=https://hf-mirror.com

CONFIG_VALUES=$(python -c "
from config import dataset_root, predictor_path
print(f'--dataset_root={dataset_root}')
print(f'--predictor_path={predictor_path}')
" | tr '\n' ' ')

CUDA_VISIBLE_DEVICES=3 python train.py \
 --model_name DINO_Classifier \
 --model_encoder vit_base_patch14_dinov2 \
 --model_pretrained \
 --image_size 224 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name DINO_vitb14_Protocol1_seed2025 \
 --teacher_temp 0.1 \
 --student_temp 1.0 \
 --ccr_weight 0.2 \
 --seed 2025 \
 --pseudo_epohcs 5 \
 --gamma 0.9 \
 --model_num_classes 41 \
 --protocol 1 \
 $CONFIG_VALUES
