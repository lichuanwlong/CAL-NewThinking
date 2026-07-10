#!/bin/bash
# =============================================================================
# ConvNeXt-V2 + CAL + DCTAttention 实验
#
# 科学问题：验证 DCTAttention 的效果来自"频域信息"还是"ResNet特征的协同"
#
# 实验矩阵：
# | Backbone  | 无频域  | Feature DCT |
# |-----------|---------|-------------|
# | ResNet    | ~50     | ~72         |
# | ConvNeXt  | ~47     | ??? (本实验) |
#
# 三种可能结果：
# 1. 47 → 66+: 频域模块具有普适性，Feature-level DCT 是关键
# 2. 47 → 52:  DCT有帮助，但与ConvNeXt特征匹配不如ResNet
# 3. 47 → 48:  ResNet+DCT存在协同效应，两者缺一不可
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
echo "===== Protocol 1: ConvNeXt-V2 + DCTAttention ====="
echo "验证: Feature-level DCT 是否具有普适性"
CUDA_VISIBLE_DEVICES=2 python train.py \
 --model_name CAL_Classifier \
 --model_encoder convnextv2_base \
 --model_pretrained \
 --model_neck bnneck \
 --model_use_dct_attention \
 --batch_size 16 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name ConvNeXtV2_DCT_Protocol1_seed2025 \
 --seed 2025 \
 --model_num_classes 41 \
 --protocol 1 \
 --optimizer_name AdamW \
 --optimizer_lr 1e-4 \
 --optimizer_weight_decay 0.05 \
 --scheduler_name CosineAnnealingLR \
 --scheduler_T_max 50 \
 --scheduler_eta_min 1e-6 \
 $CONFIG_VALUES
