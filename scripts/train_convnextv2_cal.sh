#!/bin/bash
# =============================================================================
# ConvNeXt-V2 + CAL Training Script
#
# Motivation:
#   ResNet50 (CNN) achieves Novel ACC 72.3%, DINOv2 (ViT) only 43.5%.
#   Hypothesis: CNN's local receptive field is better at capturing
#   generator fingerprints (noise patterns, upsampling artifacts)
#   than ViT's global attention which favors semantic features.
#
#   ConvNeXt-V2 is a modern CNN that combines:
#   - Local convolution (like ResNet) → good for low-level fingerprint detection
#   - Modern architecture design (LayerNorm, GELU, inverted bottleneck)
#   - Pretrained on ImageNet-21k → stronger feature representations
#
#   If ConvNeXt-V2 achieves comparable/better Novel ACC than ResNet,
#   it confirms that CNN architecture is key for open-set forgery attribution,
#   not just the training method.
#
# ConvNeXt-V2 Base: 1024-dim features, 88M params
# ResNet50: 2048-dim features, 25M params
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
echo "===== Protocol 1: ConvNeXt-V2 + CAL ====="
CUDA_VISIBLE_DEVICES=1 python train.py \
 --model_name CAL_Classifier \
 --model_encoder convnextv2_base \
 --model_pretrained \
 --model_neck bnneck \
 --batch_size 16 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name ConvNeXtV2_CAL_Protocol1_seed2025 \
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

# =============================================================================
# Protocol 2: Cross-dataset
# =============================================================================
echo "===== Protocol 2: ConvNeXt-V2 + CAL ====="
CUDA_VISIBLE_DEVICES=1 python train.py \
 --model_name CAL_Classifier \
 --model_encoder convnextv2_base \
 --model_pretrained \
 --model_neck bnneck \
 --batch_size 16 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name ConvNeXtV2_CAL_Protocol2_seed2025 \
 --seed 2025 \
 --model_num_classes 41 \
 --protocol 2 \
 --optimizer_name AdamW \
 --optimizer_lr 1e-4 \
 --optimizer_weight_decay 0.05 \
 --scheduler_name CosineAnnealingLR \
 --scheduler_T_max 50 \
 --scheduler_eta_min 1e-6 \
 $CONFIG_VALUES

# =============================================================================
# Protocol 3: Cross-manipulation + Cross-dataset
# =============================================================================
echo "===== Protocol 3: ConvNeXt-V2 + CAL ====="
CUDA_VISIBLE_DEVICES=1 python train.py \
 --model_name CAL_Classifier \
 --model_encoder convnextv2_base \
 --model_pretrained \
 --model_neck bnneck \
 --batch_size 16 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name ConvNeXtV2_CAL_Protocol3_seed2025 \
 --seed 2025 \
 --model_num_classes 41 \
 --protocol 3 \
 --optimizer_name AdamW \
 --optimizer_lr 1e-4 \
 --optimizer_weight_decay 0.05 \
 --scheduler_name CosineAnnealingLR \
 --scheduler_T_max 50 \
 --scheduler_eta_min 1e-6 \
 $CONFIG_VALUES

echo "===== All ConvNeXt-V2 + CAL training completed! ====="
