#!/bin/bash
# =============================================================================
# ConvNeXt V1 + CAL Training Script
#
# Key insight:
#   ConvNeXt-V2 failed (Novel ACC 0.12~0.47, extremely unstable) despite being
#   a modern CNN. The root cause is its MAE self-supervised pretraining, which
#   biases features toward semantic reconstruction (same problem as DINOv2).
#
#   ResNet50 succeeds because of SUPERVISED ImageNet classification pretraining,
#   which learns low-level texture/pattern features critical for detecting
#   generator fingerprints.
#
#   ConvNeXt V1 (convnext_base) uses the SAME supervised ImageNet pretraining
#   as ResNet50, but with a modern CNN architecture that outperforms ResNet on
#   ImageNet by ~2% top-1 accuracy. Best of both worlds:
#   - Supervised pretraining → low-level feature bias (like ResNet)
#   - Modern CNN design → stronger feature extraction (better than ResNet)
#
# ConvNeXt V1 Base: 1024-dim features, 89M params (ImageNet-1k supervised)
# ResNet50: 2048-dim features, 25M params (ImageNet-1k supervised)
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
echo "===== Protocol 1: ConvNeXt V1 + CAL ====="
CUDA_VISIBLE_DEVICES=3 python train.py \
 --model_name CAL_Classifier \
 --model_encoder convnext_base \
 --model_pretrained \
 --model_neck bnneck \
 --batch_size 32 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name ConvNeXtV1_CAL_Protocol1_seed2025 \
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
echo "===== Protocol 2: ConvNeXt V1 + CAL ====="
CUDA_VISIBLE_DEVICES=3 python train.py \
 --model_name CAL_Classifier \
 --model_encoder convnext_base \
 --model_pretrained \
 --model_neck bnneck \
 --batch_size 32 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name ConvNeXtV1_CAL_Protocol2_seed2025 \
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
echo "===== Protocol 3: ConvNeXt V1 + CAL ====="
CUDA_VISIBLE_DEVICES=3 python train.py \
 --model_name CAL_Classifier \
 --model_encoder convnext_base \
 --model_pretrained \
 --model_neck bnneck \
 --batch_size 32 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name ConvNeXtV1_CAL_Protocol3_seed2025 \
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

echo "===== All ConvNeXt V1 + CAL training completed! ====="
