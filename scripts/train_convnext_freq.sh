#!/bin/bash
# =============================================================================
# EXPERIMENT 2: ConvNeXt-V2 + Frequency Preprocessor
#
# ConvNeXt is a modern CNN with:
#   - Local convolution (like ResNet) → good for fingerprint detection
#   - Modern design (LayerNorm, GELU, inverted bottleneck)
#   - Less local than ResNet (7x7 depthwise conv) → broader receptive field
#
# Previous result: ConvNeXt-V2 (with DCTAttention) → Novel ACC = 0.473
#
# This experiment adds FrequencyPreprocessor (SRM+DCT+HighPass) BEFORE backbone.
# If ConvNeXt + Freq improves significantly (47 → 60+):
#   → Frequency prior benefits modern CNNs too, not just ViTs
#   → Combines CNN inductive bias + explicit frequency enhancement
#   → This could be the best of both worlds: CNN local features + freq fingerprints
# =============================================================================

source ~/miniconda3/etc/profile.d/conda.sh
conda activate owdfa

export HF_ENDPOINT=https://hf-mirror.com

CONFIG_VALUES=$(python -c "
from config import dataset_root, predictor_path
print(f'--dataset_root={dataset_root}')
print(f'--predictor_path={predictor_path}')
" | tr '\n' ' ')

echo "===== ConvNeXt-V2 + Frequency Preprocessor ====="
CUDA_VISIBLE_DEVICES=2 python train.py \
 --model_name CAL_Classifier \
 --model_encoder convnextv2_base \
 --model_pretrained \
 --model_use_freq_preprocessor \
 --model_neck bnneck \
 --batch_size 16 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name ConvNeXtV2_Freq_Protocol1_seed2025 \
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

echo "===== ConvNeXt-V2 + Frequency Preprocessor training completed! ====="
