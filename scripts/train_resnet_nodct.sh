#!/bin/bash
# =============================================================================
# EXPERIMENT 1: ResNet50 WITHOUT DCTAttention
#
# CRITICAL ABLATION: Is 72% = ResNet bias or Frequency bias?
#
# If ResNet without DCT drops significantly (72 → 60):
#   → Frequency domain is the real hero (not ResNet's local receptive field)
#   → Story: "DCTAttention is the key module for deepfake attribution"
#
# If ResNet without DCT stays strong (72 → 69+):
#   → ResNet's inductive bias (local conv, translation invariance) is the core
#   → Story: "CNN's local receptive field naturally captures generator fingerprints"
#   → DCT is just a bonus, not the main driver
# =============================================================================

source ~/miniconda3/etc/profile.d/conda.sh
conda activate owdfa

export HF_ENDPOINT=https://hf-mirror.com

CONFIG_VALUES=$(python -c "
from config import dataset_root, predictor_path
print(f'--dataset_root={dataset_root}')
print(f'--predictor_path={predictor_path}')
" | tr '\n' ' ')

echo "===== ResNet50 WITHOUT DCTAttention ====="
CUDA_VISIBLE_DEVICES=0 python train.py \
 --model_name CAL_Classifier \
 --model_encoder resnet50 \
 --model_pretrained \
 --model_no_dct_attention \
 --model_neck bnneck \
 --batch_size 64 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name ResNet_NoDCT_Protocol1_seed2025 \
 --seed 2025 \
 --model_num_classes 41 \
 --protocol 1 \
 --optimizer_name AdamW \
 --optimizer_lr 2e-4 \
 --optimizer_weight_decay 0.05 \
 --scheduler_name CosineAnnealingLR \
 --scheduler_T_max 50 \
 --scheduler_eta_min 1e-6 \
 --scheduler_warmup_epochs 5 \
 $CONFIG_VALUES

echo "===== ResNet50 WITHOUT DCTAttention training completed! ====="
