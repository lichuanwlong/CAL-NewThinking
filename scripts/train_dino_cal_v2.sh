#!/bin/bash
# =============================================================================
# DINOv2 + CAL Training Script - V2 (Accuracy Optimized)
# 
# Key changes from V1 (train_dino_cal.sh):
# 1. Lower learning rate: 3e-5 (more conservative for fine-tuning)
# 2. Longer warmup: 8 epochs (ViT needs more warmup)
# 3. Higher weight_decay: 0.05 (better regularization)
# 4. Larger batch_size: 24 (if GPU memory allows)
# 5. More epochs: 60 (V2 has more parameters to train)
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
echo "===== Protocol 1: DINOv2 + CAL V2 ====="
CUDA_VISIBLE_DEVICES=2 python train.py \
 --model_name DINO_Classifier \
 --model_encoder vit_base_patch14_dinov2 \
 --model_pretrained \
 --model_neck bnneck \
 --image_size 336 \
 --batch_size 16 \
 --epochs 60 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name DINO_CAL_V2_Protocol1_seed2025 \
 --teacher_temp 0.1 \
 --student_temp 1.0 \
 --ccr_weight 0.15 \
 --seed 2025 \
 --pseudo_epohcs 5 \
 --gamma 0.9 \
 --model_num_classes 41 \
 --protocol 1 \
 --optimizer_name AdamW \
 --optimizer_lr 3e-5 \
 --optimizer_weight_decay 0.05 \
 --scheduler_name CosineAnnealingLR \
 --scheduler_T_max 60 \
 --scheduler_eta_min 1e-6 \
 --scheduler_warmup_epochs 8 \
 $CONFIG_VALUES

# =============================================================================
# Protocol 2: Cross-dataset
# =============================================================================
echo "===== Protocol 2: DINOv2 + CAL V2 ====="
CUDA_VISIBLE_DEVICES=2 python train.py \
 --model_name DINO_Classifier \
 --model_encoder vit_base_patch14_dinov2 \
 --model_pretrained \
 --model_neck bnneck \
 --image_size 336 \
 --batch_size 16 \
 --epochs 60 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name DINO_CAL_V2_Protocol2_seed2025 \
 --teacher_temp 0.1 \
 --student_temp 1.0 \
 --ccr_weight 0.15 \
 --seed 2025 \
 --pseudo_epohcs 5 \
 --gamma 0.9 \
 --model_num_classes 41 \
 --protocol 2 \
 --optimizer_name AdamW \
 --optimizer_lr 3e-5 \
 --optimizer_weight_decay 0.05 \
 --scheduler_name CosineAnnealingLR \
 --scheduler_T_max 60 \
 --scheduler_eta_min 1e-6 \
 --scheduler_warmup_epochs 8 \
 $CONFIG_VALUES

# =============================================================================
# Protocol 3: Cross-manipulation + Cross-dataset
# =============================================================================
echo "===== Protocol 3: DINOv2 + CAL V2 ====="
CUDA_VISIBLE_DEVICES=2 python train.py \
 --model_name DINO_Classifier \
 --model_encoder vit_base_patch14_dinov2 \
 --model_pretrained \
 --model_neck bnneck \
 --image_size 336 \
 --batch_size 16 \
 --epochs 60 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name DINO_CAL_V2_Protocol3_seed2025 \
 --teacher_temp 0.1 \
 --student_temp 1.0 \
 --ccr_weight 0.15 \
 --seed 2025 \
 --pseudo_epohcs 5 \
 --gamma 0.9 \
 --model_num_classes 41 \
 --protocol 3 \
 --optimizer_name AdamW \
 --optimizer_lr 3e-5 \
 --optimizer_weight_decay 0.05 \
 --scheduler_name CosineAnnealingLR \
 --scheduler_T_max 60 \
 --scheduler_eta_min 1e-6 \
 --scheduler_warmup_epochs 8 \
 $CONFIG_VALUES

echo "===== All DINOv2 + CAL V2 training completed! ====="