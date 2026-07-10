#!/bin/bash
# =============================================================================
# DINOv2 + CAL V3.0-DCT 实验 (Feature-level DCT)
#
# 科学问题：对比 Input-level Freq vs Feature-level DCT
#
# 实验矩阵：
# | Backbone  | Input Freq (V2.0) | Feature DCT (V3.0) |
# |-----------|-------------------|---------------------|
# | DINO      | 运行中            | ??? (本实验)        |
# | ConvNeXt  | -                 | 待运行              |
#
# V3.0-DCT: Image → ViT → DCTAttention → Classifier
# - DCTAttention 作用于 ViT 输出的特征（与 ResNet 相同结构）
# - 所有 ViT blocks 冻结
# =============================================================================

source ~/miniconda3/etc/profile.d/conda.sh
conda activate owdfa

export HF_ENDPOINT=https://hf-mirror.com

CONFIG_VALUES=$(python -c "
from config import dataset_root, predictor_path
print(f'--dataset_root={dataset_root}')
print(f'--predictor_path={predictor_path}')
" | tr '\n' ' ')

echo "===== Protocol 1: DINOv2 + V3.0-DCT (Feature-level DCT) ====="
echo "对比: Feature-level DCT (与 ResNet 结构相同)"
CUDA_VISIBLE_DEVICES=2 python train.py \
 --model_name DINO_Classifier \
 --model_encoder vit_base_patch14_dinov2 \
 --model_pretrained \
 --model_neck bnneck \
 --image_size 336 \
 --batch_size 32 \
 --epochs 50 \
 --exp_root exp \
 --runner_name OWDFA_CAL \
 --exp_name DINO_V3_DCT_Protocol1_seed2025 \
 --teacher_temp 0.15 \
 --student_temp 1.0 \
 --ccr_weight 0.12 \
 --seed 2025 \
 --pseudo_epohcs 2 \
 --gamma 0.75 \
 --model_num_classes 41 \
 --protocol 1 \
 --optimizer_name AdamW \
 --optimizer_lr 5e-5 \
 --optimizer_weight_decay 0.05 \
 --scheduler_name CosineAnnealingLR \
 --scheduler_T_max 50 \
 --scheduler_eta_min 1e-6 \
 --scheduler_warmup_epochs 5 \
 $CONFIG_VALUES