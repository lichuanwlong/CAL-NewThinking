import warnings

import numpy as np
import timm
import wandb
from loguru import logger
from torch_dct import dct_2d, idct_2d

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from safetensors.torch import load_file


__all__ = ['BinaryClassifier']

MODEL_DICTS = {}
MODEL_DICTS.update(timm.models.__dict__)

warnings.filterwarnings("ignore")

# 预训练权重本地路径
PRETRAINED_WEIGHTS_PATHS = {
    'resnet50': os.path.expanduser('~/.cache/torch/hub/checkpoints/models--timm--resnet50.a1_in1k/snapshots/main/model.safetensors'),
    'convnextv2_base': os.path.expanduser('~/.cache/huggingface/hub/models--timm--convnextv2_base.fcmae_ft_in22k_in1k/snapshots/9e250ed8f88b436472d2b24af26f82a8aa8c719d/model.safetensors'),
}


def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
        nn.init.constant_(m.bias, 0.0)
    elif classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find('BatchNorm') != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)

def weights_init_classifier(m):
    if isinstance(m, torch.nn.Parameter) or isinstance(m, torch.Tensor):
        nn.init.normal_(m, std=0.001)

# Custom implementation of Adaptive Average Pooling
class AdaptiveAvgPool2dCustom(nn.Module):
    def __init__(self, output_size):
        super(AdaptiveAvgPool2dCustom, self).__init__()
        self.output_size = np.array(output_size)

    def forward(self, x: torch.Tensor):
        stride_size = np.floor(
            np.array(x.shape[-2:]) / self.output_size).astype(np.int32)
        kernel_size = np.array(x.shape[-2:]) - \
            (self.output_size - 1) * stride_size
        avg = nn.AvgPool2d(kernel_size=list(kernel_size),
                           stride=list(stride_size))
        x = avg(x)
        return x

class CAL_Classifier(nn.Module):
    def __init__(self,
                 encoder,
                 num_classes=20,
                 drop_rate=0.2,
                 is_feat=False,
                 neck='no',
                 pretrained=False,
                 use_dct_attention=True,
                 use_freq_preprocessor=False,
                 **kwargs) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.drop_rate = drop_rate
        self.is_feat = is_feat
        self.neck = neck
        self.use_dct_attention = use_dct_attention
        self.use_freq_preprocessor = use_freq_preprocessor

        # 先创建不带预训练权重的模型
        # 移除 img_size 参数，避免为 ResNet 等 CNN 传入不支持的参数
        backbone_kwargs = {k: v for k, v in kwargs.items()
                          if k not in ('img_size', 'use_input_freq')}
        self.encoder = MODEL_DICTS[encoder](pretrained=False, **backbone_kwargs)
        
        # 如果需要预训练权重，从本地文件加载
        pretrained_path = PRETRAINED_WEIGHTS_PATHS.get(encoder, None)
        if pretrained and pretrained_path and os.path.exists(pretrained_path):
            logger.info(f'Loading pretrained weights from {pretrained_path}')
            state_dict = load_file(pretrained_path)
            # 移除 'encoder.' 前缀（如果存在）
            new_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith('encoder.'):
                    new_state_dict[k[8:]] = v
                else:
                    new_state_dict[k] = v
            self.encoder.load_state_dict(new_state_dict, strict=False)
            logger.info('Pretrained weights loaded successfully!')
        elif pretrained:
            # 尝试通过 timm 自动下载
            logger.warning(f'Local pretrained weights not found for {encoder}, using timm pretrained=True')
            self.encoder = MODEL_DICTS[encoder](pretrained=True, **backbone_kwargs)

        # --- DCTAttention: can be disabled for ablation ---
        if self.use_dct_attention:
            self.fft_attn_module = DCTAttention(in_channels=3)
            logger.info('CAL_Classifier: DCTAttention ENABLED')
        else:
            self.fft_attn_module = None
            logger.info('CAL_Classifier: DCTAttention DISABLED (ablation: ResNet bias only, no frequency bias)')

        # --- Frequency Preprocessor: inject CNN-like freq bias before backbone ---
        if self.use_freq_preprocessor:
            from .dino_models import FrequencyPreprocessor
            self.freq_preprocessor = FrequencyPreprocessor(
                in_channels=3, out_channels=3, img_size=kwargs.get('img_size', 224),
                use_srm=True, use_dct=True, use_highpass=True,
            )
            logger.info('CAL_Classifier: FrequencyPreprocessor ENABLED (SRM+DCT+HighPass)')
        else:
            self.freq_preprocessor = None

        for k, v in kwargs.items():
            setattr(self, k, v)

        if hasattr(self.encoder, 'get_classifier'):
            self.num_features = self.encoder.get_classifier().in_features
        else:
            self.num_features = self.encoder.last_channel

        self.pool = AdaptiveAvgPool2dCustom((1, 1))

        self.dropout = nn.Dropout(drop_rate)

        if self.neck == 'bnneck':
            logger.info('Using BNNeck')
            self.bottleneck = nn.BatchNorm1d(self.num_features)
            self.bottleneck.bias.requires_grad_(False)  # no shift
            self.bottleneck.apply(weights_init_kaiming)

            self.fc2 = nn.Parameter(torch.empty(num_classes, self.num_features))
            self.valid_proto_num = num_classes
            weights_init_classifier(self.fc2)

        else:
            self.fc2 = nn.Linear(self.num_features, self.num_classes)

    def forward_featuremaps(self, x):
        featuremap = self.encoder.forward_features(x)
        return featuremap

    def forward_features(self, x):
        # Save original input for DCTAttention (which expects raw RGB)
        x_original = x

        # Optional frequency preprocessor (before backbone)
        if self.freq_preprocessor is not None:
            x = self.freq_preprocessor(x)

        featuremap = self.encoder.forward_features(x)  # [B, C, H, W]

        # Optional DCTAttention (after backbone, operates on original RGB)
        if self.fft_attn_module is not None:
            fft_attn = self.fft_attn_module(x_original)  # [B, 1, H, W]
            if fft_attn.shape[-2:] != featuremap.shape[-2:]:
                fft_attn = F.interpolate(fft_attn, size=featuremap.shape[-2:], mode='bilinear', align_corners=False)
            featuremap = featuremap * fft_attn  # 加权融合

        feature = self.pool(featuremap).flatten(1)

        if self.neck == 'bnneck':
            feature = self.bottleneck(feature)

        return feature

    def forward(self, x):
        feature = self.forward_features(x)
        x = self.dropout(feature)

        method = x @ self.fc2[:self.valid_proto_num].t()

        if self.is_feat:
            return method, feature
        return method

class DCTAttention(nn.Module):
    def __init__(self, in_channels, target_size=(8,8)):
        """
        Frequency-Guided Feature Enhancement (FFE) based on DCT
        """
        super().__init__()
        # Lightweight convolutional network operating in the frequency domain
        self.freq_attn_net = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 3, padding=1),
            nn.Sigmoid()
        )
        self.pool = AdaptiveAvgPool2dCustom(target_size)

    def forward(self, x_input):
        # Transform input features into frequency domain
        dct_feat = dct_2d(x_input)
        freq_attn = self.freq_attn_net(dct_feat)
        dct_mod = dct_feat * freq_attn
        attn_spatial = idct_2d(dct_mod)
        attn = torch.sigmoid(attn_spatial.mean(dim=1, keepdim=True))  # [B, 1, H, W]

        attn = self.pool(attn)
        return attn