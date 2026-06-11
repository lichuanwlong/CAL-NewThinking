import timm
import torch
import torch.nn as nn

from .models import weights_init_kaiming, weights_init_classifier

__all__ = ['DINO_Classifier']


class DINO_Classifier(nn.Module):
    """
    Classifier with DINOv2 ViT backbone replacing ResNet50.
    
    Uses timm's pretrained DINOv2 models as feature extractor.
    Supported encoders: vit_small_patch14_dinov2, vit_base_patch14_dinov2,
                         vit_large_patch14_dinov2, vit_large_patch14_reg4_dinov2
    """
    def __init__(self,
                 encoder,
                 num_classes=20,
                 drop_rate=0.2,
                 is_feat=False,
                 neck='no',
                 pretrained=False,
                 **kwargs) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.drop_rate = drop_rate
        self.is_feat = is_feat
        self.neck = neck
        
        # Extract img_size from kwargs (default 224)
        img_size = kwargs.pop('img_size', 224)

        # Create DINOv2 model from timm 用 timm 创建 DINOv2 模型
        self.encoder = timm.create_model(encoder, pretrained=pretrained, img_size=img_size)

        # DINOv2 models expose num_features (e.g., 768 for vit_base) DINOv2 模型自带属性：输出特征维度
        self.num_features = self.encoder.num_features

        self.dropout = nn.Dropout(drop_rate)

        if self.neck == 'bnneck': #（原型学习 / 开集识别用）
            self.bottleneck = nn.BatchNorm1d(self.num_features)
            self.bottleneck.bias.requires_grad_(False)  # no shift
            self.bottleneck.apply(weights_init_kaiming)
            '''
加一层 BatchNorm 做特征归一化
不学习 bias（固定住）
fc2 不是普通线性层，而是 参数化的原型矩阵
形状：[类别数，特征维度]
用于原型分类
valid_proto_num：有效原型数量
'''
            self.fc2 = nn.Parameter(torch.empty(num_classes, self.num_features))
            self.valid_proto_num = num_classes
            weights_init_classifier(self.fc2)
        else: #普通分类
            self.fc2 = nn.Linear(self.num_features, num_classes)

        for k, v in kwargs.items():
            setattr(self, k, v)

    def forward_features(self, x):
        """
        Extract features from DINOv2 backbone.
        Uses the CLS token embedding as the feature vector.
        """
        feature = self.encoder(x)  # [B, num_features] — CLS token

        if self.neck == 'bnneck':
            feature = self.bottleneck(feature)

        return feature

    def forward(self, x):
        feature = self.forward_features(x)
        x = self.dropout(feature)

        if self.is_feat:
            return x @ self.fc2[:self.valid_proto_num].t(), feature
        return x @ self.fc2[:self.valid_proto_num].t()