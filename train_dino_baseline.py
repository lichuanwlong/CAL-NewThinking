"""
DINOv2 Feature Baseline for OWDFA-40
有监督训练：所有类别的全部样本用于训练，评估在测试集上的性能
"""

import os
import argparse
import random
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import timm
from timm.data import resolve_model_data_config
from torchvision import transforms

# 引入项目内的协议配置
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset.owdfa_protocols import get_classes_from_protocol


# ============ 配置 ============
class Config:
    # 数据路径 (OWDFA-CAL 项目)
    dataset_root = "/data1_hdd/lichuanlong/deepfake40++/OWDFA-CAL/data"

    # 模型配置
    backbone = "vit_base_patch14_dinov2.lvd142m"  # DINOv2 ViT-B/14
    pretrained = True  # 使用本地缓存的预训练权重
    freeze_backbone = True  # 冻结 backbone，只训练分类头
    image_size = 518  # DINOv2 ViT-B/14 需要 518x518

    # 训练配置
    batch_size = 32  # 冻结 backbone 时，24GB 4090 可上 32
    num_workers = 8
    pin_memory = True
    epochs = 15  # linear-probe 收敛快
    lr = 1e-3
    weight_decay = 1e-4

    # 实验配置
    seed = 2025
    exp_name = "dino_baseline"
    exp_dir = "/data1_hdd/lichuanlong/deepfake40++/OWDFA-CAL/exp/dino_baseline"
    protocol = 1  # 1/2/3 详见 dataset/owdfa_protocols.py

    # 硬件
    gpu_id = 4  # 空闲的 RTX 4090
    cudnn_benchmark = True


# ============ 工具函数 ============
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 固定输入尺寸下，benchmark=True 显著提速；不需要严格可复现
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


# ============ 数据集 ============
class OWDFA40Dataset(Dataset):
    def __init__(self, data_list, transform=None):
        self.data_list = data_list  # [(img_path, label), ...]
        self.transform = transform

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        img_path, label = self.data_list[idx]
        try:
            image = Image.open(img_path).convert('RGB')
        except:
            # 如果图片损坏，返回一个随机图片
            image = Image.new('RGB', (224, 224), (128, 128, 128))

        if self.transform:
            image = self.transform(image)

        return image, label


def prepare_data(args):
    """准备所有类别的训练和测试数据。

    修复点（相对原版）：
      1. 一次性扫描目录，避免外层 0..40 循环里反复 os.listdir。
      2. 把同 class_id 的多个文件夹合并（修 0_Real_CelebDF & 0_Real_FF++ 被丢的 bug）。
      3. class 0（real face）下采样到 10000，与项目内 owdfa_dataset.py 一致。
      4. 划分前先 shuffle，避免按文件名前 80% 取到不均衡分布。
    """
    np.random.seed(args.seed)
    samples_by_label = {}

    for folder in os.listdir(args.dataset_root):
        folder_path = os.path.join(args.dataset_root, folder)
        if not os.path.isdir(folder_path):
            continue
        try:
            label = int(folder.split('_')[0])
        except ValueError:
            continue

        imgs = []
        for dirpath, _, filenames in os.walk(folder_path):
            for f in filenames:
                if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    imgs.append(os.path.join(dirpath, f))

        print(f"[Collect] Label {label} | Folder '{folder}' | {len(imgs)} images")

        # real face 类别下采样到 10000（参考 dataset/owdfa_dataset.py:88-89）
        if label == 0 and len(imgs) > 10000:
            imgs = np.random.choice(imgs, size=10000, replace=False).tolist()

        samples_by_label.setdefault(label, []).extend(imgs)

    # 按 label 划分 train/test（每类前 80% 训练，20% 测试，但先 shuffle）
    train_data, test_data = [], []
    for label, paths in samples_by_label.items():
        paths = np.array(paths)
        np.random.shuffle(paths)
        split = int(len(paths) * 0.8)
        for p in paths[:split]:
            train_data.append((str(p), int(label)))
        for p in paths[split:]:
            test_data.append((str(p), int(label)))

    return train_data, test_data


# ============ 模型 ============
class DINOClassifier(nn.Module):
    def __init__(self, backbone_name, num_classes, pretrained=True, freeze_backbone=False, image_size=518):
        super().__init__()

        # 加载 backbone
        self.backbone = timm.create_model(backbone_name, pretrained=False, num_classes=0)

        # 如果有预训练权重，手动加载
        if pretrained:
            cache_dir = "/data1_hdd/lichuanlong/deepfake40++/OWDFA-CAL/cache"
            weight_path = f"{cache_dir}/models--timm--{backbone_name}/snapshots/4685c99dabffe5affac90bd99dbffd25801ae58d/model.safetensors"
            if os.path.exists(weight_path):
                print(f"加载本地预训练权重: {weight_path}")
                state_dict = {}
                try:
                    from safetensors.torch import load_file
                    state_dict = load_file(weight_path)
                except Exception:
                    state_dict = torch.load(weight_path, map_location='cpu', weights_only=True)
                self.backbone.load_state_dict(state_dict, strict=False)
            else:
                print(f"警告: 找不到预训练权重 {weight_path}，使用随机初始化")

        # 获取特征维度
        with torch.no_grad():
            dummy = torch.randn(1, 3, image_size, image_size)
            feat_dim = self.backbone(dummy).shape[1]

        print(f"DINOv2 feature dimension: {feat_dim}")

        # 分类头
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(0.2),
            nn.Linear(feat_dim, num_classes)
        )

        # 是否冻结 backbone
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def forward(self, x):
        features = self.backbone(x)
        logits = self.head(features)
        return logits


# ============ 训练 ============
def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    pbar = tqdm(dataloader, desc="Training")
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*correct/total:.2f}%'})

    return total_loss / total, 100. * correct / total


@torch.no_grad()
def evaluate(model, dataloader, criterion, device, known_classes, num_classes=41):
    model.eval()

    # 收集所有预测和标签
    all_preds = []
    all_labels = []
    all_confs = []
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in tqdm(dataloader, desc="Evaluating"):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        probs = F.softmax(outputs, dim=1)
        confs, preds = probs.max(1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_confs.extend(confs.cpu().numpy())

        total_loss += loss.item() * images.size(0)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_confs = np.array(all_confs)

    # 计算每个类的准确率
    print("\n" + "="*50)
    print("各类别准确率:")
    print("="*50)

    class_acc = {}
    for c in range(num_classes):
        mask = all_labels == c
        if mask.sum() > 0:
            acc = (all_preds[mask] == all_labels[mask]).mean() * 100
            class_acc[c] = acc
            print(f"Class {c:2d}: {acc:6.2f}% ({mask.sum():4d} samples)")

    # 按协议给定的 known_classes 划分 known/novel
    known_set = set(int(c) for c in known_classes)
    novel_classes = sorted(set(range(num_classes)) - known_set)

    known_mask = np.isin(all_labels, list(known_set))
    novel_mask = np.isin(all_labels, novel_classes)

    known_acc = (all_preds[known_mask] == all_labels[known_mask]).mean() * 100
    novel_acc = (all_preds[novel_mask] == all_labels[novel_mask]).mean() * 100

    print("="*50)
    print(f"\nOverall Accuracy: {100.*correct/total:.2f}%")
    print(f"Known Classes ({len(known_set)}) Accuracy: {known_acc:.2f}%")
    print(f"Novel Classes ({len(novel_classes)}) Accuracy: {novel_acc:.2f}%")
    print(f"Average Confidence: {all_confs.mean()*100:.2f}%")

    return {
        'loss': total_loss / total,
        'acc': 100. * correct / total,
        'known_acc': known_acc,
        'novel_acc': novel_acc,
        'class_acc': class_acc
    }


def main():
    args = Config()
    set_seed(args.seed)
    torch.backends.cudnn.benchmark = args.cudnn_benchmark

    # 选 GPU
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请检查驱动 / conda env")
    n_gpus = torch.cuda.device_count()
    if args.gpu_id >= n_gpus:
        raise RuntimeError(f"gpu_id={args.gpu_id} 超出可用数量 {n_gpus}")
    torch.cuda.set_device(args.gpu_id)
    device = torch.device(f'cuda:{args.gpu_id}')
    print(f"Using device: {device} | {torch.cuda.get_device_name(args.gpu_id)}")
    print(f"Available GPUs: {n_gpus}")

    # 从协议加载 known_classes（用 Config.protocol 而不是硬编码）
    known_classes, train_classes = get_classes_from_protocol(args.protocol)
    num_classes = max(train_classes) + 1  # 实际最大 class_id + 1
    print(f"Protocol {args.protocol} | known ({len(known_classes)}): {known_classes}")
    print(f"Train classes ({len(train_classes)}): {train_classes}")
    print(f"num_classes = {num_classes}")

    # 数据变换 (DINOv2 需要 518x518)
    size = args.image_size
    train_transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 准备数据
    print("\n准备数据...")
    train_data, test_data = prepare_data(args)

    print(f"训练样本数: {len(train_data)}")
    print(f"测试样本数: {len(test_data)}")

    train_dataset = OWDFA40Dataset(train_data, transform=train_transform)
    test_dataset = OWDFA40Dataset(test_data, transform=test_transform)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers,
        pin_memory=args.pin_memory, drop_last=True, persistent_workers=args.num_workers > 0,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers,
        pin_memory=args.pin_memory, persistent_workers=args.num_workers > 0,
    )

    # 创建模型
    print(f"\n创建模型: {args.backbone}")
    model = DINOClassifier(args.backbone, num_classes=num_classes,
                          pretrained=args.pretrained,
                          freeze_backbone=args.freeze_backbone,
                          image_size=args.image_size)
    model = model.to(device)

    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")

    # 优化器：只训 head（baseline linear-probe 风格）
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    # 训练
    print("\n开始训练...")
    best_known_acc = 0.0
    best_overall_acc = 0.0

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 40)

        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step()

        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")

        # 每个 epoch 评估
        results = evaluate(model, test_loader, criterion, device,
                           known_classes=known_classes, num_classes=num_classes)

        if results['acc'] > best_overall_acc:
            best_overall_acc = results['acc']
        if results['known_acc'] > best_known_acc:
            best_known_acc = results['known_acc']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'known_acc': best_known_acc,
                'overall_acc': best_overall_acc,
                'protocol': args.protocol,
            }, f"{args.exp_name}_best.pth")
            print(f"*** 最佳 (known) 模型已保存! Known Acc: {best_known_acc:.2f}% / Overall: {best_overall_acc:.2f}% ***")

    print("\n" + "="*50)
    print("训练完成!")
    print(f"最佳 Overall Acc: {best_overall_acc:.2f}%")
    print(f"最佳 Known Acc:   {best_known_acc:.2f}%")
    print("="*50)


if __name__ == '__main__':
    main()
