"""
DINOv2 Feature Baseline for OWDFA-40
有监督训练：所有类别的全部样本用于训练，评估在测试集上的性能
v2: 增加 epoch 到 50，支持从 checkpoint 恢复训练
v2.1: 修复 nohup 下 tqdm 日志爆炸问题
"""

import os
import argparse
import random
from datetime import datetime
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


# ============ 日志 ============
class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


_LOG_FILE = None


def setup_logging(args):
    global _LOG_FILE
    os.makedirs(args.exp_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(args.exp_dir, f"{args.exp_name}_{timestamp}.log")
    _LOG_FILE = open(log_path, "a", buffering=1, encoding="utf-8")
    sys.stdout = Tee(sys.stdout, _LOG_FILE)
    sys.stderr = Tee(sys.stderr, _LOG_FILE)
    print(f"日志文件: {log_path}")
    return log_path


# ============ 配置 ============
class Config:
    # 数据路径 (OWDFA-CAL 项目)
    dataset_root = "/data1_hdd/lichuanlong/deepfake40++/OWDFA-CAL/data"

    # 模型配置
    backbone = "vit_base_patch14_dinov2.lvd142m"  # DINOv2 ViT-B/14
    pretrained = True  # 使用本地缓存的预训练权重
    # old code: freeze_backbone = True  # 冻结 backbone，只训练分类头
    freeze_backbone = False  # supervised upper bound: 微调整个 DINO backbone + 分类头
    image_size = 518  # DINOv2 ViT-B/14 需要 518x518

    # 训练配置
    batch_size = 32  # 冻结 backbone 时，24GB 4090 可上 32
    num_workers = 8
    pin_memory = True
    epochs = 50  # 从 15 增加到 50，让模型充分收敛
    # old code: lr = 1e-3
    # change code: DINO/ViT 全量微调 backbone 用小学习率，head 保持较大学习率
    backbone_lr = 1e-5
    head_lr = 1e-3
    weight_decay = 1e-4

    # 实验配置
    seed = 2025
    exp_name = "dino_closedset"
    # old code: exp_dir = "/data1_hdd/lichuanlong/deepfake40++/OWDFA-CAL/exp/dino_baseline"
    exp_dir = "/data1_hdd/lichuanlong/deepfake40++/OWDFA-CAL/exp/dino_supervised"
    protocol = 1  # 1/2/3 详见 dataset/owdfa_protocols.py

    # 恢复训练配置 (默认不恢复，closed-set 全新训练)
    resume = ""  # 不恢复 checkpoint
    # resume = "/data1_hdd/lichuanlong/deepfake40++/OWDFA-CAL/dino_baseline_best.pth"  # 如需恢复

    # 硬件
    gpu_id = int(os.environ.get('GPU_ID', 2))  # 默认 GPU 2，可通过环境变量覆盖
    cudnn_benchmark = True


# ============ 工具函数 ============
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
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
            image = Image.new('RGB', (224, 224), (128, 128, 128))

        if self.transform:
            image = self.transform(image)

        return image, label


def prepare_data(args):
    """准备所有类别的训练和测试数据。"""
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

        # old code: if label == 0 and len(imgs) > 10000: imgs = np.random.choice(imgs, size=10000, replace=False).tolist()
        # change code: closed-set supervised upper bound 使用全部 real 样本，不对 label 0 下采样
        samples_by_label.setdefault(label, []).extend(imgs)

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

        self.backbone = timm.create_model(backbone_name, pretrained=False, num_classes=0)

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
                # old code: self.backbone.load_state_dict(state_dict, strict=False)
                # change code: 打印权重加载情况，确认 DINO 预训练 backbone 是否完整加载
                missing, unexpected = self.backbone.load_state_dict(state_dict, strict=False)
                print(f"预训练权重加载完成: missing={len(missing)}, unexpected={len(unexpected)}")
            else:
                print(f"警告: 找不到预训练权重 {weight_path}，使用随机初始化")

        with torch.no_grad():
            dummy = torch.randn(1, 3, image_size, image_size)
            feat_dim = self.backbone(dummy).shape[1]

        print(f"DINOv2 feature dimension: {feat_dim}")

        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(0.2),
            nn.Linear(feat_dim, num_classes)
        )

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def forward(self, x):
        features = self.backbone(x)
        logits = self.head(features)
        return logits


# ============ 训练（精简日志版） ============
def train_one_epoch(model, dataloader, optimizer, criterion, device, log_interval=500):
    """训练一个 epoch，每隔 log_interval 个 batch 打印一次，epoch 结束打印汇总。"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(dataloader):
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

        # 每隔 log_interval 个 batch 打印一次进度
        if (batch_idx + 1) % log_interval == 0:
            print(f"  [{batch_idx+1}/{len(dataloader)}] loss={loss.item():.4f} acc={100.*correct/total:.2f}%")

    avg_loss = total_loss / total
    avg_acc = 100. * correct / total
    print(f"  Train Summary: Loss={avg_loss:.4f}, Acc={avg_acc:.2f}%")
    return avg_loss, avg_acc


@torch.no_grad()
def evaluate(model, dataloader, criterion, device, num_classes=41):
    """Closed-set 评估：所有类都参与训练，直接看 Overall ACC。"""
    model.eval()

    all_preds = []
    all_labels = []
    all_confs = []
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in dataloader:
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

    # 各类别准确率
    class_acc = {}
    for c in range(num_classes):
        mask = all_labels == c
        if mask.sum() > 0:
            acc = (all_preds[mask] == all_labels[mask]).mean() * 100
            class_acc[c] = acc

    # Closed-set: 不再区分 known/novel，所有类一视同仁
    overall_acc = 100. * correct / total
    avg_conf = all_confs.mean() * 100

    # 只打印汇总，不逐类打印
    print(f"  Eval Summary: Overall={overall_acc:.2f}% Conf={avg_conf:.2f}%")

    # 弱类（准确率 < 40%）单独列出（用于诊断）
    weak_classes = {c: acc for c, acc in class_acc.items() if acc < 40}
    if weak_classes:
        weak_str = ", ".join([f"C{c}:{acc:.1f}%" for c, acc in sorted(weak_classes.items())])
        print(f"  Weak classes (<40%): {weak_str}")

    return {
        'loss': total_loss / total,
        'acc': overall_acc,
        'class_acc': class_acc
    }


def main():
    args = Config()
    setup_logging(args)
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

    # 从协议加载 known_classes
    known_classes, train_classes = get_classes_from_protocol(args.protocol)
    num_classes = max(train_classes) + 1
    print(f"Protocol {args.protocol} | known ({len(known_classes)}) | num_classes = {num_classes}")

    # 数据变换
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
    print(f"训练样本数: {len(train_data)}, 测试样本数: {len(test_data)}")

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

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}, 可训练参数量: {trainable_params:,}")

    # 优化器 & scheduler
    # old code: optimizer = torch.optim.AdamW(model.head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # old code: optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=args.weight_decay)
    # change code: DINO 全量微调采用分组学习率，避免 1e-3 直接冲坏预训练 backbone
    optimizer = torch.optim.AdamW([
        {"params": (p for p in model.backbone.parameters() if p.requires_grad), "lr": args.backbone_lr},
        {"params": (p for p in model.head.parameters() if p.requires_grad), "lr": args.head_lr},
    ], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    print(f"Optimizer: backbone_lr={args.backbone_lr}, head_lr={args.head_lr}, weight_decay={args.weight_decay}")
    criterion = nn.CrossEntropyLoss()

    # 恢复训练
    start_epoch = 0
    best_overall_acc = 0.0

    if args.resume and os.path.exists(args.resume):
        print(f"\n从 checkpoint 恢复: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_overall_acc = checkpoint['overall_acc']
        print(f"恢复自 Epoch {checkpoint['epoch']} | Best Overall: {best_overall_acc:.2f}%")
        print(f"从 Epoch {start_epoch+1} 继续训练到 Epoch {args.epochs}")
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs - start_epoch
        )
    else:
        print("\n从头开始训练")

    # 训练
    print("\n" + "="*60)
    print("开始训练")
    print("="*60)

    for epoch in range(start_epoch, args.epochs):
        lr = optimizer.param_groups[0]['lr']
        print(f"\nEpoch {epoch+1}/{args.epochs} (lr={lr:.6f})")

        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step()

        results = evaluate(model, test_loader, criterion, device,
                           num_classes=num_classes)

        # Closed-set: 只跟踪 Overall ACC
        if results['acc'] > best_overall_acc:
            best_overall_acc = results['acc']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'overall_acc': best_overall_acc,
                'protocol': args.protocol,
            }, f"{args.exp_name}_best.pth")
            print(f"  *** Best model saved! Overall={best_overall_acc:.2f}% ***")

        # 保存 latest checkpoint
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'overall_acc': best_overall_acc,
            'protocol': args.protocol,
        }, f"{args.exp_name}_latest.pth")

        # 一行汇总（Closed-set，只看 Overall）
        print(f"  => Epoch {epoch+1} done | Train Loss={train_loss:.4f} Acc={train_acc:.2f}% | Overall={results['acc']:.2f}%")

    print("\n" + "="*60)
    print("训练完成!")
    print(f"最佳 Overall Acc: {best_overall_acc:.2f}%")
    print("="*60)


if __name__ == '__main__':
    main()
