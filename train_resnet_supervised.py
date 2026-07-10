"""
train_resnet_baseline.py

=========================================
基于 train_dino_baseline.py 的 ResNet 版本（Closed-set 全监督）
=========================================

相对 train_dino_baseline.py 的改动列表（搜索 '## CHANGED:'）：

1. ## CHANGED: Backbone 由 DINOv2 ViT 改为 ResNet50（也可换 resnet101）
2. ## CHANGED: image_size 改为 224（ResNet 标准输入）
3. ## CHANGED: feat_dim 自动从 backbone forward 中得到（ResNet50 = 2048）
4. ## CHANGED: 分类头去掉 LayerNorm（ResNet 输出已较好；保留也可）
5. ## CHANGED: freeze 策略改为可选冻结 stem+layer1（ResNet 常用做法）
6. ## CHANGED: 预训练权重加载路径匹配 timm ResNet 的 cache 目录
7. ## CHANGED: 训练超参微调（lr=1e-3 较适合 ResNet）
8. ## CHANGED: exp_name 改为 dino_closedset_resnet，避免和 DINO 实验混淆

其它逻辑（dataset、protocol、evaluate、train、log）保持完全一致。
"""

import os
import sys
import time
import random
import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import timm


# ===================== 训练模式开关 =====================
# True = Closed-set 全监督（所有类都参与训练）—— 诊断实验用
# False = Open-set 半监督（按 protocol 用 known classes）—— CAL 原设定
CLOSED_SET_MODE = True   ## CHANGED: 默认为 Closed-set


# ===================== Tee 多端日志 =====================
class Tee:
    """同时输出到 stdout 和日志文件。"""
    def __init__(self, log_path):
        self.terminal = sys.stdout
        self.log = open(log_path, 'a', buffering=1)

    def write(self, msg):
        self.terminal.write(msg)
        self.log.write(msg)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


def setup_logging(args):
    """创建日志目录，启动 Tee。"""
    os.makedirs(args.exp_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = os.path.join(args.exp_dir, f"{args.exp_name}_{timestamp}.log")
    # change code: 同时记录 stdout/stderr，报错也会写入日志文件
    tee = Tee(log_path)
    sys.stdout = tee
    sys.stderr = tee
    print(f"日志文件: {log_path}")


# ===================== 配置 =====================
class Config:
    # 数据路径 (OWDFA-CAL 项目)
    dataset_root = "/data1_hdd/lichuanlong/deepfake40++/OWDFA-CAL/data"

    # ============== 模型配置 ==============
    ## CHANGED: Backbone 由 DINOv2 ViT 改为 ResNet50
    backbone = "resnet50"   # 可改为 "resnet101", "resnet34", "resnext50_32x4d"
    pretrained = True
    freeze_backbone = False  # 全监督下微调整个网络
    ## CHANGED: 输入尺寸 224（ResNet 标准）
    image_size = 224

    # ============== 训练配置 ==============
    batch_size = 64        # 224x224 显存占用更小，可上调
    num_workers = 8
    pin_memory = True
    epochs = 50
    lr = 1e-3
    weight_decay = 1e-4

    # ============== 实验配置 ==============
    seed = 2025
    ## CHANGED: exp_name 区分 DINO 实验
    # old code: exp_name = "dino_closedset_resnet"
    # change code: ResNet 全监督实验单独命名，避免和 DINO 日志混在一起
    exp_name = "resnet_closedset"
    # old code: exp_dir = "/data1_hdd/lichuanlong/deepfake40++/OWDFA-CAL/exp/dino_supervised"
    # change code: ResNet checkpoint 和日志统一放到 resnet_supervised 目录
    exp_dir = "/data1_hdd/lichuanlong/deepfake40++/OWDFA-CAL/exp/resnet_supervised"
    # old code: protocol = 1
    # change code: closed-set 全监督不再依赖 protocol，类别直接从数据目录读取
    protocol = None

    # ============== 恢复训练 ==============
    resume = ""

    # ============== 硬件 ==============
    gpu_id = int(os.environ.get('GPU_ID', 0))
    cudnn_benchmark = True


# ===================== 工具函数 =====================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


# ===================== 数据集 =====================
class OWDFA40Dataset(Dataset):
    def __init__(self, data_list, transform=None):
        self.data_list = data_list  # [(img_path, label), ...]
        self.transform = transform

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        img_path, label = self.data_list[idx]
        try:
            img = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"无法加载图像: {img_path}, 错误: {e}")
            img = Image.new('RGB', (224, 224), color=(0, 0, 0))
        if self.transform:
            img = self.transform(img)
        return img, label



# change code: 按类别内部随机 8:2 划分，避免按路径整体切分导致类别泄漏/缺失
def split_data_by_class(data_list, train_ratio=0.8, seed=2025):
    rng = np.random.default_rng(seed)
    samples_by_label = {}
    for img_path, label in data_list:
        samples_by_label.setdefault(int(label), []).append((img_path, int(label)))

    train_data = []
    test_data = []
    for label in sorted(samples_by_label):
        samples = samples_by_label[label]
        indices = np.arange(len(samples))
        rng.shuffle(indices)
        split = int(len(indices) * train_ratio)
        train_indices = indices[:split]
        test_indices = indices[split:]
        train_data.extend(samples[i] for i in train_indices)
        test_data.extend(samples[i] for i in test_indices)
        print(f"[Split] Label {label}: train={len(train_indices)} test={len(test_indices)} total={len(samples)}")

    rng.shuffle(train_data)
    rng.shuffle(test_data)
    return train_data, test_data


def load_data_list(dataset_root):
    """
    扫描 dataset_root 下的所有子目录，每个子目录作为一个类。
    子目录名格式: "0_xxx" 或 "20_xxx" → label 为前缀数字
    返回 [(img_path, label), ...] 和 class_to_idx 字典
    """
    data_list = []
    class_to_idx = {}

    # 先收集所有类别目录并按 label 排序
    folders = []
    for folder in sorted(os.listdir(dataset_root)):
        folder_path = os.path.join(dataset_root, folder)
        if not os.path.isdir(folder_path):
            continue
        # 从 "0_Real_xxx" 或 "20_xxx" 提取数字
        try:
            label = int(folder.split('_')[0])
        except ValueError:
            print(f"跳过无法解析的目录: {folder}")
            continue
        folders.append((label, folder, folder_path))

    # 按 label 排序（保证标签连续）
    folders.sort(key=lambda x: x[0])
    for label, folder, folder_path in folders:
        class_to_idx[folder] = label
        for root, _, files in os.walk(folder_path):
            for f in files:
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
                    data_list.append((os.path.join(root, f), label))

    print(f"加载数据集: {len(folders)} 个类别, 共 {len(data_list)} 张图像")
    return data_list, class_to_idx


def get_classes_from_protocol(protocol_id):
    """模拟 protocol 接口，保持与 DINO 脚本兼容。
    在 Closed-set 模式下，所有类都参与训练。
    """
    if protocol_id == 1:
        known_classes = list(range(0, 21))    # 21 类 known
        train_classes = list(range(0, 41))    # 全部 41 类都参与训练
    elif protocol_id == 2:
        known_classes = list(range(0, 16))
        train_classes = list(range(0, 41))
    elif protocol_id == 3:
        known_classes = list(range(0, 11))
        train_classes = list(range(0, 41))
    else:
        raise ValueError(f"Unknown protocol {protocol_id}")
    return known_classes, train_classes


# ===================== 模型 =====================
## CHANGED: 类名 ResNetClassifier，原类名为 DINOClassifier
class ResNetClassifier(nn.Module):
    """ResNet 分类器：backbone (timm) + 简单分类头."""
    def __init__(self, backbone_name, num_classes, pretrained=True,
                 freeze_backbone=False, image_size=224):
        super().__init__()

        self.backbone = timm.create_model(backbone_name, pretrained=False, num_classes=0)

        if pretrained:
            # old code: cache_dir = "/data1_hdd/lichuanlong/deepfake40++/OWDFA-CAL/cache"
            # old code: weight_path = f"{cache_dir}/models--timm--{backbone_name}/snapshots"
            # change code: 优先查找本机已有的 timm/huggingface 缓存，避免离线机器退化为随机初始化
            candidate_roots = [
                f"/data1_hdd/lichuanlong/deepfake40++/OWDFA-CAL/cache/models--timm--{backbone_name}/snapshots",
                os.path.expanduser(f"~/.cache/torch/hub/checkpoints/models--timm--{backbone_name}/snapshots"),
                os.path.expanduser(f"~/.cache/torch/hub/checkpoints/models--timm--{backbone_name}.a1_in1k/snapshots"),
                os.path.expanduser(f"~/.cache/huggingface/hub/models--timm--{backbone_name}/snapshots"),
                os.path.expanduser(f"~/.cache/huggingface/hub/models--timm--{backbone_name}.a1_in1k/snapshots"),
            ]
            weight_file = None
            for root in candidate_roots:
                if not os.path.isdir(root):
                    continue
                for dirpath, _, filenames in os.walk(root):
                    for fname in filenames:
                        if fname.endswith(('.safetensors', '.bin', '.pth')):
                            weight_file = os.path.join(dirpath, fname)
                            break
                    if weight_file:
                        break
                if weight_file:
                    break

            if weight_file:
                print(f"加载本地预训练权重: {weight_file}")
                try:
                    from safetensors.torch import load_file
                    state_dict = load_file(weight_file)
                except Exception:
                    state_dict = torch.load(weight_file, map_location='cpu', weights_only=True)
                missing, unexpected = self.backbone.load_state_dict(state_dict, strict=False)
                print(f"预训练权重加载完成: missing={len(missing)}, unexpected={len(unexpected)}")
            else:
                # old code: 未找到项目 cache 时直接尝试远程 pretrained=True
                # change code: 本地缓存不存在时才尝试远程；离线失败会明确提示随机初始化
                try:
                    self.backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0)
                    print(f"使用远程预训练权重: {backbone_name}")
                except Exception as e:
                    print(f"无法加载预训练权重: {e}，使用随机初始化")

        with torch.no_grad():
            dummy = torch.randn(1, 3, image_size, image_size)
            feat_dim = self.backbone(dummy).shape[1]

        print(f"{backbone_name} feature dimension: {feat_dim}")

        # ## CHANGED: ResNet 输出已较好，可不加 LayerNorm；这里仍保留以保持一致
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(0.2),
            nn.Linear(feat_dim, num_classes)
        )

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            print("已冻结 backbone 参数")

    def forward(self, x):
        features = self.backbone(x)
        logits = self.head(features)
        return logits


# ===================== 训练（精简日志版）=====================
def train_one_epoch(model, dataloader, optimizer, criterion, device, log_interval=500):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(dataloader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

        if (batch_idx + 1) % log_interval == 0:
            print(f"  [{batch_idx+1}/{len(dataloader)}] loss={total_loss/total:.4f} acc={100.*correct/total:.2f}%")

    return total_loss / total, 100. * correct / total


# ===================== 评估 =====================
@torch.no_grad()
def evaluate(model, dataloader, criterion, device, known_classes, num_classes=41):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    all_confs = []

    for images, labels in dataloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        probs = F.softmax(logits, dim=1)
        confs = probs.gather(1, preds.unsqueeze(1)).squeeze(1)

        correct += (preds == labels).sum().item()
        total += images.size(0)

        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
        all_confs.append(confs.cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    all_confs = np.concatenate(all_confs)

    # 各类别准确率
    class_acc = {}
    for c in range(num_classes):
        mask = all_labels == c
        if mask.sum() > 0:
            class_acc[c] = (all_preds[mask] == all_labels[mask]).mean() * 100

    # ## CHANGED: Closed-set 模式下不再区分 known/novel
    overall_acc = 100. * correct / total
    avg_conf = all_confs.mean() * 100

    print(f"  Eval Summary: Overall={overall_acc:.2f}% Conf={avg_conf:.2f}%")

    # 弱类
    weak_classes = {c: acc for c, acc in class_acc.items() if acc < 40}
    if weak_classes:
        weak_str = ", ".join([f"C{c}:{acc:.1f}%" for c, acc in sorted(weak_classes.items())])
        print(f"  Weak classes (<40%): {weak_str}")

    return {
        'loss': total_loss / total,
        'acc': overall_acc,
        'class_acc': class_acc
    }


# ===================== 主函数 =====================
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

    # old code: 从 protocol 加载 known_classes / train_classes
    # old code: known_classes, train_classes = get_classes_from_protocol(args.protocol)
    # old code: num_classes = max(train_classes) + 1
    # change code: closed-set 全监督不使用 protocol，num_classes 在扫描数据后由真实标签决定
      # ## CHANGED: 限制单进程显存占用比例，避免和其他训练任务冲突
    # 直接硬编码：限制 device=0 的显存最多 55%
    torch.cuda.set_per_process_memory_fraction(0.55, device=0)
    print(f"## CHANGED: Closed-set 模式 = {CLOSED_SET_MODE}")

    # ## CHANGED: 数据变换（ImageNet 归一化，224 输入）
    size = args.image_size
    train_transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.1, 0.1, 0.1),  # ResNet 训练常用
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    test_transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # 加载所有数据
    print(f"\n加载数据: {args.dataset_root}")
    all_data, class_to_idx = load_data_list(args.dataset_root)
    labels = sorted({int(label) for _, label in all_data})
    num_classes = max(labels) + 1
    print(f"[Closed-set] 使用数据目录中的全部标签: {labels}")
    print(f"[Closed-set] num_classes = {num_classes}")

    # old code: filtered_data.sort(key=lambda x: x[0]); split = int(len(filtered_data) * 0.8)
    # change code: 每个类别内部随机 80/20 划分，保证 train/test 都覆盖每个类
    train_data, test_data = split_data_by_class(all_data, train_ratio=0.8, seed=args.seed)
    print(f"训练集: {len(train_data)} | 测试集: {len(test_data)}")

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
    ## CHANGED: 实例化 ResNetClassifier 而非 DINOClassifier
    model = ResNetClassifier(args.backbone, num_classes=num_classes,
                             pretrained=args.pretrained,
                             freeze_backbone=args.freeze_backbone,
                             image_size=args.image_size)
    model = model.to(device)

    # 优化器
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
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
    else:
        print(f"\n从 Epoch {start_epoch+1} 开始训练到 Epoch {args.epochs}")

    # 训练循环
    for epoch in range(start_epoch, args.epochs):
        lr = optimizer.param_groups[0]['lr']
        print(f"\nEpoch {epoch+1}/{args.epochs} (lr={lr:.6f})")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        scheduler.step()

        ## CHANGED: Closed-set 评估只传 num_classes
        # old code: results = evaluate(model, test_loader, criterion, device, known_classes=known_classes, num_classes=num_classes)
        # change code: protocol/known_classes 已不参与全监督评估
        results = evaluate(model, test_loader, criterion, device,
                           known_classes=None, num_classes=num_classes)

        if results['acc'] > best_overall_acc:
            best_overall_acc = results['acc']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'overall_acc': best_overall_acc,
                'protocol': args.protocol,
            # old code: }, f"{args.exp_name}_best.pth")
            # change code: checkpoint 保存到实验目录
            }, os.path.join(args.exp_dir, f"{args.exp_name}_best.pth"))
            print(f"  *** Best model saved! Overall={best_overall_acc:.2f}% ***")

        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'overall_acc': best_overall_acc,
            'protocol': args.protocol,
        # old code: }, f"{args.exp_name}_latest.pth")
        # change code: checkpoint 保存到实验目录
        }, os.path.join(args.exp_dir, f"{args.exp_name}_latest.pth"))

        print(f"  => Epoch {epoch+1} done | Train Loss={train_loss:.4f} Acc={train_acc:.2f}% | Overall={results['acc']:.2f}%")

    print("\n" + "="*60)
    print("训练完成!")
    print(f"最佳 Overall Acc: {best_overall_acc:.2f}%")
    print("="*60)


if __name__ == '__main__':
    main()