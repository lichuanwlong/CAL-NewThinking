"""
Baseline training script for comparing backbone performance (ResNet vs DINO).
Uses standard cross-entropy loss without CAL-specific components.
Trained on known classes only, evaluated on all classes (open-set setting).
"""

import argparse
import os
import random

import numpy as np
from loguru import logger

import torch
from torch.utils.data import DataLoader

import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger

from CAL.encoder.baseline_models import BaselineClassifier
from dataset.owdfa_protocols import get_classes_from_protocol
from dataset.owdfa_dataset import get_owdfa_datasets
from dataset.transforms import create_data_transforms_ws, WS_ViewGenerator
from utils.general_utils import init_experiment
from CAL.utils.eval import val_stat

def init_seed_torch(seed=42):
    """Sets random seeds for reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


class BaselineLightningModule(pl.LightningModule):
    """Simple training module with cross-entropy loss."""
    
    def __init__(self, model, args):
        super().__init__()
        self.model = model
        self.args = args
        self.criterion = torch.nn.CrossEntropyLoss()
        self.save_hyperparameters(ignore=['model'])
        self.num_known = len(args.known_classes)
        
    def forward(self, x):
        return self.model(x)
    
    def training_step(self, batch, batch_idx):
        # Dataset returns dict with 'image' as list of [weak, strong] views
        images = batch['image'][0]  # Use weak view for baseline
        labels = batch['target']
        
        # Only train on known class samples
        known_mask = labels < self.num_known
        if known_mask.sum() > 0:
            logits = self(images[known_mask])
            loss = self.criterion(logits, labels[known_mask])
            acc = (logits.argmax(dim=1) == labels[known_mask]).float().mean()
        else:
            # Return zero loss if no known samples in batch
            loss = torch.tensor(0.0, device=self.device, requires_grad=True)
            acc = torch.tensor(0.0, device=self.device)
        
        self.log('train_loss', loss, prog_bar=True)
        self.log('train_acc', acc, prog_bar=True)
        return loss
    
    def on_validation_epoch_start(self):
        self.val_step_outputs = {
            'preds': [],
            'labels': [],
            'confs': [],
        }
    
    def validation_step(self, batch, batch_idx):
        images = batch['image']
        if isinstance(images, list):
            images = images[0]
        labels = batch['target']
        logits = self(images)
        
        # Store predictions for open-set evaluation
        probs = torch.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
        
        self.val_step_outputs['preds'].append(pred.cpu())
        self.val_step_outputs['labels'].append(labels.cpu())
        self.val_step_outputs['confs'].append(conf.cpu())
        
        # Only compute loss for known class samples
        known_mask = labels < self.num_known
        if known_mask.any():
            loss = self.criterion(logits[known_mask], labels[known_mask])
            self.log('val_loss', loss, prog_bar=True)
        return logits
    
    def on_validation_epoch_end(self):
        logger.info(f'Epoch-{self.current_epoch} validation finished')
        
        y_pred = torch.cat(self.val_step_outputs['preds']).numpy().astype(int)
        y_label = torch.cat(self.val_step_outputs['labels']).numpy().astype(int)
        y_conf = torch.cat(self.val_step_outputs['confs']).numpy()
        
        results = val_stat(y_pred, y_label, y_conf, self.num_known)
        self.log_dict(results, on_epoch=True)
        logger.info(f"val_stat: {results}")
    
    def on_test_epoch_start(self):
        self.test_step_outputs = {
            'preds': [],
            'labels': [],
            'confs': [],
        }
    
    def test_step(self, batch, batch_idx):
        images = batch['image']
        if isinstance(images, list):
            images = images[0]
        labels = batch['target']
        logits = self(images)
        loss = self.criterion(logits, labels)
        
        # Store predictions for open-set evaluation
        probs = torch.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
        
        self.test_step_outputs['preds'].append(pred.cpu())
        self.test_step_outputs['labels'].append(labels.cpu())
        self.test_step_outputs['confs'].append(conf.cpu())
        
        self.log('test_loss', loss, prog_bar=True)
        return loss
    
    def on_test_epoch_end(self):
        logger.info(f'Test finished')
        
        y_pred = torch.cat(self.test_step_outputs['preds']).numpy().astype(int)
        y_label = torch.cat(self.test_step_outputs['labels']).numpy().astype(int)
        y_conf = torch.cat(self.test_step_outputs['confs']).numpy()
        
        results = val_stat(y_pred, y_label, y_conf, self.num_known)
        self.log_dict(results)
        logger.info(f"test_stat: {results}")
    
    def configure_optimizers(self):
        # Use different optimizers for ViT vs CNN
        is_vit = hasattr(self.model, 'is_vit') and self.model.is_vit
        
        if is_vit:
            # AdamW with weight decay is better for ViT
            optimizer = torch.optim.AdamW(
                self.parameters(), 
                lr=5e-5,  # Lower LR for fine-tuning pretrained ViT
                weight_decay=0.05,
                betas=(0.9, 0.999)
            )
            # Cosine annealing with warmup for ViT
            warmup_epochs = 5
            total_epochs = self.args.epochs
            
            def lr_lambda(epoch):
                if epoch < warmup_epochs:
                    return (epoch + 1) / warmup_epochs  # Linear warmup
                else:
                    # Cosine decay
                    progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
                    return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)))
            
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
            logger.info(f'Using AdamW optimizer with cosine annealing + warmup for ViT (lr=5e-5, weight_decay=0.05)')
        else:
            # Adam for ResNet
            optimizer = torch.optim.Adam(self.parameters(), lr=2e-4, weight_decay=1e-3)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.05)
            logger.info(f'Using Adam optimizer with StepLR for CNN (lr=2e-4, weight_decay=1e-3)')
        
        return [optimizer], [scheduler]


def main():
    parser = argparse.ArgumentParser(description="Baseline training for backbone comparison")
    
    # Data settings
    parser.add_argument("--dataset_root", type=str, default="", help="Root directory of the dataset")
    parser.add_argument("--predictor_path", type=str, default="", help="Path to auxiliary predictor")
    parser.add_argument("--image_size", type=int, default=256, help="Input image resolution")
    parser.add_argument("--mean", nargs=3, type=float, default=[0.485, 0.456, 0.406])
    parser.add_argument("--std", nargs=3, type=float, default=[0.229, 0.224, 0.225])
    
    # Training config
    parser.add_argument("--batch_size", type=int, default=128, help="Mini-batch size")
    parser.add_argument("--epochs", type=int, default=50, help="Total epochs")
    parser.add_argument("--print_interval", type=int, default=10)
    parser.add_argument("--val_interval", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prop_train_labels", type=float, default=0.75)
    
    # Model config
    parser.add_argument("--model_encoder", type=str, default="resnet50")
    parser.add_argument("--model_num_classes", type=int, default=41)
    parser.add_argument("--model_drop_rate", type=float, default=0.2)
    parser.add_argument("--model_pretrained", action='store_true', default=False)
    
    # Experiment
    parser.add_argument("--exp_root", type=str, default="exp")
    parser.add_argument("--runner_name", type=str, default="Baseline")
    parser.add_argument("--exp_name", type=str, default="baseline")
    parser.add_argument("--protocol", type=int, default=1)
    
    # Evaluation
    parser.add_argument("--eval_only", action='store_true', default=False, help="Only evaluate, skip training")
    parser.add_argument("--eval_ckpt", type=str, default="", help="Path to checkpoint for evaluation")
    
    args = parser.parse_args()
    
    # Protocol config
    known_classes, all_classes = get_classes_from_protocol(args.protocol)
    args.known_classes = known_classes
    args.all_classes = all_classes
    # For open-set baseline: train only on known classes
    args.train_classes = known_classes
    logger.info(f"Protocol {args.protocol}, known classes {known_classes}, all classes {all_classes}")
    
    # Seeds
    init_seed_torch(args.seed)
    pl.seed_everything(args.seed, workers=True)
    
    # Init experiment
    init_experiment(args)
    
    # Model
    # For open-set: model outputs all classes (41), but only known classes are trained
    model = BaselineClassifier(
        encoder=args.model_encoder,
        num_classes=len(all_classes),  # All classes for open-set
        drop_rate=args.model_drop_rate,
        pretrained=args.model_pretrained,
        img_size=args.image_size
    )
    
    # Data transforms
    weak_transform, strong_transform = create_data_transforms_ws(args, split='train')
    train_transform = WS_ViewGenerator(weak_transform=weak_transform, strong_transform=strong_transform)
    test_transform = create_data_transforms_ws(args, split='test')
    
    # Datasets - get all datasets, but only use labelled for baseline training
    datasets = get_owdfa_datasets(
        train_transform=train_transform, test_transform=test_transform,
        train_classes=args.train_classes, all_classes=args.all_classes,
        dataset_root=args.dataset_root, predictor_path=args.predictor_path,
        prop_train_labels=args.prop_train_labels, known_classes=args.known_classes
    )
    
    # For baseline: only use labelled dataset (known classes only)
    train_dataset = datasets['train_labelled']
    test_dataset = datasets['test']
    
    logger.info(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")
    
    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, 
                              num_workers=args.num_workers, drop_last=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers)
    
    # Lightning module
    lightning_model = BaselineLightningModule(model, args)
    
    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(args.log_dir, 'checkpoints'),
        filename='best',
        monitor='known_acc',
        mode='max',
        save_top_k=1
    )
    
    # Logger
    tb_logger = TensorBoardLogger(save_dir=args.log_dir, name='logs')
    
    # Trainer
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=1,
        callbacks=[checkpoint_callback],
        logger=tb_logger,
        check_val_every_n_epoch=args.val_interval,
        log_every_n_steps=args.print_interval
    )
    
    # Train or evaluate
    if args.eval_only:
        # Load checkpoint and evaluate
        if not args.eval_ckpt or not os.path.exists(args.eval_ckpt):
            raise FileNotFoundError(f"Checkpoint not found: {args.eval_ckpt}")
        
        logger.info(f"Loading checkpoint from {args.eval_ckpt}")
        checkpoint = torch.load(args.eval_ckpt, map_location='cpu', weights_only=False)
        lightning_model.load_state_dict(checkpoint['state_dict'])
        
        # Run test on test set
        trainer.test(lightning_model, test_loader)
        logger.info("Evaluation completed!")
    else:
        # Train
        trainer.fit(lightning_model, train_loader, test_loader)
        logger.info("Baseline training completed!")


if __name__ == "__main__":
    main()
