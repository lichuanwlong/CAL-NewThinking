import torch
import torch.nn.functional as F
import lightning.pytorch as pl

import wandb
from loguru import logger
from timm.models import resume_checkpoint

from CAL.utils import gather_tensor, val_stat
import CAL.encoder as encoder
import CAL.optimizers as optimizers
import CAL.schedulers as schedulers


class SLModel(pl.LightningModule):
    def __init__(self, args, **kwargs):
        super().__init__()

        self.args = args
        # construct the encoder
        self.encoder = encoder.__dict__[args.model.name](**vars(args.model.params))
        if args.model.resume is not None:
            resume_checkpoint(self.encoder, args.model.resume)
            if args.local_rank == 0:
                logger.info(f'resume model from {args.model.resume}')

    def configure_optimizers(self):
        # --- V1.4 FIX: Differential learning rates for ViT ---
        # Backbone (frozen layers already excluded by requires_grad=False)
        # gets lower LR, new layers (projection, fc2, etc.) get higher LR
        is_vit = hasattr(self.encoder, 'encoder') and hasattr(self.encoder.encoder, 'blocks')
        
        if is_vit:
            # V1.9: Separate parameters: ViT backbone vs scene/identity branches
            vit_params = []
            scene_params = []
            identity_params = []
            other_params = []

            for name, param in self.encoder.named_parameters():
                if not param.requires_grad:
                    continue
                if 'encoder.' in name:  # ViT backbone params (only unfrozen ones)
                    vit_params.append(param)
                elif 'scene_' in name or 'scene_extractor' in name:
                    # V1.9: Scene branch
                    scene_params.append(param)
                elif 'identity_' in name or 'identity_extractor' in name:
                    # V1.9: Identity branch
                    identity_params.append(param)
                else:  # Other new layers
                    other_params.append(param)

            backbone_lr = getattr(self.args.optimizer.params, 'lr', 5e-5) * 0.3
            head_lr = getattr(self.args.optimizer.params, 'lr', 5e-5)

            param_groups = [
                {'params': vit_params, 'lr': backbone_lr, 'name': 'vit_backbone'},
            ]

            if scene_params:
                param_groups.append({'params': scene_params, 'lr': head_lr, 'name': 'scene_branch'})
            if identity_params:
                param_groups.append({'params': identity_params, 'lr': head_lr, 'name': 'identity_branch'})
            if other_params:
                param_groups.append({'params': other_params, 'lr': head_lr, 'name': 'other_layers'})

            optimizer = optimizers.__dict__[self.args.optimizer.name](
                param_groups, **{k: v for k, v in vars(self.args.optimizer.params).items() if k != 'lr'})

            lr_info = (f'Differential LR: vit_backbone={backbone_lr:.2e} ({len(vit_params)} params)')
            if scene_params:
                lr_info += f', scene={head_lr:.2e} ({len(scene_params)} params)'
            if identity_params:
                lr_info += f', identity={head_lr:.2e} ({len(identity_params)} params)'
            if other_params:
                lr_info += f', other={head_lr:.2e} ({len(other_params)} params)'
            logger.info(lr_info)
        else:
            optimizer = optimizers.__dict__[self.args.optimizer.name](
                self.encoder.parameters(), **vars(self.args.optimizer.params))

        if self.args.scheduler.name == "None":
            return optimizer
        
        # Create main scheduler
        base_scheduler = schedulers.__dict__[self.args.scheduler.name](
            optimizer, **vars(self.args.scheduler.params))
        
        # Add warmup wrapper if specified
        warmup_epochs = getattr(self.args, 'scheduler_warmup_epochs', 0)
        if warmup_epochs > 0:
            # Create a combined warmup + main scheduler
            milestones = [warmup_epochs]
            schedulers_list = [
                torch.optim.lr_scheduler.LinearLR(
                    optimizer, start_factor=0.1, end_factor=1.0, 
                    total_iters=warmup_epochs
                ),
                base_scheduler
            ]
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers_list, milestones=milestones
            )
            logger.info(f'Warmup scheduler: {warmup_epochs} epochs linear warmup + {self.args.scheduler.name}')
            return [optimizer], [scheduler]
        
        return [optimizer], [base_scheduler]

    def training_step(self, batch, batch_idx):
        pass


    def on_validation_epoch_start(self):
        self.val_step_outputs = {
            'preds': [],
            'label': [],
            'conf': [],
        }

    def validation_step(self, batch, batch_idx):
        images = batch['image']
        targets = batch['target']

        output = self.encoder(images)
        prob = F.softmax(output, dim=1)
        conf, pred = prob.max(1)

        self.val_step_outputs['preds'].extend(pred)
        self.val_step_outputs['label'].extend(targets)
        self.val_step_outputs['conf'].extend(conf)
        return pred

    def on_validation_epoch_end(self):
        logger.info(f'Epoch-{self.current_epoch} validation finished')

        y_pred = gather_tensor(self.val_step_outputs['preds'], dist_=False, to_numpy=True).astype(int)
        y_label = gather_tensor(self.val_step_outputs['label'], dist_=False, to_numpy=True).astype(int)
        y_conf = gather_tensor(self.val_step_outputs['conf'], dist_=False, to_numpy=True)

        results = val_stat(y_pred, y_label, y_conf, self.num_known)
        self.log_dict(results, on_epoch=True)
        logger.info(f"val_stat: {results}")

        try:
            if self.args.use_wandb:
                wandb.log(results, step=self.current_epoch)
        except:
            pass

    def predict_step(self, batch, batch_idx):
        images = batch['image']
        result = self.encoder.forward_features(images)
        # Handle both single-tensor and tuple returns
        if isinstance(result, tuple):
            feature = result[0]
        else:
            feature = result
        feature = feature.detach().cpu().numpy()

        return {
            'feature': feature,
            'target': batch['target'],
            'img_path': batch['img_path'],
        }
