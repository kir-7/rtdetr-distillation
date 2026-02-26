import torch
import os
from tqdm.auto import tqdm
from torch.utils.data import DataLoader
from rtdetr_v2.plotting import plot_rtdetr_training_metrics, plot_rtdetr_validation_metrics
import json

class RTDETRDistillTrainer:
    def __init__(self, model, train_loader, val_loader, optimizer, scheduler, scaler, 
                 val_metrics, ema=None, device='cuda', save_path="./experiments/base"):
        self.model = model.to(device)
        self.teacher = None # Set this for distillation
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.scaler = scaler
        self.val_metrics = val_metrics
        self.ema = ema
        self.device = device
        self.save_path = save_path
        os.makedirs(save_path, exist_ok=True)

        self.feat_projector = None

        self.training_history = []
        self.validation_history = []
        self.best_map = 0
        self.global_step = 0

    def set_teacher(self, teacher_model, kd_type='logit', alpha=0.5):
        """Prepares the trainer for distillation"""
        self.teacher = teacher_model.to(self.device).eval()
        for p in self.teacher.parameters():
            p.requires_grad = False
        self.kd_type = kd_type # 'logit', 'feature', 'box'
        self.alpha = alpha

        print(f"Distillation training with\n  Teacher model paramters: {sum(p.numel() for p in self.teacher.parameters())}\n    Student model paramters: {sum(p.numel() for p in self.model.parameters())}")

    def compute_distillation_loss(self, s_preds, t_preds):
        """Calculates the distillation component of the loss"""
        # s_preds/t_preds structure: (dec_bboxes, dec_scores, enc_bboxes, enc_scores, ...)
        s_bboxes, s_scores = s_preds[0], s_preds[1]
        t_bboxes, t_scores = t_preds[0], t_preds[1]

        if self.kd_type == 'logit':
            # KL Divergence for classification logits
            soft_s = torch.log_softmax(s_scores / 2.0, dim=-1)
            soft_t = torch.softmax(t_scores / 2.0, dim=-1)
            return torch.nn.functional.kl_div(soft_s, soft_t, reduction='batchmean') * 4.0
        
        elif self.kd_type == 'box':
            # L1 Loss for bounding box mimicking
            return torch.nn.functional.l1_loss(s_bboxes, t_bboxes)
        
        elif self.kd_type == 'feature':
            # loss between student and teacher encoder feature maps 
            # feature maps is of form (y1, y2, y3),
            s_feats, t_feats = s_preds[-1], t_preds[-1]

            # compute loss between last level feature map
            s_f, t_f = s_feats[-1], t_feats[-1]

            if s_f.shape[1] != t_f.shape[1]:

                # init the feat_project for the first time
                if self.feat_projector is None: 
                    self.feat_projector = torch.nn.Conv2d(s_f.shape[1], t_f.shape[1], 1).to(self.device)  # To convert the feature maps for teacher and student to same dim
                    self.optimizer.add_param_group({'params': self.feat_projector.parameters()})                
            
                s_f = self.feat_projector(s_f)

            return torch.nn.functional.mse_loss(s_f, t_f)
        
        # case where it is baseline for either small or large rtdetr then no distillation loss
        return torch.tensor(0.0).to(self.device)

    def train_one_epoch(self, epoch, mosaic_close_ep=30):
        self.model.train()
        if epoch == (self.train_loader.dataset.epochs - mosaic_close_ep):
            self.train_loader.dataset.mosaic_prob = 0.0
            
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        for batch in pbar:
            batch = {k: v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
            
            with torch.autocast(device_type=self.device.type):
                # Standard Loss
                loss, loss_dict = self.model.loss(batch)
                
                # Distillation Loss (If teacher exists)
                if self.teacher is not None:
                    with torch.no_grad():
                        t_preds = self.teacher(batch['img'])
                    s_preds = self.model(batch['img'])  # since model is training at this points s_preds will be (*decoder_outs, enc_feats)
                    
                    # teacher is always in eval model so teacher output preds will be of form (y, x) where x is (*decoder_outs, enc_feats) therefore
                    actual_t_preds = t_preds if self.teacher.training else t_preds[1] 

                    distill_loss = self.compute_distillation_loss(s_preds, actual_t_preds)
                    loss = (1 - self.alpha) * loss + (self.alpha * distill_loss)
                    loss_dict['distill_loss'] = distill_loss.item()

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            if self.ema: self.ema.update(self.model)
            self.optimizer.zero_grad(set_to_none=True)
            self.scheduler.step()

            # Logging           
            loss_dict.update({'loss': loss.item(), 'step': self.global_step, 'lr1': self.optimizer.param_groups[0]['lr']}, )
            self.training_history.append(loss_dict)
            self.global_step += 1
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

    @torch.no_grad()
    def validate(self, epoch):
        self.model.eval()
        self.val_metrics.reset()
        
        for batch in self.val_loader:
            batch = {k: v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
            with torch.autocast(device_type=self.device.type):
                loss_preds, preds = self.model.predict(batch, conf=0.2)
            
            # Metric formatting (Using your existing logic)
            targets = self._prepare_targets(batch)
            formatted_preds = self._prepare_preds(preds)
            self.val_metrics.update(formatted_preds, targets)

        metrics = self.val_metrics.compute()
        metrics = {k: v.item() if torch.is_tensor(v) else v for k, v in metrics.items()}
        metrics['epoch'] = epoch
        
        print(f"Epoch {epoch} mAP: {metrics['map']:.4f}")
        if metrics['map'] > self.best_map:
            self.best_map = metrics['map']
            torch.save(self.model.state_dict(), f"{self.save_path}/best.pt")
        
        self.validation_history.append(metrics)
        return metrics

    def _prepare_targets(self, batch):
        targets = []
        h, w = batch.get('scale', (640, 640))
        for i in range(len(batch['img'])):
            indices = (batch['batch_idx'] == i)
            boxes = batch['boxes'][indices].clone()
            boxes[:, 0::2] *= w
            boxes[:, 1::2] *= h
            targets.append({'boxes': boxes, 'labels': batch['cls'][indices]})
        return targets

    def _prepare_preds(self, preds):
        return [{"boxes": o[:, :4], "scores": o[:, -2], "labels": o[:, -1].type(torch.int)} for o in preds]

    def save_history(self):
        
        output = {
                    "metadata": {"exp_name":f"RTDETR {self.kd_type} distillation", "save_path":self.save_path, "teacher_parameters":sum(p.numel() for p in self.teacher.parameters()), "student_parameters":sum(p.numel() for p in self.model.parameters())},
                    "training": self.training_history,
                    "validation": self.validation_history
                }

        history_path = os.path.join(self.save_path, "history.json")
        with open(history_path, 'w') as f:
            json.dump(output, f, indent=4)

        torch.save(self.model.state_dict(), f"{self.save_path}/last.pt")
        plot_rtdetr_training_metrics(self.training_history, f"{self.save_path}/train.png")
        plot_rtdetr_validation_metrics(self.validation_history, f"{self.save_path}/val.png")
        

    def fit(self, epochs):
        try:
            for epoch in range(epochs):
                self.train_one_epoch(epoch)
                if epoch % 5 == 0:
                    self.validate(epoch)
            
            print(f"Training done for {epochs} EPOCHS\n Saving Model weights and metrics history")
            self.save_history() # Final save
        except KeyboardInterrupt:
            self.save_history()
