import torch
from torch import nn
import os
import math
from copy import deepcopy

# this model class is not structured, properly add a config for the model and control the component arguments using that

class RTDETR(nn.Module):
    def __init__(self, backbone, encoder, decoder, criterion):
        super().__init__()
        self.backbone = backbone
        self.encoder = encoder
        self.decoder = decoder

        self.criterion = criterion

    @classmethod
    def from_pretrained(cls, path, map_location=None, **model_kwargs):

        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint file not found: {path}")

        try:
            model = cls(**model_kwargs)

            if map_location is None:
                map_location = 'cuda' if torch.cuda.is_available() else 'cpu'

            checkpoint = torch.load(path, map_location=map_location)

            if isinstance(checkpoint, dict):
                if 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                elif 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                else:
                    state_dict = checkpoint
            else:
                state_dict = checkpoint

            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

            if missing_keys:
                print(f"Missing keys in checkpoint: {missing_keys}")
            if unexpected_keys:
                print(f"Unexpected keys in checkpoint: {unexpected_keys}")

            model.eval()

            return model

        except Exception as e:
            raise RuntimeError(f"Error loading checkpoint from {path}: {str(e)}")

    def forward(self, x, batch=None):

        feats = self.encoder(self.backbone(x))  # feats is tuple of (y1, y2, y3)
        outs = self.decoder(feats, batch)  # batch is required for denosing part only during training

        if self.training:
            return outs + (feats, )
        
        return (outs[0], outs[1]+(feats, ))

    def loss(self, batch, preds=None):

        img = batch['img']

        bs = len(img)
        batch_idx = batch["batch_idx"]
        gt_groups = [(batch_idx == i).sum().item() for i in range(bs)]
        targets = {
            "cls": batch["cls"].to(img.device, dtype=torch.long).view(-1),
            "bboxes": batch["boxes"].to(device=img.device),
            "batch_idx": batch_idx.to(img.device, dtype=torch.long).view(-1),
            "gt_groups": gt_groups,
        }

        preds = self.forward(img, batch=targets) if preds is None else preds
        dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta, enc_feats = preds if self.training else preds[1]
        if dn_meta is None:
            dn_bboxes, dn_scores = None, None
        else:
            dn_bboxes, dec_bboxes = torch.split(dec_bboxes, dn_meta["dn_num_split"], dim=2)
            dn_scores, dec_scores = torch.split(dec_scores, dn_meta["dn_num_split"], dim=2)

        # this is the "including hybrid encoder predictions into loss" part

        dec_bboxes = torch.cat([enc_bboxes.unsqueeze(0), dec_bboxes])  # (7, bs, 300, 4)
        dec_scores = torch.cat([enc_scores.unsqueeze(0), dec_scores])

        loss = self.criterion((dec_bboxes, dec_scores), targets, dn_bboxes=dn_bboxes, dn_scores=dn_scores, dn_meta=dn_meta)
        return sum(loss.values()), {k:v.detach() for k, v in loss.items() if k in ['cls_loss', "box_loss", "giou_loss"]}

    @torch.no_grad()
    def predict(self, batch, conf=0.5):
        self.eval()

        img = batch['img']

        bs = len(img)
        batch_idx = batch["batch_idx"]
        gt_groups = [(batch_idx == i).sum().item() for i in range(bs)]
        targets = {
            "cls": batch["cls"].to(img.device, dtype=torch.long).view(-1),
            "bboxes": batch["boxes"].to(device=img.device),
            "batch_idx": batch_idx.to(img.device, dtype=torch.long).view(-1),
            "gt_groups": gt_groups,
        }

        # this is only called when self.training is false, so the out is (y, x) where x also contains the feat maps
        predict_outs = self.forward(img, batch=targets)

        # preds should be (y, x) with out enc feats for backward compatibility
        preds = (predict_outs[0], predict_outs[1][:-1])

        # post process for geting the bboxes and respective classes
        # return bboxes and classes and process for metrics in trainer class

        if not isinstance(preds, (list, tuple)):  # list for PyTorch inference but list[0] Tensor for export inference
            preds = [preds, None]

        bs, _, nd = preds[0].shape
        bboxes, scores = preds[0].split((4, nd - 4), dim=-1)

        w, h = batch['scale']

        bboxes[:, :, 0::2] *= w
        bboxes[:, :, 1::2] *= h

        outputs = [torch.zeros((0, 6), device=bboxes.device)] * bs

        for i, bbox in enumerate(bboxes):  # (300, 4)

            # bbox = ops.xywh2xyxy(bbox) dont convert to xyxy, keep in xywh

            score, cls = scores[i].max(-1)  # (300, )

            pred = torch.cat([bbox, score[..., None], cls[..., None]], dim=-1)  # filter

            # Sort by confidence to correctly get internal metrics
            # pred = pred[score.argsort(descending=True)]   # i dont know why this is required

            outputs[i] = pred[score > conf]

        return preds, outputs  # the outputs are of shape (n_preds, 6) where it is for each prediction the bbox coords in xywh and the score and the pred cls


class EMAModel:
    """
    Exponential Moving Average tracker for model parameters.
    
    This class maintains a shadow copy of model parameters that are updated
    using exponential moving average during training.
    """
    
    def __init__(self, model, decay=0.9999, tau=2000, updates=0):
        """
        Initialize EMA for 'model' with given arguments.

        Args:
            model (nn.Module): Model to create EMA for.
            decay (float, optional): Maximum EMA decay rate.
            tau (int, optional): EMA decay time constant.
            updates (int, optional): Initial number of updates.
        """
        self.ema = deepcopy(model).eval()  # FP32 EMA
        self.updates = updates  # number of EMA updates
        self.decay = lambda x: decay * (1 - math.exp(-x / tau))  # decay exponential ramp (to help early epochs)
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.enabled = True

    def update(self, model):
        """
        Update EMA parameters.

        Args:
            model (nn.Module): Model to update EMA from.
        """
        if self.enabled:
            self.updates += 1
            d = self.decay(self.updates)

            msd = model.state_dict()  # model state_dict
            for k, v in self.ema.state_dict().items():
                if v.dtype.is_floating_point:  # true for FP16 and FP32
                    v *= d
                    v += (1 - d) * msd[k].detach()
                    # assert v.dtype == msd[k].dtype == torch.float32, f'{k}: EMA {v.dtype},  model {msd[k].dtype}'
