
import torch
from torch import nn
import torch.nn.functional as F
import torchvision

from typing import List, Optional, Dict, Any, Tuple
from matcher import HungarianMatcher, box_iou


class RTDETRCriterion(nn.Module):
    def __init__(self, nc:int, loss_weights:Optional[Dict]=None, use_aux:bool=True, matcher:Optional[HungarianMatcher] = None, alpha:float=0.25, gamma:float=2.0):
        super().__init__()

        self.nc = nc
        self.loss_weights = loss_weights
        if self.loss_weights is None:
            self.loss_weights = {"cls": 1, "bbox": 5, "giou": 2, "no_object": 0.1}

        self.matcher = matcher
        if self.matcher is None:
            self.matcher =  HungarianMatcher(cost_weights={"cls": 2, "bbox": 5, "giou": 2})

        self.device = None
        self.alpha= alpha
        self.gamma= gamma


    def _cls_loss(self, pred_scores: torch.Tensor, targets: torch.Tensor, num_gt: int):
        bs, nq = pred_scores.shape[:2]

        one_hot = torch.zeros((bs, nq, self.nc + 1), dtype=torch.int64, device=targets.device)
        one_hot.scatter_(2, targets.unsqueeze(-1), 1)

        one_hot = one_hot[..., :-1]

        loss = torchvision.ops.sigmoid_focal_loss(pred_scores, one_hot.float(), self.alpha, self.gamma, reduction='none')
        loss = loss.mean(1).sum()
        loss /= max(num_gt, 1) / nq

        return {"cls_loss" : loss.squeeze() * self.loss_weights['cls']}

    def _box_loss(self, pred_boxes : torch.Tensor, gt_boxes : torch.Tensor):

        loss = {}
        if len(gt_boxes) == 0:
            loss["box_loss"] = torch.tensor(0.0, device=self.device)
            loss['giou_loss'] = torch.tensor(0.0, device=self.device)
            return loss

        loss['box_loss'] = (F.smooth_l1_loss(pred_boxes, gt_boxes, reduction='sum') / len(gt_boxes) )  * self.loss_weights['bbox']
        loss['giou_loss'] = ((1.0 - box_iou(pred_boxes, gt_boxes, xywh=True, GIoU=True)).sum() / len(gt_boxes)) * self.loss_weights['giou']

        return loss

    def _aux_loss(self, pred_boxes, pred_scores, gt_boxes, gt_cls, gt_groups, match_indices=None):

        loss = torch.zeros(3, device=pred_boxes.device)

        for i, (aux_boxes, aux_scores) in enumerate(zip(pred_boxes, pred_scores)):
            loss_ = self._loss(aux_boxes, aux_scores, gt_boxes, gt_cls, gt_groups, match_indices=match_indices)
            loss[0] += loss_['cls_loss']
            loss[1] += loss_['box_loss']
            loss[2] += loss_['giou_loss']

        return {'cls_aux_loss':loss[0], "box_aux_loss":loss[1], 'giou_aux_loss':loss[2]}


    def _loss(self, pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups, match_indices=None):

        if match_indices is None:
            match_indices = self.matcher(pred_bboxes, pred_scores, gt_bboxes, gt_cls, gt_groups)


        idx, gt_idx = self._get_index(match_indices)

        pred_bboxes, gt_bboxes = pred_bboxes[idx], gt_bboxes[gt_idx]

        bs, nq = pred_scores.shape[:2]

        targets = torch.full((bs, nq), self.nc, device=pred_scores.device, dtype=gt_cls.dtype)
        targets[idx] = gt_cls[gt_idx]

        return {**self._cls_loss(pred_scores, targets, len(gt_bboxes)), **self._box_loss(pred_bboxes, gt_bboxes)}

    def forward(self, preds, batch, dn_bboxes=None, dn_scores=None, dn_meta=None):


        pred_boxes, pred_scores = preds

        self.device = pred_boxes.device


        gt_cls, gt_boxes, gt_groups = batch["cls"], batch["bboxes"], batch["gt_groups"]

        total_loss = {}

        total_loss.update(self._loss(pred_boxes[-1], pred_scores[-1], gt_boxes, gt_cls, gt_groups))
        total_loss.update(self._aux_loss(pred_boxes[:-1], pred_scores[:-1], gt_boxes, gt_cls, gt_groups))


        if dn_meta is not None:
            dn_pos_idx, dn_num_group = dn_meta["dn_pos_idx"], dn_meta["dn_num_group"]
            assert len(gt_groups) == len(dn_pos_idx)

            # Get the match indices for denoising
            match_indices = self.get_dn_match_indices(dn_pos_idx, dn_num_group, batch["gt_groups"])

            # Compute the denoising training loss
            # dn has like 6 layers outputs so calculate the last layer loss and the aux loss for intermediate losses
            dn_loss = self._loss(dn_bboxes[-1], dn_scores[-1], gt_boxes, gt_cls, gt_groups, match_indices=match_indices)
            dn_loss_aux = self._aux_loss(dn_bboxes[:-1], dn_scores[:-1], gt_boxes, gt_cls, gt_groups, match_indices=match_indices)
            total_loss.update({f"{k}_dn":v for k, v in dn_loss.items()})
            total_loss.update({f"{k}_aux_dn":v for k, v in dn_loss_aux.items()})

        else:
            # If no denoising metadata is provided, set denoising loss to zero
            total_loss.update({f"{k}_dn": torch.tensor(0.0, device=self.device) for k in total_loss.keys()})

        return total_loss


    @staticmethod
    def _get_index(match_indices: List[Tuple]) -> Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(match_indices)])
        src_idx = torch.cat([src for (src, _) in match_indices])
        dst_idx = torch.cat([dst for (_, dst) in match_indices])
        return (batch_idx, src_idx), dst_idx

    @staticmethod
    def get_dn_match_indices(dn_pos_idx, dn_num_group, gt_groups):
        dn_match_indices = []
        idx_groups = torch.as_tensor([0, *gt_groups[:-1]]).cumsum_(0)
        for i, num_gt in enumerate(gt_groups):
            if num_gt > 0:
                gt_idx = torch.arange(end=num_gt, dtype=torch.long) + idx_groups[i]
                gt_idx = gt_idx.repeat(dn_num_group)
                assert len(dn_pos_idx[i]) == len(gt_idx), (
                    f"Expected the same length, but got {len(dn_pos_idx[i])} and {len(gt_idx)} respectively."
                )
                dn_match_indices.append((dn_pos_idx[i], gt_idx))
            else:
                dn_match_indices.append((torch.zeros([0], dtype=torch.long), torch.zeros([0], dtype=torch.long)))
        return dn_match_indices
