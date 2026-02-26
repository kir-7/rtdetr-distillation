
import torch
from torch import nn
import torch.nn.functional as F

import numpy as np
from scipy.optimize import linear_sum_assignment

from typing import List, Optional, Dict, Any, Tuple


def box_iou(box1, box2, xywh, GIoU=False, eps=1e-7):
    if xywh:  # transform from xywh to xyxy
        (x1, y1, w1, h1), (x2, y2, w2, h2) = box1.chunk(4, -1), box2.chunk(4, -1)
        w1_, h1_, w2_, h2_ = w1 / 2, h1 / 2, w2 / 2, h2 / 2
        b1_x1, b1_x2, b1_y1, b1_y2 = x1 - w1_, x1 + w1_, y1 - h1_, y1 + h1_
        b2_x1, b2_x2, b2_y1, b2_y2 = x2 - w2_, x2 + w2_, y2 - h2_, y2 + h2_
    else:  # x1, y1, x2, y2 = box1
        b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, -1)
        b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, -1)
        w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
        w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps

    inter = (b1_x2.minimum(b2_x2) - b1_x1.maximum(b2_x1)).clamp_(0) * (
        b1_y2.minimum(b2_y2) - b1_y1.maximum(b2_y1)
    ).clamp_(0)

    # Union Area
    union = w1 * h1 + w2 * h2 - inter + eps

    iou = inter / union

    if GIoU:
        cw = b1_x2.maximum(b2_x2) - b1_x1.minimum(b2_x1)  # convex (smallest enclosing box) width
        ch = b1_y2.maximum(b2_y2) - b1_y1.minimum(b2_y1)  # convex height
        c_area = cw * ch + eps

        return iou - (c_area - union) / c_area

    return iou  # IoU


class HungarianMatcher(nn.Module):
    def __init__(self, cost_weights:Optional[Dict]=None, alpha:float=0.25, gamma:float=2.0):
        super().__init__()
        self.cost_weights = cost_weights
        if self.cost_weights is None:
            self.cost_weights = {'cls':1, "giou":2, "bbox":5}  # regression is a harder task than classification
        self.alpha = alpha
        self.gamma = gamma


    def forward(self, pred_boxes:torch.Tensor, pred_scores:torch.Tensor, gt_boxes:torch.Tensor, gt_classes:torch.Tensor, gt_groups:List[int]):

        bs, nq, nc = pred_scores.shape

        if sum(gt_groups) == 0:
            return [(torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long)) for _ in range(bs)]

        pred_scores = pred_scores.detach().view(-1, nc)

        pred_scores = F.sigmoid(pred_scores) # use focal loss
        pred_boxes = pred_boxes.detach().view(-1, 4)

        pred_scores = pred_scores[:, gt_classes]

        neg_cls_cost = (1-self.alpha) * (pred_scores ** self.gamma) * (-(1 - pred_scores + 1e-8).log())
        pos_cls_cost = self.alpha * ((1- pred_scores) ** self.gamma) * (-(pred_scores + 1e-8).log())

        cost_cls = pos_cls_cost - neg_cls_cost



        cost_bbox = (pred_boxes.unsqueeze(1) - gt_boxes.unsqueeze(0)).abs().sum(-1)  # (bs * num_queries, num_gt)
        cost_giou = 1.0 - box_iou(pred_boxes.unsqueeze(1), gt_boxes.unsqueeze(0), xywh=True, GIoU=True).squeeze(-1)

        cost = (cost_cls * self.cost_weights['cls']) + (cost_bbox * self.cost_weights['bbox']) + (cost_giou * self.cost_weights['giou'])

        cost = cost.view(bs, nq, -1).cpu()
        indices = [linear_sum_assignment(c[i]) for i, c in enumerate(cost.split(gt_groups, -1))]

        gt_groups = torch.as_tensor([0, *gt_groups[:-1]]).cumsum_(0)  # (idx for queries, idx for gt)

        return [
            (torch.tensor(i, dtype=torch.long), torch.tensor(j, dtype=torch.long) + gt_groups[k])
            for k, (i, j) in enumerate(indices)
        ]
