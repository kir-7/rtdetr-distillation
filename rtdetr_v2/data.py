import torch
from torch import nn
import torch.nn.functional as F
from torchvision import datasets

import numpy as np
from typing import List, Optional, Dict, Any, Tuple
import random
import cv2

mscoco_category2name = {
    1: 'person',
    2: 'bicycle',
    3: 'car',
    4: 'motorcycle',
    5: 'airplane',
    6: 'bus',
    7: 'train',
    8: 'truck',
    9: 'boat',
    10: 'traffic light',
    11: 'fire hydrant',
    13: 'stop sign',
    14: 'parking meter',
    15: 'bench',
    16: 'bird',
    17: 'cat',
    18: 'dog',
    19: 'horse',
    20: 'sheep',
    21: 'cow',
    22: 'elephant',
    23: 'bear',
    24: 'zebra',
    25: 'giraffe',
    27: 'backpack',
    28: 'umbrella',
    31: 'handbag',
    32: 'tie',
    33: 'suitcase',
    34: 'frisbee',
    35: 'skis',
    36: 'snowboard',
    37: 'sports ball',
    38: 'kite',
    39: 'baseball bat',
    40: 'baseball glove',
    41: 'skateboard',
    42: 'surfboard',
    43: 'tennis racket',
    44: 'bottle',
    46: 'wine glass',
    47: 'cup',
    48: 'fork',
    49: 'knife',
    50: 'spoon',
    51: 'bowl',
    52: 'banana',
    53: 'apple',
    54: 'sandwich',
    55: 'orange',
    56: 'broccoli',
    57: 'carrot',
    58: 'hot dog',
    59: 'pizza',
    60: 'donut',
    61: 'cake',
    62: 'chair',
    63: 'couch',
    64: 'potted plant',
    65: 'bed',
    67: 'dining table',
    70: 'toilet',
    72: 'tv',
    73: 'laptop',
    74: 'mouse',
    75: 'remote',
    76: 'keyboard',
    77: 'cell phone',
    78: 'microwave',
    79: 'oven',
    80: 'toaster',
    81: 'sink',
    82: 'refrigerator',
    84: 'book',
    85: 'clock',
    86: 'vase',
    87: 'scissors',
    88: 'teddy bear',
    89: 'hair drier',
    90: 'toothbrush'
}

mscoco_category2label = {k: i for i, k in enumerate(mscoco_category2name.keys())}
mscoco_label2category = {v: k for k, v in mscoco_category2label.items()}
mscoco128_category2label = {i+1:i for i in range(80)}
mscoco128_label2category = {v:k for k, v in mscoco128_category2label.items()}

vital_category2name = {1:"number"}
vital_category2label = {1:0}
vital_label2category = {0:1}

class CocoDetection(datasets.CocoDetection):
    def __init__(self, img_folder, ann_file, transforms, subset_size=None, split='train', remap_coco_categories=False, mosaic_prob=0.5, img_size=640):
        super().__init__(img_folder, ann_file)

        self._transforms = transforms
        self.remap_coco_categories = remap_coco_categories
        self.mscoco_category2label = mscoco_category2label

        self.mosaic_prob = mosaic_prob
        self.img_size = img_size
        self.min_mask_area_pixels = 1000 # Min mask area to be kept after mosaic clipping

        if subset_size is not None:
            if subset_size > len(self.ids):
                subset_size = len(self.ids)
            self.ids = self.ids[:subset_size] if split=="train" else self.ids[-subset_size:]
            print(f"Using a subset of {len(self.ids)} images for split '{split}'.")
        

    def prepare(self, img, target):
        w, h = img.size
        image_id = target["image_id"]
        anno = target["annotations"]
        anno = [obj for obj in anno if 'iscrowd' not in obj or obj['iscrowd'] == 0]        

        boxes = np.array([obj["bbox"] for obj in anno], dtype=np.float32).reshape(-1, 4)
                
        # all the boxes should be xywh format already
        if len(boxes) > 0:
            boxes[:, 0] = np.clip(boxes[:, 0], 0, w)  # x
            boxes[:, 1] = np.clip(boxes[:, 1], 0, h)  # y
            boxes[:, 2] = np.clip(boxes[:, 2], 0, w - boxes[:, 0])  # width
            boxes[:, 3] = np.clip(boxes[:, 3], 0, h - boxes[:, 1])  # height

        if self.remap_coco_categories:
            classes = [vital_category2label[obj["category_id"]] for obj in anno]
        else:
            classes = [obj["category_id"] for obj in anno]

        if len(boxes) > 0:
            keep = (boxes[:, 3] > 0) & (boxes[:, 2] > 0)  # width > 0 and height > 0
            boxes = boxes[keep]
            classes = np.array(classes)[keep].tolist()

        target = {}
        target["boxes"] = boxes
        target["cls"] = classes
        target["image_id"] = image_id

        area = np.array([obj["area"] for obj in anno])
        iscrowd = np.array([obj["iscrowd"] if "iscrowd" in obj else 0 for obj in anno])
        if len(boxes) > 0:
            target['area'] = area[keep]
            target['iscrowd'] = iscrowd[keep]
        else:
            target['area'] = np.array([])
            target['iscrowd'] = np.array([])

        target["orig_size"] = np.array([int(h), int(w)])
        target["size"] = np.array([int(h), int(w)])

        return np.array(img), target

    def mosaic_augmentation(self, idx):
        all_boxes, all_classes, all_masks = [], [], []
        mosaic_size = self.img_size * 2
        mosaic_img = np.full((mosaic_size, mosaic_size, 3), 114, dtype=np.uint8)

        xc = int(random.uniform(self.img_size * 0.5, self.img_size * 1.5))
        yc = int(random.uniform(self.img_size * 0.5, self.img_size * 1.5))

        indices = [idx] + random.choices(range(len(self.ids)), k=3)

        for i, index in enumerate(indices):
            img_raw, target_raw = super().__getitem__(index)
            image_id = self.ids[index]
            img, target = self.prepare(img_raw, {'image_id': image_id, 'annotations': target_raw})
            
            # Unpack the structured target dictionary
            boxes = target['boxes']
            classes = target['cls']
            h, w = target['orig_size']
            
            # Define placement coordinates
            if i == 0:  # top left
                x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
                x1b, y1b, x2b, y2b = w - (x2a - x1a), h - (y2a - y1a), w, h
            elif i == 1:  # top right
                x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, mosaic_size), yc
                x1b, y1b, x2b, y2b = 0, h - (y2a - y1a), min(w, x2a - x1a), h
            elif i == 2:  # bottom left
                x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(mosaic_size, yc + h)
                x1b, y1b, x2b, y2b = w - (x2a - x1a), 0, w, min(y2a - y1a, h)
            else:  # bottom right
                x1a, y1a, x2a, y2a = xc, yc, min(xc + w, mosaic_size), min(mosaic_size, yc + h)
                x1b, y1b, x2b, y2b = 0, 0, min(w, x2a - x1a), min(y2a - y1a, h)

            mosaic_img[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
            padw, padh = x1a - x1b, y1a - y1b

            if len(boxes) > 0:
                boxes_xyxy = boxes.copy()
                boxes_xyxy[:, 2] += boxes_xyxy[:, 0]
                boxes_xyxy[:, 3] += boxes_xyxy[:, 1]
                boxes_xyxy[:, 0::2] = np.clip(boxes_xyxy[:, 0::2] + padw, x1a, x2a)
                boxes_xyxy[:, 1::2] = np.clip(boxes_xyxy[:, 1::2] + padh, y1a, y2a)
                boxes_xywh = boxes_xyxy.copy()
                boxes_xywh[:, 2] -= boxes_xywh[:, 0]
                boxes_xywh[:, 3] -= boxes_xywh[:, 1]
                valid_bbox_area = (boxes_xywh[:, 2] > 1) & (boxes_xywh[:, 3] > 1)

                if valid_bbox_area.any():
                    candidate_boxes = boxes_xywh[valid_bbox_area]
                    candidate_classes = np.array(classes)[valid_bbox_area]
                    
                    for j in range(len(candidate_boxes)):
                        box = candidate_boxes[j]
                        cls = candidate_classes[j]
                        all_boxes.append(box)
                        all_classes.append(cls)

        # Final resize and scaling of all annotations
        scale = self.img_size / mosaic_size
        final_img = cv2.resize(mosaic_img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        final_boxes = np.array(all_boxes) * scale if len(all_boxes) > 0 else np.empty((0, 4))
        
        return final_img, final_boxes, all_classes

    def __getitem__(self, idx):
        
        use_mosaic = random.random() < self.mosaic_prob and len(self.ids) >= 4

        if use_mosaic:
            img, boxes, class_labels = self.mosaic_augmentation(idx)
        else:
            img_raw, target_raw = super().__getitem__(idx)
            image_id = self.ids[idx]
            img, target = self.prepare(img_raw, {'image_id': image_id, 'annotations': target_raw})
            boxes = target['boxes']
            class_labels = target['cls']            
        
        if self._transforms is not None:
            
            transformed = self._transforms(
                image=img,
                bboxes=boxes if len(boxes) > 0 else [],
                class_labels=class_labels,
                masks=list(masks)
            )
            img = transformed['image']
            boxes = np.array(transformed['bboxes'])
            class_labels = transformed['class_labels']
            masks = transformed['masks'] 

        final_target = {}
        final_target['img'] = img 
        final_target['cls'] = torch.tensor(class_labels, dtype=torch.long)

        if len(boxes) > 0:
            
            # boxes are in xywh format
            boxes_xywh = boxes.copy()
            h, w = img.shape[-2:]
            boxes_xywh[:, 0::2] /= w
            boxes_xywh[:, 1::2] /= h
            final_target['boxes'] = torch.tensor(boxes_xywh, dtype=torch.float32)

            # --- KEY CHANGE: Create the combined mask ---
            # 1. Start with an empty mask
            combined_mask = np.zeros((h, w), dtype=np.uint8)
            # 2. "Paint" each individual instance mask onto the combined mask
            for mask in masks:
                # If the mask is a tensor, convert it to a NumPy array first
                if isinstance(mask, torch.Tensor):
                    mask = mask.cpu().numpy()
                # Ensure mask is uint8 for bitwise operations
                mask = mask.astype(np.uint8)
                # Use bitwise OR to merge the masks.
                combined_mask = np.bitwise_or(combined_mask, mask)

           
            
        else:
            # Handle cases with no objects
            h, w = img.shape[-2:]                    
            final_target['boxes'] = torch.empty((0, 4), dtype=torch.float32)
            
        # This is for the collate_fn to create the 'batch_idx' tensor later
        final_target['batch_idx'] = torch.zeros(len(boxes)) if len(boxes) > 0 else torch.empty((0,))

        return final_target           
    
def collate_fn(batch:List[Dict]):

    # model wants all the boxes to be concatenated, as if they belong to one image, and the use batch_idx to seperate them

    new_batch = {}
    batch = [dict(sorted(b.items())) for b in batch]  # make sure the keys are in the same order
    keys = batch[0].keys()
    values = list(zip(*[list(b.values()) for b in batch]))

    for i, k in enumerate(keys):

        value = values[i]

        if k== "img":
            value = torch.stack(value, 0)
        if k in {"boxes", "cls"}:
            value = torch.cat(value, 0)

        new_batch[k] = value

    new_batch["batch_idx"] = list(new_batch["batch_idx"])


    for i in range(len(new_batch["batch_idx"])):
        new_batch["batch_idx"][i] += i

    new_batch["batch_idx"] = torch.cat(new_batch["batch_idx"], 0)
    return new_batch
