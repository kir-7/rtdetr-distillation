import torch

import albumentations as A
import cv2

from rtdetr_v2.layers import PretrainedHGNet
from rtdetr_v2.neck import Encoder
from rtdetr_v2.decoder import RTDETRDecoder
from rtdetr_v2.criterion import RTDETRCriterion
from rtdetr_v2.data import CocoDetection, collate_fn
from rtdetr_v2.rtdetr import RTDETR

def get_model_with_type(model_type='small', nc=1):
    loss_weights = {"cls": 1, "bbox": 5, "giou": 2}
    
    if model_type == 'small':
        # Student: Compact and Fast
        backbone = PretrainedHGNet("hgnet_tiny")
        encoder = Encoder(in_channels=[448, 512, 768], h_dim=256, n_heads=8, dim_ffn_aifi=512)
        decoder = RTDETRDecoder(nc=nc, in_chs=[256, 256, 256], nq=300, ndl=3, dim_ffn=512)
        
    elif model_type == 'large':
        backbone = PretrainedHGNet("hgnet_small") 
        
        teacher_in_channels = [768, 1024, 1536] 
        
        encoder = Encoder(in_channels=teacher_in_channels, h_dim=512, n_heads=8, dim_ffn_aifi=1024)
        decoder = RTDETRDecoder(nc=nc, in_chs=[512, 512, 512], nq=300, ndl=6, dim_ffn=1024)

    criterion = RTDETRCriterion(nc, loss_weights)
    model = RTDETR(backbone, encoder, decoder, criterion)
    return model

def get_model():

    # config for custom hgnetv2 but might not use that

    # stem_channels = [3, 32, 48]
    # stage_config =  {
    #                 # in_channels, mid_channels, out_channels, num_blocks, downsample, light_block, kernel_size, layer_num
    #                 "stage1": [48, 48, 128, 1, False, False, 3, 6],
    #                 "stage2": [128, 96, 512, 1, True, False, 3, 6],
    #                 "stage3": [512, 192, 1024, 3, True, True, 5, 6],
    #                 "stage4": [1024, 384, 2048, 1, True, True, 5, 6],
    #             }

    # criterion loss weights, give more weight to cls_loss as after 50 epochs i notice that cls needs to be better
    
    loss_weights = {"cls": 1, "bbox": 5, "giou": 2}

    backbone = PretrainedHGNet("hgnet_tiny")

    encoder = Encoder([448, 512, 768], 256, 8, 0.2, dim_ffn_aifi=512)

    decoder = RTDETRDecoder(nc=1, in_chs = [256, 256, 256], dropout=0.2, nq=100, ndl=3, dim_ffn=768)
    criterion = RTDETRCriterion(1, loss_weights)

    model = RTDETR(backbone, encoder, decoder, criterion)

def get_data_args(image_size=560):
    from albumentations.pytorch import ToTensorV2

    val_transform = A.Compose([
        A.LongestMaxSize(max_size=image_size),
        A.PadIfNeeded(
            min_height=image_size, 
            min_width=image_size, 
            border_mode=cv2.BORDER_CONSTANT,
            fill=114
        ),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(format='coco', label_fields=['class_labels']))

    transform_list = []
    transform_list.extend([
            A.LongestMaxSize(max_size=image_size),
            A.PadIfNeeded(
                min_height=image_size, 
                min_width=image_size, 
                border_mode=cv2.BORDER_CONSTANT,
                fill=114
            )
        ])
    transform_list.extend([
        A.Affine(
            p=0.7,  # Apply more often
            scale=(0.5, 1.0),        # Increase scaling range
            translate_percent=0.10,   # Increase translation
            rotate=(-10, 10),         # MUCH more rotation. Use a range.
            shear=(-10, 10),           # MUCH more shear.
            fill=114
        ),

        A.Perspective(
            scale=(0.05, 0.1), # How strong the perspective effect is
            pad_mode=cv2.BORDER_CONSTANT,
            p=0.3,
            fill=114
        ),

        A.OneOf([
            A.RandomBrightnessContrast(p=0.8),
            A.HueSaturationValue(
                hue_shift_limit=0.015,
                sat_shift_limit=0.7,
                val_shift_limit=0.4,
                p=0.9
            ),
            A.RGBShift(p=0.8),
            A.ColorJitter(p=0.8),
        ], p=0.5), # Increased probability for the group
                
        
        A.HorizontalFlip(p=0.4),
        A.VerticalFlip(p=0.3),
        
        A.OneOf([
            A.Blur(blur_limit=3, p=1.0),
            A.GaussianBlur(blur_limit=3, p=1.0),
        ], p=0.01),
        
        A.ToGray(p=0.01),
        A.CLAHE(p=0.01),
        A.ImageCompression(quality_range=(75, 100), p=0.01),
        
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

    train_transform = A.Compose(
        transform_list,
        bbox_params=A.BboxParams(format='coco', min_visibility=0.3, label_fields=['class_labels'])
    )
    
    train_dataset = CocoDetection("/content/coco_dataset/train/images", "/content/coco_dataset/train/annotations/instances_train.json", transforms=train_transform,  split='train', remap_coco_categories=True, mosaic_prob=1, img_size=image_size)
    test_dataset = CocoDetection("/content/coco_dataset/val/images", "/content/coco_dataset/val/annotations/instances_val.json", transforms=val_transform, split='val', remap_coco_categories=True, mosaic_prob=0, img_size=image_size)

    return {
        "train": {
            "dataset": train_dataset,
            "batch_size": 64, # This is your micro-batch size
            "shuffle": True,
            "collate_fn": collate_fn,
            "num_workers": 2, # Added for efficiency
            "pin_memory": True, # Added for efficiency
            "drop_last":True
        },
        "val": {
            "dataset": test_dataset,
            "batch_size": 64, # Validation can often use a larger batch size
            "shuffle": False, # No need to shuffle validation data
            "collate_fn": collate_fn,
            "num_workers": 2, # Added for efficiency
            "pin_memory": True # Added for efficiency
        }
    }

def get_optimizers(model, epochs, steps_per_epoch, device):
    from torchmetrics.detection import MeanAveragePrecision    

    params_group = [{"params":model.backbone.parameters(), "lr":1e-5},
                    {"params":model.head.parameters(), "lr":3e-4},
                    {'params':model.segment.parameters(), "lr":3e-4}]

    optimizer = torch.optim.AdamW(params_group, lr=3e-4, betas=(0.9, 0.999), weight_decay=0.0)
    
    # sch_func = multi_cycle()
    
    # scheduler = torch.optim.lr_scheduler.LamdaLR(optimizer, sch_func)

    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=[pg['lr'] for pg in optimizer.param_groups], epochs=epochs, steps_per_epoch=steps_per_epoch, pct_start=0.35, div_factor=25, final_div_factor=1e4)
    
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0 = epochs * 0.33)

    scaler = torch.amp.GradScaler(device.type, enabled=True)
    val_metrics = MeanAveragePrecision(box_format='xywh').to('cuda')


    return optimizer, scheduler, scaler, val_metrics


    