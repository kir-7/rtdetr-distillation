import torch
from torch.utils.data import DataLoader

from rtdetr_v2.config import get_data_args, get_model, get_optimizers, get_model_with_type
from rtdetr_v2.rtdetr import EMAModel
from rtdetr_v2.plotting import plot_rtdetr_training_metrics, plot_rtdetr_validation_metrics

import os
import json 
from tqdm.auto import tqdm

def denormalize_boxes(boxes, h, w):

    denorm_boxes = boxes.clone()
    denorm_boxes[:, 0::2] *= w
    denorm_boxes[:, 1::2] *= h
    return denorm_boxes

# a very simple training loop to overfit the model

EPOCHS = 100
data_loader_args = get_data_args(image_size=640)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_type= "small"

model = get_model_with_type(model_type)

model = model.to(device)
ema = EMAModel(model)

train_loader = DataLoader(**data_loader_args['train'])
val_loader = DataLoader(**data_loader_args['val'])

# optimizer, scheduler, scaler = get_optimizers(model, EPOCHS, len(train_loader), device)
optimizer, scheduler, scaler, val_metrics = get_optimizers(model, EPOCHS, device)

save_path = f"./runs/{model_type}_rtdetr_baseline"
os.makedirs(save_path, exist_ok=True)

training_history = []
validation_history = []

global_step = 0
best_map = 0
mosaic_close_ep = 30

pbar = tqdm(range(EPOCHS), desc='Training')

print(f"Training the RTDETR model type: {model_type} with parameters: {sum(p.numel() for p in model.parameters())}")


for epoch in pbar:
    if epoch == EPOCHS - mosaic_close_ep:
        train_loader.dataset.mosaic_prob = 0.0
        train_loader.iterator = train_loader._get_iterator() 

    scheduler.step()

    # train the model for one epoch
    model.train()
    for batch in train_loader:

        batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v  for k, v in batch.items()}        
        with torch.autocast(device_type=device.type):
            loss, loss_dict = model.loss(batch)

        scaler.scale(loss).backward()    
            
        scaler.unscale_(optimizer)                                                                                                                                                  
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)                                                                                                           
        scaler.step(optimizer)                                                                                                                                                      
        scaler.update()    
        ema.update(model)
        optimizer.zero_grad(set_to_none=True)
        

        current_lr1 = optimizer.param_groups[0]['lr']
        current_lr2 = optimizer.param_groups[1]['lr']
        current_lr3 = optimizer.param_groups[2]['lr']
        details = {
            "step":global_step,
            'loss': f'{loss.item():.4f}',
            "GIoU_loss":f'{loss_dict["giou_loss"].detach().cpu().item():.4f}',
            "cls_loss":f'{loss_dict["cls_loss"].detach().cpu().item():.4f}',
            "box_loss":f'{loss_dict["box_loss"].detach().cpu().item():.4f}',
            'lr1': f'{current_lr1:.8f}',
            'lr2': f'{current_lr2:.8f}',
            'lr3': f'{current_lr3:.8f}'
        }

        training_history.append(details)
        global_step += 1


    # validate every 5 epochs:
    if epoch % 5 == 0:

        model.eval()
        val_metrics.reset()
        avg_loss, avg_giou, avg_box, avg_cls = 0, 0, 0, 0
        total = len(val_loader)

        with torch.no_grad():

            for batch in val_loader:
                
                batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
                
                with torch.autocast(device_type=device.type):
                    loss_preds, preds = model.predict(batch, conf=0.2)
                    loss, loss_dict = model.loss(batch, loss_preds)
                
                batch['scale'] = (640, 640)

                avg_loss += loss.item()
                avg_cls += loss_dict['cls_loss'].detach().cpu().item()
                avg_giou += loss_dict['giou_loss'].detach().cpu().item()
                avg_box += loss_dict['box_loss'].detach().cpu().item()

                targets = []

                for i in range(len(batch['img'])):
                    gt_indices = (batch['batch_idx'] == i)


                    targets.append({
                        'boxes': denormalize_boxes(batch['boxes'][gt_indices], *batch['scale']),
                        'labels': batch['cls'][gt_indices],
                    })
                boxes = [o[:, :4] for o in preds]
                labels = [o[:, -1].type(torch.int) for o in preds]
                scores = [o[:, -2] for o in preds]

                preds = [{"boxes":b, "labels":l, 'scores':s} for b, l, s in zip(boxes, labels, scores)]

                val_metrics.update(preds, targets)

        metrics = val_metrics.compute()
        details = {k:v.item() for k, v in metrics.items() if k.startswith('map') or k.startswith('mar')}
        details.update({"epoch":epoch})

        avg_loss /= total
        avg_giou /= total
        avg_cls /= total
        avg_box /= total

        details.update({
            'loss': f'{avg_loss:.4f}',
            "GIoU_loss":f'{avg_giou:.4f}',
            "cls_loss":f'{avg_cls:.4f}',
            "box_loss":f'{avg_box:.4f}'
        })
        
        print(details)        
        if details['map']  > best_map:
            best_map = details['map']
            print(f"New best mAP: {best_map:.4f}! Saving model...")
            torch.save(model.state_dict(), f"{save_path}/best.pt")

        validation_history.append(details)

print(f"saving last weights to: {save_path}/last.pt")
torch.save(model.state_dict(), f"{save_path}/last.pt")

print(f"saving ema weights to: {save_path}/ema.pt")
torch.save(ema.ema.state_dict(), f"{save_path}/ema.pt")


plot_rtdetr_training_metrics(training_history, f"{save_path}/train.png")
plot_rtdetr_validation_metrics(validation_history, f"{save_path}/val.png")

# save the training and validation history objects

output = {
    "metadata": {"exp_name":f"{model_type} Rtdetr baseline", "save_path":save_path, "parameters":sum(p.numel() for p in model.parameters())},
    "training": training_history,
    "validation": validation_history
}

history_path = os.path.join(save_path, "history.json")
with open(history_path, 'w') as f:
    json.dump(output, f, indent=4)

print(f"History updated: {history_path}")

    