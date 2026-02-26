from rtdetr_v2.config import get_data_args, get_model, get_optimizers, get_model_with_type
from rtdetr_v2.rtdetr import EMAModel, RTDETR
from trainer import RTDETRTrainer
import torch
import argparse

'''
We need to do these things:

1. Train a large RTDETR model (already have a pretrained model, i think)
2. Train a small RTDETR model (need to do this independently using the original main.py)
3. Train small RTDETR using 3 distillation techniques
4. Will end up with 4 logs (3 dsitill and 1 without distill) compare these 4 logs and show which distill technique works the best  

Best way to strucure all this is to structure the get_model() method such that it takes the input small or big to give the bigger or smaller model
'''


parser = argparse.ArgumentParser(description="A script to perform rtdetr experiments")
parser.add_argument("mode", type=str, help="The experimentation mode. Can be: small_rtdetr_baseline, distill_logit, distill_box, large_rtdetr_distill")

args = parser.parse_args()

print(args.mode)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 100
data_args = get_data_args(image_size=640)

student = get_model_with_type('small').to(device)
ema = EMAModel(student)
train_loader = torch.utils.data.DataLoader(**data_args['train'])
val_loader = torch.utils.data.DataLoader(**data_args['val'])
opt, sched, scaler, metrics = get_optimizers(student, EPOCHS, len(train_loader), device)

MODE = "distill_logit" # options: "small_rtdetr_baseline", "distill_logit", "distill_box", "distill_feature", "large_rtdetr_distill"

save_path = f"./runs/{MODE}"
trainer = RTDETRTrainer(student, train_loader, val_loader, opt, sched, scaler, metrics, ema, device, save_path=save_path)

if MODE.startswith("distill"):
    # Load Teacher (Example: a previously trained best model)
    teacher = RTDETR.from_pretrained("./runs/large_rtdetr_baseline/last.pt")
    trainer.set_teacher(teacher, kd_type=MODE.split("_")[1], alpha=0.4)

trainer.fit(EPOCHS)