import json
import matplotlib.pyplot as plt

# Paths to your 4 JSON files
exps = {
    "Baseline": "runs/baseline/history.json",
    "Logit KD": "runs/distill_logit/history.json",
    "Box KD":   "runs/distill_box/history.json",
    "Feat KD":  "runs/distill_feat/history.json"
}

plt.figure(figsize=(10, 6))

for name, path in exps.items():
    with open(path, 'r') as f:
        data = json.load(f)
    
    # Extract epochs and mAP
    epochs = [v['epoch'] for v in data['validation']]
    maps = [v['map'] for v in data['validation']]
    
    plt.plot(epochs, maps, label=name, marker='o')

plt.title("Comparison of RT-DETR Distillation Techniques")
plt.xlabel("Epoch")
plt.ylabel("mAP @ 0.5:0.95")
plt.legend()
plt.grid(True)
plt.show()