import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

def plot_rtdetr_validation_metrics(data_list):

    # Extract data
    epochs = [int(item['epoch']) for item in data_list]

    # mAP metrics
    map_overall = [float(item['map']) for item in data_list]
    map_50 = [float(item['map_50']) for item in data_list]
    map_75 = [float(item['map_75']) for item in data_list]
    map_small = [float(item['map_small']) for item in data_list]
    map_medium = [float(item['map_medium']) for item in data_list]
    map_large = [float(item['map_large']) for item in data_list]

    # mAR metrics
    mar_1 = [float(item['mar_1']) for item in data_list]
    mar_10 = [float(item['mar_10']) for item in data_list]
    mar_100 = [float(item['mar_100']) for item in data_list]
    mar_small = [float(item['mar_small']) for item in data_list]
    mar_medium = [float(item['mar_medium']) for item in data_list]
    mar_large = [float(item['mar_large']) for item in data_list]

    # Validation losses
    val_loss = [float(item['loss']) for item in data_list]
    val_giou_loss = [float(item['GIoU_loss']) for item in data_list]
    val_cls_loss = [float(item['cls_loss']) for item in data_list]
    val_box_loss = [float(item['box_loss']) for item in data_list]

    # Create figure with subplots
    fig = plt.figure(figsize=(20, 15))
    gs = GridSpec(4, 2, figure=fig, hspace=0.4, wspace=0.3)

    # Plot 1: Main mAP metrics
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(epochs, map_overall, 'b-', linewidth=2, label='mAP (Overall)', alpha=0.8, marker='o')
    ax1.plot(epochs, map_50, 'g-', linewidth=2, label='mAP@0.5', alpha=0.8, marker='s')
    ax1.plot(epochs, map_75, 'r-', linewidth=2, label='mAP@0.75', alpha=0.8, marker='^')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('mAP Score')
    ax1.set_title('Mean Average Precision (mAP) Metrics', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, max(max(map_overall), max(map_50), max(map_75)) * 1.1)

    # Plot 2: mAP by object size
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(epochs, map_small, 'orange', linewidth=2, label='mAP Small', alpha=0.8, marker='o')
    ax2.plot(epochs, map_medium, 'purple', linewidth=2, label='mAP Medium', alpha=0.8, marker='s')
    ax2.plot(epochs, map_large, 'brown', linewidth=2, label='mAP Large', alpha=0.8, marker='^')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('mAP Score')
    ax2.set_title('mAP by Object Size', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, max(max(map_small), max(map_medium), max(map_large)) * 1.1)

    # Plot 3: mAR metrics by detection count
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(epochs, mar_1, 'cyan', linewidth=2, label='mAR@1', alpha=0.8, marker='o')
    ax3.plot(epochs, mar_10, 'magenta', linewidth=2, label='mAR@10', alpha=0.8, marker='s')
    ax3.plot(epochs, mar_100, 'lime', linewidth=2, label='mAR@100', alpha=0.8, marker='^')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('mAR Score')
    ax3.set_title('Mean Average Recall (mAR) by Detection Count', fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(0, max(max(mar_1), max(mar_10), max(mar_100)) * 1.1)

    # Plot 4: mAR by object size
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(epochs, mar_small, 'orange', linewidth=2, label='mAR Small', alpha=0.8, marker='o')
    ax4.plot(epochs, mar_medium, 'purple', linewidth=2, label='mAR Medium', alpha=0.8, marker='s')
    ax4.plot(epochs, mar_large, 'brown', linewidth=2, label='mAR Large', alpha=0.8, marker='^')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('mAR Score')
    ax4.set_title('mAR by Object Size', fontsize=12, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim(0, max(max(mar_small), max(mar_medium), max(mar_large)) * 1.1)

    # Plot 5: Validation losses
    ax5 = fig.add_subplot(gs[2, :])
    ax5.plot(epochs, val_loss, 'b-', linewidth=2, label='Total Val Loss', alpha=0.8, marker='o')
    ax5.plot(epochs, val_giou_loss, 'g-', linewidth=2, label='Val GIoU Loss', alpha=0.8, marker='s')
    ax5.plot(epochs, val_cls_loss, 'orange', linewidth=2, label='Val Classification Loss', alpha=0.8, marker='^')
    ax5.plot(epochs, val_box_loss, 'purple', linewidth=2, label='Val Box Loss', alpha=0.8, marker='d')
    ax5.set_xlabel('Epoch')
    ax5.set_ylabel('Loss')
    ax5.set_title('Validation Losses', fontsize=12, fontweight='bold')
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    # Plot 6: Combined mAP and mAR overview
    ax6 = fig.add_subplot(gs[3, :])
    ax6.plot(epochs, map_overall, 'b-', linewidth=3, label='mAP Overall', alpha=0.9, marker='o')
    ax6.plot(epochs, map_50, 'g-', linewidth=2, label='mAP@0.5', alpha=0.8, marker='s')
    ax6.plot(epochs, mar_100, 'r-', linewidth=2, label='mAR@100', alpha=0.8, marker='^')
    ax6.set_xlabel('Epoch')
    ax6.set_ylabel('Score')
    ax6.set_title('Key Performance Metrics Overview', fontsize=12, fontweight='bold')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    ax6.set_ylim(0, max(max(map_overall), max(map_50), max(mar_100)) * 1.1)

    plt.suptitle('RT-DETR Validation Metrics Dashboard', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig("fifteenth_run_overfit_50e_281_71_split_vital_data_light_aug_val.png", dpi=300, bbox_inches='tight')
    plt.show()


def plot_rtdetr_training_metrics(data_list):

    # Extract data
    steps = [float(item['step']) for item in data_list]
    loss = [float(item['loss']) for item in data_list]
    giou_loss = [float(item['GIoU_loss']) for item in data_list]
    cls_loss = [float(item['cls_loss']) for item in data_list]
    box_loss = [float(item['box_loss']) for item in data_list]
    lr1 = [float(item['lr1']) for item in data_list]
    lr2 = [float(item['lr2']) for item in data_list]
    lr3 = [float(item['lr3']) for item in data_list]

    # Create figure with subplots
    fig = plt.figure(figsize=(15, 12))
    gs = GridSpec(3, 2, figure=fig, hspace=0.3, wspace=0.3)

    # Plot 1: Total Loss
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(steps, loss, 'b-', linewidth=2, label='Total Loss', alpha=0.8)
    ax1.set_xlabel('Training Step')
    ax1.set_ylabel('Loss')
    ax1.set_title('RT-DETR Training Loss Progress', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Component Losses
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(steps, giou_loss, 'g-', linewidth=2, label='GIoU Loss', alpha=0.8)
    ax2.plot(steps, cls_loss, 'orange', linewidth=2, label='Classification Loss', alpha=0.8)
    ax2.plot(steps, box_loss, 'purple', linewidth=2, label='Box Loss', alpha=0.8)
    ax2.set_xlabel('Training Step')
    ax2.set_ylabel('Loss')
    ax2.set_title('Component Losses', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: Learning Rates for 3 Parameter Groups
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(steps, lr1, 'red', linewidth=2, label='LR Group 1', alpha=0.8)
    ax3.plot(steps, lr2, 'blue', linewidth=2, label='LR Group 2', alpha=0.8)
    ax3.plot(steps, lr3, 'green', linewidth=2, label='LR Group 3', alpha=0.8)
    ax3.set_xlabel('Training Step')
    ax3.set_ylabel('Learning Rate')
    ax3.set_title('Learning Rate Schedule (3 Parameter Groups)', fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.ticklabel_format(style='scientific', axis='y', scilimits=(0,0))

    # Plot 4: All losses on log scale (useful if losses vary greatly)
    ax4 = fig.add_subplot(gs[2, :])
    ax4.semilogy(steps, loss, 'b-', linewidth=2, label='Total Loss', alpha=0.8)
    ax4.semilogy(steps, giou_loss, 'g-', linewidth=2, label='GIoU Loss', alpha=0.8)
    ax4.semilogy(steps, cls_loss, 'orange', linewidth=2, label='Classification Loss', alpha=0.8)
    ax4.semilogy(steps, box_loss, 'purple', linewidth=2, label='Box Loss', alpha=0.8)
    ax4.set_xlabel('Training Step')
    ax4.set_ylabel('Loss (Log Scale)')
    ax4.set_title('All Losses - Log Scale View', fontsize=12, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.suptitle('RT-DETR Training Metrics Dashboard', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig("fifteenth_run_overfit_50e_281_71_split_vital_data_light_aug_train.png")
    plt.show()

