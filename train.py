"""
train_kitti.py -- Train GroundSegCNN on Real KITTI BEV Data

Loads Diya's BEV .npy files (shape: 500x400x4, channels: X, Y, Z, Intensity),
generates ground-truth labels from the Z (height) channel, and trains the CNN.

Label generation logic:
  - Ground (1):     pixel has data AND z < Z_THRESHOLD (below sensor)
  - Non-ground (0): pixel is empty OR z >= Z_THRESHOLD (obstacles)

Usage:
    python train_kitti.py --bev_dir kitti_data/BEV_npy --epochs 50

Author : Naveen Joseph J (MDL23EVLSI042)
Project: CNN-Based LiDAR Ground Segmentation IP for ADAS SoCs
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from cnn_model import GroundSegCNN, count_parameters


# ===================================================================
# 1. KITTI BEV DATASET
# ===================================================================

# Ground truth threshold: KITTI sensor is mounted ~1.73m above ground.
# Points with z < -0.5 are typically road surface / ground.
Z_GROUND_THRESHOLD = -0.5


class KITTIBEVDataset(Dataset):
    """
    Dataset for KITTI BEV ground segmentation.

    Each .npy file from Diya's bev_generator.py has shape (500, 400, 4):
        Channel 0: X coordinate
        Channel 1: Y coordinate
        Channel 2: Z coordinate (height)
        Channel 3: Intensity

    Labels are derived from the Z channel:
        Ground (1):     non-empty pixel with z < Z_GROUND_THRESHOLD
        Non-ground (0): empty pixel OR z >= Z_GROUND_THRESHOLD
    """

    def __init__(self, bev_dir, z_threshold=Z_GROUND_THRESHOLD):
        self.bev_dir = bev_dir
        self.z_threshold = z_threshold

        self.files = sorted([
            f for f in os.listdir(bev_dir) if f.endswith('.npy')
        ])

        if len(self.files) == 0:
            raise FileNotFoundError(f"No .npy files found in {bev_dir}")

        # Load first file to get dimensions
        sample = np.load(os.path.join(bev_dir, self.files[0]))
        print(f"  Loaded {len(self.files)} KITTI BEV frames")
        print(f"  Frame shape: {sample.shape} (H x W x Channels)")
        print(f"  Z threshold for ground: {z_threshold}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        # Load BEV frame: (500, 400, 4)
        bev = np.load(os.path.join(self.bev_dir, self.files[idx]))

        # --- Normalize each channel to [0, 1] ---
        inp = np.zeros_like(bev, dtype=np.float32)

        # Channel 0 (X): range [0, 50]
        inp[:, :, 0] = bev[:, :, 0] / 50.0

        # Channel 1 (Y): range [-20, 20] -> shift to [0, 40] then /40
        inp[:, :, 1] = (bev[:, :, 1] + 20.0) / 40.0

        # Channel 2 (Z): range [-2, 2] -> shift to [0, 4] then /4
        inp[:, :, 2] = (bev[:, :, 2] + 2.0) / 4.0

        # Channel 3 (Intensity): already [0, 1]
        inp[:, :, 3] = bev[:, :, 3]

        # --- Generate ground truth label from Z channel ---
        z = bev[:, :, 2]
        has_data = np.any(bev != 0, axis=2)  # pixel is non-empty

        label = np.zeros((bev.shape[0], bev.shape[1]), dtype=np.float32)
        label[(z < self.z_threshold) & has_data] = 1.0  # ground

        # Convert to tensors: (H, W, 4) -> (4, H, W)
        x = torch.from_numpy(inp).permute(2, 0, 1).float()  # (4, 500, 400)
        y = torch.from_numpy(label).unsqueeze(0).float()     # (1, 500, 400)

        return x, y


# ===================================================================
# 2. METRICS
# ===================================================================

def compute_metrics(preds, targets, threshold=0.5):
    """Compute pixel-level binary segmentation metrics."""
    pred_binary = (preds >= threshold).float()
    tp = ((pred_binary == 1) & (targets == 1)).sum().float()
    tn = ((pred_binary == 0) & (targets == 0)).sum().float()
    fp = ((pred_binary == 1) & (targets == 0)).sum().float()
    fn = ((pred_binary == 0) & (targets == 1)).sum().float()

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "iou": float(iou),
    }


# ===================================================================
# 3. TRAINING
# ===================================================================

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  GroundSegCNN -- KITTI BEV Training")
    print(f"  Device: {device}")
    print(f"{'='*60}\n")

    # -- Data --
    print("Loading KITTI BEV dataset...")
    full_dataset = KITTIBEVDataset(args.bev_dir, z_threshold=args.z_threshold)

    n_total = len(full_dataset)
    n_val = max(1, int(0.2 * n_total))
    n_train = n_total - n_val

    train_dataset, val_dataset = random_split(
        full_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    print(f"  Train: {n_train} frames | Val: {n_val} frames")
    print(f"  Batch size: {args.batch_size}")

    # -- Model --
    model = GroundSegCNN().to(device)
    print(f"  Model parameters: {count_parameters(model):,}")
    print(f"  Input: 4 channels (X, Y, Z, Intensity)")
    print(f"  Output: 1 channel (ground probability)\n")

    # -- Loss & Optimizer --
    # Use weighted BCE because ground pixels >> non-ground pixels
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )

    # -- History --
    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": [],
        "train_iou": [], "val_iou": [],
        "train_f1": [], "val_f1": [],
    }

    best_val_iou = 0.0
    os.makedirs(args.output_dir, exist_ok=True)

    # -- Training Loop --
    for epoch in range(1, args.epochs + 1):

        # --- Train ---
        model.train()
        train_loss = 0.0
        train_metrics = {"accuracy": 0, "precision": 0, "recall": 0, "f1": 0, "iou": 0}
        n_batches = 0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            metrics = compute_metrics(pred.detach(), batch_y)
            for k in train_metrics:
                train_metrics[k] += metrics[k]
            n_batches += 1

        train_loss /= n_batches
        for k in train_metrics:
            train_metrics[k] /= n_batches

        # --- Validate ---
        model.eval()
        val_loss = 0.0
        val_metrics = {"accuracy": 0, "precision": 0, "recall": 0, "f1": 0, "iou": 0}
        n_val_batches = 0

        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)

                pred = model(batch_x)
                loss = criterion(pred, batch_y)

                val_loss += loss.item()
                metrics = compute_metrics(pred, batch_y)
                for k in val_metrics:
                    val_metrics[k] += metrics[k]
                n_val_batches += 1

        val_loss /= n_val_batches
        for k in val_metrics:
            val_metrics[k] /= n_val_batches

        scheduler.step(val_loss)

        # --- Record ---
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_metrics["accuracy"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["train_iou"].append(train_metrics["iou"])
        history["val_iou"].append(val_metrics["iou"])
        history["train_f1"].append(train_metrics["f1"])
        history["val_f1"].append(val_metrics["f1"])

        # --- Print ---
        if epoch % 5 == 0 or epoch == 1:
            print(
                f"  Epoch {epoch:3d}/{args.epochs} | "
                f"Train Loss: {train_loss:.4f}  Acc: {train_metrics['accuracy']:.4f}  "
                f"IoU: {train_metrics['iou']:.4f} | "
                f"Val Loss: {val_loss:.4f}  Acc: {val_metrics['accuracy']:.4f}  "
                f"IoU: {val_metrics['iou']:.4f}"
            )

        # --- Save Best ---
        if val_metrics["iou"] > best_val_iou:
            best_val_iou = val_metrics["iou"]
            model_path = os.path.join(args.output_dir, "cnn_model.pth")
            torch.save(model.state_dict(), model_path)

    # -- Summary --
    print(f"\n{'='*60}")
    print(f"  Training Complete!")
    print(f"  Best Validation IoU: {best_val_iou:.4f}")
    print(f"  Model saved to: {os.path.join(args.output_dir, 'cnn_model.pth')}")
    print(f"{'='*60}")

    # -- Save Plots --
    save_training_plots(history, args.output_dir, args.epochs)

    return model, history


# ===================================================================
# 4. PLOTS
# ===================================================================

def save_training_plots(history, output_dir, epochs):
    epochs_range = range(1, epochs + 1)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("GroundSegCNN -- KITTI BEV Training Report", fontsize=16, fontweight='bold')

    axes[0, 0].plot(epochs_range, history["train_loss"], 'b-', label='Train Loss', linewidth=1.5)
    axes[0, 0].plot(epochs_range, history["val_loss"], 'r-', label='Val Loss', linewidth=1.5)
    axes[0, 0].set_xlabel("Epoch"); axes[0, 0].set_ylabel("BCE Loss")
    axes[0, 0].set_title("(a) Loss vs. Epoch"); axes[0, 0].legend(); axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(epochs_range, history["train_acc"], 'b-', label='Train Accuracy', linewidth=1.5)
    axes[0, 1].plot(epochs_range, history["val_acc"], 'r-', label='Val Accuracy', linewidth=1.5)
    axes[0, 1].set_xlabel("Epoch"); axes[0, 1].set_ylabel("Pixel Accuracy")
    axes[0, 1].set_title("(b) Accuracy vs. Epoch"); axes[0, 1].legend(); axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(epochs_range, history["train_iou"], 'b-', label='Train IoU', linewidth=1.5)
    axes[1, 0].plot(epochs_range, history["val_iou"], 'r-', label='Val IoU', linewidth=1.5)
    axes[1, 0].set_xlabel("Epoch"); axes[1, 0].set_ylabel("IoU (Ground Class)")
    axes[1, 0].set_title("(c) IoU vs. Epoch"); axes[1, 0].legend(); axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(epochs_range, history["train_f1"], 'b-', label='Train F1', linewidth=1.5)
    axes[1, 1].plot(epochs_range, history["val_f1"], 'r-', label='Val F1', linewidth=1.5)
    axes[1, 1].set_xlabel("Epoch"); axes[1, 1].set_ylabel("F1 Score")
    axes[1, 1].set_title("(d) F1 Score vs. Epoch"); axes[1, 1].legend(); axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(output_dir, "training_curves_kitti.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  [OK] Training curves saved to: {plot_path}")


# ===================================================================
# 5. MAIN
# ===================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GroundSegCNN on KITTI BEV data")

    # Auto-detect BEV directory location
    if os.path.exists("BEV_npy"):
        default_bev = "BEV_npy"
    elif os.path.exists("../lidar_cnn_ground_seg/kitti_data/BEV_npy"):
        default_bev = "../lidar_cnn_ground_seg/kitti_data/BEV_npy"
    else:
        default_bev = "kitti_data/BEV_npy"

    parser.add_argument("--bev_dir", type=str, default=default_bev,
                        help="Directory containing .npy BEV files")
    parser.add_argument("--output_dir", type=str, default="output",
                        help="Directory to save model and plots")
    parser.add_argument("--epochs", type=int, default=10,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate")
    parser.add_argument("--z_threshold", type=float, default=-0.5,
                        help="Z height threshold for ground classification")
    args = parser.parse_args()

    train(args)

