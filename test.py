"""
test.py — Model Evaluation, Inference & Metrics (Team Member 4)

Technologies: Python, PyTorch, NumPy, Matplotlib
Tasks:
  1. Load trained model (cnn_model.pth)
  2. Run inference on BEV test images
  3. Measure PC inference time (latency in ms)
  4. Compare prediction against ground truth
  5. Generate segmented prediction comparison figures
  6. Calculate performance metrics: Accuracy, Precision, Recall, IoU
  7. Plot Confusion Matrix and save evaluation report

Project: LiDAR-CNN Ground Segmentation IP for ADAS SoCs
"""

import os
import time
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from cnn_model import GroundSegCNN
from train_kitti import KITTIBEVDataset, compute_metrics

def evaluate_model(model_path, bev_dir, output_dir="output", num_samples=10, z_threshold=-0.5):
    """
    Run inference on test BEV images, evaluate metrics, plot predictions and confusion matrix.
    """
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "="*65)
    print("   Team Member 4: Model Evaluation & Performance Testing")
    print(f"   Device: {device}")
    print("="*65 + "\n")

    # 1. Load Model
    model = GroundSegCNN().to(device)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found at {model_path}")
    
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    print(f"[OK] Successfully loaded model from: {model_path}")

    # 2. Load Dataset
    dataset = KITTIBEVDataset(bev_dir, z_threshold=z_threshold)
    n_frames = len(dataset)
    num_samples = min(num_samples, n_frames)
    print(f"[OK] Evaluating on {num_samples} test frames from: {bev_dir}")

    # Track metrics
    acc_list, prec_list, rec_list, f1_list, iou_list = [], [], [], [], []
    latencies_ms = []

    all_tps, all_tns, all_fps, all_fns = 0, 0, 0, 0
    sample_vis_data = []

    print("\n--- Running Inference & Measuring PC Latency ---")
    with torch.no_grad():
        for idx in range(num_samples):
            x_tensor, y_true_tensor = dataset[idx]
            x_input = x_tensor.unsqueeze(0).to(device) # (1, 4, H, W)
            y_true  = y_true_tensor.squeeze().numpy()  # (H, W)

            # Warmup CPU/GPU
            if idx == 0:
                _ = model(x_input)

            # Measure Inference Latency
            start_t = time.perf_counter()
            y_pred_prob = model(x_input).squeeze().cpu().numpy() # (H, W)
            end_t = time.perf_counter()

            latency_ms = (end_t - start_t) * 1000.0
            latencies_ms.append(latency_ms)

            # Binary threshold at 0.5
            y_pred_binary = (y_pred_prob >= 0.5).astype(np.float32)

            # Compute pixel counts
            tp = np.sum((y_pred_binary == 1) & (y_true == 1))
            tn = np.sum((y_pred_binary == 0) & (y_true == 0))
            fp = np.sum((y_pred_binary == 1) & (y_true == 0))
            fn = np.sum((y_pred_binary == 0) & (y_true == 1))

            all_tps += tp; all_tns += tn; all_fps += fp; all_fns += fn

            # Metrics for single frame
            tot = tp + tn + fp + fn
            acc = (tp + tn) / tot if tot > 0 else 0.0
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

            acc_list.append(acc)
            prec_list.append(prec)
            rec_list.append(rec)
            f1_list.append(f1)
            iou_list.append(iou)

            if idx < 3:
                sample_vis_data.append((x_tensor.numpy(), y_true, y_pred_prob, y_pred_binary))

            print(f"  Frame {idx+1:02d}/{num_samples:02d} | Latency: {latency_ms:.2f} ms | Acc: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | IoU: {iou:.4f}")

    # Summary Stats
    avg_latency = np.mean(latencies_ms)
    fps = 1000.0 / avg_latency if avg_latency > 0 else 0
    mean_acc  = np.mean(acc_list)
    mean_prec = np.mean(prec_list)
    mean_rec  = np.mean(rec_list)
    mean_f1   = np.mean(f1_list)
    mean_iou  = np.mean(iou_list)

    print("\n" + "="*65)
    print("   ACCURACY & PERFORMANCE METRICS TABLE")
    print("="*65)
    print(f"  {'Metric':<25s} | {'Score / Value':<15s}")
    print("-" * 45)
    print(f"  {'Mean Accuracy':<25s} | {mean_acc * 100:.2f}%")
    print(f"  {'Mean Precision':<25s} | {mean_prec * 100:.2f}%")
    print(f"  {'Mean Recall':<25s} | {mean_rec * 100:.2f}%")
    print(f"  {'Mean F1-Score':<25s} | {mean_f1 * 100:.2f}%")
    print(f"  {'Mean IoU (Ground Class)':<25s} | {mean_iou * 100:.2f}%")
    print("-" * 45)
    print(f"  {'Avg PC Inference Latency':<25s} | {avg_latency:.2f} ms")
    print(f"  {'Inference Throughput':<25s} | {fps:.1f} FPS")
    print("="*65 + "\n")

    # 3. Generate Prediction Comparison Figures
    fig, axes = plt.subplots(len(sample_vis_data), 4, figsize=(16, 4 * len(sample_vis_data)))
    fig.suptitle("LiDAR BEV CNN Ground Segmentation — Prediction Results (Team Member 4)", fontsize=16, fontweight='bold')

    for r, (inp_img, gt, pred_p, pred_b) in enumerate(sample_vis_data):
        bev_intensity = inp_img[3, :, :] # Intensity channel

        ax_bev  = axes[r, 0] if len(sample_vis_data) > 1 else axes[0]
        ax_gt   = axes[r, 1] if len(sample_vis_data) > 1 else axes[1]
        ax_pred = axes[r, 2] if len(sample_vis_data) > 1 else axes[2]
        ax_err  = axes[r, 3] if len(sample_vis_data) > 1 else axes[3]

        # Input BEV Intensity
        im0 = ax_bev.imshow(bev_intensity, cmap='viridis')
        ax_bev.set_title(f"Frame #{r+1} BEV Input")
        ax_bev.axis('off')
        plt.colorbar(im0, ax=ax_bev, fraction=0.046, pad=0.04)

        # Ground Truth Mask
        im1 = ax_gt.imshow(gt, cmap='Greens')
        ax_gt.set_title("Ground Truth Mask")
        ax_gt.axis('off')

        # CNN Prediction Probability
        im2 = ax_pred.imshow(pred_p, cmap='plasma')
        ax_pred.set_title("CNN Ground Probability")
        ax_pred.axis('off')
        plt.colorbar(im2, ax=ax_pred, fraction=0.046, pad=0.04)

        # Error Map: Green = Correct, Red = False Positive, Blue = False Negative
        error_map = np.zeros((*gt.shape, 3), dtype=np.float32)
        error_map[(pred_b == 1) & (gt == 1)] = [0.0, 1.0, 0.0] # TP (Green)
        error_map[(pred_b == 1) & (gt == 0)] = [1.0, 0.0, 0.0] # FP (Red)
        error_map[(pred_b == 0) & (gt == 1)] = [0.0, 0.0, 1.0] # FN (Blue)

        ax_err.imshow(error_map)
        ax_err.set_title("Error Map (Green=TP, Red=FP, Blue=FN)")
        ax_err.axis('off')

    plt.tight_layout()
    pred_fig_path = os.path.join(output_dir, "prediction_images.png")
    plt.savefig(pred_fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved prediction comparison figure to: {pred_fig_path}")

    # 4. Plot Confusion Matrix
    cm = np.array([[all_tns, all_fps],
                   [all_fns, all_tps]], dtype=np.int64)

    fig, ax = plt.subplots(figsize=(6, 5))
    cax = ax.matshow(cm, cmap='Blues')
    plt.title("Pixel-Level Confusion Matrix", fontweight='bold', pad=20)
    fig.colorbar(cax)

    labels = ["Non-Ground (0)", "Ground (1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    plt.xlabel("Predicted Class", fontweight='bold')
    plt.ylabel("True Class", fontweight='bold')

    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            ax.text(j, i, f"{val:,}", ha='center', va='center',
                    color='white' if val > cm.max()/2 else 'black', fontweight='bold', fontsize=12)

    plt.tight_layout()
    cm_fig_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved confusion matrix to: {cm_fig_path}")

    # 5. Save Summary Report File
    report_path = os.path.join(output_dir, "evaluation_report.txt")
    with open(report_path, "w") as f:
        f.write("="*60 + "\n")
        f.write("  TEAM MEMBER 4: MODEL EVALUATION & PERFORMANCE REPORT\n")
        f.write("="*60 + "\n\n")
        f.write(f"Model Evaluated        : {model_path}\n")
        f.write(f"Test Dataset Path      : {bev_dir}\n")
        f.write(f"Number of Test Frames  : {num_samples}\n\n")
        f.write("Performance Metrics:\n")
        f.write(f"  - Mean Accuracy      : {mean_acc*100:.2f}%\n")
        f.write(f"  - Mean Precision     : {mean_prec*100:.2f}%\n")
        f.write(f"  - Mean Recall        : {mean_rec*100:.2f}%\n")
        f.write(f"  - Mean F1-Score      : {mean_f1*100:.2f}%\n")
        f.write(f"  - Mean IoU (Ground)  : {mean_iou*100:.2f}%\n\n")
        f.write("PC Benchmark Results:\n")
        f.write(f"  - Avg Inference Time : {avg_latency:.2f} ms / frame\n")
        f.write(f"  - Throughput         : {fps:.1f} FPS\n\n")
        f.write("Pixel Confusion Matrix:\n")
        f.write(f"  - True Positives (TP): {all_tps:,}\n")
        f.write(f"  - True Negatives (TN): {all_tns:,}\n")
        f.write(f"  - False Positives(FP): {all_fps:,}\n")
        f.write(f"  - False Negatives(FN): {all_fns:,}\n")

    print(f"[OK] Saved full evaluation report to: {report_path}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate GroundSegCNN performance metrics")
    default_bev = "../lidar_cnn_ground_seg/kitti_data/BEV_npy" if os.path.exists("../lidar_cnn_ground_seg/kitti_data/BEV_npy") else "kitti_data/BEV_npy"

    parser.add_argument("--model", type=str, default="output/cnn_model.pth", help="Path to trained model")
    parser.add_argument("--bev_dir", type=str, default=default_bev, help="Directory containing BEV .npy files")
    parser.add_argument("--output_dir", type=str, default="output", help="Output directory for reports and figures")
    parser.add_argument("--num_samples", type=int, default=15, help="Number of test frames to evaluate")
    args = parser.parse_args()

    evaluate_model(args.model, args.bev_dir, args.output_dir, args.num_samples)

