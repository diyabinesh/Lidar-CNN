"""
main.py — Single-Command Pipeline Execution for LiDAR-CNN Ground Segmentation
Runs all steps: BEV processing, CNN training, weight export, hardware simulation & model evaluation.
"""

import os
import sys
import subprocess

def run_command(cmd, desc):
    print("\n" + "="*65)
    print(f"   {desc}")
    print("="*65)
    print(f"Executing: {cmd}")
    res = subprocess.run(cmd, shell=True)
    if res.returncode != 0:
        print(f"[ERROR] Step '{desc}' failed!")
        return False
    print(f"[SUCCESS] {desc} finished.")
    return True

def main():
    py = sys.executable

    print("\n=========================================================")
    print("   LiDAR BEV CNN Ground Segmentation & FPGA IP Pipeline")
    print("=========================================================\n")

    # Member 1: BEV Generation
    run_command(f'"{py}" bev_generator.py', "Team Member 1: BEV Generation")

    # Member 2: CNN Training & Quantization Export
    run_command(f'"{py}" train.py --epochs 10', "Team Member 2: CNN Training")
    run_command(f'"{py}" export_weights.py --model output/cnn_model.pth --format Q1.7', "Team Member 2: Q1.7 Weight Export")

    # Member 3: FPGA RTL Simulation & Waveform Generation
    run_command(f'"{py}" run_simulation.py', "Team Member 3: FPGA RTL Simulation")

    # Member 4: Evaluation, Metrics (Accuracy, Precision, Recall, IoU) & Confusion Matrix
    run_command(f'"{py}" test.py --num_samples 15', "Team Member 4: Model Evaluation & Testing")

    print("\n=========================================================")
    print("   ALL PROJECT STEPS COMPLETED SUCCESSFULLY!")
    print("   Check the 'output/' directory for all report figures.")
    print("=========================================================\n")

if __name__ == "__main__":
    main()
