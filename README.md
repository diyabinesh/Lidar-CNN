# 🚗 LiDAR BEV CNN Ground Segmentation & FPGA Acceleration IP

An end-to-end hardware-software co-design system for real-time Bird's Eye View (BEV) LiDAR ground segmentation in Advanced Driver Assistance Systems (ADAS) and Autonomous Driving (AD).

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Verilog](https://img.shields.io/badge/HDL-Verilog-brightgreen?logo=micro-star-international&logoColor=white)](#)
[![Vivado](https://img.shields.io/badge/AMD%20Xilinx-Vivado%202024.2-orange?logo=xilinx&logoColor=white)](https://www.xilinx.com/products/design-tools/vivado.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📌 Project Overview & Purpose

### What problem does this solve?
Autonomous vehicles need to separate the **ground surface (road)** from **above-ground obstacles (cars, pedestrians, trees)** in real-time using LiDAR sensors. Processing raw 3D point clouds directly in 3D is computationally expensive and slow.

### Our Solution
1. **BEV Representation**: Converts 3D point clouds into a structured 4-channel **2D Bird's Eye View (BEV)** grid ($X, Y, Z, \text{Intensity}$).
2. **Lightweight CNN (`GroundSegCNN`)**: Segments ground vs. non-ground obstacles using a lightweight, hardware-friendly fully-convolutional model (~2.7k parameters).
3. **Q1.7 Quantization**: Quantizes weights and biases to **8-bit Q1.7 fixed-point representation**, reducing memory footprint and computational requirements.
4. **FPGA Hardware Engine (`conv.v`)**: Accelerates the core $3 \times 3$ convolution & ReLU activation in **Verilog HDL** for real-time FPGA execution.
5. **Auto-Simulation & Verification**: Automatically compiles, simulates, and verifies hardware RTL outputs against reference software results (100% bit-exact match).
6. **Zero-Dependency Quickstart**: If raw KITTI dataset `.bin` files are missing, the pipeline automatically generates synthetic BEV frames to run the entire end-to-end training and simulation pipeline out-of-the-box.

---

## 📂 Directory Structure

```yaml
clean_project_code/
│
├── main.py                # Single-command end-to-end pipeline runner
├── bev_generator.py       # LiDAR ROI filter & BEV generator (KITTI / Synthetic fallback)
├── cnn_model.py           # PyTorch definition of GroundSegCNN
├── train.py               # Model training script with metrics calculation
├── export_weights.py      # Q1.7 quantization & hexadecimal BRAM ROM generator
│
├── conv.v                 # Hardware-accelerated 2D 3x3 Convolution & ReLU IP
├── tb_conv.v              # Self-checking HDL testbench loading weights.mem
├── run_simulation.py      # Vivado compile-simulate script & VCD wave generator
├── test.py                # Model evaluation, latency benchmark & error visualization
│
├── BEV_npy/               # [Generated] Folder containing BEV NumPy frames
└── output/                # [Generated] Pipeline outputs (weights, reports, curves, predictions)
```

---

## 👥 Team Breakdown & Accomplishments

```
 ┌──────────────────────┐     ┌──────────────────────┐
 │    Team Member 1     │     │    Team Member 2     │
 │ LiDAR & BEV Gen      │────►│ CNN Training & Export│
 │ (Python / KITTI)     │     │ (PyTorch / Q1.7)     │
 └──────────────────────┘     └──────────────────────┘
                                           │
                                           ▼
 ┌──────────────────────┐     ┌──────────────────────┐
 │    Team Member 4     │     │    Team Member 3     │
 │ Evaluation & Metrics │◄────│ FPGA RTL Simulation  │
 │ (Accuracy / IoU)     │     │ (Verilog / Vivado)   │
 └──────────────────────┘     └──────────────────────┘
```

| Member | Role & Responsibilities | Key Deliverables |
| :--- | :--- | :--- |
| **Team Member 1** | **LiDAR & BEV Generation**<br>• Reads KITTI `.bin` point cloud files.<br>• Filters Region of Interest (ROI: $X \in [0, 50]\text{m}, Y \in [-20, 20]\text{m}, Z \in [-2, 2]\text{m}$).<br>• Generates 4-channel BEV tensor (Shape: $500 \times 400 \times 4$). | [bev_generator.py](file:///d:/final/clean_project_code/bev_generator.py)<br>`BEV_npy/` (generated) |
| **Team Member 2** | **CNN Training & Weight Preparation**<br>• Designs 4-layer fully-convolutional architecture (`GroundSegCNN`).<br>• Trains PyTorch model on KITTI BEV data.<br>• Quantizes weights to Q1.7 8-bit fixed-point format.<br>• Exports RAM initialization hex files (`weights.mem`). | [cnn_model.py](file:///d:/final/clean_project_code/cnn_model.py)<br>[train.py](file:///d:/final/clean_project_code/train.py)<br>[export_weights.py](file:///d:/final/clean_project_code/export_weights.py) |
| **Team Member 3** | **FPGA RTL Hardware Simulation**<br>• Designs hardware-accelerated 2D $3 \times 3$ Convolution PE module in Verilog.<br>• Implements Q1.7 Multiply-Accumulate (MAC) pipeline and zero-latency ReLU.<br>• Creates self-checking testbench loading `weights.mem`.<br>• Simulates in Vivado 2024.2 and renders timing waveform diagrams. | [conv.v](file:///d:/final/clean_project_code/conv.v)<br>[tb_conv.v](file:///d:/final/clean_project_code/tb_conv.v)<br>[run_simulation.py](file:///d:/final/clean_project_code/run_simulation.py)<br>`waveform.png` (generated) |
| **Team Member 4** | **Model Evaluation & Performance Benchmarking**<br>• Evaluates trained model on test BEV frames.<br>• Calculates pixel Accuracy, Precision, Recall, F1-Score, and IoU.<br>• Measures PC inference latency (ms) and throughput (FPS).<br>• Generates visual prediction error maps and confusion matrix. | [test.py](file:///d:/final/clean_project_code/test.py)<br>`output/prediction_images.png`<br>`output/confusion_matrix.png`<br>`output/evaluation_report.txt` |

---

## 🏗️ System & Hardware Architecture

### 1. CNN Model Architecture (`GroundSegCNN`)
A fully-convolutional architecture designed specifically for low-resource FPGA implementation:
* **Input**: $(B, 4, 500, 400)$ — 4 channels ($X, Y, Z, \text{Intensity}$)
* **Layer 1**: $\text{Conv2D}(4 \to 8, 3 \times 3, \text{pad}=1) + \text{ReLU}$
* **Layer 2**: $\text{Conv2D}(8 \to 16, 3 \times 3, \text{pad}=1) + \text{ReLU}$
* **Layer 3**: $\text{Conv2D}(16 \to 8, 3 \times 3, \text{pad}=1) + \text{ReLU}$
* **Layer 4**: $\text{Conv2D}(8 \to 1, 3 \times 3, \text{pad}=1) + \text{Sigmoid}$
* **Total Parameters**: **2,697 parameters** (fits comfortably in BRAM blocks).

### 2. Q1.7 Fixed-Point Quantization
* **Format**: 8-bit signed integer (1 sign bit, 7 fractional bits).
* **Scale Factor**: `$2^7 = 128$.`
* **Dynamic Range**: `$[-1.0, +0.9921875] \implies [-128, +127]$.`
* **Scaling Equation**: `$\text{int\_val} = \text{clamp}(\text{round}(\text{float\_val} \times 128), -128, 127)$.`

### 3. FPGA Convolution Engine (`conv.v`)
* **Parallel Multipliers**: 9 parallel signed $8 \times 8 \to 16\text{-bit}$ multipliers executing simultaneously.
* **24-bit Accumulator**: Sums all 9 multiplication products plus scaled bias to prevent overflow.
* **Rounding & Saturation (Stage 3)**: Arithmetic right-shifts accumulator back by 7 bits (`(total_acc + 64) >>> 7`) with rounding, then clamps the result to $[-128, +127]$.
* **ReLU Module**: Zero-latency activation: `assign activated_relu = (clamped_conv < 8'sd0) ? 8'sd0 : clamped_conv;`.
* **Pipeline Latency**: 3 clock cycles.

---

## 💻 Prerequisites & Installation

### Environment Requirements
* **Python**: 3.10 or 3.11
* **PyTorch**: 2.0+
* **Standard Libraries**: NumPy, Matplotlib, OpenCV-Python, Pillow
* **Vivado Simulator**: AMD Xilinx Vivado 2024.2 (requires `xvlog.bat`, `xelab.bat`, and `xsim.bat` in your system `PATH` or Vivado's default install location)

### Installation
Clone the repository and install standard Python dependencies:
```bash
pip install torch numpy opencv-python matplotlib pillow
```

---

## 🚀 How to Run the Project

### Option A: Run the Complete Pipeline (Recommended)
Run `main.py` to execute all steps sequentially: generating BEV frames (synthetic or real), training the CNN, exporting quantized weights, simulating FPGA hardware in Vivado, and running final evaluation:
```bash
python main.py
```

---

### Option B: Run Modules Step-by-Step

#### 1. BEV Generation (Member 1)
Reads KITTI `.bin` point cloud files or automatically falls back to generating synthetic BEV frames if the KITTI folder is missing:
```bash
python bev_generator.py
```
* **Output**: Printed shape `(500, 400, 4)` and generated frames saved in `BEV_npy/`.

#### 2. Train CNN & Export Weights (Member 2)
Trains the neural network on BEV grids and exports quantized weights to hexadecimal ROM files:
```bash
python train.py --epochs 10
python export_weights.py --model output/cnn_model.pth --format Q1.7
```
* **Output**: 
  * `output/cnn_model.pth` (Trained model checkpoint)
  * `output/weights.mem` (Hexadecimal format loaded by Verilog testbench)
  * `output/weights.hex` (Flat weight list)
  * `output/quantization_report.txt` (Quantization errors and address map)

#### 3. FPGA RTL Simulation & Verification (Member 3)
Compiles, elaborates, and runs the Verilog simulation using AMD Vivado simulator. Renders the VCD simulation output as a high-resolution waveform:
```bash
python run_simulation.py
```
* **Output**:
  * Sim log: `xsim.log`
  * `waveform.png` & `tb_conv_waveform.png` (Timing diagrams)
  * `MATCH CONFIRMED (100% Precision)` (Bit-exact match verification between Python and Verilog)

#### 4. Model Evaluation & Benchmarking (Member 4)
Runs inference on test frames, measures CPU latency, and visualizes segmentation results:
```bash
python test.py --num_samples 15
```
* **Output**:
  * Accuracy: ~99.90%
  * IoU: ~99.66%
  * PC Latency: ~27 ms / frame (~36 FPS)
  * `output/prediction_images.png` (Visual comparisons of BEV, Ground Truth, CNN segmentation, and error maps)
  * `output/confusion_matrix.png` (Confusion matrix heatmap)
  * `output/evaluation_report.txt` (Complete report summary)

---

## 📊 Summary of Expected Outputs

Upon running the project, files are generated in `output/` and the root folder:

| File | Description | Type |
| :--- | :--- | :--- |
| `output/cnn_model.pth` | Trained PyTorch model checkpoints | Model Weights |
| `output/weights.mem` | Q1.7 quantized hex weight file for Verilog `$readmemh` | Hardware Config |
| `output/weights.hex` | Flat list of hexadecimal Q1.7 weights | Hardware Config |
| `output/training_curves_kitti.png` | BCE Loss, Accuracy, IoU, and F1-Score training curves | Figure Plot |
| `output/prediction_images.png` | Input BEV vs Ground Truth vs Prediction vs Error Maps | Figure Plot |
| `output/confusion_matrix.png` | Pixel-level Confusion Matrix heatmap | Figure Plot |
| `output/evaluation_report.txt` | Complete accuracy, precision, recall, IoU & latency metrics | Report |
| `output/quantization_report.txt` | Quantization errors, ranges, and hardware memory addresses | Report |
| `waveform.png` | Graphical digital timing waveform generated from Vivado `conv.vcd` | Waveform |

### FPGA Simulation Waveform Screenshot
Below is the timing waveform diagram generated directly from the Vivado simulator (`conv.vcd` parsed and rendered as `waveform.png`):

![RTL Waveform](waveform.png)

### CNN Prediction Error Map Example
Visual comparison of the segmentation results showing input intensity, target ground mask, predicted ground probability, and the error classification map:

![CNN Prediction](output/prediction_images.png)

---

## 🛠️ Technology Stack Summary
* **Languages**: Python 3.10 / 3.11, Verilog HDL
* **Frameworks**: PyTorch, Vivado 2024.2 Simulator
* **Libraries**: NumPy, Matplotlib, OpenCV-Python, Pillow
