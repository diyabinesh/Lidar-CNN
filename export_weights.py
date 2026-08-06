"""
export_weights.py — Quantize & Export CNN Weights for Verilog RTL

This is YOUR MOST CRITICAL DELIVERABLE for the hardware team (Sanganidhi).

What this script does:
  1. Loads the trained PyTorch model (cnn_model.pth)
  2. Quantizes all weights & biases from float32 → fixed-point integer
  3. Exports them as hexadecimal strings into weights.mem
  4. Verilog reads this file using:  $readmemh("weights.mem", weight_rom);
  5. Generates a detailed weight report for documentation

Quantization Formats Supported:
  - Q1.7  (8-bit):  1 sign bit, 0 integer bits, 7 fractional bits  → range [-1.0, +0.9921875]
  - Q8.8  (16-bit): 1 sign bit, 7 integer bits, 8 fractional bits  → range [-128.0, +127.996]

Usage:
    python export_weights.py --model output/cnn_model.pth --format Q1.7
    python export_weights.py --model output/cnn_model.pth --format Q8.8

Author : Naveen Joseph J (MDL23EVLSI042)
Project: CNN-Based LiDAR Ground Segmentation IP for ADAS SoCs
"""

import os
import argparse
import numpy as np
import torch

from cnn_model import GroundSegCNN, count_parameters


# ═══════════════════════════════════════════════════════════════════
# 1. QUANTIZATION ENGINE
# ═══════════════════════════════════════════════════════════════════

class FixedPointQuantizer:
    """
    Converts floating-point values to fixed-point integers.

    Supported formats:
        Q1.7  →  8-bit, 7 fractional bits, range [-1.0, +0.9921875]
        Q8.8  → 16-bit, 8 fractional bits, range [-128.0, +127.996]
    """

    FORMATS = {
        "Q1.7": {"total_bits": 8,  "frac_bits": 7},
        "Q8.8": {"total_bits": 16, "frac_bits": 8},
    }

    def __init__(self, fmt="Q1.7"):
        if fmt not in self.FORMATS:
            raise ValueError(f"Unknown format '{fmt}'. Choose from {list(self.FORMATS.keys())}")

        self.fmt = fmt
        self.total_bits = self.FORMATS[fmt]["total_bits"]
        self.frac_bits = self.FORMATS[fmt]["frac_bits"]
        self.scale = 2 ** self.frac_bits

        # Two's complement range
        self.int_min = -(2 ** (self.total_bits - 1))        # e.g., -128 for 8-bit
        self.int_max = (2 ** (self.total_bits - 1)) - 1     # e.g., +127 for 8-bit

        self.float_min = self.int_min / self.scale
        self.float_max = self.int_max / self.scale

        # Hex digit count
        self.hex_digits = self.total_bits // 4

    def quantize(self, float_val):
        """
        Convert a single float to a fixed-point integer.

        Formula: int_val = round(float_val × 2^frac_bits)
        Then clamp to [int_min, int_max].
        """
        scaled = float_val * self.scale
        int_val = int(np.round(scaled))
        int_val = max(self.int_min, min(self.int_max, int_val))
        return int_val

    def to_hex(self, int_val):
        """
        Convert a fixed-point integer to a hex string (two's complement).

        Examples (Q1.7, 8-bit):
            +64  → '40'
            -32  → 'E0'
              0  → '00'
        """
        if int_val < 0:
            # Two's complement for negative values
            int_val = (1 << self.total_bits) + int_val
        return format(int_val, f'0{self.hex_digits}X')

    def quantize_to_hex(self, float_val):
        """Float → fixed-point integer → hex string (one step)."""
        return self.to_hex(self.quantize(float_val))

    def quantization_error(self, float_val):
        """Compute the quantization error for a single value."""
        int_val = self.quantize(float_val)
        reconstructed = int_val / self.scale
        return abs(float_val - reconstructed)

    def info(self):
        """Print format information."""
        print(f"  Format:          {self.fmt}")
        print(f"  Total bits:      {self.total_bits}")
        print(f"  Fractional bits: {self.frac_bits}")
        print(f"  Scale factor:    {self.scale}")
        print(f"  Integer range:   [{self.int_min}, {self.int_max}]")
        print(f"  Float range:     [{self.float_min:.6f}, {self.float_max:.6f}]")
        print(f"  Resolution:      {1.0/self.scale:.6f}")


# ═══════════════════════════════════════════════════════════════════
# 2. WEIGHT EXPORT
# ═══════════════════════════════════════════════════════════════════

def export_weights(model_path, output_dir="output", fmt="Q1.7"):
    """
    Load trained model, quantize all weights/biases, export to .mem file.

    Weight ordering in the .mem file:
        Layer 1 weights (flattened: out_ch × in_ch × kH × kW)
        Layer 1 biases  (out_ch values)
        Layer 2 weights
        Layer 2 biases
        ...and so on

    This ordering must match the RTL weight ROM addressing scheme.
    """

    os.makedirs(output_dir, exist_ok=True)
    quantizer = FixedPointQuantizer(fmt)

    # ── Load Model ──
    print(f"\n{'='*60}")
    print(f"  Weight Export — {fmt} Fixed-Point Quantization")
    print(f"{'='*60}\n")

    quantizer.info()
    print()

    model = GroundSegCNN()
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()

    print(f"  Loaded model from: {model_path}")
    print(f"  Total parameters:  {count_parameters(model):,}\n")

    # ── Extract & Quantize ──
    mem_lines = []         # Hex strings for weights.mem
    report_lines = []      # Human-readable report
    total_weights = 0
    total_quant_error = 0.0
    max_quant_error = 0.0
    num_clipped = 0

    layer_info = []

    for name, param in model.named_parameters():
        values = param.detach().cpu().numpy().flatten()
        n = len(values)
        total_weights += n

        layer_errors = []
        layer_clipped = 0

        report_lines.append(f"\n--- {name} ---")
        report_lines.append(f"    Shape: {list(param.shape)}  |  Count: {n}")

        hex_values = []
        for v in values:
            # Check for clipping
            if v < quantizer.float_min or v > quantizer.float_max:
                layer_clipped += 1

            hex_str = quantizer.quantize_to_hex(float(v))
            hex_values.append(hex_str)

            # Track error
            err = quantizer.quantization_error(float(v))
            layer_errors.append(err)

        mem_lines.extend(hex_values)

        avg_err = np.mean(layer_errors)
        max_err = np.max(layer_errors)
        total_quant_error += sum(layer_errors)
        max_quant_error = max(max_quant_error, max_err)
        num_clipped += layer_clipped

        report_lines.append(f"    Avg quant error: {avg_err:.6f}")
        report_lines.append(f"    Max quant error: {max_err:.6f}")
        report_lines.append(f"    Clipped values:  {layer_clipped}")
        report_lines.append(f"    Float range:     [{values.min():.6f}, {values.max():.6f}]")
        report_lines.append(f"    First 5 hex:     {' '.join(hex_values[:5])}")

        layer_info.append({
            "name": name,
            "shape": list(param.shape),
            "count": n,
            "avg_err": avg_err,
            "max_err": max_err,
            "clipped": layer_clipped,
        })

    # ── Write weights.mem ──
    mem_path = os.path.join(output_dir, "weights.mem")
    with open(mem_path, "w") as f:
        # Header comment (Verilog ignores lines starting with //)
        f.write(f"// weights.mem — {fmt} fixed-point quantized weights\n")
        f.write(f"// Total entries: {len(mem_lines)}\n")
        f.write(f"// Generated by export_weights.py\n")
        f.write(f"// Format: {quantizer.total_bits}-bit, {quantizer.frac_bits} fractional bits\n")
        f.write(f"// Verilog: $readmemh(\"weights.mem\", weight_rom);\n")
        f.write(f"//\n")

        # Write address comments for each layer boundary
        addr = 0
        param_idx = 0
        for name, param in model.named_parameters():
            n = param.numel()
            f.write(f"// [{addr:04d}] {name} ({n} values)\n")
            for i in range(n):
                f.write(f"{mem_lines[param_idx + i]}\n")
            addr += n
            param_idx += n

    print(f"  [OK] weights.mem saved to: {mem_path}")
    print(f"     Total entries: {len(mem_lines)}")

    # ── Write weights.hex (alternative flat format) ──
    hex_path = os.path.join(output_dir, "weights.hex")
    with open(hex_path, "w") as f:
        for line in mem_lines:
            f.write(f"{line}\n")

    print(f"  [OK] weights.hex saved to: {hex_path}  (flat, no comments)")

    # ── Write Report ──
    avg_total_error = total_quant_error / total_weights if total_weights > 0 else 0

    report_path = os.path.join(output_dir, "quantization_report.txt")
    with open(report_path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write(f"  QUANTIZATION REPORT — {fmt}\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"  Model: {model_path}\n")
        f.write(f"  Format: {fmt} ({quantizer.total_bits}-bit, {quantizer.frac_bits} frac bits)\n")
        f.write(f"  Total weights exported: {total_weights}\n")
        f.write(f"  Total hex entries in weights.mem: {len(mem_lines)}\n\n")
        f.write(f"  Overall avg quantization error: {avg_total_error:.6f}\n")
        f.write(f"  Overall max quantization error: {max_quant_error:.6f}\n")
        f.write(f"  Total clipped values: {num_clipped}\n\n")

        f.write("  Per-Layer Summary:\n")
        f.write(f"  {'Layer':<30s} {'Count':>6s} {'Avg Err':>10s} {'Max Err':>10s} {'Clipped':>8s}\n")
        f.write("  " + "-" * 66 + "\n")
        for info in layer_info:
            f.write(f"  {info['name']:<30s} {info['count']:>6d} "
                    f"{info['avg_err']:>10.6f} {info['max_err']:>10.6f} "
                    f"{info['clipped']:>8d}\n")

        f.write("\n\nDetailed per-layer breakdown:\n")
        for line in report_lines:
            f.write(line + "\n")

    print(f"  [OK] Quantization report: {report_path}")

    # ── Print Summary ──
    print(f"\n  -- Summary --")
    print(f"  Total weights:    {total_weights:,}")
    print(f"  Avg quant error:  {avg_total_error:.6f}")
    print(f"  Max quant error:  {max_quant_error:.6f}")
    print(f"  Clipped values:   {num_clipped}")
    print(f"\n  Files for Sanganidhi (RTL team):")
    print(f"    > {mem_path}")
    print(f"    > {hex_path}")
    print(f"{'='*60}\n")

    # ── Verify: print address map for RTL team ──
    print("  ADDRESS MAP (for Verilog weight ROM):")
    print(f"  {'Start':>6s}  {'End':>6s}  {'Layer':<30s} {'Shape'}")
    print("  " + "-" * 60)
    addr = 0
    for info in layer_info:
        end_addr = addr + info["count"] - 1
        print(f"  {addr:>6d}  {end_addr:>6d}  {info['name']:<30s} {info['shape']}")
        addr = end_addr + 1
    print()


# ═══════════════════════════════════════════════════════════════════
# 3. MAIN
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quantize & export CNN weights for Verilog")
    parser.add_argument("--model", type=str, default="output/cnn_model.pth",
                        help="Path to trained .pth model file")
    parser.add_argument("--output_dir", type=str, default="output",
                        help="Directory to save weights.mem and report")
    parser.add_argument("--format", type=str, default="Q1.7", choices=["Q1.7", "Q8.8"],
                        help="Fixed-point format: Q1.7 (8-bit) or Q8.8 (16-bit)")
    args = parser.parse_args()

    export_weights(args.model, args.output_dir, args.format)
