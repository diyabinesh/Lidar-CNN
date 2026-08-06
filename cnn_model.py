"""
cnn_model.py — Lightweight CNN for LiDAR Ground Segmentation (BEV)

Architecture: 4-layer fully convolutional network
  Input:  (B, 1, H, W)  — single-channel BEV height map
  Output: (B, 1, H, W)  — per-pixel ground probability [0, 1]

Hardware-Friendly Design Constraints:
  • 3×3 kernels only          → standard FPGA line-buffer support
  • ReLU activation only      → trivial in Verilog: max(0, x)
  • No Batch Normalization    → avoids BN-folding complexity
  • Power-of-2 channel counts → efficient FPGA addressing
  • ~2,500 parameters total   → fits comfortably in BRAM

Author : Naveen Joseph J (MDL23EVLSI042)
Project: CNN-Based LiDAR Ground Segmentation IP for ADAS SoCs
"""

import torch
import torch.nn as nn


class GroundSegCNN(nn.Module):
    """
    Lightweight fully-convolutional network for binary ground segmentation.

    Layer breakdown:
        Layer 1: Conv2d(1  → 8,  3×3, pad=1) + ReLU   →  80 params (72 weights + 8 biases)
        Layer 2: Conv2d(8  → 16, 3×3, pad=1) + ReLU   → 1,168 params (1,152 weights + 16 biases)
        Layer 3: Conv2d(16 → 8,  3×3, pad=1) + ReLU   → 1,160 params (1,152 weights + 8 biases)
        Layer 4: Conv2d(8  → 1,  3×3, pad=1) + Sigmoid →   73 params (72 weights + 1 bias)
        ─────────────────────────────────────────────────
        Total: 2,481 parameters
    """

    def __init__(self):
        super(GroundSegCNN, self).__init__()

        # --- Encoder / Feature Extraction ---
        self.conv1 = nn.Conv2d(
            in_channels=4, out_channels=8,
            kernel_size=3, stride=1, padding=1, bias=True
        )
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            in_channels=8, out_channels=16,
            kernel_size=3, stride=1, padding=1, bias=True
        )
        self.relu2 = nn.ReLU(inplace=True)

        # --- Decoder / Classification ---
        self.conv3 = nn.Conv2d(
            in_channels=16, out_channels=8,
            kernel_size=3, stride=1, padding=1, bias=True
        )
        self.relu3 = nn.ReLU(inplace=True)

        self.conv4 = nn.Conv2d(
            in_channels=8, out_channels=1,
            kernel_size=3, stride=1, padding=1, bias=True
        )
        self.sigmoid = nn.Sigmoid()

        # Initialize weights using Kaiming (He) initialization
        self._initialize_weights()

    def _initialize_weights(self):
        """Kaiming initialization for ReLU-based networks."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: Input tensor of shape (B, 1, H, W) — BEV height map

        Returns:
            Ground probability map of shape (B, 1, H, W), values in [0, 1]
        """
        x = self.relu1(self.conv1(x))   # (B, 1, H, W)  → (B, 8, H, W)
        x = self.relu2(self.conv2(x))   # (B, 8, H, W)  → (B, 16, H, W)
        x = self.relu3(self.conv3(x))   # (B, 16, H, W) → (B, 8, H, W)
        x = self.sigmoid(self.conv4(x)) # (B, 8, H, W)  → (B, 1, H, W)
        return x


def count_parameters(model):
    """Count total trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary(model, input_size=(1, 1, 128, 128)):
    """Print a detailed summary of the model architecture."""
    print("=" * 65)
    print("  GroundSegCNN — Model Summary")
    print("=" * 65)

    total_params = 0
    for name, param in model.named_parameters():
        num = param.numel()
        total_params += num
        print(f"  {name:<25s}  shape={str(list(param.shape)):<20s}  params={num}")

    print("-" * 65)
    print(f"  Total trainable parameters: {total_params:,}")
    print("=" * 65)

    # Test forward pass
    device = next(model.parameters()).device
    dummy = torch.randn(*input_size, device=device)
    output = model(dummy)
    print(f"\n  Input shape  : {list(dummy.shape)}")
    print(f"  Output shape : {list(output.shape)}")
    print(f"  Output range : [{output.min().item():.4f}, {output.max().item():.4f}]")
    print()


# ── Quick self-test ──────────────────────────────────────────────
if __name__ == "__main__":
    model = GroundSegCNN()
    print_model_summary(model)
    print(f"[OK] cnn_model.py is working correctly.")
    print(f"   Total parameters: {count_parameters(model):,}")
