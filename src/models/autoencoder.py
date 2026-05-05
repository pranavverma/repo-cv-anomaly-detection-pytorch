import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Strided conv → BN → LeakyReLU. Halves spatial dims when stride=2."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2):
        super().__init__()
        # kernel_size=4 with stride=2, padding=1 gives exact halving
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpConvBlock(nn.Module):
    """Transposed conv → BN → ReLU. Doubles spatial dims when stride=2."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2, last: bool = False):
        super().__init__()
        # final block skips BN and uses Sigmoid to keep output in [0, 1]
        self.block = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=stride, padding=1, bias=False),
            nn.Identity() if last else nn.BatchNorm2d(out_ch),
            nn.Sigmoid() if last else nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AnomalyAutoencoder(nn.Module):
    """
    Fully-convolutional autoencoder for unsupervised surface defect detection.

    The model is trained only on defect-free images, so it learns to reconstruct
    normal texture patterns well. When shown a defective image at inference time,
    the damaged region can't be reconstructed accurately, and the per-pixel MSE
    map naturally highlights where the defect is.

    Encoder: 128×128 → 64 → 32 → 16 → 8  (spatial)
    Decoder:           8 → 16 → 32 → 64 → 128
    """

    def __init__(self, in_channels: int = 3, base_filters: int = 64):
        super().__init__()

        f = base_filters
        self.encoder = nn.Sequential(
            ConvBlock(in_channels, f),      # → (f)  × 64 × 64
            ConvBlock(f, f * 2),            # → (2f) × 32 × 32
            ConvBlock(f * 2, f * 4),        # → (4f) × 16 × 16
            ConvBlock(f * 4, f * 8),        # → (8f) × 8  × 8
        )

        self.decoder = nn.Sequential(
            UpConvBlock(f * 8, f * 4),              # → (4f) × 16 × 16
            UpConvBlock(f * 4, f * 2),              # → (2f) × 32 × 32
            UpConvBlock(f * 2, f),                  # → (f)  × 64 × 64
            UpConvBlock(f, in_channels, last=True), # → (c)  × 128 × 128
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    @torch.no_grad()
    def reconstruction_error_map(self, x: torch.Tensor) -> torch.Tensor:
        """Per-pixel squared error averaged across channels. Shape: (B, 1, H, W)."""
        recon = self.forward(x)
        return ((x - recon) ** 2).mean(dim=1, keepdim=True)
