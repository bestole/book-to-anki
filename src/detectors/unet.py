"""Small grayscale U-Net. Inputs and outputs have shape (batch, 1, height, width)."""

import torch
from torch import nn
from torch.nn import functional as F


def _block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Two 3x3 convolution layers. One pixel of padding keeps the size."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.ReLU(),
    )


class TinyUNet(nn.Module):
    """Return one logit per pixel. Both dimensions must be multiples of four."""

    def __init__(self):
        super().__init__()
        # These names and channel counts match the local checkpoint's keys and shapes.
        self.enc1 = _block(1, 8)
        self.enc2 = _block(8, 16)
        self.mid = _block(16, 32)
        self.dec2 = _block(32 + 16, 16)
        self.dec1 = _block(16 + 8, 8)
        self.out = nn.Conv2d(8, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        full = self.enc1(x)
        half = self.enc2(F.max_pool2d(full, 2))
        quarter = self.mid(F.max_pool2d(half, 2))

        # Restore resolution and concatenate the saved features along the channel axis.
        up = F.interpolate(quarter, scale_factor=2, mode="nearest")
        decoded = self.dec2(torch.cat([up, half], dim=1))
        up = F.interpolate(decoded, scale_factor=2, mode="nearest")
        return self.out(self.dec1(torch.cat([up, full], dim=1)))
