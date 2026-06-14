"""
Multi-scale feature fusion module for TAN + Mamba.

This module is designed to be inserted after the Mamba branch and before the
CGA / subsequent convolution. It follows the split-transform-aggregate idea
used by the original TAN paper: different dilation rates provide different
receptive fields, then the branch features are concatenated and fused back to
the original channel number.
"""

from typing import Sequence

import torch
import torch.nn as nn


class MultiScaleFusion(nn.Module):
    """Dilated multi-scale fusion for 2D feature maps.

    Args:
        dim: input/output channel number.
        rates: dilation rates. The default [1, 2, 4, 8] follows the original
            paper's multi-scale atrous-convolution design.
        use_residual: if True, add the input feature back for stable training.
    """

    def __init__(self, dim: int, rates: Sequence[int] = (1, 2, 4, 8), use_residual: bool = True):
        super().__init__()
        if dim % len(rates) != 0:
            raise ValueError(f"dim={dim} must be divisible by the number of rates={len(rates)}")

        self.use_residual = use_residual
        branch_channels = dim // len(rates)

        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.ReflectionPad2d(rate),
                nn.Conv2d(dim, branch_channels, kernel_size=3, padding=0, dilation=rate, bias=True),
                nn.ReLU(inplace=True),
            )
            for rate in rates
        ])

        self.fuse = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=True),
        )

        # A small learnable residual scale keeps the initial optimization close
        # to the previous Mamba-only model, reducing the risk of unstable loss.
        self.gamma = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        multi_scale_feat = torch.cat([branch(x) for branch in self.branches], dim=1)
        multi_scale_feat = self.fuse(multi_scale_feat)
        if self.use_residual:
            return x + self.gamma * multi_scale_feat
        return multi_scale_feat
