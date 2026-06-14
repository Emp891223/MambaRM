"""
Official Mamba replacement block for TAN's DEConv/VDConv module.

This file is a strict official-Mamba version:
- It requires `mamba_ssm.Mamba`.
- It does NOT provide any lightweight fallback.
- If mamba-ssm is not installed correctly, the program will stop immediately.

Tensor interface is the same as DEConv(dim): [B, C, H, W] -> [B, C, H, W].
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm import Mamba
except Exception as exc:  # pragma: no cover - depends on user environment
    raise ImportError(
        "Official mamba_ssm.Mamba is required, but it could not be imported.\n"
        "Please install the official package first, for example:\n"
        "  pip install causal-conv1d --no-build-isolation\n"
        "  pip install mamba-ssm --no-build-isolation\n"
        "Note: official mamba-ssm is mainly designed for Linux + NVIDIA GPU + CUDA."
    ) from exc


class Mamba2DBranch(nn.Module):
    """Bidirectional 2D Mamba branch for feature maps.

    The feature map is optionally pooled before sequence modeling to avoid
    excessive memory/time at 256x256 resolution. The modeled feature is then
    upsampled back to the original resolution.
    """

    def __init__(self, dim: int, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, max_tokens: int = 4096):
        super().__init__()
        self.dim = dim
        self.max_tokens = max_tokens
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)

    def _target_hw(self, h: int, w: int):
        tokens = h * w
        if tokens <= self.max_tokens:
            return h, w

        scale = math.sqrt(self.max_tokens / float(tokens))
        th = max(1, int(round(h * scale)))
        tw = max(1, int(round(w * scale)))

        # Guard against rounding above max_tokens.
        while th * tw > self.max_tokens:
            if th >= tw and th > 1:
                th -= 1
            elif tw > 1:
                tw -= 1
            else:
                break
        return th, tw

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        th, tw = self._target_hw(h, w)

        if (th, tw) != (h, w):
            xs = F.adaptive_avg_pool2d(x, (th, tw))
        else:
            xs = x

        seq = xs.flatten(2).transpose(1, 2).contiguous()  # [B, L, C]
        seq = self.norm(seq)

        # Forward scan + reversed scan to make the flattened 2D sequence non-causal.
        y_fwd = self.mamba(seq)
        y_bwd = torch.flip(self.mamba(torch.flip(seq, dims=[1]).contiguous()), dims=[1])
        y = 0.5 * (y_fwd + y_bwd)

        y = y.transpose(1, 2).reshape(b, c, th, tw)
        if (th, tw) != (h, w):
            y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
        return y


class MambaConv(nn.Module):
    """Drop-in replacement for DEConv(dim).

    Original TAN DEConv combines one vanilla convolution and several difference
    convolutions. This replacement keeps a vanilla 3x3 convolution for local
    structure and replaces the difference-convolution part with the official
    mamba_ssm.Mamba branch for long-range spatial dependency modeling.
    """

    def __init__(self, dim: int, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, max_tokens: int = 4096):
        super().__init__()
        self.local_conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=True)
        self.mamba_branch = Mamba2DBranch(
            dim=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            max_tokens=max_tokens,
        )
        self.fuse = nn.Conv2d(dim, dim, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local_feat = self.local_conv(x)
        global_feat = self.mamba_branch(x)
        return self.fuse(local_feat + global_feat)
