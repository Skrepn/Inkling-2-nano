"""Small helpers: norms, L2 clips, log scaling, softcap."""

import torch
import torch.nn as nn


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Divides x by its RMS over the last dimension, without a learned gain."""
    x32 = x.float()
    rms = torch.sqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x32 / rms).type_as(x)


class RMSNorm(nn.Module):
    """Divides x by its RMS, then applies a learned gain."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalizes the last dimension of x."""
        normed = rms_norm(x.float(), self.eps)  # still fp32 here
        return (self.weight.float() * normed).type_as(x)


def l2_clip(x: torch.Tensor, max_norm: float) -> torch.Tensor:
    """Shrinks vectors (last dimension) longer than max_norm to length max_norm."""
    x32 = x.float()
    norm = x32.norm(dim=-1, keepdim=True)  # (batch, seq_len, num_heads, 1)
    factor = (max_norm / (norm + 1e-6)).clamp(max=1.0)  # 1 for shorter vectors
    return (x32 * factor).type_as(x)


class ScaledL2Clip(nn.Module):
    """Learned per-head scale, then L2 clipping; used for queries and rel states."""

    def __init__(self, n_heads: int, dim: int, max_norm: float) -> None:
        super().__init__()
        self.max_norm = max_norm
        self.scale = nn.Parameter(torch.ones(n_heads, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Scales and clips every head vector of x."""
        x32 = x.float() * self.scale.float()
        return l2_clip(x32, self.max_norm).type_as(x)


def log_scale(
    x: torch.Tensor,
    pos: torch.Tensor,
    n_floor: int,
    alpha: float,
) -> torch.Tensor:
    """Applies position-based log scaling to queries and rel states."""
    ratio = ((pos + 1).float() / n_floor).clamp(min=1.0)
    scale = 1 + alpha * torch.log(ratio)
    return (x.float() * scale[..., None, None]).type_as(x)


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    """Smoothly bounds tensor values within the range (-cap, cap) using tanh."""
    return (cap * torch.tanh(x.float() / cap)).type_as(x)
