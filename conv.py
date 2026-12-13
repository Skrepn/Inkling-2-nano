"""Short causal convolutions: static (per channel) and dynamic (per token)."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ShortConvolution(nn.Module):
    """Depthwise causal convolution with an inner residual connection."""

    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        # Same order as nn.Conv1d: weight[:, -1] multiplies the current token.
        self.weight = nn.Parameter(torch.randn(channels, kernel_size) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Mix each channel with its values from previous tokens."""
        seq_len = x.shape[1]
        K = self.kernel_size
        x32 = x.float()  # (batch, seq_len, channels)
        w = self.weight.float()  # (channels, kernel_size)
        # From right by left according to dimensions.
        # channels -> (0, 0), seq_len -> (K - 1, 0).
        # So K - 1 zeros are added before the first token.
        x_pad = F.pad(x32, (0, 0, K - 1, 0))
        y = torch.zeros_like(x32)
        # Apply each kernel positions to all tokens and channels.
        for j in range(K):
            y = y + w[:, j] * x_pad[:, j : j + seq_len]

        # Add residual and divide by sqrt(K + 1) to keep output variance stable.
        return ((y + x32) / math.sqrt(K + 1)).type_as(x)


class DynamicShortConvolution(nn.Module):
    """Causal convolution with per-token taps, shared within each KV head."""

    def __init__(
        self,
        channels: int,
        hidden_size: int,
        n_heads: int,
        kernel_size: int,
    ) -> None:
        super().__init__()
        assert channels % n_heads == 0
        self.n_heads = n_heads
        self.kernel_size = kernel_size
        # Order by lag (as in HF): [0] multiplies the current token.
        self.static_weight = nn.Parameter(torch.zeros(kernel_size, channels))
        # Predict dynamic weights from the hidden state u at each token.
        self.weight_proj = nn.Linear(
            hidden_size, n_heads * kernel_size, bias=False
        )

    def forward(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Mix each channel with previous tokens using static + dynamic taps."""
        batch, seq_len, channels = x.shape
        K, n_heads = self.kernel_size, self.n_heads
        head_dim = channels // n_heads
        x32 = x.float()  # (batch, seq_len, channels)
        x_pad = F.pad(x32, (0, 0, K - 1, 0))
        x_pad = x_pad.view(batch, seq_len + K - 1, n_heads, head_dim)
        static = self.static_weight.float().view(K, n_heads, head_dim)
        dynamic = self.weight_proj(u).float().view(batch, seq_len, n_heads, K)
        y = torch.zeros(batch, seq_len, n_heads, head_dim, device=x.device)
        for j in range(K):
            lag = K - 1 - j  # x_pad[:, j : j + seq_len] holds the tokens t - lag
            # static[lag]: (n_heads, head_dim)
            # dynamic[..., lag, None]: (batch, seq_len, n_heads, 1)
            # Broadcast sum -> taps: (batch, seq_len, n_heads, head_dim)
            taps = static[lag] + dynamic[..., lag, None]
            # x_pad slice: (batch, seq_len, n_heads, head_dim)
            y = y + taps * x_pad[:, j : j + seq_len]
        y = y.view(batch, seq_len, channels)
        # Add residual and divide by sqrt(2*K + 1) (K static + K dynamic + x32)
        return ((y + x32) / math.sqrt(2 * K + 1)).type_as(x)
