"""Attention with a relative position bias, a sink and a gated output."""

import math

import torch
import torch.nn as nn

from config import InklingConfig
from conv import DynamicShortConvolution, ShortConvolution
from ops import ScaledL2Clip, l2_clip, log_scale, rms_norm


def attend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    allowed: torch.Tensor,
    sink: torch.Tensor,
) -> torch.Tensor:
    """Computes scaled dot-product attention with a zero-value attention sink.

    Args:
        q: Queries, (batch, n_heads, seq_len, head_dim).
        k: Keys, same shape as q.
        v: Values, same shape as q.
        bias: Relative position bias, (batch, n_heads, seq_len, seq_len).
        allowed: True where query i may look at key j, (seq_len, seq_len).
        sink: Sink logit of every query, (batch, n_heads, seq_len, 1).

    Returns:
        Attention output, (batch, n_heads, seq_len, head_dim).
    """
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1]) + bias
    scores = scores.masked_fill(~allowed, float("-inf"))
    # The sink is one extra key at the end: (batch, n_heads, seq_len, seq_len + 1).
    probs = torch.cat([scores.float(), sink.float()], dim=-1).softmax(dim=-1)
    # Drop the sink column and don't renormalize the rows.
    return probs[..., :-1].type_as(v) @ v


class RelativePositionBias(nn.Module):
    """Attention bias from the query token and its distance to the key."""

    def __init__(
        self,
        config: InklingConfig,
        extent: int,
        log_scaling: bool,
    ) -> None:
        super().__init__()
        n_heads, d_rel = config.num_attention_heads, config.d_rel
        self.config = config
        self.extent = extent
        self.log_scaling = log_scaling
        self.proj = nn.Linear(config.hidden_size, n_heads * d_rel, bias=False)
        self.clip = ScaledL2Clip(n_heads, d_rel, config.rel_l2_clip_threshold)
        self.profiles = nn.Parameter(torch.randn(d_rel, extent) * 0.02)

    def forward(
        self,
        aq: torch.Tensor,
        pos: torch.Tensor,
        dist: torch.Tensor,
    ) -> torch.Tensor:
        """Computes the bias of every query and key, zero unless 0 <= dist < extent.

        Args:
            aq: Query input, (batch, seq_len, hidden_size).
            pos: Absolute position of every token, (seq_len,).
            dist: Distance i - j from query i to key j, (seq_len, seq_len).

        Returns:
            Bias, (batch, n_heads, seq_len, seq_len).
        """
        cfg = self.config
        batch, seq_len, _ = aq.shape
        n_heads = cfg.num_attention_heads
        rho = self.clip(self.proj(aq).view(batch, seq_len, n_heads, cfg.d_rel))
        if self.log_scaling:
            rho = log_scale(rho, pos, cfg.log_scaling_n_floor, cfg.log_scaling_alpha)
        # (batch, seq_len, n_heads, d_rel) @ (d_rel, extent)
        prof = rho @ self.profiles  # (batch, seq_len, n_heads, extent)
        prof = prof.transpose(1, 2)  # (batch, n_heads, seq_len, extent)
        index = dist.clamp(0, self.extent - 1).expand(batch, n_heads, -1, -1)
        bias = prof.gather(-1, index)  # (batch, n_heads, seq_len, seq_len)
        return bias.masked_fill((dist < 0) | (dist >= self.extent), 0.0)


class Attention(nn.Module):
    """Sliding or global attention; q, k and v can come from different inputs."""

    def __init__(self, config: InklingConfig, is_global: bool) -> None:
        super().__init__()
        self.config = config
        self.is_global = is_global
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        hidden = config.hidden_size
        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        kernel = config.conv_kernel_size

        self.q_proj = nn.Linear(hidden, q_dim, bias=False)
        self.k_proj = nn.Linear(hidden, kv_dim, bias=False)
        self.v_proj = nn.Linear(hidden, kv_dim, bias=False)
        self.q_clip = ScaledL2Clip(
            self.n_heads, self.head_dim, config.qk_l2_clip_threshold
        )
        if is_global:
            self.k_conv = DynamicShortConvolution(
                kv_dim, hidden, self.n_kv_heads, kernel
            )
            self.v_conv = DynamicShortConvolution(
                kv_dim, hidden, self.n_kv_heads, kernel
            )
        else:
            self.k_conv = ShortConvolution(kv_dim, kernel)
            self.v_conv = ShortConvolution(kv_dim, kernel)
        # Sliding layers see only the last W tokens.
        extent = config.rel_extent if is_global else config.sliding_window_size
        self.rel_bias = RelativePositionBias(config, extent, log_scaling=is_global)
        self.sink_proj = nn.Linear(hidden, self.n_heads, bias=False)
        self.gate_proj = nn.Linear(hidden, q_dim, bias=False)
        self.out_proj = nn.Linear(q_dim, hidden, bias=False)

    def forward(
        self,
        aq: torch.Tensor,
        ak: torch.Tensor,
        av: torch.Tensor,
    ) -> torch.Tensor:
        """Attends from every token to itself and to the tokens before it.

        Args:
            aq: Query input, (batch, seq_len, hidden_size).
            ak: Key input, same shape as aq.
            av: Value input, same shape as aq.

        Returns:
            Attention output, (batch, seq_len, hidden_size).
        """
        cfg = self.config
        batch, seq_len, _ = aq.shape
        pos = torch.arange(seq_len, device=aq.device)
        # Calculate the distance between every pair of tokens positions.
        # Positive values mean that key token is before query token.
        dist = pos[:, None] - pos[None, :]

        q = self.q_proj(aq).view(batch, seq_len, self.n_heads, self.head_dim)
        # Limit large query values to keep attention scores under control.
        q = self.q_clip(q)
        if self.is_global:
            # Scale queries based on token positions to support on long-range attention.
            q = log_scale(q, pos, cfg.log_scaling_n_floor, cfg.log_scaling_alpha)
            # Project keys and use convolution to include information from nearby tokens.
            k = self.k_conv(self.k_proj(ak), ak)
            # Project values and use convolution to include information from nearby tokens.
            v = self.v_conv(self.v_proj(av), av)
        else:
            # Project keys and use convolution to process information from local tokens.
            k = self.k_conv(self.k_proj(ak))
            # Project values and use convolution to process information from local tokens.
            v = self.v_conv(self.v_proj(av))
        k = k.view(batch, seq_len, self.n_kv_heads, self.head_dim)
        v = v.view(batch, seq_len, self.n_kv_heads, self.head_dim)
        # Limit large key vectors to prevent excessively large attention scores.
        k = l2_clip(k, cfg.qk_l2_clip_threshold)
        # Normalize value vectors
        v = rms_norm(v, cfg.rms_norm_eps)

        # GQA
        n_rep = self.n_heads // self.n_kv_heads  # Query heads per KV head.
        q = q.transpose(1, 2)  # (batch, n_heads, seq_len, head_dim)
        k = k.transpose(1, 2).repeat_interleave(n_rep, dim=1)  
        v = v.transpose(1, 2).repeat_interleave(n_rep, dim=1)

        # Allows each token to attend itself and all previous tokens.
        allowed = dist >= 0
        if not self.is_global:
            # Limit attention to the most recent tokens in the sliding_window.
            allowed = allowed & (dist < cfg.sliding_window_size)
        # Calculate relative position bias.
        bias = self.rel_bias(aq, pos, dist)
        # One sink logit per query and head: (batch, n_heads, seq_len, 1).
        sink = self.sink_proj(aq).transpose(1, 2)[..., None]
        o = attend(q, k, v, bias, allowed, sink)
        # Concatenate all heads: (batch, seq_len, n_heads * head_dim).
        o = o.transpose(1, 2).reshape(batch, seq_len, -1)

        # Gated output.
        o32 = o.float()
        gate = torch.sigmoid(self.gate_proj(aq).float())
        return self.out_proj((o32 * gate).type_as(o))
