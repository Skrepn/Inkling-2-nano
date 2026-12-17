"""Dense Llama-style baseline: RMSNorm, RoPE, GQA and SwiGLU."""

import dataclasses
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ops import RMSNorm


@dataclasses.dataclass
class DenseConfig:
    """Hyperparameters of the dense baseline (63.5M parameters).

    Attributes:
        vocab_size: Number of tokens in the tokenizer vocabulary.
        hidden_size: Width of the residual stream (d_model).
        num_hidden_layers: Number of transformer layers.
        num_attention_heads: Number of query heads.
        num_key_value_heads: Number of key/value heads (GQA).
        intermediate_size: Hidden size of the SwiGLU MLP.
        rope_theta: Base of the RoPE wavelengths.
        rms_norm_eps: Small constant that keeps RMSNorm stable.
    """
    vocab_size: int = 8192
    hidden_size: int = 384
    num_hidden_layers: int = 24
    num_attention_heads: int = 6
    num_key_value_heads: int = 2
    intermediate_size: int = 1728
    rope_theta: float = 10_000.0
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        """Checks that the heads fit the hidden size."""
        assert self.hidden_size % self.num_attention_heads == 0
        assert self.num_attention_heads % self.num_key_value_heads == 0


def rope_angles(
    n_tokens: int,
    head_dim: int,
    theta: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes the RoPE rotation angle of every position and channel pair.

    Returns:
        Cosines and sines of the angles, each (n_tokens, head_dim / 2).
    """
    exponent = torch.arange(0, head_dim, 2, device=device).float() / head_dim
    freqs = theta ** -exponent
    pos = torch.arange(n_tokens, device=device).float()
    angles = pos[:, None] * freqs[None, :]
    return angles.cos(), angles.sin()


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Rotates every channel pair of x by the angle of its position.

    Args:
        x: Queries or keys, (batch, n_heads, n_tokens, head_dim).
        cos: Cosines of the angles, (n_tokens, head_dim / 2).
        sin: Sines of the angles, same shape as cos.

    Returns:
        Rotated x, same shape and dtype.
    """
    # Channel i forms a pair with channel i + head_dim / 2.
    a, b = x.float().chunk(2, dim=-1)
    out = torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)
    return out.type_as(x)


class DenseAttention(nn.Module):
    """Causal grouped-query attention with RoPE."""

    def __init__(self, config: DenseConfig) -> None:
        super().__init__()
        self.hidden = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = self.hidden // self.n_heads
        kv_dim = self.n_kv_heads * self.head_dim
        self.q_proj = nn.Linear(self.hidden, self.hidden, bias=False)
        self.k_proj = nn.Linear(self.hidden, kv_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden, kv_dim, bias=False)
        self.out_proj = nn.Linear(self.hidden, self.hidden, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """Apply causal group-query attention.

        Args:
            x: Normalized input, (batch, n_tokens, hidden_size).
            cos: RoPE cosine values, (n_tokens, head_dim / 2).
            sin: RoPE sine values, (n_tokens, head_dim / 2).

        Returns:
            Attention output, (batch, n_tokens, hidden_size).
        """
        batch, n_tokens, _ = x.shape
        q = self.q_proj(x).view(
            batch, n_tokens, self.n_heads, -1
        ).transpose(1, 2)
        k = self.k_proj(x).view(
            batch, n_tokens, self.n_kv_heads, -1
        ).transpose(1, 2)
        v = self.v_proj(x).view(
            batch, n_tokens, self.n_kv_heads, -1
        ).transpose(1, 2)
        # Apply rotary positional embeddings to queries and keys.
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        # Repeat each KV head to match the number of query heads.
        n_rep = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(n_rep, dim=1)
        v = v.repeat_interleave(n_rep, dim=1)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        o = o.transpose(1, 2).contiguous().view(
            batch, n_tokens, self.hidden
        )
        return self.out_proj(o)


class SwiGLU(nn.Module):
    """MLP with a SiLU gate: down(up(x) * silu(gate(x)))."""

    def __init__(self, config: DenseConfig) -> None:
        super().__init__()
        hidden = config.hidden_size
        inner = config.intermediate_size
        self.gate_proj = nn.Linear(hidden, inner, bias=False)
        self.up_proj = nn.Linear(hidden, inner, bias=False)
        self.down_proj = nn.Linear(inner, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies the MLP to every token."""
        return self.down_proj(self.up_proj(x) * F.silu(self.gate_proj(x)))


class DenseLayer(nn.Module):
    """Pre-norm decoder layer with plain residual connections."""

    def __init__(self, config: DenseConfig) -> None:
        super().__init__()
        hidden = config.hidden_size
        eps = config.rms_norm_eps
        self.input_layernorm = RMSNorm(hidden, eps)
        self.self_attn = DenseAttention(config)
        self.post_attention_layernorm = RMSNorm(hidden, eps)
        self.mlp = SwiGLU(config)

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """Adds the attention and the MLP outputs to the residual stream."""
        h = h + self.self_attn(self.input_layernorm(h), cos, sin)
        return h + self.mlp(self.post_attention_layernorm(h))


class DenseModel(nn.Module):
    """Dense decoder with the same interface as InklingModel."""

    def __init__(self, config: DenseConfig) -> None:
        super().__init__()
        self.config = config
        hidden = config.hidden_size
        self.embed_tokens = nn.Embedding(config.vocab_size, hidden)
        self.layers = nn.ModuleList(
            DenseLayer(config) for _ in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(hidden, config.rms_norm_eps)
        self.lm_head = nn.Linear(hidden, config.vocab_size, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        """Draws weights from normal(0, 0.02), smaller for layer outputs."""
        out_std = 0.02 / math.sqrt(2 * self.config.num_hidden_layers)
        for name, module in self.named_modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                is_output = name.endswith(("out_proj", "down_proj"))
                std = out_std if is_output else 0.02
                nn.init.normal_(module.weight, mean=0.0, std=std)

    def forward(
        self,
        ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Computes the next-token logits and, given targets, the loss.

        Args:
            ids: Token ids, (batch, n_tokens).
            targets: Next-token ids, (batch, n_tokens), or None.

        Returns:
            Logits in fp32, (batch, n_tokens, vocab_size), and the mean
            cross-entropy loss (None without targets).
        """
        cfg = self.config
        head_dim = cfg.hidden_size // cfg.num_attention_heads
        # All layers share the same angles.
        cos, sin = rope_angles(
            ids.shape[1], head_dim, cfg.rope_theta, ids.device
        )
        # (batch, n_tokens, hidden_size).
        h = self.embed_tokens(ids)
        for layer in self.layers:
            h = layer(h, cos, sin)
        logits = self.lm_head(self.norm(h)).float()
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.flatten(0, 1), targets.flatten()
            )
        return logits, loss
