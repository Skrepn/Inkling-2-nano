"""Decoder layer: attention and MoE whose inputs are mixes over blocks."""

import torch
import torch.nn as nn

from attention import Attention
from attnres import BlockAttentionResidual
from config import InklingConfig
from conv import ShortConvolution
from moe import SparseMoeBlock
from ops import RMSNorm
from loop import LoopMessageGate


class DecoderLayer(nn.Module):
    """Sliding or global decoder layer with block attention residuals."""

    def __init__(self, config: InklingConfig, layer_idx: int) -> None:
        super().__init__()
        hidden = config.hidden_size
        eps = config.rms_norm_eps
        kernel = config.conv_kernel_size
        self.is_global = config.is_global(layer_idx)
        # The first layer of every AttnRes block starts a new running sum.
        self.is_block_start = (
            layer_idx % config.n_layers_per_attn_res_block == 0
        )
        # Layer 0 has nothing to mix; global layers mix q, k, and v.
        self.attention_input = None
        if layer_idx > 0:
            n_queries = 3 if self.is_global else 1
            self.attention_input = BlockAttentionResidual(config, n_queries)
        # One pre-norm per attention input: 3 for global, 1 for sliding.
        if self.is_global:
            self.q_input_layernorm = RMSNorm(hidden, eps)
            self.k_input_layernorm = RMSNorm(hidden, eps)
            self.v_input_layernorm = RMSNorm(hidden, eps)
        else:
            self.input_layernorm = RMSNorm(hidden, eps)
        self.self_attn = Attention(config, self.is_global)
        # Apply short convolution after attention.
        self.post_attention_convolution = ShortConvolution(hidden, kernel)
        self.mlp_input = BlockAttentionResidual(config)
        self.post_attention_layernorm = RMSNorm(hidden, eps)
        self.mlp = SparseMoeBlock(config)
        # Apply short convolution after MLP.
        self.post_mlp_convolution = ShortConvolution(hidden, kernel)
        # Loop layers gate the message of the previous pass into their
        # Q, K, V and MLP inputs.
        start = config.loop_layer_index_start
        end = config.loop_layer_index_end
        if start <= layer_idx < end:
            self.q_message_gate = LoopMessageGate(config)
            self.k_message_gate = LoopMessageGate(config)
            self.v_message_gate = LoopMessageGate(config)
            self.mlp_message_gate = LoopMessageGate(config)

    def forward(
        self,
        h: torch.Tensor,
        sources: list[torch.Tensor],
        messages: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Runs attention and MoE blocks with AttnRes.
        
        Args:
            h: Current hidden states of shape (batch, n_tokens, hidden_size).
            sources: Hidden states saved from completed AttnRes blocks.
            messages: The Q, K, V and MLP messages of the previous loop pass,
                each (batch, n_tokens, hidden_size).
        
        Returns:
            A tuple containing the updated hidden states and the updated
            list of completed block representations.
        """
        if self.attention_input is None:
            # Layer 0: no blocks to mix yet, so h itself input of Q, K, V.
            x = (h, h, h)
        elif self.is_global:
            # Global layer: its own mix for each of Q, K, V (3 queries).
            x = self.attention_input(sources, h)
        else:
            # Sliding layer: one mix shared by Q, K, V
            x = self.attention_input(sources, h) * 3

        if messages is not None:
            # Gate the messages into Q, K, V before the norms.
            x = (
                self.q_message_gate(x[0], messages[0]),
                self.k_message_gate(x[1], messages[1]),
                self.v_message_gate(x[2], messages[2]),
            )

        if self.is_global:
            a = self.self_attn(
                self.q_input_layernorm(x[0]),
                self.k_input_layernorm(x[1]),
                self.v_input_layernorm(x[2]),
            )
        elif messages is None:
            x = self.input_layernorm(x[0])
            a = self.self_attn(x, x, x)
        else:
            norm = self.input_layernorm
            a = self.self_attn(norm(x[0]), norm(x[1]), norm(x[2]))

        # The residual stream stays in fp32, so the conv also runs in fp32.
        a = self.post_attention_convolution(a.float())
        if self.is_block_start:
            # Save the previous block representaion.
            sources = sources + [h]
            # Start new block with the attention output.
            h = a
        else:
            # Add attention output to the current block.
            h = h + a
        # mlp_input returns 1-element tuple; [0] takes the tensor out.
        # (batch, n_tokens, hidden_size).
        m = self.mlp_input(sources, h)[0]
        if messages is not None:
            # Gate the MLP message.
            m = self.mlp_message_gate(m, messages[3])
        mlp_out = self.mlp(self.post_attention_layernorm(m))
        h = h + self.post_mlp_convolution(mlp_out.float())
        return h, sources

