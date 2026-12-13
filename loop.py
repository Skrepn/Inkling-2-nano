"""The loop: message gate and message mix over the previous pass."""

import torch
import torch.nn as nn

from attnres import mix
from config import InklingConfig
from ops import rms_norm


class LoopMessageGate(nn.Module):
    """Gated a message from the previous loop pass into the input."""

    def __init__(self, config: InklingConfig) -> None:
        super().__init__()
        hidden = config.hidden_size
        rank = config.loop_gate_rank
        self.eps = config.rms_norm_eps
        self.down_proj = nn.Linear(2 * hidden, rank, bias=False)
        self.forget_gate_proj = nn.Linear(rank, hidden, bias=False)
        self.message_gate_proj = nn.Linear(rank, hidden, bias=False)

    def forward(self, x: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        """Mixes the message into the input through two learned gates.
        
        Args:
            x: Current input, (batch, n_tokens, hidden_size).
            message: Information from previous loop pass, same shape as x.

        Returns:
            Gated input with the same shape and dtype as x.
        """
        x32, m32 = x.float(), message.float()
        # Normalize before the gates: they see derections, not sizes.
        # Then concatenate: (batch, n_tokens, 2 * hidden_size).
        z = torch.cat(
            [rms_norm(x32, self.eps), rms_norm(m32, self.eps)], dim=-1
        )
        # Compress to the lower rank: (batch, n_tokens, rank).
        z = self.down_proj(z)
        # Disable outer autocast so the gate run in fp32.
        with torch.autocast(x.device.type, enabled=False):
            z32 = z.float()
            # Learn how much of the current input should be forgotten.
            forget = torch.tanh(self.forget_gate_proj(z32))
            # Learn how much information from the message should be added.
            gain = torch.tanh(self.message_gate_proj(z32))
            # Combine the current input with the previous message.
            # (batch, n_tokens, hidden_size).
            out = (1 - forget) * x32 + gain * m32
        return out.type_as(x)


class LoopMessageAttentionResidual(nn.Module):
    """Reads 4 message (Q, K, V, mlp) per loop layer from the previous pass."""

    def __init__(self, config: InklingConfig) -> None:
        super().__init__()
        # Count the layers that belong of loop.
        n_loop = config.loop_layer_index_end - config.loop_layer_index_start
        # Create four learned queries for each loop layer: Q, K, V and MLP.
        self.query = nn.Parameter(
            torch.zeros(n_loop, 4, config.hidden_size)
        )

    def forward(
        self,
        sources: list[torch.Tensor],
        partial: torch.Tensor,
        loop_layer_idx: int,
    ) -> tuple[torch.Tensor, ...]:
        """Mixes the previous into the message of one loop layer.
        
        Args:
            sources: Completed blocks inside the previous pass,
                (batch, n_tokens, hidden_size).
            partial: Running sum of the last block of the previous pass,
                (batch, n_tokens, hidden_size).
            loop_layer_idx: Index of the layer inside the loop, 0 for 
                the first loop layer.
            
        Returns:
            The Q, K, V and MLP messages, (batch, n_tokens, hidden_size).
        """
        # Combine information from previous blocks using four learned queries.
        messages = mix(
            sources, partial, self.query[loop_layer_idx]
        )

        # Split the result into 4 separate messages: Q, K, V, and MLP.
        return messages.unbind(-2)