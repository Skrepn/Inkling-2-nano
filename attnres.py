"""Block attention residual."""

import math

import torch
import torch.nn as nn

from config import InklingConfig
from ops import rms_norm


def mix(
    sources: list[torch.Tensor],
    partial: torch.Tensor,
    query: torch.Tensor,
) -> torch.Tensor:
    """Mixes source representations using query-dependent softmax weights.
    
    Each query learns how much information to take from each completed
    block and the current partial block.

    Args:
        sources: Completed block outputs, each with shape
            (batch, n_tokens, hidden_size).
        partial: Running output of the current block, with shape
            (batch, n_tokens, hidden_size).
        query: Learned query vectors, with shape
            (n_queries, hidden_size).
        
    Returns:
        Mixed representations with shape
        (batch, n_tokens, n_queries, hidden_size).
    """
    # Disable outer autocast to keep normalization and attention scores in fp32
    with torch.autocast(partial.device.type, enabled=False):
        # Stack all completed blocks and current partial block.
        # (batch, n_tokens, n_sources, hidden_size).
        values = rms_norm(torch.stack(sources + [partial], dim=-2).float())
        # Compare each learned query with every source.
        # (batch, n_tokens, n_queries, n_sources).
        scores = (
            query.float() @ values.transpose(-2, -1) 
            / math.sqrt(partial.shape[-1])
        )
        weights = scores.softmax(dim=-1)
        # Compute a weighted sum of the source representations.
        # (batch, n_tokens, n_queries, hidden_size).
        out = weights @ values

    return out.type_as(partial)


class BlockAttentionResidual(nn.Module):
    """Input of a sublayer, a learned mix of the blocks so far and the partial."""

    def __init__(self, config: InklingConfig, n_queries: int = 1) -> None:
        super().__init__()
        self.query = nn.Parameter(
            torch.zeros(n_queries, config.hidden_size)
        )

    def forward(
        self,
        sources: list[torch.Tensor],
        partial: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Returns one mix per query, each (batch, n_tokens, hidden_size)."""
        return mix(sources, partial, self.query).unbind(dim=-2)