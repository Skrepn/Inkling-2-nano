"""Mixture of experts: a sigmoid top-k router and softcapped SwiGLU experts."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import InklingConfig
from ops import softcap


def softcapped_swiglu(
    gate: torch.Tensor,
    up: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    """SwiGLU with softcaps on the linear gate factor and on up, in fp32."""
    gate32, up32 = gate.float(), up.float()
    # SiLU with a capped linear part: softcap(g) * sigmoid(g).
    gate_part = softcap(gate32, gate_cap) * torch.sigmoid(gate32)
    # Multiply by the capped up branch.
    h = gate_part * softcap(up32, up_cap)
    return h.type_as(gate)


def count_tokens(experts: torch.Tensor, n_experts: int) -> torch.Tensor:
    """Counts the tokens of every expert."""
    ids = experts.flatten()
    counts = torch.zeros(n_experts, dtype=torch.long, device=ids.device)
    return counts.index_add_(0, ids, torch.ones_like(ids))


class TopKRouter(nn.Module):
    """Sigmoid router: picks top-k experts of every token."""

    def __init__(self, config: InklingConfig) -> None:
        super().__init__()
        n_experts = config.n_routed_experts
        self.config = config
        self.weight = nn.Parameter(
            torch.randn(n_experts, config.hidden_size) * 0.02
        )
        self.register_buffer("bias", torch.zeros(n_experts))
        # Track expert loads separately per loop pass.
        self.register_buffer(
            "load",
            torch.zeros(config.loop_num_passes, n_experts, dtype=torch.long),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the weights and id of the picked experts."""
        cfg = self.config
        # Disable outer autocast to compute routing logits in fp32.
        with torch.autocast(x.device.type, enabled=False):
            # Apply a linaer projection to get one score for each expert.
            # (n_tokens, n_experts)
            logits = F.linear(x.float(), self.weight.float())

        # Convert logits into scores between 0 to 1.
        # Higher scores mean that an expert is better for token.
        scores = torch.sigmoid(logits)
        # The bias can help adjust how often different experts are selected.
        # Extract indices: (n_tokens, top_k)
        experts = (scores + self.bias).topk(
            cfg.num_experts_per_tok, dim=-1
        ).indices
        # Get the original sigmoid scores.
        picked = scores.gather(-1, experts)  # (n_tokens, top_k)
        # Normalize the selected scores.
        weight = (
            picked 
            / (picked.sum(dim=-1, keepdim=True) + 1e-20) 
            * cfg.route_scale
        )
        # Tokens of every expert in this call, InklingModel adds them up.
        self.counts = count_tokens(experts, cfg.n_routed_experts)

        return weight, experts


class Experts(nn.Module):
    """All experts of one layer; every token runs through its top-k only."""

    def __init__(self, config: InklingConfig) -> None:
        super().__init__()
        n_experts = config.n_routed_experts  # Total experts in MoE.
        hidden = config.hidden_size
        inner = config.moe_intermediate_size
        self.config = config
        # Store separate gate and up projection weights for every expert.
        # Both projections are packed into one matrix 
        # to reduce number of operations.
        self.gate_up_proj = nn.Parameter(
            torch.randn(n_experts, 2 * inner, hidden) * 0.02
        )
        # Store separate down projection weights for every expert.
        self.down_proj = nn.Parameter(
            torch.randn(n_experts, hidden, inner) * 0.02
        )

    def forward(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        experts: torch.Tensor,
    ) -> torch.Tensor:
        """Sends every token to its experts and combine their outputs.
        
        Args:
            x: Tokens, (n_tokens, hidden_size).
            weights: Routing weights, (n_tokens, top_k).
            experts: Expert ids, (n_tokens, top_k).

        Returns:
            MoE output, (n_tokens, hidden_size),
        """
        cfg = self.config
        n_tokens, top_k = experts.shape
        # Position grouped by expert id.
        # flat: [2, 0, 1, 0, 2, 0] -> order: [1, 3, 5, 2, 0, 4].
        # (n_tokens * top_k, ).
        order = torch.argsort(experts.flatten(), stable=True)
        # Count how many tokens each experts received.
        sizes = count_tokens(experts, cfg.n_routed_experts).tolist()
        # Group tokens of the same expert together.
        # (n_tokens * top_k, hidden_size) by expert.
        rows = x[order // top_k]
        gate_up = torch.cat(
            [
                F.linear(chunk, weight)
                for chunk, weight in zip(
                    rows.split(sizes), self.gate_up_proj.unbind(0)
                )
            ]
        )
        gate, up = gate_up.chunk(2, dim=-1)
        h = softcapped_swiglu(
            gate, up, cfg.mlp_gate_softcap, cfg.mlp_up_softcap
        )
        out = torch.cat(
            [
                F.linear(chunk, weight)
                for chunk, weight in zip(
                    h.split(sizes), self.down_proj.unbind(0)
                )
            ]
        )
        y = torch.empty_like(out)
        # Move expert outputs back to their original routing positions.
        y[order] = out
        y32 = y.view(n_tokens, top_k, -1).float() * weights[..., None]
        # (n_tokens, top_k, hidden_size) -> (n_tokens, hidden_size).
        return y32.sum(dim=1).type_as(x)


class SparseMoeBlock(nn.Module):
    """Router plus experts; no shared experts."""

    def __init__(self, config: InklingConfig) -> None:
        super().__init__()
        self.router = TopKRouter(config)
        self.experts = Experts(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies the MoE to every token.
        
        Args:
            x: Tensor, (batch, n_tokens, hidden_size).

        Returns:
            Output, (batch, n_tokens, hidden_size)
        """
        # (batch * n_tokens, hidden_size)
        x_flat = x.flatten(0, 1)
        weights, experts = self.router(x_flat)
        return self.experts(x_flat, weights, experts).view_as(x)




    


