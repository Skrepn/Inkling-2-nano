"""Counts the model parameters.

Run from the repo root: python -m tools.param_count
"""

import torch.nn as nn

from config import InklingConfig, tiny
from model import InklingModel

# The official Inkling-2-mini sizes.
OFFICIAL = InklingConfig(
    vocab_size=201024,
    hidden_size=2304,
    num_hidden_layers=24,
    n_layers_per_attn_res_block=6,
    num_attention_heads=24,
    num_key_value_heads=8,
    head_dim=128,
    sliding_window_size=1024,
    rel_extent=1024,
    n_routed_experts=128,
    moe_intermediate_size=1152,
    loop_layer_index_start=6,
    loop_layer_index_end=18,
    loop_gate_rank=64,
)


def gate_params(config: InklingConfig) -> int:
    """Parameters of the 4 message gates (Q, K, V, MLP) of one loop layer."""
    D = config.hidden_size
    r = config.loop_gate_rank
    return 4 * (2 * D * r + 2 * r * D)


def layer_params(config: InklingConfig, layer_idx: int) -> int:
    """Parameters of one decoder layer."""
    D = config.hidden_size
    H = config.num_attention_heads
    G = config.num_key_value_heads
    d = config.head_dim
    R = config.d_rel
    K = config.conv_kernel_size
    E = config.n_routed_experts
    inner = config.moe_intermediate_size
    is_global = config.is_global(layer_idx)
    # Global layers have separate Q, K, V inputs.
    n_inputs = 3 if is_global else 1
    mixes = n_inputs * D if layer_idx > 0 else 0
    # Each input stream has its own RMSNorm scale vector of size D.
    norms = n_inputs * D
    # Q, K, V and the Q clip scale.
    proj = D * H * d + 2 * D * G * d + H * d
    if is_global:
        # Each dunamic convolution has static taps and weighte projection.
        # 2 for K and V.
        convs = 2 * (K * G * d + D * G * K)
        extent = config.rel_extent
    else:
        # Local layer use two static convolution filters without
        # weight projections.
        convs = 2 * K * G * d
        extent = config.sliding_window_size
    # Count relative position bias, projection, clip scale, profiles.
    rel = D * H * R + H * R + R * extent
    # Count attention sink, output gate, output projection.
    out = D * H + 2 * D * H * d
    # Count router weights and the gate, up, 
    # and down projection for all experts.
    moe = E * D + 3 * E * inner * D
    # Count two post-processing convolutions, the mlp_input query
    # and the post_attention_layernorm scale vector.
    rest = 2 * D * K + 2 * D
    # Loop layers also have the message gates.
    start = config.loop_layer_index_start
    end = config.loop_layer_index_end
    gates = gate_params(config) if start <= layer_idx < end else 0
    return mixes + norms + proj + convs + rel + out + moe + rest + gates


def loop_params(config: InklingConfig) -> int:
    """Counts parameters associated with the repeated loop layers."""
    D = config.hidden_size
    # Number of layers that are repeated in the loop.
    n_loop = config.loop_layer_index_end - config.loop_layer_index_start
    # 4 message queries and 4 message gates per loop layer.
    return n_loop * (4 * D + gate_params(config))


def total_params(config: InklingConfig) -> int:
    """All parameters: embedding, layer, final mix and norm, head, loop."""
    D = config.hidden_size
    V = config.vocab_size
    n_loop = config.loop_layer_index_end - config.loop_layer_index_start
    layers = sum(
        layer_params(config, i)
        for i in range(config.num_hidden_layers)
    )
    # 2 * V * D: input embedding plus output head.
    # 3 * D: embedding norm, final mix query and final norm.
    # n_loop * 4 * D: message queries (the gates are inside the layers).
    return 2 * V * D + 3 * D + layers + n_loop * 4 * D


def numel(module: nn.Module) -> int:
    """Number of parameters in a module (buffers are not counted)."""
    return sum(p.numel() for p in module.parameters())


def check(config: InklingConfig) -> None:
    """Verifies that real parameter counts match the analityc formulas."""
    model = InklingModel(config)
    for i, layer in enumerate(model.layers):
        # Expected number of parameters for layer number i.
        expected = layer_params(config, i)
        assert numel(layer) == expected, (
            f"layer {i}: {numel(layer)} != {expected}")
    # The model now has all loop modules, so the totals must match.
    expected = total_params(config)
    assert numel(model) == expected, f"model: {numel(model)} != {expected}"


def main() -> None:
    """Prints parameters counts and check them for the mini and tiny configs."""
    configs = {"official": OFFICIAL, "mini": InklingConfig(), "tiny": tiny()}
    for name, config in configs.items():
        if name != "official":
            check(config)
        total, loop = total_params(config), loop_params(config)
        print(f"{name:>8}: {total / 1e6:12,.3f}M total, {loop / 1e6:8,.3f}M loop")


if __name__ == "__main__":
    main()
