"""Config of out small Inkling 2 Mine. Field name are the same as in the HF
config."""

import dataclasses


@dataclasses.dataclass
class InklingConfig:
    """Hyperparameters of the scaled-down Inkling 2 Mini model.

    Attributes:
        vocab_size: Number of tokens in the tokenizer vocabulary.
        hidden_size: Width of the residual stream (d_model).
        num_hidden_layers: Number of transformer layers with unique weights.
        n_layers_per_attn_res_block: Layers grouped into one AttnRes block.
        num_attention_heads: Number of query heads.
        num_key_value_heads: Number of key/value heads (GQA).
        head_dim: Size of one attention head.
        sliding_window_size: How many tokens a local layer sees, itself included.
        rel_extent: Distances 0 .. rel_extent - 1 get a relative position bias.
        d_rel: Size of one relative position embedding.
        qk_l2_clip_threshold: Max L2 norm of query and key vectors.
        rel_l2_clip_threshold: Max L2 norm of relative embeddings.
        log_scaling_n_floor: Length below which attention is not rescaled.
        log_scaling_alpha: Strength of the log-length attention scaling.
        conv_kernel_size: Width of the short causal convolution.
        n_routed_experts: Total number of MoE experts.
        num_experts_per_tok: Experts the router picks for each token.
        moe_intermediate_size: Hidden size inside one expert.
        route_scale: Multiplier applied to the router weights.
        mlp_gate_softcap: Softcap value for the MLP gate projection.
        mlp_up_softcap: Softcap value for the MLP up projection.
        final_logit_softcapping: Softcap value for the output logits.
        rms_norm_eps: Small constant that keeps RMSNorm stable.
        loop_layer_index_start: First layer of the loop (inclusive).
        loop_layer_index_end: End of the loop (exclusive).
        loop_num_passes: How many times the loop layers are run.
        loop_gate_rank: Rank of the low-rank gate between loop passes.
    """
    vocab_size: int = 8192
    hidden_size: int = 384
    num_hidden_layers: int = 12
    n_layers_per_attn_res_block: int = 3
    num_attention_heads: int = 6
    num_key_value_heads: int = 2
    head_dim: int = 64
    sliding_window_size: int = 256
    rel_extent: int = 256
    d_rel: int = 16
    qk_l2_clip_threshold: float = 16.0
    rel_l2_clip_threshold: float = 8.0
    log_scaling_n_floor: int = 2048
    log_scaling_alpha: float = 0.1
    conv_kernel_size: int = 4
    # Mixture of experts.
    n_routed_experts: int = 32
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 192
    route_scale: float = 8.0
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    # Output.
    final_logit_softcapping: float = 30.0
    rms_norm_eps: float = 1e-6
    # The loop: layers [start, end) run loop_num_passes times
    loop_layer_index_start: int = 3
    loop_layer_index_end: int = 9
    loop_num_passes: int = 3
    loop_gate_rank: int = 16

    def __post_init__(self) -> None:
        """Checks that the hyperparameters are consistent.

        Called automatically by the dataclass right after __init__.
        """
        S = self.n_layers_per_attn_res_block
        assert self.num_attention_heads % self.num_key_value_heads == 0
        start, end = self.loop_layer_index_start, self.loop_layer_index_end
        # At least one layer before the loop, and the loop is not empty.
        assert 0 < start < end <= self.num_hidden_layers
        # The loop must start and end on an AttnRes block boundary.
        assert start % S == 0 and end % S == 0

    def is_global(self, layer_idx: int) -> bool:
        """Tells whether a layer uses full (global) attention.

        The last layer of every AttnRes block is global, the rest use
        sliding window attention. With S = 3 the global layers are
        2, 5, 8 and 11.
        """
        return (layer_idx + 1) % self.n_layers_per_attn_res_block == 0


def tiny() -> InklingConfig:
    """Returns the small config used by the tests (sizes from SPEC section 1)."""
    # Fields not listed here keep the mini defaults.
    return InklingConfig(
        vocab_size=512,
        hidden_size=64,
        num_hidden_layers=8,
        n_layers_per_attn_res_block=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window_size=16,
        rel_extent=16,
        d_rel=4,
        qk_l2_clip_threshold=8.0,
        rel_l2_clip_threshold=4.0,
        log_scaling_n_floor=32,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        route_scale=2.0,
        loop_layer_index_start=2,
        loop_layer_index_end=6,
        loop_gate_rank=8,
    )


def scaled(hidden_size: int) -> InklingConfig:
    """Returns the mini config at another width; scaled(384) is mini."""
    assert hidden_size % 64 == 0
    n_heads = hidden_size // 64
    return InklingConfig(
        hidden_size=hidden_size,
        num_attention_heads=n_heads,
        num_key_value_heads=max(1, n_heads // 3),
        moe_intermediate_size=hidden_size // 2,
    )