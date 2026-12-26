"""The full Inkling 2 decoder model."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from attnres import BlockAttentionResidual
from config import InklingConfig
from layers import DecoderLayer
from loop import LoopMessageAttentionResidual, LoopMessageGate
from ops import RMSNorm, softcap


class InklingModel(nn.Module):
    """Inkling 2 mini decoder: prelude, P passes of the loop layers."""

    def __init__(self, config: InklingConfig) -> None:
        super().__init__()
        self.config = config
        hidden = config.hidden_size
        eps = config.rms_norm_eps
        self.embed_tokens = nn.Embedding(config.vocab_size, hidden)
        self.embed_norm = RMSNorm(hidden, eps)
        self.layers = nn.ModuleList(
            DecoderLayer(config, i)
            for i in range(config.num_hidden_layers)
        )
        self.message_input = LoopMessageAttentionResidual(config)
        self.final_input = BlockAttentionResidual(config)
        self.norm = RMSNorm(hidden, eps)
        self.lm_head = nn.Linear(hidden, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        # True: the backward pass recompute the activations of every layer.
        # instead of storing them. Less memory, but slower.
        self.recompute = False

    def _init_weights(self, module: nn.Module) -> None:
        """Initialize module weight.
        
        Linear and embedding wegiths are initialized from a normal
        distribution with mean = 0.0 and std = 0.02.
        Forget and message gate projection weights are initialized to zero.
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, LoopMessageGate):
            nn.init.zeros_(module.forget_gate_proj.weight)
            nn.init.zeros_(module.message_gate_proj.weight)


    def forward(
        self,
        ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        num_passes: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Computes the next-token logits and given targets, the loss.
        
        Args:
            ids: Token ids, (batch, n_tokens).
            targets: Next-token ids, (batch, n_tokens), or None.
            num_passes: Passes through the loop layers.
        
        Returns:
            Logits in fp32, (batch, n_tokens, vocab_size), and mean
            cross-entropy loss (None without targets).
        """
        cfg = self.config
        if num_passes is None:
            num_passes = cfg.loop_num_passes
        assert num_passes >= 1
        start = cfg.loop_layer_index_start
        end = cfg.loop_layer_index_end
        # The residual stream and the blocks stay in fp32.
        # (batch, n_tokens, hidden_size).
        h = self.embed_norm(self.embed_tokens(ids))
        # Completed blocks; layer 0 adds the embedding.
        sources = []
        # Run all layers before the loop only once.
        for layer in self.layers[:start]:
            h, sources = self._run_layer(layer, h, sources)

        # Save the output of the prelude.
        h_pre, sources_pre = h, sources

        # Run the loop layers for the first time.
        for layer in self.layers[start:end]:
            h, sources = self._run_layer(layer, h, sources)

        for pass_idx in range(1, num_passes):
            # Get completed blocks from the previous loop pass.
            blocks = sources[len(sources_pre) + 1 :]
            # Save the final state from the previous pass.
            partial = h
            # Every pass restart from the prelude output.
            h, sources = h_pre, sources_pre
            # Run the same loop layers again.
            for j, layer in enumerate(self.layers[start:end]):
                # Build Q, K, V, MLP messages for this loop layer.
                messages = self.message_input(blocks, partial, j)
                h, sources = self._run_layer(
                    layer, h, sources, messages, pass_idx
                )
        
        for layer in self.layers[end:]:
            h, sources = self._run_layer(layer, h, sources)

        x = self.norm(self.final_input(sources, h)[0])
        logits = softcap(
            self.lm_head(x).float(), 
            self.config.final_logit_softcapping,
        )
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.flatten(0, 1), targets.flatten()
            )
        return logits, loss


    def _run_layer(
        self,
        layer: DecoderLayer,
        h: torch.Tensor,
        sources: list[torch.Tensor],
        messages: tuple[torch.Tensor, ...] | None = None,
        pass_idx: int = 0,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Runs one layer and counts its expert load of this loop pass."""
        if self.recompute:
            # Stores only the inputs, the backward pass reruns the layer.
            h, sources = checkpoint(
                layer, h, sources, messages,
                use_reentrant=False, preserve_rng_state=False,
            )
        else:
            h, sources = layer(h, sources, messages)
        # Counted outside the layer: a rerun does not count twice.
        router = layer.mlp.router
        router.load[pass_idx] += router.counts
        return h, sources
