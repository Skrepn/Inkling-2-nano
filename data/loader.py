"""Random training windows from a uint16 token file."""

from pathlib import Path

import numpy as np
import torch


def load_tokens(path: Path) -> np.memmap:
    """Opens token file read-only, without loading it into memory."""
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_batch(
    tokens: np.ndarray,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Samples random windows of seq_len + 1 tokens and splits them into x, y.
    
    Args:
        tokens: All tokens ids of one split, (n_tokens, ).
        batch_size: Number of windows.
        seq_len: Tokens per window.
        device: Where to put the batch.
        generator: Optional seeded generator, 
            the same seed gives the same windows (useful for a fixed eval set).
    
    Returns:
        Input ids x and next-token targets y, each (batch_size, n_tokens).
    """
    starts = torch.randint(
        len(tokens) - seq_len, (batch_size, ), generator=generator
    )
    windows = np.stack([tokens[s : s + seq_len + 1]
                        for s in starts.tolist()])
    # Convert uint16 into int64: nn.Embedding 
    # and cross_entropy need long type token id.
    # (batch, seq_len + 1)
    batch = torch.from_numpy(windows.astype(np.int64))
    # Move the batch to GPU using pinned memory for faster data transfer.
    if device.type == "cuda":
        batch = batch.pin_memory().to(device, non_blocking=True)

    return batch[:, :-1], batch[:, 1:]



