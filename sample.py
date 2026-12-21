"""Generates stories from a trained checkpoint with temperature / top-k."""

import argparse
import json

import torch
import torch.nn as nn
from tokenizers import Tokenizer

from train import DATA_DIR, RUNS_DIR, build_model


def parse_args() -> argparse.Namespace:
    """Reads the sampling settings from the command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="folder inside runs/")
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--num_samples", type=int, default=3)
    parser.add_argument("--max_new_tokens", type=int, default=300)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=50,
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


@torch.no_grad()
def generate(
    model: nn.Module,
    ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    seq_len: int,
    eos_id: int,
    autocast: torch.autocast,
) -> torch.Tensor:
    """Generate tokens until all sequences reach the EOS token.
    
    Args:
        model: Trained model in evaluation mode.
        ids: Input token ids with shape (batch, n_tokens).
        max_new_tokens: Maximum number of tokens to generate.
        temperature: Controls randomness in token sampling.
        top_k: Number of most likely tokens allowed for sampling.
        seq_len: Context length used in training.
        eos_id: Token id that marks the end of a sequence.
        autocast: Autocast context used during training.

    Returns:
        The prompt and the new tokens, (batch, n_tokens + new tokens).
    """
    # Track which sequences have generated the EOS token.
    done = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
    for _ in range(max_new_tokens):
        # Use only the last seq_len tokens as a model input.
        # KV cache is not used, so the model processes the full context again.
        with autocast:
            logits, _ = model(ids[:, -seq_len:])
        logits = logits[:, -1, :] / temperature
        # Find the threshold for the top-k most likely tokens.
        kth = torch.topk(
            logits, min(top_k, logits.shape[-1])
        ).values[:, -1:]
        logits[logits < kth] = -float("inf")
        probs = torch.softmax(logits, dim=-1)
        # Sample one next token for each sequence.
        next_id = torch.multinomial(probs, num_samples=1)
        ids = torch.cat([ids, next_id], dim=1)
        # Mark sequences that have generated the EOS token.
        done |= next_id[:, 0] == eos_id
        # Stop when every sequence has reached EOS.
        if done.all():
            break

    return ids


def main() -> None:
    """Loads runs/name/ckpt.pt and prints a few stories."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast = torch.autocast(
        device.type, dtype=torch.float16, enabled=device.type == "cuda"
    )
    torch.manual_seed(args.seed)
    # Load dataset metadata and the EOS token id.
    meta = json.loads((DATA_DIR / "meta.json").read_text())
    eos_id = meta["eos_id"]
    # Load the tokenizer.
    tokenizer = Tokenizer.from_file(str(DATA_DIR / "tokenizer.json"))
    # Load the checkpoint into CPU memory.
    ckpt = torch.load(RUNS_DIR / args.name / "ckpt.pt", map_location="cpu")
    train_args = argparse.Namespace(**ckpt["args"])
    # Create the model with saved configuration.
    model = build_model(train_args, meta["vocab_size"])
    # Load the trained model weights.
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    print(f"{train_args.model}, step {ckpt['step']}, {device}")

    # Encode the prompt and add EOS at the beginning.
    prompt = [eos_id] + tokenizer.encode(args.prompt).ids

    # Create a batch with multiple copies of the prompt.
    ids = torch.tensor([prompt] * args.num_samples, device=device)
    ids = generate(
        model,
        ids,
        args.max_new_tokens,
        args.temperature,
        args.top_k,
        train_args.seq_len,
        eos_id,
        autocast,
    )

    # Decode and print each generated story.
    for row in ids.tolist():
        # Remove the initial EOS token.
        story = row[1:]
        # Remove EOS and all tokens after it.
        if eos_id in story:
            story = story[:story.index(eos_id)]
        print("-" * 80)
        print(tokenizer.decode(story))


if __name__ == "__main__":
    main()