"""Trains the dense baseline or Inkling on TinyStories data."""

import argparse
import csv
import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from config import scaled, tiny
from data.loader import get_batch, load_tokens
from dense import DenseConfig, DenseModel
from model import InklingModel
from moe import TopKRouter

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "tinystories"
RUNS_DIR = ROOT / "runs"


# 2-D parameters that are not matrices.
NO_DECAY = (
    "scale", "query", "static_weight", "conv.weight", "convolution.weight"
)


def parse_args() -> argparse.Namespace:
    """Reads the training settings from the command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="folder inside runs/")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--compile",
        action="store_true",
        help="compile the model with torch.compile"
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="recompute activations in backward pass"
    )
    # Model.
    parser.add_argument(
        "--model",
        default="inkling",
        choices=["inkling", "tiny", "dense"],
    )
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--num_passes", type=int, default=3)
    # Data: one step sees batch_size * grad_accum * seq_len = 32k tokens.
    parser.add_argument("--tokens", type=int, default=10_000_000)
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument(
        "--overfit",
        action="store_true",
        help="train on one batch, the loss must go to 0",
    )
    # Optimizer.
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup_steps", type=int, default=50)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--router_gamma", type=float, default=1e-3)
    # Logging and evaluation.
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--eval_every", type=int, default=150)
    parser.add_argument("--eval_tokens", type=int, default=2**19)
    parser.add_argument("--final_eval_tokens", type=int, default=2**21)
    return parser.parse_args()


def build_model(args: argparse.Namespace, vocab_size: int) -> nn.Module:
    """Creates the model chosen by --model, --width and --num_passes."""
    if args.model == "dense":
        return DenseModel(DenseConfig(vocab_size=vocab_size))
    config = tiny() if args.model == "tiny" else scaled(args.width)
    config = dataclasses.replace(
        config, vocab_size=vocab_size, loop_num_passes=args.num_passes
    )
    return InklingModel(config)


def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Splits the parameters: only real matrices get weight decay."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        is_matrix = param.dim() >= 2 and not name.endswith(NO_DECAY)
        if is_matrix:
            decay.append(param)
        else:
            no_decay.append(param)

    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def lr_factor(step: int, max_steps: int, warmup_steps: int) -> float:
    """Returns the learning rate multiplier for the current training step."""
    # Linearly increase the learning rate during warmup.
    warmup = (step + 1) / warmup_steps
    # Linearly decrease the learning rate during the final 20% of training.
    cooldown = (max_steps - step) / (0.2 * max_steps)
    # The smallest wins: warmup at the start, cooldown at the end, 1 between.
    return min(1.0, warmup, cooldown)


@torch.no_grad()
def update_router_bias(model: nn.Module, gamma: float) -> None:
    """Updates the router bias to balance expert loads."""
    for module in model.modules():
        if isinstance(module, TopKRouter):
            # All loop passes share one bias per expert.
            load = module.load.sum(dim=0).float()
            # Decrease the bias of overloaded experts and increase
            # the bias of underloaded experts.
            module.bias += gamma * torch.sign(load.mean() - load)
            # Reset the load counters to collect statistics
            # for the next update.
            module.load.zero_()


@torch.no_grad()
def evaluate(
    model: nn.Module,
    tokens: np.ndarray,
    n_tokens: int,
    args: argparse.Namespace,
    device: torch.device,
    autocast: torch.autocast,
) -> float:
    """Returns the mean loss over about n_tokens validation tokens."""
    model.eval()
    # The same seed every time: every eval of every run sees the same windows.
    rng = torch.Generator().manual_seed(0)
    # Calculate how many batches are needed to cover the target
    # number of validation tokens.
    n_batches = math.ceil(n_tokens / (args.batch_size * args.seq_len))
    total = 0.0
    for _ in range(n_batches):
        x, y = get_batch(
            tokens, args.batch_size, args.seq_len, device, rng
        )
        with autocast:
            _, loss = model(x, y)
        total += loss.item()
    model.train()
    return total / n_batches


def log(path: Path, values: dict) -> None:
    """Prints the values and appends them to a JSONL file."""
    print("  ".join(
        f"{key} {value:.4g}" if isinstance(value, float) else f"{key} {value}"
        for key, value in values.items()
    ), flush=True)
    with open(path, "a") as f:
        f.write(json.dumps(values) + "\n")


def append_row(path: Path, row: dict) -> None:
    """Appends one row to a CSV file, with a header if file is new."""
    is_new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row)
        # Write column names only when creating a new file.
        if is_new:
            writer.writeheader()
        # Append the dictionary values as a new CSV row.
        writer.writerow(row)


def main() -> None:
    """Trains one model and writes its logs and checkpoint to runs/name."""
    args = parse_args()
    # Create paths for the current training run.
    run_dir = RUNS_DIR / args.name
    ckpt_path = run_dir / "ckpt.pt"
    # Check that the checkpoint exists when resuming,
    # and does not exist when starting a new run.
    assert args.resume == ckpt_path.exists(), (
        f"{ckpt_path}: --resume needs this file, a new run needs a new --name"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"
    autocast = torch.autocast(
        device.type, dtype=torch.float16, enabled=use_fp16
    )
    # Enable gradient scaling to prevent fp16 gradient underflow.
    scaler = torch.amp.GradScaler(device.type, enabled=use_fp16)

    meta = json.loads((DATA_DIR / "meta.json").read_text())
    train_tokens = load_tokens(DATA_DIR / "train.bin")
    val_tokens = load_tokens(DATA_DIR / "val.bin")
    # Calculate the average number of bytes represented by one validation token.
    bytes_per_token = meta["val"]["bytes"] / meta["val"]["tokens"]

    torch.manual_seed(args.seed)
    model = build_model(args, meta["vocab_size"]).to(device)
    if args.compile:
        model.compile()
    if args.recompute:
        assert args.model != "dense", "--recompute is only for Inkling"
        model.recompute = True
    # MoE routers, none in the dense model.
    routers = [m for m in model.modules() if isinstance(m, TopKRouter)]
    moe_load = 0  # Expert tokens since the last moe.jsonl record.
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(
        param_groups(model, args.weight_decay),
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=device.type == "cuda",
    )

    data_rng = torch.Generator().manual_seed(args.seed)
    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    max_steps = args.tokens // tokens_per_step
    start_step = 0
    if args.resume:
        # Restore the full training state, not only the weights.
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        data_rng.set_state(ckpt["data_rng"])
        start_step = ckpt["step"]
    print(f"{args.model}: {n_params / 1e6:.1f}M params, {max_steps} steps, {device}")

    for step in range(start_step + 1, max_steps + 1):
        is_log = step % args.log_every == 0 or step == max_steps
        if is_log and device.type == "cuda":
            torch.cuda.synchronize()
        start_time = time.time()
        lr = args.lr * lr_factor(step - 1, max_steps, args.warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        if args.overfit:
            # Same seed each step gives the same batch (overfit test).
            data_rng.manual_seed(args.seed)

        train_loss = 0.0
        for _ in range(args.grad_accum):
            x, y = get_batch(
                train_tokens,
                args.batch_size,
                args.seq_len,
                device,
                data_rng,
            )
            with autocast:
                _, loss = model(x, y)

            
            loss = loss / args.grad_accum
            scaler.scale(loss).backward()
            train_loss += loss.detach()

        # Unscale gradients before clipping.
        scaler.unscale_(optimizer)
        # Clip to max norm.
        grad_norm = nn.utils.clip_grad_norm_(
            model.parameters(), args.grad_clip
        )
        # Skip the update if gradients contain inf or NaN.
        scaler.step(optimizer)
        # Change the scale factor for next training step.
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        # Add up expert loads, the bias update resets them.
        if routers:
            moe_load += torch.stack([r.load for r in routers])
        # Balance MoE experts load with router biases, without gradients.
        update_router_bias(model, args.router_gamma)

        if is_log:
            values = {
                "step": step,
                "loss": train_loss.item(),
                "lr": lr,
                "grad_norm": grad_norm.item(),
                "tok/s": round(
                    tokens_per_step / (time.time() - start_time)
                )
            }
            if device.type == "cuda":
                # Peak GPU memory since program start, in GB.
                values["peak_gb"] = (
                    torch.cuda.max_memory_allocated() / 2**30
                )

            log(run_dir / "log.jsonl", values)

        is_last = step == max_steps
        is_eval = step % args.eval_every == 0 or is_last
        if is_eval:
            # The final evaluation uses more tokens for a precise result.
            n_tokens = args.final_eval_tokens if is_last else args.eval_tokens
            val_loss = evaluate(
                model, val_tokens, n_tokens, args, device, autocast
            )
            # Nats per token -> bits per token -> bits per byte.
            val_bpb = val_loss / math.log(2) / bytes_per_token
            log(run_dir / "log.jsonl",
                {"step": step, "val_loss": val_loss, "val_bpb": val_bpb})
            ckpt = {
                "step": step,
                "args": vars(args),
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "data_rng": data_rng.get_state(),
            }

            # Saves to a temporary file then renames it. A crash cannot
            # break ckpt.pt.
            torch.save(ckpt, run_dir / "ckpt.tmp")
            (run_dir / "ckpt.tmp").replace(ckpt_path)

            if is_last and not args.overfit:
                append_row(RUNS_DIR / "scaling.csv", {
                    "name": args.name,
                    "model": args.model,
                    "width": model.config.hidden_size,
                    "num_passes": 1 if args.model == "dense" else args.num_passes,
                    "params": n_params,
                    "tokens": max_steps * tokens_per_step,
                    "lr": args.lr,
                    "seed": args.seed,
                    "val_loss": val_loss,
                    "val_bpb": val_bpb,
                })

        if routers and (is_log or is_eval):
            # Raw numbers only: the plot script computes the statistics.
            record = {
                "step": step,
                # (n_layers, n_passes, n_experts)
                "load": moe_load.tolist(),
                "bias": [r.bias.tolist() for r in routers],
            }
            if is_eval:
                # The load on the validation tokens is still in the routers.
                # Reset it, so that it does not move the router bias.
                record["val_load"] = [r.load.tolist() for r in routers]
                for router in routers:
                    router.load.zero_()
            with open(run_dir / "moe.jsonl", "a") as f:
                f.write(json.dumps(record) + "\n")
            moe_load = 0


if __name__ == "__main__":
    main()
