"""Draws the MoE routing metrics of a run to runs/<name>/moe.png."""

import argparse
import json
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

RUNS_DIR = Path(__file__).resolve().parents[1] / "runs"


def fractions(counts: np.ndarray) -> np.ndarray:
    """Share of every expert, sums to 1 over the last axis."""
    return counts / counts.sum(axis=-1, keepdims=True)


def moved(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Part of the load that sits on other experts in b than in a."""
    return 0.5 * np.abs(fractions(a) - fractions(b)).sum(axis=-1)


def max_violation(counts: np.ndarray) -> np.ndarray:
    """Load of the busiest expert over the mean load, minus 1."""
    return counts.max(axis=-1) / counts.mean(axis=-1) - 1


def routing_metrics(records: list[dict]) -> dict:
    """Health of the routers over the run."""
    steps = [r["step"] for r in records]
    # (n_records, n_layers, n_passes, n_experts).
    load = np.array([r["load"] for r in records])
    bias = np.array([r["bias"] for r in records])
    # The loop passes share one bias, so balance is about their sum.
    # (n_records, n_layers, n_experts).
    total = load.sum(axis=2)
    violation = max_violation(total)
    p = fractions(total)
    # exp(entropy) of the load: how many experts really work.
    effective = np.exp(-(p * np.log(np.where(p > 0, p, 1))).sum(axis=-1))
    # Keep records that contain validation expert loads.
    evals = [r for r in records if "val_load" in r]
    val_steps = [r["step"] for r in evals]
    val = np.array([r["val_load"] for r in evals])
    # (n_evals, n_layers, n_experts).
    val = val.reshape(-1, *load.shape[1:]).sum(axis=2)
    # Compute MaxVio for each layer, then average across layers
    # for each validation run.
    # (n_evals, ).
    val_violation = max_violation(val).mean(axis=1)
    # Compare each layer's expert load distribution between
    # consecutive validation runs.
    # (n_evals - 1, n_layers).
    churn = moved(val[:-1], val[1:])
    # Find layers that received tokens after the first pass.
    loop = load[-1, :, 1:].any(axis=(1, 2))
    between_passes = {
        f"pass {k + 1} vs {k}": (
            steps,
            moved(load[:, loop, k - 1], load[:, loop, k]).mean(axis=1),
        )
        for k in range(1, load.shape[2])
    }
    return {
        "Max violation, 0 = balanced": {
            "mean of layers": (steps, violation.mean(axis=1)),
            "worst layer": (steps, violation.max(axis=1)),
            "validation, mean of layers": (val_steps, val_violation),
        },
        f"Effective experts of {load.shape[3]}": {
            "mean of layers": (steps, effective.mean(axis=1)),
            "worst layer": (steps, effective.min(axis=1)),
        },
        "Dead experts, share of all": {
            "no tokens in a record": (steps, (total == 0).mean(axis=(1, 2))),
        },
        "Load moved since the previous eval": {
            "mean of layers": (val_steps[1:], churn.mean(axis=1)),
            "worst layer": (val_steps[1:], churn.max(axis=1)),
        },
        "Load moved between loop passes": between_passes,
        "Largest |router bias|": {
            "all layers": (steps, np.abs(bias).max(axis=(1, 2))),
        },
    }


def draw(run_dir: Path) -> None:
    """Draws the load of every pass now and the metrics over the steps."""
    # Read complete lines from MoE log.
    path = run_dir / "moe.jsonl"
    records = []
    if path.exists():
        with open(path) as f:
            records = [json.loads(line) for line in f if line.endswith("\n")]
    # The training writes the first record at its first log step.
    if not records:
        print(f"no records yet in {path}")
        return
    records = list({r["step"]: r for r in records}.values())
    # Get the step and expert loads from the last record.
    step = records[-1]["step"]
    # (n_layers, n_passes, n_experts).
    last_load = np.array(records[-1]["load"])
    n_layers, n_passes, n_experts = last_load.shape
    # Calculate metrics for all records.
    metrics = routing_metrics(records)

    # Use metric names as plot labels.
    titles = list(metrics)
    # Create one wide load plot and six metric plots.
    fig, axes = plt.subplot_mosaic(
        [["load"] * 3, titles[:3], titles[3:]],
        figsize=(15, 11), layout="constrained",
    )

    with np.errstate(invalid="ignore"):
        share = fractions(last_load) * n_experts
    # Draw the expert loads as a heatmap.
    ax = axes["load"]
    image = ax.imshow(
        share.reshape(n_layers, -1),
        cmap="coolwarm",
        vmin=0,
        vmax=2,
        aspect="auto"
    )
    # Draw a line between each pair of passes.
    for p in range(1, n_passes):
        ax.axvline(p * n_experts - 0.5, color="black", linewidth=1)
    ax.set_xticks([(p + 0.5) * n_experts - 0.5 for p in range(n_passes)],
                  [f"pass {p + 1}" for p in range(n_passes)])
    # Add a color scale for the relative expert load.
    fig.colorbar(image, ax=ax, extend="max", label="1 = equal share")
    ax.set(
        title=f"Expert load at step {step}, loop passes side by side",
        xlabel=f"{n_experts} experts in every pass",
        ylabel="layer"
    )

    print(f"step {step}:")
    # Draw one plot for each metric.
    for title, lines in metrics.items():
        ax = axes[title]
        # Plot each line using its steps and metric values.
        for label, (x, y) in lines.items():
            ax.plot(x, y, ".-", label=label)
        ax.set(title=title,
               xlabel="step",
               xlim=(0, 1.05 * step),
               ylim=(0, None),
        )
        if lines:
            ax.legend()
        last = ", ".join(
            f"{label} {y[-1]:.3g}"
            for label, (_, y) in lines.items() if len(y)
        )
        print(f"  {title}: {last}")

    # Save the figure and release its resources.
    fig.savefig(run_dir / "moe.png", dpi=110)
    plt.close(fig)
    print(f"saved {run_dir / 'moe.png'}")


def main() -> None:
    """Draws the figure once, or every few seconds."""
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="folder inside runs/")
    parser.add_argument(
        "--every",
        type=int,
        default=0,
        help="redraw every N seconds"
    )
    args = parser.parse_args()
    # Render the figure to a file without opening a window.
    matplotlib.use("Agg")
    while True:
        draw(RUNS_DIR / args.name)
        if not args.every:
            break
        time.sleep(args.every)


if __name__ == "__main__":
    main()
