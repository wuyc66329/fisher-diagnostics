"""Plotting helpers for the runnable demonstrations."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .channels import LayerSNR


def _finish(fig: plt.Figure, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_loss_and_snr(
    losses: Sequence[float],
    history: Sequence[LayerSNR],
    output_path: str | Path,
    *,
    title: str,
) -> Path:
    """Write a two-panel loss and per-layer SNR figure."""

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(np.arange(1, len(losses) + 1), losses, color="#2563eb", lw=1.6)
    axes[0].set(xlabel="Training step", ylabel="Loss", title="Training loss")
    axes[0].grid(alpha=0.25)

    by_layer: dict[str, list[LayerSNR]] = defaultdict(list)
    for record in history:
        by_layer[record.layer].append(record)
    for layer, records in sorted(by_layer.items()):
        axes[1].plot(
            [record.step for record in records],
            [record.snr for record in records],
            lw=1.5,
            label=layer,
        )
    axes[1].set(
        xlabel="Training step",
        ylabel="SNR proxy $r_l$",
        title="Per-layer diagnostic",
        ylim=(-0.02, 1.02),
    )
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=9)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    return _finish(fig, output_path)


def plot_snr_history(
    history: Sequence[LayerSNR],
    output_path: str | Path,
    *,
    title: str = "Per-group SNR proxy — diagnose only",
) -> Path:
    """Write a standalone SNR trajectory figure for diagnose-first workflows."""

    fig, axis = plt.subplots(figsize=(8.5, 4.8))
    by_layer: dict[str, list[LayerSNR]] = defaultdict(list)
    for record in history:
        by_layer[record.layer].append(record)
    for layer, records in sorted(by_layer.items()):
        axis.plot(
            [record.step for record in records],
            [record.snr for record in records],
            lw=1.5,
            label=layer,
        )
    axis.set(
        xlabel="Training step",
        ylabel="SNR proxy $r_l$",
        title=title,
        ylim=(-0.02, 1.02),
    )
    axis.grid(alpha=0.25)
    if len(by_layer) <= 20:
        axis.legend(fontsize=8)
    return _finish(fig, output_path)


def plot_intervention_comparison(
    baseline_losses: Sequence[float],
    intervention_losses: Sequence[float],
    lr_history: Mapping[str, Sequence[float]],
    output_path: str | Path,
    *,
    tail: int,
) -> Path:
    """Write baseline/intervention loss, layer LR, and tail-variability plots."""

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    steps = np.arange(1, len(baseline_losses) + 1)
    axes[0].plot(steps, baseline_losses, label="Baseline", color="#64748b", lw=1.5)
    axes[0].plot(
        steps, intervention_losses, label="SNR-scaled", color="#dc2626", lw=1.5
    )
    axes[0].set(xlabel="Training step", ylabel="Loss", title="Matched training runs")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    for layer, values in sorted(lr_history.items()):
        axes[1].plot(
            np.arange(1, len(values) + 1), values, label=layer, lw=1.5
        )
    axes[1].set(xlabel="Training step", ylabel="Learning rate", title="Layer LR trajectories")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.25)

    baseline_tail = float(np.std(baseline_losses[-tail:]))
    intervention_tail = float(np.std(intervention_losses[-tail:]))
    bars = axes[2].bar(
        ["Baseline", "SNR-scaled"],
        [baseline_tail, intervention_tail],
        color=["#64748b", "#dc2626"],
        width=0.6,
    )
    axes[2].bar_label(bars, fmt="%.4f")
    axes[2].set(ylabel="Loss standard deviation", title=f"Last {tail} steps")
    axes[2].grid(axis="y", alpha=0.25)
    fig.suptitle(
        "Noisy-input mechanism demo — not evidence of large-scale benefit",
        fontsize=13,
        fontweight="bold",
    )
    return _finish(fig, output_path)
