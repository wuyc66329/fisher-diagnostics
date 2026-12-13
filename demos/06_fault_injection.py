#!/usr/bin/env python3
"""Demo 06: fault injection — localize a silently corrupted layer and excise it.

A small MLP is trained with **SGD + momentum** on a clean regression task.
(Gradient-domain faults are deliberately tested under a non-adaptive optimizer:
Adam's per-parameter normalization absorbs exactly this class of fault, which is
itself a useful finding.)

At a fixed step, one hidden layer ("fc2") is corrupted: with a fixed
probability each step, its gradients are multiplied by a large factor — a
stand-in for a straggler worker polluting an all-reduce in data-parallel
training. Three matched runs react to the same fault:

- blind:      constant learning rates; the loss trace only tells you
              "something went wrong", not where, and with momentum the
              intermittent explosions can accumulate into divergence.
- uniform:    a global conservative reaction — once the *mean* SNR collapses,
              every layer's LR is clamped. Stable, but it throttles healthy
              layers and stalls at a worse plateau.
- diagnostic: per-layer SNR localization — the corrupted layer (and its
              downstream victim) is clamped toward ``r_min`` while healthy
              layers keep most of their learning rate.

Read the run as a localization result first: the diagnostic concentrates its
clamping budget on the faulted branch. Any recovery-speed difference is a
secondary, mechanism-level observation, not a universal benefit claim.
"""

from __future__ import annotations

import argparse
import copy
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn

from demos._utils import RESULTS, seed_everything, write_csv
from fisher_diagnostics import (
    SNRDiagnostic,
    SNRLayerLRScheduler,
    layer_parameter_groups,
)


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(12, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = torch.relu(self.fc1(features))
        hidden = torch.relu(self.fc2(hidden))
        return self.fc3(hidden).squeeze(1)


def make_data(seed: int, samples: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(samples, 12, generator=generator)
    weights = torch.randn(12, 1, generator=generator)
    targets = (features @ weights).squeeze(1) + 0.05 * torch.randn(samples, generator=generator)
    return features, targets


def corrupt_gradients(
    model: nn.Module,
    *,
    layer: str,
    scale: float,
    probability: float,
    generator: torch.Generator,
) -> bool:
    """With the given probability, blow up one layer's gradients (injected fault)."""
    if float(torch.rand((), generator=generator)) >= probability:
        return False
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.startswith(layer):
                parameter.grad.mul_(scale)
    return True


def train_run(
    initial: MLP,
    features: torch.Tensor,
    targets: torch.Tensor,
    *,
    steps: int,
    seed: int,
    lr: float,
    fault_at: int,
    fault_layer: str,
    fault_scale: float,
    fault_probability: float,
    mode: str,  # "blind" | "uniform" | "diagnostic"
    r_target: float,
    r_min: float,
    warmup: int = 20,
) -> dict:
    model = copy.deepcopy(initial)
    groups = layer_parameter_groups(model, lr=lr)
    optimizer = torch.optim.SGD(groups, lr=lr, momentum=0.9)
    scheduler = SNRLayerLRScheduler(optimizer, r_target=r_target, r_min=r_min)
    diagnostic = SNRDiagnostic(model, beta=0.90)
    objective = nn.MSELoss()
    generator = torch.Generator().manual_seed(seed)
    fault_generator = torch.Generator().manual_seed(seed + 777)

    losses: list[float] = []
    lr_history = {str(group["layer_name"]): [] for group in groups}
    uniform_triggered = False
    mean_snr_peak = 0.0

    for step in range(1, steps + 1):
        indices = torch.randint(0, len(features), (128,), generator=generator)
        optimizer.zero_grad()
        loss = objective(model(features[indices]), targets[indices])
        loss.backward()
        if step >= fault_at:
            corrupt_gradients(
                model,
                layer=fault_layer,
                scale=fault_scale,
                probability=fault_probability,
                generator=fault_generator,
            )
        snapshot = diagnostic.update(step=step)
        mean_snr = float(np.mean([record.snr for record in snapshot]))
        mean_snr_peak = max(mean_snr_peak, mean_snr) if step > warmup else mean_snr_peak
        if mode == "diagnostic" and step > warmup:
            scheduler.step(snapshot)
        elif mode == "uniform" and step > warmup and not uniform_triggered:
            # Global detector: react when the *mean* SNR loses half its peak.
            if mean_snr_peak > 0 and mean_snr < 0.5 * mean_snr_peak:
                uniform_triggered = True
        if uniform_triggered:
            for group in optimizer.param_groups:
                group["lr"] = lr * r_min
        for group in optimizer.param_groups:
            lr_history[str(group["layer_name"])].append(float(group["lr"]))
        optimizer.step()
        losses.append(float(loss.detach()))

    return {
        "losses": losses,
        "lr_history": lr_history,
        "diagnostic": diagnostic,
        "uniform_triggered": uniform_triggered,
        "uniform_trigger_step": next(
            (
                i + 1
                for i in range(warmup + 1, len(next(iter(lr_history.values()))))
                if all(abs(history[i] - lr * r_min) < 1e-12 for history in lr_history.values())
            ),
            None,
        ),
    }


def finite(values: list[float]) -> list[float]:
    return [value for value in values if math.isfinite(value)]


def recovery_step(losses: list[float], fault_at: int, reference: float, *, window: int = 20) -> int | None:
    """First step after the fault after which the smoothed loss stays near the reference."""
    clean = [min(value, 1e6) if math.isfinite(value) else 1e6 for value in losses]
    moving = np.convolve(clean, np.ones(window) / window, mode="valid")
    for index in range(fault_at, len(moving)):
        if moving[index] < reference and np.all(moving[index:] < reference * 1.3):
            return index + window
    return None


def plot_fault_demo(
    runs: dict[str, dict],
    fault_at: int,
    fault_layer: str,
    output_path: Path,
    *,
    r_min: float,
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    steps = np.arange(1, len(runs["blind"]["losses"]) + 1)
    colors = {"blind": "#64748b", "uniform": "#d97706", "diagnostic": "#dc2626"}
    for mode, run in runs.items():
        display = [value if math.isfinite(value) and value > 1e-8 else np.nan for value in run["losses"]]
        axes[0].plot(steps, display, label=mode, color=colors[mode], lw=1.4)
    axes[0].axvline(fault_at, color="black", ls="--", lw=1)
    axes[0].set(yscale="log", xlabel="Training step", ylabel="Loss (log)",
                title="Blind vs uniform vs diagnostic — log loss")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.25, which="both")

    for layer, values in sorted(runs["diagnostic"]["lr_history"].items()):
        linewidth = 2.4 if layer == fault_layer else 1.3
        axes[1].plot(steps, values, label=layer, lw=linewidth)
    axes[1].axvline(fault_at, color="black", ls="--", lw=1)
    axes[1].set(xlabel="Training step", ylabel="Learning rate",
                title="Diagnostic run: clamp budget lands on the faulted layer")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.25)

    history = runs["diagnostic"]["diagnostic"].history
    by_layer: dict[str, list] = {}
    for record in history:
        by_layer.setdefault(record.layer, []).append(record)
    for layer, records in sorted(by_layer.items()):
        linewidth = 2.4 if layer == fault_layer else 1.4
        axes[2].plot([r.step for r in records], [r.snr for r in records],
                     label=layer, lw=linewidth)
    axes[2].axvline(fault_at, color="black", ls="--", lw=1)
    axes[2].axhline(r_min, color="gray", ls=":", lw=1)
    axes[2].set(xlabel="Training step", ylabel="SNR proxy $r_l$",
                title="Localization: the corrupted branch drops first", ylim=(-0.02, 1.02))
    axes[2].legend(fontsize=9)
    axes[2].grid(alpha=0.25)

    fig.suptitle("Fault injection — spatial localization beats global conservatism",
                 fontsize=13, fontweight="bold")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--fault-at", type=int, default=250)
    parser.add_argument("--fault-layer", type=str, default="fc2")
    parser.add_argument("--fault-scale", type=float, default=8.0)
    parser.add_argument("--fault-probability", type=float, default=0.10)
    parser.add_argument("--r-target", type=float, default=0.10)
    parser.add_argument("--r-min", type=float, default=0.05)
    parser.add_argument("--recovery-threshold", type=float, default=0.15,
                        help="fraction above the pre-fault loss that counts as recovered")
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    if not 1 <= args.fault_at < args.steps:
        parser.error("--fault-at must lie in [1, --steps)")
    seed_everything(args.seed)

    features, targets = make_data(args.seed)
    initial = MLP()
    common = dict(
        features=features, targets=targets, steps=args.steps, seed=args.seed + 100,
        lr=args.lr, fault_at=args.fault_at, fault_layer=args.fault_layer,
        fault_scale=args.fault_scale, fault_probability=args.fault_probability,
        r_target=args.r_target, r_min=args.r_min,
    )
    runs = {mode: train_run(initial, mode=mode, **common) for mode in ("blind", "uniform", "diagnostic")}

    pre_fault_reference = float(np.mean(finite(runs["blind"]["losses"])[args.fault_at - 20 : args.fault_at]))
    threshold = pre_fault_reference * (1.0 + args.recovery_threshold)

    figure = plot_fault_demo(
        runs, args.fault_at, args.fault_layer,
        args.output_dir / "fault_injection_comparison.png", r_min=args.r_min,
    )

    print(f"Fault: from step {args.fault_at}, gradients of '{args.fault_layer}' are "
          f"scaled by {args.fault_scale} with probability {args.fault_probability} per step.")
    print(f"Pre-fault smoothed loss: {pre_fault_reference:.4f}; recovery threshold: {threshold:.4f}")
    run_rows = []
    for mode, run in runs.items():
        recovery = recovery_step(run["losses"], args.fault_at, threshold)
        effective = (recovery - args.fault_at) if recovery else (args.steps - args.fault_at)
        finite_losses = finite(run["losses"])
        final = run["losses"][-1]
        final_str = f"{final:.4f}" if math.isfinite(final) else "diverged"
        print(f"{mode:>10}: final loss={final_str}, recovery step={recovery}, "
              f"effective steps to recover={effective}, uniform_trigger={run['uniform_triggered']}")
        run_rows.append({
            "demo": "fault_injection", "mode": mode,
            "final_loss": final if math.isfinite(final) else "",
            "recovered": recovery is not None,
            "recovery_step": recovery, "effective_steps_to_recover": effective,
        })

    post_fault = slice(args.fault_at, args.steps)
    mean_post_lrs = {
        layer: float(np.mean(values[post_fault]))
        for layer, values in runs["diagnostic"]["lr_history"].items()
    }
    clamp_budget = {layer: args.lr - value for layer, value in mean_post_lrs.items()}
    total_clamp = sum(clamp_budget.values())
    layer_rows = []
    for layer in sorted(mean_post_lrs):
        share = clamp_budget[layer] / total_clamp if total_clamp > 0 else 0.0
        print(f"  diagnostic layer {layer}: mean post-fault LR={mean_post_lrs[layer]:.5f} "
              f"(base {args.lr}), clamp-budget share={share:.2f}")
        layer_rows.append({
            "demo": "fault_injection_layer", "mode": "diagnostic", "layer": layer,
            "mean_post_fault_lr": mean_post_lrs[layer],
            "clamp_budget_share": share,
            "is_faulted_layer": layer == args.fault_layer,
        })

    write_csv(args.output_dir / "fault_injection_runs.csv", run_rows)
    write_csv(args.output_dir / "fault_injection_layers.csv", layer_rows)
    print(f"Figure: {figure}")
    print("Localization demo: the corrupted layer and its downstream victim absorb the "
          "clamping budget while healthy layers keep training — not a universal benefit claim.")


if __name__ == "__main__":
    main()
