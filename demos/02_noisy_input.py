#!/usr/bin/env python3
"""Demo 02: compare constant LR with diagnostic-driven per-layer LR scaling."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch import nn

from demos._utils import RESULTS, seed_everything, write_csv
from fisher_diagnostics import (
    SNRDiagnostic,
    SNRLayerLRScheduler,
    layer_parameter_groups,
)
from fisher_diagnostics.plotting import plot_intervention_comparison, plot_loss_and_snr


class BranchMLP(nn.Module):
    """Separate signal/noise branches make the controller's action visible."""

    def __init__(self) -> None:
        super().__init__()
        self.signal = nn.Linear(5, 16)
        self.noise = nn.Linear(25, 16)
        self.readout = nn.Linear(32, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        signal = torch.tanh(self.signal(features[:, :5]))
        noise = torch.tanh(self.noise(features[:, 5:]))
        return self.readout(torch.cat((signal, noise), dim=1)).squeeze(1)


def make_data(seed: int, samples: int = 2048) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(samples, 30, generator=generator)
    informative = features[:, :5]
    targets = (
        2.0 * informative[:, 0]
        - 1.4 * informative[:, 1]
        + 1.1 * informative[:, 2]
        + 0.7 * informative[:, 3]
        + 0.5 * informative[:, 4]
        + 0.05 * torch.randn(samples, generator=generator)
    )
    return features, targets


def train_run(
    initial: BranchMLP,
    features: torch.Tensor,
    targets: torch.Tensor,
    *,
    steps: int,
    seed: int,
    intervene: bool,
    r_target: float,
    r_min: float,
) -> dict:
    model = copy.deepcopy(initial)
    groups = layer_parameter_groups(model, lr=0.01)
    optimizer = torch.optim.Adam(groups)
    scheduler = SNRLayerLRScheduler(optimizer, r_target=r_target, r_min=r_min)
    diagnostic = SNRDiagnostic(model, beta=0.90)
    objective = nn.MSELoss()
    generator = torch.Generator().manual_seed(seed)
    losses: list[float] = []
    lr_history = {str(group["layer_name"]): [] for group in groups}

    for step in range(1, steps + 1):
        indices = torch.randint(0, len(features), (128,), generator=generator)
        optimizer.zero_grad()
        loss = objective(model(features[indices]), targets[indices])
        loss.backward()
        snapshot = diagnostic.update(step=step)
        if intervene and step > 20:
            scheduler.step(snapshot)
        for group in optimizer.param_groups:
            lr_history[str(group["layer_name"])].append(float(group["lr"]))
        optimizer.step()
        losses.append(float(loss.detach()))

    return {
        "losses": losses,
        "lr_history": lr_history,
        "diagnostic": diagnostic,
        "final_lrs": {name: values[-1] for name, values in lr_history.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--r-target", type=float, default=0.10)
    parser.add_argument("--r-min", type=float, default=0.05)
    parser.add_argument("--tail", type=int, default=60)
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.tail > args.steps:
        parser.error("--tail cannot exceed --steps")
    seed_everything(args.seed)

    features, targets = make_data(args.seed)
    initial = BranchMLP()
    common = dict(
        features=features,
        targets=targets,
        steps=args.steps,
        seed=args.seed + 100,
        r_target=args.r_target,
        r_min=args.r_min,
    )
    baseline = train_run(initial, intervene=False, **common)
    intervention = train_run(initial, intervene=True, **common)

    figure = plot_intervention_comparison(
        baseline["losses"],
        intervention["losses"],
        intervention["lr_history"],
        args.output_dir / "noisy_input_comparison.png",
        tail=args.tail,
    )
    plot_loss_and_snr(
        intervention["losses"],
        intervention["diagnostic"].history,
        args.output_dir / "noisy_input_snr.png",
        title="5 signal + 25 noise features — diagnostic run",
    )

    diagnostic = intervention["diagnostic"]
    latest = diagnostic.latest()
    for layer in sorted(latest):
        record = next(item for item in reversed(diagnostic.history) if item.layer == layer)
        print(
            f"{layer}: r={record.snr:.3f}, final LR={intervention['final_lrs'][layer]:.6f}, "
            f"verdict={record.verdict}"
        )
    baseline_tail = float(np.std(baseline["losses"][-args.tail :]))
    intervention_tail = float(np.std(intervention["losses"][-args.tail :]))
    print(f"Tail loss std — baseline: {baseline_tail:.6f}; SNR-scaled: {intervention_tail:.6f}")
    print(f"Figure: {figure}")
    print("Mechanism demonstration only; no improvement at scale is claimed.")

    rows = []
    for layer, snr in sorted(latest.items()):
        rows.append(
            {
                "demo": "noisy_input",
                "layer": layer,
                "final_snr": snr,
                "baseline_final_loss": baseline["losses"][-1],
                "intervention_final_loss": intervention["losses"][-1],
                "baseline_tail_loss_std": baseline_tail,
                "intervention_tail_loss_std": intervention_tail,
                "intervention_final_lr": intervention["final_lrs"][layer],
            }
        )
    write_csv(args.output_dir / "noisy_input_summary.csv", rows)


if __name__ == "__main__":
    main()
