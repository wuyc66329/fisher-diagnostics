#!/usr/bin/env python3
"""Demo 01: train a tiny spiral classifier and print per-layer SNR verdicts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch import nn

from demos._utils import RESULTS, seed_everything, write_csv
from fisher_diagnostics import SNRDiagnostic
from fisher_diagnostics.plotting import plot_loss_and_snr


def make_spirals(seed: int, samples_per_class: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    points, labels = [], []
    for label in (0, 1):
        theta = torch.sqrt(torch.rand(samples_per_class, generator=generator)) * 3.0 * torch.pi
        radius = theta / (3.0 * torch.pi)
        angle = theta + label * torch.pi
        x = torch.stack((radius * torch.cos(angle), radius * torch.sin(angle)), dim=1)
        x += 0.035 * torch.randn(x.shape, generator=generator)
        points.append(x)
        labels.append(torch.full((samples_per_class,), label, dtype=torch.long))
    return torch.cat(points), torch.cat(labels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    seed_everything(args.seed)

    features, targets = make_spirals(args.seed)
    model = nn.Sequential(
        nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 2)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    diagnostic = SNRDiagnostic(model, beta=0.90)
    objective = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(args.seed + 1)
    losses: list[float] = []

    for step in range(1, args.steps + 1):
        indices = torch.randint(0, len(features), (96,), generator=generator)
        optimizer.zero_grad()
        loss = objective(model(features[indices]), targets[indices])
        loss.backward()
        diagnostic.update(step=step)
        optimizer.step()
        losses.append(float(loss.detach()))

    latest = diagnostic.latest()
    print(f"Final loss: {losses[-1]:.4f}")
    for layer, snr in sorted(latest.items()):
        record = next(item for item in reversed(diagnostic.history) if item.layer == layer)
        print(f"{layer}: SNR {record.verdict} (r={snr:.3f})")

    figure = plot_loss_and_snr(
        losses,
        diagnostic.history,
        args.output_dir / "spiral_curves.png",
        title="Spiral classification — per-layer SNR diagnostics",
    )
    write_csv(args.output_dir / "spiral_snr.csv", [r.as_dict() for r in diagnostic.history])
    final_records = [
        {"demo": "spiral", "layer": layer, "final_snr": snr, "final_loss": losses[-1]}
        for layer, snr in sorted(latest.items())
    ]
    write_csv(args.output_dir / "summary.csv", final_records)
    print(f"Figure: {figure}")
    print("Diagnostic output only; this demo is not evidence for a training-method claim.")


if __name__ == "__main__":
    main()
