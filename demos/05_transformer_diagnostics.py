#!/usr/bin/env python3
"""Demo 05: diagnose-first integration with a small Transformer encoder."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch import nn

from demos._utils import RESULTS, seed_everything
from fisher_diagnostics import Diagnostics, auto_group_layers


class TinyTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input = nn.Linear(8, 32)
        layer = nn.TransformerEncoderLayer(
            d_model=32,
            nhead=4,
            dim_feedforward=64,
            dropout=0.0,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.readout = nn.Linear(32, 2)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(self.input(sequence))
        return self.readout(hidden.mean(dim=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "transformer")
    args = parser.parse_args()
    seed_everything(args.seed)

    model = TinyTransformer()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.02, momentum=0.9)
    diagnostic = Diagnostics(
        model,
        mode="diagnose_only",
        every=5,
        warmup_frac=0.5,
        tail_every=10,
        total_steps=args.steps,
    )
    objective = nn.CrossEntropyLoss()
    initial_lr = optimizer.param_groups[0]["lr"]

    print("Review the automatic grouping before interpreting curves:")
    for group, names in auto_group_layers(model).items():
        print(f"  {group}: {len(names)} parameters")

    generator = torch.Generator().manual_seed(args.seed + 1)
    for step in range(args.steps):
        sequence = torch.randn(32, 6, 8, generator=generator)
        targets = (sequence[:, :, 0].mean(dim=1) > 0).long()
        optimizer.zero_grad()
        loss = objective(model(sequence), targets)
        loss.backward()
        diagnostic.step(step)  # gradient provider: before optimizer.step()
        optimizer.step()

    assert optimizer.param_groups[0]["lr"] == initial_lr
    paths = diagnostic.report(args.output_dir)
    print(f"Final loss: {float(loss.detach()):.4f}; LR unchanged: {initial_lr}")
    print(f"Latest SNR: {diagnostic.latest()}")
    print(f"Report: {paths['figure']}")
    print("SGD + momentum is supported through the optimizer-independent gradient provider.")


if __name__ == "__main__":
    main()
