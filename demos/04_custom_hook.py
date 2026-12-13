#!/usr/bin/env python3
"""Demo 04: a minimal template for adding diagnostics to your own training loop."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch import nn

from demos._utils import seed_everything
from fisher_diagnostics import SNRDiagnostic


def main() -> None:
    seed_everything(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    features, targets = torch.randn(64, 4), torch.randint(0, 2, (64,))
    objective = nn.CrossEntropyLoss()

    # Copy these ten lines into an existing supervised training script.
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    diagnostic = SNRDiagnostic(model, beta=0.95)
    for step in range(1, 101):
        optimizer.zero_grad()
        loss = objective(model(features), targets)
        loss.backward()
        snapshot = diagnostic.update(step=step)  # after backward, before step
        optimizer.step()
        if step % 20 == 0:
            print({record.layer: round(record.snr, 3) for record in snapshot})

    print("Integration complete. The optimizer and gradients were not modified.")


if __name__ == "__main__":
    main()
