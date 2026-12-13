#!/usr/bin/env python3
"""Demo 03: run a small CNN on MNIST (CPU or GPU, with optional intervention)."""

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
from fisher_diagnostics import (
    SNRDiagnostic,
    SNRLayerLRScheduler,
    layer_parameter_groups,
)
from fisher_diagnostics.plotting import plot_loss_and_snr


class SmallCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 12, kernel_size=5)
        self.conv2 = nn.Conv2d(12, 24, kernel_size=3)
        self.fc1 = nn.Linear(24 * 10 * 10, 64)
        self.classifier = nn.Linear(64, 10)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv1(images))
        x = torch.max_pool2d(x, 2)
        x = torch.relu(self.conv2(x))
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        return self.classifier(x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--intervene", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    seed_everything(args.seed)

    try:
        from torchvision import datasets, transforms
    except ImportError as error:
        raise SystemExit("Install the optional MNIST dependency: pip install torchvision") from error

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    dataset = datasets.MNIST(args.data_dir, train=True, download=True, transform=transform)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True
    )
    model = SmallCNN().to(device)
    if args.intervene:
        optimizer = torch.optim.Adam(layer_parameter_groups(model, lr=0.001))
        scheduler = SNRLayerLRScheduler(optimizer, r_target=0.25, r_min=0.05)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        scheduler = None
    diagnostic = SNRDiagnostic(model, beta=0.95)
    objective = nn.CrossEntropyLoss()
    losses: list[float] = []
    iterator = iter(loader)

    for step in range(1, args.steps + 1):
        try:
            images, targets = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            images, targets = next(iterator)
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad()
        loss = objective(model(images), targets)
        loss.backward()
        snapshot = diagnostic.maybe_update(step=step, interval=5)
        if scheduler is not None and snapshot and step > 25:
            scheduler.step(snapshot)
        optimizer.step()
        losses.append(float(loss.detach()))
        if step % 50 == 0 or step == 1:
            print(f"step={step:4d} loss={losses[-1]:.4f}")

    figure = plot_loss_and_snr(
        losses,
        diagnostic.history,
        args.output_dir / "mnist_cnn_curves.png",
        title=f"Small CNN on MNIST ({device.type})",
    )
    write_csv(args.output_dir / "mnist_cnn_snr.csv", [r.as_dict() for r in diagnostic.history])
    for layer, snr in sorted(diagnostic.latest().items()):
        print(f"{layer}: r={snr:.3f}")
    print(f"Figure: {figure}")
    print("Small-scale diagnostic demonstration only; not a pretraining benchmark.")


if __name__ == "__main__":
    main()
