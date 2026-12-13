"""High-level diagnose-first API with grouping and frequency controls."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from torch import nn
from torch.optim import Optimizer

from .channels import LayerSNR
from .diagnostics import SNRDiagnostic
from .grouping import auto_group_layers, model_layer_grouper
from .plotting import plot_snr_history
from .providers import AdamMomentProvider, GradientMomentProvider, MomentProvider
from .schedulers import SNRLayerLRScheduler


class Diagnostics(SNRDiagnostic):
    """Scheduled, diagnose-only-by-default training diagnostics.

    ``step()`` is a scheduled alternative to ``update()``. With the default
    gradient provider, call it after ``backward()`` and before ``optimizer.step()``.
    With ``provider='adam'``, call it after ``optimizer.step()``. If ``total_steps``
    is available, the early phase uses ``every`` and the remainder ``tail_every``.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        optimizer: Optimizer | None = None,
        provider: str | MomentProvider = "gradient",
        beta: float = 0.95,
        layer_pattern: str | None = None,
        mode: str = "diagnose_only",
        every: int = 100,
        warmup_frac: float = 0.20,
        tail_every: int = 1000,
        total_steps: int | None = None,
        r_target: float = 0.20,
        r_min: float = 0.05,
    ) -> None:
        if every < 1 or tail_every < 1:
            raise ValueError("every and tail_every must be at least 1")
        if not 0.0 <= warmup_frac <= 1.0:
            raise ValueError("warmup_frac must lie in [0, 1]")
        if total_steps is not None and total_steps < 1:
            raise ValueError("total_steps must be positive")
        if mode not in {"diagnose_only", "intervene"}:
            raise ValueError("mode must be 'diagnose_only' or 'intervene'")

        if isinstance(provider, str):
            if provider == "gradient":
                moment_provider: MomentProvider = GradientMomentProvider(beta=beta)
            elif provider == "adam":
                if optimizer is None:
                    raise ValueError("provider='adam' requires optimizer=")
                moment_provider = AdamMomentProvider(optimizer)
            else:
                raise ValueError("provider must be 'gradient', 'adam', or a MomentProvider")
        elif isinstance(provider, MomentProvider):
            moment_provider = provider
        else:
            raise TypeError("provider must be a string or MomentProvider instance")

        super().__init__(
            model,
            beta=beta,
            layer_grouper=model_layer_grouper(model, layer_pattern=layer_pattern),
            provider=moment_provider,
        )
        self.layer_pattern = layer_pattern
        self.mode = mode
        self.every = int(every)
        self.warmup_frac = float(warmup_frac)
        self.tail_every = int(tail_every)
        self.total_steps = total_steps
        self.scheduler: SNRLayerLRScheduler | None = None

        if mode == "intervene":
            if optimizer is None:
                raise ValueError("mode='intervene' requires optimizer=")
            if not any("layer_name" in group for group in optimizer.param_groups):
                raise ValueError(
                    "Intervention requires named layer groups. Build the optimizer "
                    "with layer_parameter_groups(model, layer_pattern=..., lr=...)."
                )
            self.scheduler = SNRLayerLRScheduler(
                optimizer, r_target=r_target, r_min=r_min
            )

    def interval_for(self, step: int, *, total_steps: int | None = None) -> int:
        """Return the early- or late-phase interval for a zero-based step."""

        total = self.total_steps if total_steps is None else total_steps
        if total is not None and step >= self.warmup_frac * total:
            return self.tail_every
        return self.every

    def step(
        self, step: int, *, total_steps: int | None = None
    ) -> list[LayerSNR]:
        """Run when due, optionally apply intervention, and return the snapshot."""

        if step < 0:
            raise ValueError("step must be non-negative")
        if step % self.interval_for(step, total_steps=total_steps) != 0:
            return []
        snapshot = self.update(step=step)
        if self.scheduler is not None:
            self.scheduler.step(snapshot)
        return snapshot

    def report(self, output_dir: str | Path = "diagnostics") -> dict[str, Path]:
        """Write SNR history, a figure, and the exact grouping/configuration used."""

        if not self.history:
            raise RuntimeError("No diagnostic history is available; run step() first")
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        csv_path = directory / "snr.csv"
        figure_path = directory / "snr.png"
        metadata_path = directory / "metadata.json"

        rows = [record.as_dict() for record in self.history]
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        plot_snr_history(self.history, figure_path)
        metadata = {
            "mode": self.mode,
            "provider": self.provider.__class__.__name__,
            "every": self.every,
            "warmup_frac": self.warmup_frac,
            "tail_every": self.tail_every,
            "total_steps": self.total_steps,
            "layer_pattern": self.layer_pattern,
            "groups": auto_group_layers(
                self.model, layer_pattern=self.layer_pattern
            ),
            "scope": "Heuristic per-group moment proxy; inspect trends before intervention.",
        }
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return {"csv": csv_path, "figure": figure_path, "metadata": metadata_path}
