"""Diagnostic-driven per-layer learning-rate scaling."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from torch import nn
from torch.optim import Optimizer

from .channels import LayerSNR
from .diagnostics import snapshot_as_dict
from .grouping import auto_group_layers


def snr_lr_scale(snr: float, *, r_target: float = 0.20, r_min: float = 0.05) -> float:
    """Return ``clamp(snr / r_target, r_min, 1)``."""

    if not 0.0 < r_target <= 1.0:
        raise ValueError("r_target must satisfy 0 < r_target <= 1")
    if not 0.0 <= r_min <= 1.0:
        raise ValueError("r_min must lie in [0, 1]")
    if not 0.0 <= snr <= 1.0:
        raise ValueError("snr must lie in [0, 1]")
    return max(r_min, min(1.0, snr / r_target))


class SNRLayerLRScheduler:
    """Scale named optimizer groups from an SNR snapshot.

    Each participating optimizer group needs a custom ``layer_name`` entry.
    Groups without that entry are intentionally left unchanged.  This is a
    heuristic controller, not a PyTorch convergence-backed LR scheduler.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        *,
        r_target: float = 0.20,
        r_min: float = 0.05,
    ) -> None:
        # Validate even before the first snapshot arrives.
        snr_lr_scale(r_target, r_target=r_target, r_min=r_min)
        self.optimizer = optimizer
        self.r_target = float(r_target)
        self.r_min = float(r_min)
        self.base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        self.last_lrs = self.base_lrs.copy()

    def step(self, snapshot: Iterable[LayerSNR] | Mapping[str, float]) -> dict[str, float]:
        """Apply one snapshot and return the layer learning rates now in use."""

        values = (
            dict(snapshot)
            if isinstance(snapshot, Mapping)
            else snapshot_as_dict(snapshot)
        )
        applied: dict[str, float] = {}
        for index, group in enumerate(self.optimizer.param_groups):
            layer = group.get("layer_name")
            if layer is None:
                self.last_lrs[index] = float(group["lr"])
                continue
            if layer not in values:
                self.last_lrs[index] = float(group["lr"])
                applied[str(layer)] = float(group["lr"])
                continue
            scale = snr_lr_scale(
                float(values[layer]), r_target=self.r_target, r_min=self.r_min
            )
            learning_rate = self.base_lrs[index] * scale
            group["lr"] = learning_rate
            self.last_lrs[index] = learning_rate
            applied[str(layer)] = learning_rate
        return applied


def layer_parameter_groups(
    model: nn.Module,
    *,
    lr: float,
    layer_pattern: str | None = None,
    **optimizer_kwargs: Any,
) -> list[dict[str, Any]]:
    """Build optimizer groups using the inspectable automatic layer mapping."""

    parameters = dict(model.named_parameters())
    grouped = auto_group_layers(model, layer_pattern=layer_pattern)
    return [
        {
            "params": [parameters[name] for name in names],
            "layer_name": layer,
            "lr": lr,
            **optimizer_kwargs,
        }
        for layer, names in grouped.items()
    ]
