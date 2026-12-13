"""PyTorch training-loop integration for per-layer moment diagnostics."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import nn

from .channels import LayerSNR
from .grouping import default_layer_name
from .providers import GradientMomentProvider, MomentProvider


class SNRDiagnostic:
    """Aggregate provider-supplied moments without modifying gradients.

    The default :class:`GradientMomentProvider` must be sampled after
    ``loss.backward()`` and before ``zero_grad()``. Other providers can have
    different timing; for example, ``AdamMomentProvider`` samples after
    ``optimizer.step()``. The diagnostic itself remains read-only with respect
    to model parameters, gradients, and optimizer state.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        beta: float = 0.95,
        layer_grouper: Callable[[str], str] = default_layer_name,
        provider: MomentProvider | None = None,
    ) -> None:
        if provider is None:
            provider = GradientMomentProvider(beta=beta)
        self.model = model
        self.beta = float(beta)
        self.layer_grouper = layer_grouper
        self.provider = provider
        self._updates = 0
        self.history: list[LayerSNR] = []

    @torch.no_grad()
    def update(self, *, step: int | None = None) -> list[LayerSNR]:
        """Sample the moment provider and return one record per layer."""

        moments = self.provider.sample(self.model)
        self._updates += 1
        current_step = self._updates if step is None else int(step)
        grouped: dict[str, dict[str, float | int]] = {}

        for name, pair in moments.items():
            if pair.mean.shape != pair.second.shape:
                raise ValueError(f"Moment shape mismatch for parameter {name}")
            signal = pair.mean.square().sum()
            noise = (pair.second - pair.mean.square()).clamp_min(0.0).sum()
            layer = self.layer_grouper(name)
            aggregate = grouped.setdefault(
                layer, {"signal": 0.0, "noise": 0.0, "numel": 0, "observations": 0}
            )
            aggregate["signal"] = float(aggregate["signal"]) + float(signal.cpu())
            aggregate["noise"] = float(aggregate["noise"]) + float(noise.cpu())
            aggregate["numel"] = int(aggregate["numel"]) + pair.mean.numel()
            aggregate["observations"] = int(aggregate["observations"]) + 1

        snapshot: list[LayerSNR] = []
        for layer, values in grouped.items():
            signal = float(values["signal"])
            noise = float(values["noise"])
            denominator = signal + noise
            snr = 0.0 if denominator == 0.0 else signal / denominator
            record = LayerSNR(
                layer=layer,
                step=current_step,
                snr=float(snr),
                signal=signal,
                noise=noise,
                numel=int(values["numel"]),
                observations=int(values["observations"]),
            )
            snapshot.append(record)
            self.history.append(record)
        return snapshot

    def maybe_update(self, *, step: int, interval: int = 1) -> list[LayerSNR]:
        """Update only when ``step`` is on the requested diagnostic interval."""

        if interval < 1:
            raise ValueError("interval must be at least 1")
        if step % interval == 0:
            return self.update(step=step)
        return []

    def latest(self) -> dict[str, float]:
        """Return the most recently observed SNR value for each layer."""

        latest: dict[str, float] = {}
        for record in self.history:
            latest[record.layer] = record.snr
        return latest

    def state_dict(self) -> dict[str, Any]:
        """Return a serializable diagnostic state (history included)."""

        return {
            "version": 2,
            "provider": self.provider.__class__.__name__,
            "provider_state": self.provider.state_dict(),
            "updates": self._updates,
            "history": [record.as_dict() for record in self.history],
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore a state produced by :meth:`state_dict` on the current model."""

        if not isinstance(self.provider, GradientMomentProvider):
            raise TypeError("Only gradient-provider diagnostic states can be restored")
        if "provider_state" in state_dict:
            provider_state = state_dict["provider_state"]
        else:
            # Backward compatibility with v0.1.0 state dictionaries.
            provider_state = {
                "beta": state_dict.get("beta", self.provider.beta),
                "moments": state_dict["moments"],
            }
        self.provider.load_state_dict(self.model, provider_state)
        self._updates = int(state_dict["updates"])
        self.history = [LayerSNR(**record) for record in state_dict["history"]]


def snapshot_as_dict(snapshot: Iterable[LayerSNR]) -> dict[str, float]:
    """Convert an update result to the scheduler's mapping format."""

    return {record.layer: record.snr for record in snapshot}
