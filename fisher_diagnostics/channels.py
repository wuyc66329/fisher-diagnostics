"""Numerical channel helpers and the per-layer SNR proxy.

Only :func:`snr_proxy` is used by the training demos.  ``ChannelSnapshot`` is a
typed container for externally computed theory channels; this package does not
claim that Adam-style moments identify T1, T2, T3, or T_diff.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ChannelSnapshot:
    """Externally computed information-channel values at one training step."""

    t1: float
    t2: float
    t3: float
    t_diff: float
    step: int | None = None

    def as_dict(self) -> dict[str, float | int | None]:
        return asdict(self)


@dataclass(frozen=True)
class LayerSNR:
    """One layer's diagnostic snapshot."""

    layer: str
    step: int
    snr: float
    signal: float
    noise: float
    numel: int
    observations: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def verdict(self) -> str:
        return snr_verdict(self.snr)


def snr_proxy(
    mean: np.ndarray | list[float] | float,
    second_moment: np.ndarray | list[float] | float,
) -> float:
    """Return ``||m||^2 / (||m||^2 + ||max(v-m^2, 0)||)``.

    ``mean`` and ``second_moment`` may be scalars or equally shaped arrays.
    Entries are treated as independent coordinates and summed over the whole
    input. A zero denominator maps to zero.
    """

    m = np.asarray(mean, dtype=np.float64)
    v = np.asarray(second_moment, dtype=np.float64)
    if m.shape != v.shape:
        raise ValueError(f"Shape mismatch: mean {m.shape}, second moment {v.shape}")
    if not np.all(np.isfinite(m)) or not np.all(np.isfinite(v)):
        raise ValueError("SNR moments must contain only finite values")
    if np.any(v < 0):
        raise ValueError("Raw second moments must be non-negative")

    signal = np.sum(m * m, dtype=np.float64)
    noise = np.sum(np.maximum(v - m * m, 0.0), dtype=np.float64)
    denominator = signal + noise
    result = 0.0 if denominator == 0 else signal / denominator
    return float(result)


def snr_verdict(snr: float, *, healthy: float = 0.25, degraded: float = 0.10) -> str:
    """Map an SNR value to a deliberately coarse, human-readable verdict."""

    if not 0.0 <= snr <= 1.0:
        raise ValueError("snr must lie in [0, 1]")
    if not 0.0 <= degraded < healthy <= 1.0:
        raise ValueError("Require 0 <= degraded < healthy <= 1")
    if snr >= healthy:
        return "healthy"
    if snr < degraded:
        return "degraded"
    return "watch"
