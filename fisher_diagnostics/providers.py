"""Pluggable sources of per-parameter first and second raw moments."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer


@dataclass
class MomentPair:
    """Bias-corrected first and second raw moments for one parameter."""

    mean: torch.Tensor
    second: torch.Tensor


class MomentProvider(ABC):
    """Abstract moment source consumed by :class:`SNRDiagnostic`."""

    @abstractmethod
    def sample(self, model: nn.Module) -> dict[str, MomentPair]:
        """Return currently available moments, or raise with timing guidance."""

    def state_dict(self) -> dict[str, Any]:
        """Return provider-owned state; optimizer-owned providers return empty."""

        return {}

    def load_state_dict(self, model: nn.Module, state: dict[str, Any]) -> None:
        """Restore provider-owned state, if any."""


class GradientMomentProvider(MomentProvider):
    """Maintain gradient EMA moments independently of the optimizer.

    Call ``sample`` after ``loss.backward()`` and before gradients are cleared.
    This provider works with SGD, Adam-family optimizers, Lion, and other
    optimizers as long as dense parameter gradients are available. The moments
    are this provider's own EMA statistics, not the optimizer's internal state.
    """

    def __init__(self, *, beta: float = 0.95) -> None:
        if not 0.0 <= beta < 1.0:
            raise ValueError("beta must satisfy 0 <= beta < 1")
        self.beta = float(beta)
        self._moments: dict[str, dict[str, Any]] = {}

    @torch.no_grad()
    def sample(self, model: nn.Module) -> dict[str, MomentPair]:
        result: dict[str, MomentPair] = {}
        for name, parameter in model.named_parameters():
            gradient = parameter.grad
            if not parameter.requires_grad or gradient is None or gradient.is_sparse:
                continue
            gradient = gradient.detach()
            state = self._moments.get(name)
            if state is None:
                state = {
                    "mean": torch.zeros_like(gradient),
                    "second": torch.zeros_like(gradient),
                    "count": 0,
                }
                self._moments[name] = state
            state["mean"].mul_(self.beta).add_(gradient, alpha=1.0 - self.beta)
            state["second"].mul_(self.beta).add_(
                gradient.square(), alpha=1.0 - self.beta
            )
            state["count"] += 1
            correction = 1.0 - self.beta ** state["count"]
            result[name] = MomentPair(
                mean=state["mean"] / correction,
                second=state["second"] / correction,
            )
        if not result:
            raise RuntimeError(
                "No dense parameter gradients found. With provider='gradient', call "
                "after backward() and before zero_grad()."
            )
        return result

    def state_dict(self) -> dict[str, Any]:
        return {
            "beta": self.beta,
            "moments": {
                name: {
                    "mean": state["mean"].detach().cpu().clone(),
                    "second": state["second"].detach().cpu().clone(),
                    "count": state["count"],
                }
                for name, state in self._moments.items()
            },
        }

    def load_state_dict(self, model: nn.Module, state: dict[str, Any]) -> None:
        parameters = dict(model.named_parameters())
        restored: dict[str, dict[str, Any]] = {}
        for name, value in state.get("moments", {}).items():
            if name not in parameters:
                raise ValueError(f"Unknown parameter in diagnostic state: {name}")
            parameter = parameters[name]
            restored[name] = {
                "mean": value["mean"].to(
                    device=parameter.device, dtype=parameter.dtype
                ),
                "second": value["second"].to(
                    device=parameter.device, dtype=parameter.dtype
                ),
                "count": int(value["count"]),
            }
        self._moments = restored
        self.beta = float(state.get("beta", self.beta))


class AdamMomentProvider(MomentProvider):
    """Read bias-corrected ``exp_avg`` and ``exp_avg_sq`` from Adam state.

    Call ``sample`` after ``optimizer.step()``. Parameters without initialized
    Adam state are skipped. The optimizer remains the sole owner of its moments.
    """

    def __init__(self, optimizer: Optimizer) -> None:
        self.optimizer = optimizer
        self._betas = {
            id(parameter): tuple(group.get("betas", (0.9, 0.999)))
            for group in optimizer.param_groups
            for parameter in group["params"]
        }

    @torch.no_grad()
    def sample(self, model: nn.Module) -> dict[str, MomentPair]:
        result: dict[str, MomentPair] = {}
        for name, parameter in model.named_parameters():
            state = self.optimizer.state.get(parameter)
            if not state or "exp_avg" not in state or "exp_avg_sq" not in state:
                continue
            beta1, beta2 = self._betas[id(parameter)]
            raw_step = state.get("step", 1)
            step = float(raw_step.item()) if isinstance(raw_step, torch.Tensor) else float(raw_step)
            if step <= 0:
                continue
            result[name] = MomentPair(
                mean=state["exp_avg"] / (1.0 - beta1**step),
                second=state["exp_avg_sq"] / (1.0 - beta2**step),
            )
        if not result:
            raise RuntimeError(
                "No Adam exp_avg/exp_avg_sq state found. With provider='adam', "
                "call after optimizer.step() and use an Adam-compatible optimizer."
            )
        return result
