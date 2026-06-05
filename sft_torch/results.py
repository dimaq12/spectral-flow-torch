from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class DecompositionResult:
    rank: int
    singular: torch.Tensor
    U: torch.Tensor
    Vh: torch.Tensor
    W_pinv: torch.Tensor
    ker: torch.Tensor
    im: torch.Tensor
    condition_number: float

    def summary(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "condition_number": self.condition_number,
            "singular": self.singular.detach().cpu().tolist(),
        }


class InverseResult(tuple):
    """Tuple-compatible inverse result: ``k, error, converged = result``."""

    def __new__(
        cls,
        k: torch.Tensor,
        error: float,
        converged: bool,
        *,
        steps: int = 0,
        n_refresh: int = 0,
        condition_number: float = float("inf"),
        trajectory: torch.Tensor | None = None,
    ):
        obj = super().__new__(cls, (k, error, converged))
        obj.steps = int(steps)
        obj.n_refresh = int(n_refresh)
        obj.condition_number = float(condition_number)
        obj.trajectory = trajectory
        return obj

    @property
    def k(self) -> torch.Tensor:
        return self[0]

    @property
    def error(self) -> float:
        return self[1]

    @property
    def converged(self) -> bool:
        return self[2]

    def summary(self) -> dict[str, Any]:
        return {
            "error": self.error,
            "converged": self.converged,
            "steps": self.steps,
            "n_refresh": self.n_refresh,
            "condition_number": self.condition_number,
        }


@dataclass(frozen=True)
class KappaResult:
    value: torch.Tensor
    method: str
    batch_size: int | None
    device: str
    eigh_count: int
    time_ms: float = 0.0

    def summary(self) -> dict[str, Any]:
        value = self.value.detach().cpu()
        return {
            "value": value.tolist() if value.ndim else float(value),
            "method": self.method,
            "batch_size": self.batch_size,
            "device": self.device,
            "eigh_count": self.eigh_count,
            "time_ms": self.time_ms,
        }


@dataclass(frozen=True)
class TailResult:
    omega: torch.Tensor
    ks: tuple[int, ...]
    alpha: float | None
    beta: float | None
    growth_class: str
    karamata_residual: float | None
    N: int
    assumptions: tuple[str, ...]

    def summary(self) -> dict[str, Any]:
        return {
            "omega": self.omega.detach().cpu().tolist(),
            "ks": self.ks,
            "alpha": self.alpha,
            "beta": self.beta,
            "growth_class": self.growth_class,
            "karamata_residual": self.karamata_residual,
            "N": self.N,
            "assumptions": self.assumptions,
        }


@dataclass(frozen=True)
class TailInverseResult:
    dk: torch.Tensor
    omega_error: float
    spectrum_residual: float
    converged: bool
    n_refresh: int = 0

    def summary(self) -> dict[str, Any]:
        return {
            "omega_error": self.omega_error,
            "spectrum_residual": self.spectrum_residual,
            "converged": self.converged,
            "n_refresh": self.n_refresh,
        }
