from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from .codec import SpectralCodec
from .core import OperatorFamily
from .ep import puiseux_inverse_calibrated
from .hessian import cheap_c_h_proxy, hessian_analytic, spectral_curvature, stability_diagnostics
from .results import KappaResult, TailInverseResult
from .tail import omega_vec, tail_result


@dataclass(frozen=True)
class OperatorSpec:
    A0: torch.Tensor
    basis: Any
    topology: str = "operator"
    lift: str = "explicit"
    metadata: dict[str, Any] = field(default_factory=dict)

    def plan(self, *, device=None, dtype=None, batch: int | None = None, autograd: str = "off", precision: str = "safe") -> "ExecutionPlan":
        return ExecutionPlan(spec=self, device=device, dtype=dtype, batch=batch, autograd=autograd, precision=precision)


@dataclass(frozen=True)
class ExecutionPlan:
    spec: OperatorSpec
    device: str | torch.device | None = None
    dtype: Any = None
    batch: int | None = None
    autograd: str = "off"
    precision: str = "safe"

    def compile(self) -> "SpectralProgram":
        family = OperatorFamily(
            self.spec.A0,
            self.spec.basis,
            device=self.device,
            dtype=self.dtype,
            hermitian=bool(self.spec.metadata.get("hermitian", True)),
        )
        return SpectralProgram(family=family, spec=self.spec, plan=self)


class SpectralProgram:
    """Compiled spectral operator program."""

    def __init__(self, *, family: OperatorFamily, spec: OperatorSpec, plan: ExecutionPlan):
        self.family = family
        self.spec = spec
        self.plan = plan

    @property
    def W(self) -> torch.Tensor:
        return self.family.W

    @property
    def W_pinv(self) -> torch.Tensor:
        return self.family.W_pinv

    @property
    def lam0(self) -> torch.Tensor:
        return self.family.lam0

    @property
    def vecs(self) -> torch.Tensor:
        return self.family.vecs

    @property
    def right_vecs(self) -> torch.Tensor:
        return self.family.right_vecs

    @property
    def left_vecs(self) -> torch.Tensor | None:
        return self.family.left_vecs

    @property
    def N(self) -> int:
        return self.family.N

    @property
    def M(self) -> int:
        return self.family.M

    @property
    def device(self):
        return self.family.device

    @property
    def dtype(self):
        return self.family.dtype

    def kernel(self, refresh: bool = False) -> torch.Tensor:
        if refresh:
            self.family.refresh(self.family.reference.k_ref)
        return self.family.W

    def spectrum(self, k=None) -> torch.Tensor:
        return self.family.spectrum(k)

    def eigensystem(self, k=None):
        return self.family.eigensystem(k)

    def predict(self, dk) -> torch.Tensor:
        return self.family.predict(dk)

    def predict_only(self, dk) -> torch.Tensor:
        dk = torch.as_tensor(dk, device=self.device, dtype=self.dtype).reshape(-1)
        if dk.shape != (self.M,):
            raise ValueError(f"dk must have shape ({self.M},), got {tuple(dk.shape)}")
        return self.lam0.detach() + self.W.detach() @ dk

    def predict_only_loss(self, dk, target) -> torch.Tensor:
        pred = self.predict_only(dk)
        target_t = torch.as_tensor(target, device=self.device, dtype=pred.dtype).reshape(-1)
        if target_t.shape != pred.shape:
            raise ValueError(f"target must have shape {tuple(pred.shape)}, got {tuple(target_t.shape)}")
        residual = pred - target_t
        return torch.real(torch.vdot(residual, residual))

    def loss(self, dk, target) -> torch.Tensor:
        if self.plan.autograd == "predict_only":
            return self.predict_only_loss(dk, target)
        if self.plan.autograd != "off":
            raise ValueError(f"unsupported autograd mode: {self.plan.autograd}")
        pred = self.predict(dk)
        target_t = torch.as_tensor(target, device=self.device, dtype=pred.dtype).reshape(-1)
        if target_t.shape != pred.shape:
            raise ValueError(f"target must have shape {tuple(pred.shape)}, got {tuple(target_t.shape)}")
        residual = pred - target_t
        return torch.real(torch.vdot(residual, residual))

    def predict_many(self, DK) -> torch.Tensor:
        return self.family.predict_many(DK)

    def predict_weights(self, weights) -> torch.Tensor:
        w = torch.as_tensor(weights, device=self.device, dtype=self.dtype).reshape(-1)
        if w.shape != (self.M,):
            raise ValueError(f"weights must have shape ({self.M},), got {tuple(w.shape)}")
        base = self.spec.metadata.get("base_weights")
        if base is None:
            base_w = torch.ones(self.M, device=self.device, dtype=self.dtype)
        else:
            base_w = torch.as_tensor(base, device=self.device, dtype=self.dtype).reshape(-1)
        if base_w.shape != (self.M,):
            raise ValueError(f"base_weights must have shape ({self.M},), got {tuple(base_w.shape)}")
        return self.family.predict(w - base_w)

    def inverse(self, target, **kw):
        return self.family.inverse(target, **kw)

    def decompose(self):
        return self.family.decompose()

    def nullspace(self) -> torch.Tensor:
        return self.family.nullspace()

    def commutator_norm(self, *, relative: bool = False) -> float:
        return self.family.commutator_norm(relative=relative)

    def continue_predict(self, dk, *, segments: int = 8, refresh: bool = True) -> torch.Tensor:
        return self.family.continue_predict(dk, segments=segments, refresh=refresh)

    def hessian(self) -> torch.Tensor:
        return hessian_analytic(self.family)

    def stability_diagnostics(self, *, exact: bool = False) -> dict[str, float]:
        out = stability_diagnostics(self.family)
        out["C_proxy"] = cheap_c_h_proxy(self.family)
        if exact:
            out["C_exact"] = self.c_h_prime(mode="exact")
        return out

    def c_h_prime(self, *, mode: str = "exact") -> float:
        if mode == "proxy":
            return cheap_c_h_proxy(self.family)
        if mode != "exact":
            raise ValueError("mode must be 'exact' or 'proxy'")
        H = self.hessian()
        if H.numel() == 0:
            return 0.0
        vals = torch.linalg.matrix_norm(H.reshape(self.N, self.M, self.M), dim=(-2, -1))
        return float(torch.max(vals).detach().cpu())

    def suggested_step(self, epsilon: float, *, mode: str = "proxy") -> float:
        eps = float(epsilon)
        if eps <= 0:
            raise ValueError("epsilon must be positive")
        c_h = self.c_h_prime(mode=mode)
        if c_h <= 0:
            return float("inf")
        return float((2.0 * eps / c_h) ** 0.5)

    def refresh_bound(self, path_length: float, epsilon: float, *, mode: str = "proxy") -> int:
        step = self.suggested_step(epsilon, mode=mode)
        if step == float("inf"):
            return 1
        return max(1, int(torch.ceil(torch.tensor(float(path_length) / step)).item()))

    def conditioned_continue(self, dk, *, epsilon: float = 1e-4, mode: str = "proxy") -> torch.Tensor:
        dk_t = torch.as_tensor(dk, device=self.device, dtype=self.dtype).reshape(-1)
        length = float(torch.linalg.vector_norm(dk_t).detach().cpu())
        segments = self.refresh_bound(length, epsilon, mode=mode)
        return self.continue_predict(dk_t, segments=segments, refresh=True)

    def ep_inverse(self, eigenvalues, *, order: int = 2, scale=1.0) -> torch.Tensor:
        return puiseux_inverse_calibrated(eigenvalues, scale, order=order)

    def kappa(self, method: str = "auto", *, n_pert: int = 3, eps: float = 0.1) -> KappaResult:
        if method == "auto":
            method = "hessian"
        if method == "hessian":
            value = spectral_curvature(self.family)
            return KappaResult(value=value, method=method, batch_size=self.plan.batch, device=str(self.device), eigh_count=1)
        if method == "perturbation":
            gen = torch.Generator(device="cpu").manual_seed(2024)
            W0 = self.W
            vals = []
            for _ in range(n_pert):
                dk = torch.randn(self.M, generator=gen, dtype=self.dtype).to(self.device)
                dk = eps * dk / (torch.linalg.vector_norm(dk) + 1e-15)
                _, V = self.family.eigensystem(dk)
                Wk = self.family._basis_backend.kernel(V)
                vals.append(torch.linalg.matrix_norm(Wk - W0) / float(eps))
            value = torch.stack(vals).mean()
            return KappaResult(value=value, method=method, batch_size=self.plan.batch, device=str(self.device), eigh_count=n_pert + 1)
        raise ValueError(f"unknown kappa method: {method}")

    def tail(self, ks=None, *, strict: bool = False):
        return tail_result(self.lam0, ks=(2, 4, 8, 16) if ks is None else ks, strict=strict)

    def tail_predict(self, dk, ks=None, *, strict: bool = False):
        return tail_result(self.predict(dk), ks=(2, 4, 8, 16) if ks is None else ks, strict=strict)

    def tail_inverse(self, target_omega, ks=None, *, eps: float = 1e-4) -> TailInverseResult:
        ks = (2, 4, 8, 16) if ks is None else tuple(ks)
        base = omega_vec(self.lam0, ks)
        target = torch.as_tensor(target_omega, device=self.device, dtype=self.dtype).reshape(-1)
        if target.shape != base.shape:
            raise ValueError(f"target_omega must have shape {tuple(base.shape)}, got {tuple(target.shape)}")
        cols = []
        eye = torch.eye(self.M, device=self.device, dtype=self.dtype)
        for j in range(self.M):
            om_j = omega_vec(self.predict(eps * eye[j]), ks)
            cols.append((om_j - base) / eps)
        J = torch.stack(cols, dim=1)
        dk = torch.linalg.pinv(J) @ (target - base)
        achieved = omega_vec(self.predict(dk), ks)
        omega_error = float(torch.linalg.vector_norm(achieved - target).detach().cpu())
        spectrum_residual = float(torch.linalg.vector_norm(self.predict(dk) - self.lam0).detach().cpu())
        return TailInverseResult(dk=dk, omega_error=omega_error, spectrum_residual=spectrum_residual, converged=omega_error < 1e-6)

    def omega_jacobian(self, ks=None, *, eps: float = 1e-4) -> torch.Tensor:
        """Finite-difference Jacobian of Omega(predict(dk)) at the current reference."""
        ks = (2, 4, 8, 16) if ks is None else tuple(ks)
        base = omega_vec(self.lam0, ks)
        cols = []
        eye = torch.eye(self.M, device=self.device, dtype=self.dtype)
        h = float(eps)
        if h <= 0:
            raise ValueError("eps must be positive")
        for j in range(self.M):
            cols.append((omega_vec(self.predict(h * eye[j]), ks) - base) / h)
        return torch.stack(cols, dim=1)

    def omega_quadratic_residual(self, dk, ks=None, *, eps: float = 1e-4) -> dict[str, float]:
        dk_t = torch.as_tensor(dk, device=self.device, dtype=self.dtype).reshape(-1)
        if dk_t.shape != (self.M,):
            raise ValueError(f"dk must have shape ({self.M},), got {tuple(dk_t.shape)}")
        ks = (2, 4, 8, 16) if ks is None else tuple(ks)
        base = omega_vec(self.lam0, ks)
        J = self.omega_jacobian(ks, eps=eps)
        linear = base + J @ dk_t
        actual = omega_vec(self.predict(dk_t), ks)
        residual = torch.linalg.vector_norm(actual - linear)
        scale = torch.linalg.vector_norm(dk_t)
        return {
            "residual": float(residual.detach().cpu()),
            "dk_norm": float(scale.detach().cpu()),
            "residual_over_dk2": float((residual / torch.clamp(scale**2, min=torch.finfo(scale.real.dtype).eps)).detach().cpu()),
        }

    def codec(self) -> SpectralCodec:
        return SpectralCodec(self.family)

    def summary(self) -> dict[str, Any]:
        out = self.family.summary()
        out.update({"topology": self.spec.topology, "lift": self.spec.lift, "batch": self.plan.batch})
        return out

    def explain(self) -> dict[str, Any]:
        return {
            "topology": self.spec.topology,
            "lift": self.spec.lift,
            "basis_kind": self.family.basis_kind,
            "device": str(self.device),
            "dtype": str(self.dtype).replace("torch.", ""),
            "batch": self.plan.batch,
            "autograd": self.plan.autograd,
            "precision": self.plan.precision,
            "stability": self.stability_diagnostics(exact=False),
            "warnings": _plan_warnings(self),
        }

    def to_numpy(self) -> dict[str, Any]:
        return {
            "W": self.W.detach().cpu().numpy(),
            "lam0": self.lam0.detach().cpu().numpy(),
            "summary": self.summary(),
        }


def _plan_warnings(program: SpectralProgram) -> list[str]:
    warnings: list[str] = []
    if program.device.type == "cuda" and (program.plan.batch is None or program.plan.batch < 16) and program.N < 512:
        warnings.append("CUDA requested for small single/batch problem; CPU may be faster.")
    if program.dtype == torch.float32:
        warnings.append("float32 rank and pseudoinverse estimates can be unstable.")
    if program.family.basis_kind == "dense" and program.family.materialized_elements > 10_000_000:
        warnings.append("dense basis is large; consider an implicit basis lift.")
    return warnings
