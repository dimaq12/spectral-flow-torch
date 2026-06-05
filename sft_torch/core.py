from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .basis import BasisBackend, as_tensor, make_basis_backend
from .results import DecompositionResult, InverseResult


@dataclass(frozen=True)
class ReferenceState:
    k_ref: torch.Tensor
    lam: torch.Tensor
    vecs: torch.Tensor


@dataclass(frozen=True)
class BiorthogonalState:
    k_ref: torch.Tensor
    lam: torch.Tensor
    left_vecs: torch.Tensor
    right_vecs: torch.Tensor
    overlap: torch.Tensor


@dataclass(frozen=True)
class KernelState:
    W: torch.Tensor
    W_pinv: torch.Tensor
    rank: int
    singular: torch.Tensor


def _default_dtype(dtype=None):
    if dtype is None:
        return torch.float64
    if isinstance(dtype, str):
        return getattr(torch, dtype)
    return dtype


class OperatorFamily:
    """Torch-native parametric operator family ``A(k)=A0+sum_j k_j B_j``."""

    def __init__(
        self,
        A0,
        basis,
        *,
        device: str | torch.device | None = None,
        dtype=None,
        svd_tol: float | None = None,
        hermitian: bool = True,
    ):
        self.hermitian = bool(hermitian)
        dtype = _default_dtype(dtype)
        if not self.hermitian and dtype in (torch.float16, torch.float32, torch.float64):
            dtype = torch.complex128 if dtype == torch.float64 else torch.complex64
        self.A0 = as_tensor(A0, device=device, dtype=dtype)
        if self.A0.ndim != 2 or self.A0.shape[0] != self.A0.shape[1]:
            raise ValueError("A0 must be a square matrix")
        if not torch.isfinite(self.A0).all():
            raise ValueError("A0 contains NaN or Inf")
        self.N = int(self.A0.shape[0])
        self.device = self.A0.device
        self.dtype = self.A0.dtype
        self._basis_backend = make_basis_backend(basis, N=self.N, device=self.device, dtype=self.dtype)
        self.M = int(self._basis_backend.M)
        self.svd_tol = svd_tol
        self.reference: ReferenceState | None = None
        self.biorthogonal: BiorthogonalState | None = None
        self.kernel_state: KernelState | None = None
        self.set_reference(self.A0, k0=torch.zeros(self.M, device=self.device, dtype=self.dtype))

    @property
    def basis_kind(self) -> str:
        return self._basis_backend.kind

    @property
    def materialized_elements(self) -> int:
        return self._basis_backend.materialized_elements

    @property
    def lam0(self) -> torch.Tensor:
        return self.reference.lam

    @property
    def vecs(self) -> torch.Tensor:
        return self.reference.vecs

    @property
    def right_vecs(self) -> torch.Tensor:
        return self.reference.vecs

    @property
    def left_vecs(self) -> torch.Tensor | None:
        return None if self.biorthogonal is None else self.biorthogonal.left_vecs

    @property
    def W(self) -> torch.Tensor:
        return self.kernel_state.W

    @property
    def W_pinv(self) -> torch.Tensor:
        return self.kernel_state.W_pinv

    @property
    def W_rank(self) -> int:
        return self.kernel_state.rank

    @property
    def W_singular(self) -> torch.Tensor:
        return self.kernel_state.singular

    @property
    def complexity(self) -> float:
        return float(self.W_rank / max(self.N, 1))

    def _check_k(self, k: torch.Tensor, *, name: str = "k") -> torch.Tensor:
        k = as_tensor(k, device=self.device, dtype=self.dtype).reshape(-1)
        if k.shape != (self.M,):
            raise ValueError(f"{name} must have shape ({self.M},), got {tuple(k.shape)}")
        return k

    def build(self, k: torch.Tensor) -> torch.Tensor:
        k = self._check_k(k)
        return self.A0 + self._basis_backend.build_delta(k)

    def eigensystem(self, k: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        A = self.A0 if k is None else self.build(k)
        if self.hermitian:
            return torch.linalg.eigh(A)
        lam, right, _left, _overlap = _eig_biorthogonal(A)
        return lam, right

    def spectrum(self, k: torch.Tensor | None = None) -> torch.Tensor:
        return self.eigensystem(k)[0]

    def set_reference(self, A_ref: torch.Tensor, k0: torch.Tensor | None = None) -> "OperatorFamily":
        A_ref = as_tensor(A_ref, device=self.device, dtype=self.dtype)
        if A_ref.shape != (self.N, self.N):
            raise ValueError(f"A_ref must have shape ({self.N},{self.N}), got {tuple(A_ref.shape)}")
        if k0 is None:
            k0 = torch.zeros(self.M, device=self.device, dtype=self.dtype)
        k0 = self._check_k(k0, name="k0")
        with torch.no_grad():
            if self.hermitian:
                lam, vecs = torch.linalg.eigh(A_ref)
                W = self._basis_backend.kernel(vecs)
                biorthogonal = None
            else:
                lam, vecs, left_vecs, overlap = _eig_biorthogonal(A_ref)
                W = self._basis_backend.biorthogonal_kernel(left_vecs, vecs)
                biorthogonal = BiorthogonalState(k_ref=k0, lam=lam, left_vecs=left_vecs, right_vecs=vecs, overlap=overlap)
            decomp = _decompose_W(W, tol=self.svd_tol)
        self.reference = ReferenceState(k_ref=k0, lam=lam, vecs=vecs)
        self.biorthogonal = biorthogonal
        self.kernel_state = KernelState(
            W=W,
            W_pinv=decomp.W_pinv,
            rank=decomp.rank,
            singular=decomp.singular,
        )
        return self

    def refresh(self, k: torch.Tensor) -> "OperatorFamily":
        k = self._check_k(k)
        return self.set_reference(self.build(k), k0=k)

    def predict(self, dk: torch.Tensor) -> torch.Tensor:
        dk = self._check_k(dk, name="dk")
        return self.lam0 + self.W @ dk

    def predict_at(self, k: torch.Tensor) -> torch.Tensor:
        k = self._check_k(k)
        return self.lam0 + self.W @ (k - self.reference.k_ref)

    def predict_many(self, DK: torch.Tensor) -> torch.Tensor:
        DK = as_tensor(DK, device=self.device, dtype=self.dtype)
        if DK.ndim != 2 or DK.shape[1] != self.M:
            raise ValueError(f"DK must have shape (B,{self.M}), got {tuple(DK.shape)}")
        return self.lam0[None, :] + DK @ self.W.T

    def decompose(self) -> DecompositionResult:
        return _decompose_W(self.W, tol=self.svd_tol)

    def condition_number(self) -> float:
        return self.decompose().condition_number

    def nullspace(self) -> torch.Tensor:
        return self.decompose().ker

    def dense_basis_stack(self) -> torch.Tensor:
        eye = torch.eye(self.M, device=self.device, dtype=self.dtype)
        return torch.stack([self._basis_backend.build_delta(eye[j]) for j in range(self.M)])

    def commutator_norm(self, *, relative: bool = False) -> float:
        """Maximum pairwise basis commutator norm, a Hermitian noncommutativity diagnostic."""
        if self.M < 2:
            return 0.0
        basis = self.dense_basis_stack()
        max_val = basis.new_zeros(())
        max_scale = basis.new_zeros(())
        for i in range(self.M):
            for j in range(i + 1, self.M):
                comm = basis[i] @ basis[j] - basis[j] @ basis[i]
                val = torch.linalg.matrix_norm(comm)
                max_val = torch.maximum(max_val, val)
                if relative:
                    scale = torch.linalg.matrix_norm(basis[i]) * torch.linalg.matrix_norm(basis[j])
                    max_scale = torch.maximum(max_scale, scale)
        if relative:
            max_val = max_val / (max_scale + torch.finfo(max_val.real.dtype).eps)
        return float(max_val.detach().cpu())

    def continue_predict(self, dk: torch.Tensor, *, segments: int = 8, refresh: bool = True) -> torch.Tensor:
        """Segmented first-order prediction with optional W refresh along the path."""
        dk = self._check_k(dk, name="dk")
        segments = int(segments)
        if segments <= 0:
            raise ValueError("segments must be positive")
        temp = OperatorFamily(self.A0, self._basis_backend, device=self.device, dtype=self.dtype, svd_tol=self.svd_tol, hermitian=self.hermitian)
        k = self.reference.k_ref.clone()
        temp.set_reference(self.build(k), k0=k)
        step = dk / float(segments)
        lam = temp.lam0
        for _ in range(segments):
            lam = temp.predict(step)
            k = k + step
            if refresh:
                temp.refresh(k)
        return lam

    def inverse(
        self,
        target_lam: torch.Tensor,
        *,
        steps: int = 20,
        alpha: float = 0.3,
        tol: float = 1e-8,
        refresh: str | bool = "adaptive",
    ) -> InverseResult:
        target = as_tensor(target_lam, device=self.device, dtype=self.dtype).reshape(-1)
        if target.numel() < self.N:
            raise ValueError(f"target spectrum must have at least {self.N} values")
        target = target[: self.N]
        k = self.reference.k_ref.clone()
        history = []
        best_err = float("inf")
        n_refresh = 0
        converged = False
        for step in range(1, steps + 1):
            lam = self.spectrum(k)
            residual = target - lam
            err = float(torch.linalg.vector_norm(residual).detach().cpu())
            history.append(k.clone())
            if err < tol:
                converged = True
                break
            if refresh is True or (refresh == "adaptive" and err > best_err * 0.98 and step > 1):
                self.refresh(k)
                n_refresh += 1
            best_err = min(best_err, err)
            dk = self.W_pinv @ residual
            k = k + float(alpha) * dk
        final_lam = self.spectrum(k)
        final_err = float(torch.linalg.vector_norm(target - final_lam).detach().cpu())
        if final_err < tol:
            converged = True
        trajectory = torch.stack(history) if history else k[None, :]
        return InverseResult(
            k,
            final_err,
            converged,
            steps=len(history),
            n_refresh=n_refresh,
            condition_number=self.condition_number(),
            trajectory=trajectory,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "N": self.N,
            "M": self.M,
            "basis_kind": self.basis_kind,
            "rank": self.W_rank,
            "complexity": self.complexity,
            "condition_number": self.condition_number(),
            "device": str(self.device),
            "dtype": str(self.dtype).replace("torch.", ""),
            "materialized_elements": self.materialized_elements,
            "hermitian": self.hermitian,
        }


def _eig_biorthogonal(A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lam, right = torch.linalg.eig(A)
    if lam.numel() > 1:
        gaps = torch.abs(lam[:, None] - lam[None, :])
        mask = ~torch.eye(lam.numel(), device=lam.device, dtype=torch.bool)
        min_gap = torch.min(gaps[mask])
        gap_tol = torch.finfo(lam.real.dtype).eps * 128 * max(float(torch.max(torch.abs(lam)).detach().cpu()), 1.0)
        if float(min_gap.detach().cpu()) <= gap_tol:
            raise RuntimeError("non-Hermitian eigensystem is repeated/degenerate and may be defective")
    lam_left_raw, left_raw = torch.linalg.eig(A.conj().T)
    remaining = list(range(lam_left_raw.numel()))
    order: list[int] = []
    for value in lam:
        distances = torch.abs(lam_left_raw[remaining].conj() - value)
        local = int(torch.argmin(distances).detach().cpu())
        order.append(remaining.pop(local))
    left = left_raw[:, order].clone()
    overlap = left.conj().T @ right
    for i in range(lam.numel()):
        denom = left[:, i].conj() @ right[:, i]
        if torch.abs(denom) <= torch.finfo(denom.real.dtype).eps * 16:
            raise RuntimeError("left/right eigenvectors are nearly orthogonal; biorthogonal normalization failed")
        left[:, i] = left[:, i] / denom.conj()
    gram = left.conj().T @ right
    if not torch.isfinite(gram).all():
        raise RuntimeError("biorthogonal normalization produced non-finite overlap")
    eye = torch.eye(lam.numel(), device=A.device, dtype=A.dtype)
    tol = torch.finfo(gram.real.dtype).eps * 1024
    if torch.linalg.matrix_norm(gram - eye) > tol * max(lam.numel(), 1):
        raise RuntimeError("biorthogonal normalization failed to produce L^*R ~= I")
    return lam, right, left, gram


def _decompose_W(W: torch.Tensor, tol: float | None = None) -> DecompositionResult:
    U, S, Vh = torch.linalg.svd(W, full_matrices=True)
    if S.numel() == 0:
        rank = 0
        cond = float("inf")
    else:
        threshold = tol if tol is not None else float(torch.finfo(W.dtype).eps * max(W.shape) * S[0])
        rank = int(torch.sum(S > threshold).detach().cpu())
        cond = float((S[0] / S[rank - 1]).detach().cpu()) if rank > 0 else float("inf")
    W_pinv = torch.linalg.pinv(W) if tol is None else torch.linalg.pinv(W, rcond=tol)
    ker = Vh[rank:, :].conj().T if rank < Vh.shape[0] else W.new_empty((W.shape[1], 0))
    im = U[:, :rank] if rank > 0 else W.new_empty((W.shape[0], 0))
    return DecompositionResult(
        rank=rank,
        singular=S,
        U=U,
        Vh=Vh,
        W_pinv=W_pinv,
        ker=ker,
        im=im,
        condition_number=cond,
    )
