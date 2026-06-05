from __future__ import annotations

from . import algebra, diagnostics, ep, families, tail, topology
from .api import graph, grid, operator, sequence, tokens
from .codec import SpectralCodec
from .core import BiorthogonalState, KernelState, OperatorFamily, ReferenceState
from .program import ExecutionPlan, OperatorSpec, SpectralProgram
from .results import (
    DecompositionResult,
    InverseResult,
    KappaResult,
    TailInverseResult,
    TailResult,
)

__version__ = "0.2.0"


def compile(data, *, topology: str = "auto", lift: str = "auto", target=None, **kw) -> SpectralProgram:
    """Convenience compiler. Prefer explicit ``sft.grid(...).laplacian()`` in production."""
    if topology == "auto":
        try:
            import torch

            x = torch.as_tensor(data)
            if x.ndim == 1:
                topology = "sequence"
            elif x.ndim >= 2:
                topology = "grid"
            else:
                topology = "sequence"
        except Exception:
            topology = "sequence"
    if topology == "sequence":
        builder = sequence(data).fourier_bands() if lift in ("auto", "fourier", "fourier_bands") else sequence(data).fourier_bands()
    elif topology == "grid":
        builder = grid(data).laplacian() if lift in ("auto", "laplacian") else grid(data).patch_covariance()
    else:
        raise ValueError(f"compile convenience does not support topology={topology!r}; use explicit constructor")
    return builder.compile(target, **kw)


def kappa(data, *, topology: str = "auto", lift: str = "auto", device=None, **kw):
    return compile(data, topology=topology, lift=lift, target=device).kappa(**kw)


def rank(data, *, topology: str = "auto", lift: str = "auto", device=None, **kw) -> int:
    return compile(data, topology=topology, lift=lift, target=device).family.W_rank


def codec(data, *, topology: str = "auto", lift: str = "auto", device=None, **kw) -> SpectralCodec:
    return compile(data, topology=topology, lift=lift, target=device, **kw).codec()


def embed(data, *, topology: str = "auto", lift: str = "auto", device=None, **kw):
    # Minimal v1: spectral coordinates are eigenvectors.
    program = compile(data, topology=topology, lift=lift, target=device, **kw)
    return program.vecs


def audio(signal, **meta):
    return sequence(signal, **meta)


def image(pixels, **meta):
    return grid(pixels, **meta)


def video(frames, **meta):
    return grid(frames, **meta)


def text(corpus, **meta):
    return tokens(text=corpus, **meta)


__all__ = [
    "__version__",
    "OperatorFamily",
    "ReferenceState",
    "BiorthogonalState",
    "KernelState",
    "OperatorSpec",
    "ExecutionPlan",
    "SpectralProgram",
    "SpectralCodec",
    "DecompositionResult",
    "InverseResult",
    "KappaResult",
    "TailResult",
    "TailInverseResult",
    "families",
    "algebra",
    "diagnostics",
    "topology",
    "ep",
    "tail",
    "sequence",
    "grid",
    "graph",
    "tokens",
    "operator",
    "compile",
    "kappa",
    "rank",
    "codec",
    "embed",
    "audio",
    "image",
    "video",
    "text",
]
