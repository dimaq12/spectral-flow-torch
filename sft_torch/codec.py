from __future__ import annotations

import torch

from .core import OperatorFamily


class SpectralCodec:
    """One-shot W-codec: ``encode(dk)=W@dk`` and ``decode(y)=W_pinv@y``."""

    def __init__(self, family: OperatorFamily):
        self.family = family

    def encode(self, dk) -> torch.Tensor:
        k = torch.as_tensor(dk, device=self.family.device, dtype=self.family.dtype).reshape(-1)
        if k.shape != (self.family.M,):
            raise ValueError(f"dk must have shape ({self.family.M},), got {tuple(k.shape)}")
        return self.family.W @ k

    def decode(self, y, *, scale: float = 1.0) -> torch.Tensor:
        yy = torch.as_tensor(y, device=self.family.device, dtype=self.family.dtype).reshape(-1)
        if yy.shape != (self.family.N,):
            raise ValueError(f"y must have shape ({self.family.N},), got {tuple(yy.shape)}")
        return float(scale) * (self.family.W_pinv @ yy)

    def roundtrip(self, dk) -> tuple[torch.Tensor, float]:
        x = torch.as_tensor(dk, device=self.family.device, dtype=self.family.dtype).reshape(-1)
        rec = self.decode(self.encode(x))
        err = float((x - rec).abs().amax().detach().cpu())
        return rec, err

    def capacity(self) -> float:
        s = self.family.W_singular
        if s.numel() <= 1:
            return 0.0
        snr = float((s[0] / (s[-1] + 1e-15)).detach().cpu())
        return max(0.0, torch.log2(torch.tensor(1.0 + snr)).item() * self.family.W_rank)
