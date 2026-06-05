from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import torch

import sft_torch as sft


def _dtype(name: str):
    return getattr(torch, name)


def _device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    return torch.device(requested)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak_memory(device: torch.device) -> int | None:
    if device.type != "cuda":
        return None
    return int(torch.cuda.max_memory_allocated(device))


def _metrics(program, *, suite: str, time_ms: float, batch: int | None = None, eigh_count: int = 1, svd_count: int = 1, throughput_items: int | None = None, accuracy: float | None = None) -> dict[str, Any]:
    return {
        "suite": suite,
        "time_ms": time_ms,
        "device": str(program.device),
        "dtype": str(program.dtype).replace("torch.", ""),
        "batch": batch,
        "N": program.N,
        "M": program.M,
        "eigh_count": eigh_count,
        "svd_count": svd_count,
        "basis_kind": program.family.basis_kind,
        "materialized_elements": program.family.materialized_elements,
        "peak_memory": _peak_memory(torch.device(program.device)),
        "throughput": None if throughput_items is None else throughput_items / max(time_ms / 1000.0, 1e-12),
        "accuracy": accuracy,
        "plan": program.explain(),
    }


def run_core(*, n: int, k: int, batch: int, device: str, dtype: str) -> dict:
    dev = _device(device)
    dt = _dtype(dtype)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    fam = sft.families.random(n, k, seed=42, device=dev, dtype=dt)
    prog = sft.operator(fam.A0, fam._basis_backend.stack).compile(dev, dtype=dt, batch=batch)
    DK = torch.randn(batch, prog.M, dtype=prog.dtype, device=prog.device)
    pred = prog.predict_many(DK)
    _sync(dev)
    time_ms = (time.perf_counter() - t0) * 1000.0
    out = _metrics(prog, suite="core", time_ms=time_ms, batch=batch, throughput_items=int(pred.numel()))
    out.update({
        "predict_many_shape": tuple(pred.shape),
        "tail": prog.tail().summary(),
    })
    return out


def run_grid(*, n: int, batch: int, device: str, dtype: str) -> dict:
    dev = _device(device)
    dt = _dtype(dtype)
    side = max(2, int(n))
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    x = torch.rand(side, side, dtype=dt, device=dev)
    prog = sft.grid(x).laplacian(weight=0.3).compile(dev, dtype=dt, batch=batch)
    kappa = prog.kappa()
    _sync(dev)
    time_ms = (time.perf_counter() - t0) * 1000.0
    out = _metrics(prog, suite="grid", time_ms=time_ms, batch=batch, eigh_count=kappa.eigh_count, throughput_items=prog.N)
    out.update({
        "kappa": kappa.summary(),
        "tail": prog.tail().summary(),
    })
    return out


def _path_edges(n: int) -> torch.Tensor:
    src = torch.arange(0, n - 1, dtype=torch.long)
    dst = torch.arange(1, n, dtype=torch.long)
    return torch.stack([src, dst])


def run_graph(*, n: int, k: int, batch: int, device: str, dtype: str) -> dict:
    dev = _device(device)
    dt = _dtype(dtype)
    n = max(int(n), 2)
    if k > 0:
        n = max(n, k + 1)
    edge_index = _path_edges(n)
    if k > 0:
        edge_index = edge_index[:, : min(k, edge_index.shape[1])]
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    prog = sft.graph(edge_index, n=n).laplacian().compile(dev, dtype=dt, batch=batch)
    weights = torch.ones(prog.M, dtype=prog.dtype) * 1.05
    predicted = prog.predict_weights(weights)
    _sync(dev)
    time_ms = (time.perf_counter() - t0) * 1000.0
    out = _metrics(prog, suite="graph", time_ms=time_ms, batch=batch, throughput_items=int(predicted.numel()))
    out.update({
        "predicted": prog.predict_weights(weights).detach().cpu().tolist(),
    })
    return out


def run_tail(*, n: int, k: int, device: str, dtype: str) -> dict:
    dev = _device(device)
    dt = _dtype(dtype)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    idx = torch.arange(1, int(n) + 1, device=dev, dtype=dt)
    lam = idx**1.25
    ks = tuple(v for v in (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32) if v <= max(k, 2))
    result = sft.tail.tail_result(lam, ks=ks, strict=False)
    _sync(dev)
    time_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "suite": "tail",
        "time_ms": time_ms,
        "device": str(dev),
        "dtype": dtype,
        "batch": None,
        "N": int(n),
        "M": len(ks),
        "eigh_count": 0,
        "svd_count": 0,
        "basis_kind": "none",
        "materialized_elements": 0,
        "peak_memory": _peak_memory(dev),
        "throughput": int(n) / max(time_ms / 1000.0, 1e-12),
        "accuracy": float(abs((result.alpha or 0.0) - 1.25)),
        "tail": result.summary(),
    }


def run_nonhermitian(*, n: int, k: int, batch: int, device: str, dtype: str) -> dict:
    dev = _device(device)
    real_dt = _dtype(dtype)
    complex_dt = torch.complex128 if real_dt == torch.float64 else torch.complex64
    n = max(2, int(n))
    k = max(1, int(k))
    batch = max(1, int(batch))
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    if n == 2:
        model = "ep2"
        z = torch.tensor(0.25 + 0.0j, dtype=complex_dt, device=dev)
        A0 = sft.topology.ep2_matrix(z).to(device=dev, dtype=complex_dt)
        base_basis = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=complex_dt, device=dev)
        basis = torch.stack([base_basis * (1.0 / (j + 1)) for j in range(k)])
    else:
        model = "random_stable_nonnormal"
        gen = torch.Generator(device="cpu").manual_seed(1234)
        diag = torch.linspace(0.5, 2.5, n, dtype=real_dt).to(complex_dt)
        A0 = torch.diag(diag).to(dev)
        upper = torch.triu(torch.ones((n, n), dtype=complex_dt, device=dev), diagonal=1)
        nonnormal_scale = torch.tensor(0.03 + 0.02j, dtype=complex_dt, device=dev)
        A0 = A0 + nonnormal_scale * upper / max(n, 1)
        basis_parts = []
        for _ in range(k):
            real = torch.randn(n, n, generator=gen, dtype=real_dt).to(dev)
            imag = torch.randn(n, n, generator=gen, dtype=real_dt).to(dev)
            basis_parts.append(torch.complex(real, imag).to(complex_dt) / (n * max(k, 1)))
        basis = torch.stack(basis_parts)
    t0 = time.perf_counter()
    prog = sft.operator(A0, basis, hermitian=False).compile(dev, dtype=complex_dt, batch=batch)
    DK = torch.full((batch, prog.M), 1e-3, dtype=prog.dtype, device=prog.device)
    pred_many = prog.predict_many(DK)
    dk = DK[0]
    pred = pred_many[0]
    exact_raw = prog.spectrum(dk)
    remaining = list(range(exact_raw.numel()))
    ordered_exact = []
    for value in pred:
        distances = torch.abs(exact_raw[remaining] - value)
        local = int(torch.argmin(distances).detach().cpu())
        ordered_exact.append(exact_raw[remaining.pop(local)])
    exact = torch.stack(ordered_exact)
    if model == "ep2":
        mats = sft.topology.ep2_loop(radius=1e-2, steps=max(16, min(n * 32, 256))).to(device=dev, dtype=complex_dt)
    else:
        ts = torch.linspace(0.0, 1e-2, max(3, min(n, 32)), dtype=real_dt, device=dev).to(complex_dt)
        mats = torch.stack([A0 + t * basis[0] for t in ts])
    _tracked, _perms, overlap = sft.topology.track_projectors(mats)
    exact_mode = n <= 32 and k <= 8
    diag = prog.stability_diagnostics(exact=exact_mode)
    refreshes = prog.refresh_bound(path_length=0.02, epsilon=1e-6, mode="proxy")
    _sync(dev)
    time_ms = (time.perf_counter() - t0) * 1000.0
    out = _metrics(prog, suite="nonhermitian", time_ms=time_ms, batch=batch, eigh_count=2 + mats.shape[0] * 2, throughput_items=int(pred_many.numel()))
    out.update(
        {
            "model": model,
            "prediction_error": float(torch.linalg.vector_norm(pred - exact).detach().cpu()),
            "branch_tracking": "projector",
            "min_projector_overlap": overlap,
            "C_proxy": diag["C_proxy"],
            "C_exact": diag.get("C_exact"),
            "ch_mode": "exact+proxy" if exact_mode else "proxy",
            "K_bio": diag["K_bio"],
            "min_gap": diag["min_gap"],
            "refresh_count": refreshes,
        }
    )
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", nargs="?", default="core", choices=["core", "grid", "graph", "tail", "nonhermitian"])
    parser.add_argument("--n", "--N", dest="n", type=int, default=32)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    parser.add_argument("--json", action="store_true", help="emit compact JSON")
    parser.add_argument("--output", type=Path, help="optional path for benchmark JSON")
    args = parser.parse_args(argv)
    runners = {
        "core": lambda: run_core(n=args.n, k=args.k, batch=args.batch, device=args.device, dtype=args.dtype),
        "grid": lambda: run_grid(n=args.n, batch=args.batch, device=args.device, dtype=args.dtype),
        "graph": lambda: run_graph(n=args.n, k=args.k, batch=args.batch, device=args.device, dtype=args.dtype),
        "tail": lambda: run_tail(n=args.n, k=args.k, device=args.device, dtype=args.dtype),
        "nonhermitian": lambda: run_nonhermitian(n=args.n, k=args.k, batch=args.batch, device=args.device, dtype=args.dtype),
    }
    result = runners[args.suite]()
    payload = json.dumps(result, separators=(",", ":") if args.json else None, indent=None if args.json else 2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
