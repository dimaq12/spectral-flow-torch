from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

import sft_torch as sft


def _check(name: str, passed: bool, metric: float | int | str, threshold: str) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "metric": metric, "threshold": threshold}


def run_validation(*, include_benchmarks: bool = True) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    fam = sft.families.diagonal(8)
    checks.append(_check("core_diagonal_exact_prediction", bool(torch.allclose(fam.predict(torch.zeros(fam.M)), fam.lam0)), 0.0, "exact"))

    idx = torch.arange(1, 1025, dtype=torch.float64)
    omega_err = torch.max(torch.abs(sft.tail.omega_vec(idx**1.25, (2, 4, 8, 16), require_divisors=True) - sft.tail.omega_theory(1.25, (2, 4, 8, 16))))
    checks.append(_check("omega_power_law_closed_form", float(omega_err) < 1e-12, float(omega_err), "<1e-12"))

    program = sft.operator(sft.topology.ep2_matrix(1.0 - 0.7**2), torch.stack([torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.complex128)]), hermitian=False).compile()
    diag = program.stability_diagnostics(exact=True)
    checks.append(_check("nonselfadjoint_ch_proxy_bounds_exact", diag["C_proxy"] >= diag["C_exact"], diag["C_proxy"] / diag["C_exact"], ">=1"))

    tracked, _perms, overlap = sft.topology.track_projectors(sft.topology.ep2_loop(radius=1e-2, steps=64))
    checks.append(_check("ep_projector_monodromy_swap", sft.topology.endpoint_permutation(tracked) == [1, 0], str(sft.topology.endpoint_permutation(tracked)), "[1, 0]"))
    checks.append(_check("ep_projector_overlap", overlap > 0.95, overlap, ">0.95"))

    if include_benchmarks:
        from .bench import run_core, run_nonhermitian

        core = run_core(n=8, k=3, batch=4, device="cpu", dtype="float64")
        nh = run_nonhermitian(n=4, k=2, batch=2, device="cpu", dtype="float64")
        checks.append(_check("benchmark_core_throughput_positive", core["throughput"] > 0, core["throughput"], ">0"))
        checks.append(_check("benchmark_nonhermitian_reports_proxy", nh["C_proxy"] > 0, nh["C_proxy"], ">0"))

    return {"passed": all(c["passed"] for c in checks), "checks": checks}


def write_reports(payload: dict[str, Any], out_dir: str | Path) -> None:
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    (path / "sft_torch_validation.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = ["# SFT Torch Validation Report", "", f"- overall: `{'PASS' if payload['passed'] else 'FAIL'}`", "", "| Check | Status | Metric | Threshold |", "|---|---:|---:|---|"]
    for c in payload["checks"]:
        lines.append(f"| `{c['name']}` | {'PASS' if c['passed'] else 'FAIL'} | `{c['metric']}` | {c['threshold']} |")
    (path / "SFT_TORCH_VALIDATION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run grouped SFT Torch validation gates.")
    parser.add_argument("--out-dir", default=None, help="Optional directory for JSON/Markdown reports.")
    parser.add_argument("--no-benchmarks", action="store_true", help="Skip benchmark smoke gates.")
    args = parser.parse_args(argv)
    payload = run_validation(include_benchmarks=not args.no_benchmarks)
    if args.out_dir is not None:
        write_reports(payload, args.out_dir)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
