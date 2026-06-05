# SFT Torch Theory Coverage Matrix

This document maps the proof/stand files in `/home/dima/FA/theory` and
`/home/dima/FA/commonOperators` to the Torch implementation, tests, and release
status in this package.

Status legend:

- `covered`: implemented and guarded by tests.
- `partial`: implemented but still limited in dimension, scope, or API surface.
- `diagnostic`: intentionally available only as an optional/off-hot-path tool.
- `out-of-scope`: not claimed by the current package.

## Non-Self-Adjoint Theory

| Source | Status | Implementation | Gates |
|---|---|---|---|
| `theory/nonselfadjoint_hessian_formula.py` | covered | `sft_torch/hessian.py` | `tests/test_theory_nonselfadjoint_coverage.py`, `tests/test_nonhermitian_core.py` |
| `theory/nonselfadjoint_ch_estimator.py` | covered | `sft_torch/hessian.py`, `sft_torch/program.py` | `tests/test_theory_nonselfadjoint_coverage.py`, `tests/test_ch_estimator.py` |
| `theory/nonselfadjoint_theoremF_bound.py` | covered | `sft_torch/program.py`, `sft_torch/core.py` | `tests/test_theory_nonselfadjoint_coverage.py`, `tests/test_theorem_f_nonhermitian.py` |
| `theory/nonselfadjoint_branch_tracking.py` | covered | `sft_torch/topology.py` | `tests/test_branch_tracking.py`, `tests/test_theory_topology_coverage.py` |
| `theory/ep_puiseux_inverse.py` | covered | `sft_torch/ep.py`, `sft_torch/algebra.py` | `tests/test_theory_ep_jordan_coverage.py`, `tests/test_ep_jordan_puiseux.py` |
| `theory/extended_nonselfadjoint_stands.py` | partial | `sft_torch/diagnostics.py`, `sft_torch/topology.py`, `sft_torch/algebra.py` | `tests/test_theory_ep_jordan_coverage.py`, `tests/test_optional_diagnostics.py` |
| `theory/nonselfadjoint_pseudospectrum_dashboard.py` | diagnostic | `sft_torch/diagnostics.py` | `tests/test_optional_diagnostics.py` |
| `theory/nonselfadjoint_wow_dashboard.py` | diagnostic | `sft_torch/diagnostics.py` | `tests/test_optional_diagnostics.py` |
| `theory/reproduce_all.py` | covered | `sft_torch/validate.py` | `tests/test_validation_harness.py` |

## CommonOperators / Omega Theory

| Source | Status | Implementation | Gates |
|---|---|---|---|
| `commonOperators/production_validation.py` | covered | `sft_torch/tail.py` | `tests/test_tail_commonoperators.py`, `tests/test_tail_production_coverage.py` |
| `commonOperators/omega_convergence_rates.py` | covered | `sft_torch/tail.py` | `tests/test_tail_convergence_rates.py` |
| `commonOperators/omega_composition_stress.py` | covered | `sft_torch/tail.py` | `tests/test_tail_composition_stress.py` |
| `commonOperators/sft_omega_integration.py` | covered | `sft_torch/program.py`, `sft_torch/tail.py` | `tests/test_sft_omega_integration.py`, `tests/test_sft_omega_jacobian.py` |
| `commonOperators/w_to_omega_jacobian.py` | covered | `sft_torch/program.py` | `tests/test_sft_omega_jacobian.py` |
| `commonOperators/jacobian_quadratic_proof.py` | covered | `sft_torch/program.py` | `tests/test_sft_omega_jacobian.py` |
| `commonOperators/*codec*.py` | partial | `sft_torch/codec.py` | `tests/test_core_api.py` |

## Data Lifts And Graph Semantics

| Feature | Status | Implementation | Gates |
|---|---|---|---|
| Undirected graph Laplacian | covered | `sft_torch/api.py`, `sft_torch/families.py` | `tests/test_real_data_views.py` |
| Normalized undirected graph Laplacian | covered | `sft_torch/api.py` | `tests/test_graph_batch_lifts.py` |
| Directed graph Laplacian | covered as explicit non-Hermitian lift | `sft_torch/api.py` | `tests/test_graph_batch_lifts.py` |
| Multi-slice grid batch | covered as explicit batch modes | `sft_torch/api.py` | `tests/test_graph_batch_lifts.py` |
| Video/grid temporal modes | partial | `sft_torch/api.py` | `tests/test_graph_batch_lifts.py` |

## Release Policy

Features move from `experimental` to `production-covered` only when they have:

1. a corresponding implementation path,
2. positive controls,
3. negative controls where applicable,
4. finite-N or stability tolerance gates,
5. documentation in this matrix.

Pseudospectrum and numerical-range dashboards remain optional diagnostics by
design and are not called from hot-path methods such as `SpectralProgram.explain()`.
