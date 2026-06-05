# SFT-Torch Release Notes

## 0.1.0

Initial release candidate for the Hermitian / real-symmetric Torch lane of the
Spectral Flow Transform.

PyPI package: `sftransform`
Import package: `sft_torch`
Repository: `https://github.com/dimaq12/spectral-flow-torch`

### Scope

- Torch-native `OperatorFamily` for `A(k) = A0 + sum_j k_j B_j`.
- Hellmann-Feynman kernel `W`, pseudoinverse, rank, nullspace, prediction,
  batched prediction, inverse, and spectral curvature.
- Data-agnostic compiler:
  `DataView -> Lift -> OperatorSpec -> ExecutionPlan -> SpectralProgram`.
- Lifts for sequences, grids, graphs, tokens, and explicit operator families.
- Omega tail diagnostics, strict proof mode for `k | N`, composition laws, and
  `SFT x Omega` integration tests.
- JSON benchmark harness for `core`, `grid`, `graph`, and `tail`.

### Validation

Release checks include:

```bash
python3 -m pytest -m "not slow and not cuda"
python3 -m sft_torch.bench core --json
python3 -m sft_torch.bench tail --N 7680 --json
python3 -m build
```

The local release-readiness suite currently covers public exports, NumPy/SciPy
`sft` parity for Hermitian families, real-data-like fixtures, commonOperators
Omega gates, composition laws, and performance guardrails.

### Known Limitations

- This is not a full Torch port of `sft` 0.3.
- The theory epic adds experimental non-Hermitian support: `hermitian=False`,
  biorthogonal `W`, standalone bridge gates, EP2 winding, Puiseux inverse,
  conditioned continuation diagnostics, and predict-only autograd.
- Full production non-Hermitian workflows are still guarded: robust branch
  tracking, Jordan fusion, and EP-safe inverse workflows remain roadmap items.
- Directed and normalized graph Laplacians intentionally raise
  `NotImplementedError`.
- Multi-slice `grid[B,H,W]` lifts use the first slice in this release.
- CUDA tests are optional and skip when CUDA is unavailable.

## 0.2.0

Theory coverage expansion release.

This repository now includes a coverage pass that maps the proof/stand files in
`theory` and `commonOperators` to Torch implementation and tests.

### Added Coverage

- `THEORY_COVERAGE.md` maps theory/commonOperators stands to modules and tests.
- Non-self-adjoint production gates cover CH proxy, exact Hessian, F-prime
  continuation, PT sweeps, and random stable complex families.
- Branch tracking gates mirror projector-overlap monodromy stands, including
  sorted endpoint negative controls and tracked gap winding.
- EP/Puiseux/Jordan gates cover EP2, EP4, and EP8 companion models, calibrated
  Puiseux inverse, and Jordan fingerprints.
- Optional pseudospectrum and numerical-range diagnostics are available outside
  hot paths.
- Omega/S gates mirror production validation, finite-N convergence rates,
  composition stress laws, and W-to-Omega Jacobian/quadratic residual checks.
- Graph semantics now include normalized undirected Laplacian and explicit
  directed non-Hermitian out-degree Laplacian.
- Grid batch semantics are explicit through `batch_mode="first"`, `"mean"`, and
  `"block"`.
- `sft_torch.validate` / `sftransform-validate` emits grouped JSON/Markdown
  validation reports.
