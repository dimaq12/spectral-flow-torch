# Non-Hermitian / EP Roadmap

`sft_torch` `0.1.0` shipped with a Hermitian / real-symmetric production default.
The repository now includes a theory-coverage expansion that gates a focused
non-self-adjoint stack against the local `theory` stands. This roadmap tracks
what is covered and what remains future work.

Source of truth:

- `/home/dima/FA/theory/TORCH_INTEGRATION_HANDOFF.md`
- `/home/dima/FA/theory/proof_nonselfadjoint_spectral_flow.md`
- `/home/dima/FA/theory/nonselfadjoint_hessian_formula.py`
- `/home/dima/FA/theory/nonselfadjoint_theoremF_bound.py`
- `/home/dima/FA/theory/ep_puiseux_inverse.py`
- `/home/dima/FA/sft/tests/test_nonhermitian_core.py`
- `/home/dima/FA/sft/tests/test_ep_topology.py`
- `/home/dima/FA/sft/tests/test_jordan_fuse.py`

## Guardrail

Do not implement this by blindly applying autograd through `torch.linalg.eig`.
Near exceptional points, the correct coordinates are Puiseux/Jordan coordinates,
not raw eigenvalue derivatives.

## Stage 0: Standalone Torch Bridge

Status: covered.

- Reproduce biorthogonal Hellmann-Feynman `W_ij = L_i^* B_j R_i` in a standalone
  Torch script.
- Validate against NumPy `sft` on PT-symmetric and generic non-normal families.
- Add finite-difference gates for biorthogonal `W` and Hessian.
- Prove that sorted complex eigenvalues are not used as branches.

Exit gates:

- PT biorthogonal `W` parity below `1e-10`.
- Biorthogonal Hessian finite-difference relative error near `1e-6`.
- Hessian blow-up near EP reproduced.

## Stage 1: Package Biorthogonal Core

Status: covered.

- `OperatorFamily(..., hermitian=False)` or a separate `NonHermitianOperatorFamily`.
- Store right eigenvectors, left eigenvectors, and normalization `L^* R = I`.
- Compute complex `W` with `L_i^* B_j R_i`.
- Expose branch IDs separately from sorted eigenvalue order.

Exit gates:

- Existing Hermitian tests unchanged.
- Non-Hermitian parity tests pass against NumPy `sft`.
- Complex dtype behavior is documented and tested.

## Stage 2: Branch Tracking And Topology

Status: covered for small/medium paths and deterministic fallback.

- Add overlap/Hungarian branch tracking for EP-free paths.
- Port EP loop winding checks.
- Port exceptional-point atlas smoke tests.
- Keep tail/Omega usage explicit: Omega applies after a valid branch/tail
  selection, not after arbitrary complex sorting.

Exit gates:

- EP2 winding near `0.5`.
- EP4 Puiseux exponent near `0.25`.
- Branch tracking beats naive sorting on crossing examples.

## Stage 3: Puiseux/Jordan Inverse

Status: covered for explicit local EP charts.

- Add local EP models where `lambda ~ z^(1/q)`.
- Implement inverse in `lambda^q` coordinates.
- Port Jordan fuse/fingerprint tests from NumPy `sft`.

Exit gates:

- Puiseux inverse max relative error near machine precision.
- Naive linear inverse failure reproduced as a negative control.

## Stage 4: Conditioned Continuation And Predict-Only Autograd

Status: covered for proxy/exact gates and local continuation.

- Expose `gap`, `K_bio`, reduced-resolvent proxies, and `C_H'`.
- Add step-size rule `h <= sqrt(2 epsilon / C_H')`.
- Add refresh-bound estimates for continuation/inverse.
- Implement `autograd="predict_only"`: gradients through frozen local `W`, not
  through the eigensolver near degeneracies or EPs.

Exit gates:

- Local error divided by epsilon stays below the target bound.
- Refresh complexity grows near EP as predicted.
- Segmented refresh beats naive one-step prediction.
- Predict-only autograd matches analytic local gradients away from EP.

## Remaining Roadmap

- Fully automatic global EP-safe inverse workflows that detect and select EP
  charts without user-provided local coordinates.
- Large-scale branch tracking beyond the current exact/Hungarian-small and
  greedy fallback policy.
- Pseudospectrum/numerical-range dashboards as richer report artifacts and
  visualizations, still outside hot paths.
- CUDA validation on real GPU hardware for non-Hermitian benchmarks.

## Release Policy

Non-Hermitian features should be described by their gate level:

- coverage-gated: biorthogonal W/Hessian/proxy, projector tracking, local
  Puiseux/Jordan helpers, conditioned continuation;
- diagnostic: pseudospectrum and numerical-range dashboards;
- roadmap: fully automatic global EP-safe inverse and large-scale tracking.
