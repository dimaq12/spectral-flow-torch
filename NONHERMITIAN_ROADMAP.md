# Non-Hermitian / EP Roadmap

`sft_torch` `0.1.0` is intentionally Hermitian / real-symmetric. This roadmap
tracks the separate future work needed before claiming support for the
non-self-adjoint SFT theory.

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

No package API changes.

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

Add explicit non-Hermitian state without changing Hermitian defaults.

- `OperatorFamily(..., hermitian=False)` or a separate `NonHermitianOperatorFamily`.
- Store right eigenvectors, left eigenvectors, and normalization `L^* R = I`.
- Compute complex `W` with `L_i^* B_j R_i`.
- Expose branch IDs separately from sorted eigenvalue order.

Exit gates:

- Existing Hermitian tests unchanged.
- Non-Hermitian parity tests pass against NumPy `sft`.
- Complex dtype behavior is documented and tested.

## Stage 2: Branch Tracking And Topology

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

- Add local EP models where `lambda ~ z^(1/q)`.
- Implement inverse in `lambda^q` coordinates.
- Port Jordan fuse/fingerprint tests from NumPy `sft`.

Exit gates:

- Puiseux inverse max relative error near machine precision.
- Naive linear inverse failure reproduced as a negative control.

## Stage 4: Conditioned Continuation And Predict-Only Autograd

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

## Release Policy

Non-Hermitian support should land only after Stage 0 gates pass outside the
package. Until then, public docs must describe `sft_torch` as Hermitian /
real-symmetric.
