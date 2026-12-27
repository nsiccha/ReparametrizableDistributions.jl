# Changelog

## 0.4.1

- Accumulate vector concentrations in at least Float64 precision in
  `dirichlet_log_simplex!`. With Float16 or Float32 output, rounding a finite
  suffix sum could distort both the log density and the log weights. Narrow
  outputs now use a temporary vector even when the sums fit in range.

## 0.4.0

- **Breaking:** remove `lkj_cholesky!`, `simplex!` and `advance!!`, which
  BayesianRegressionModels and WarmupHMC no longer call. The README shows how
  `dirichlet_log_simplex!` replaces `simplex!`. `dirichlet_log_simplex!`,
  `PartiallyCentered` and `reparam` are unchanged.
- Drop the Distributions and LinearAlgebra dependencies.

## 0.3.6

- Return the density in at least Float64 from `lkj_cholesky!` and
  `dirichlet_log_simplex!` for every `init`, as `simplex!` already does.
  A start such as `(0, 0)` or `(0f0, 0)` made both allocate and return a
  type that depended on the number of components.
- Restore C++ emission of `dirichlet_log_simplex!` through ReactiveKernels,
  which 0.3.5 broke.
- Support a vector of concentrations in JAX and C++ emission. Only a scalar
  was accepted before.

## 0.3.5

- Avoid concentration overflow in `simplex!`, `dirichlet_log_simplex!` and
  `lkj_cholesky!` for integer and narrow floating-point inputs. Preserve
  accuracy near uniform weights in `simplex!` and near zero correlations
  in `lkj_cholesky!` at high concentration.

## 0.3.4

- Support ReactiveKernels 0.2 in the optional JAX extension while retaining
  support for the 0.1 series from 0.1.672.

## 0.3.3

- Fix incorrect Dirichlet log weights and densities for unsigned stick
  coordinates and signed integer minima.
- Preserve small coordinates when centering frames coincide or nearly
  coincide. Keep adjacent integer residuals at floating endpoints and scale
  coordinates and gradients even when the exponential alone is out of range.
- Reject infinite `alpha` in `simplex!` and infinite `eta` in `lkj_cholesky!`
  with `DomainError` before reading coordinates or modifying output.

## 0.3.2

- Add an optional ReactiveKernels extension for JAX emission of
  `dirichlet_log_simplex!(log_weights, x; alpha=a)`. A learned scalar concentration
  and the stick coordinates remain differentiable through the normalized density
  and the written log weights, including where a weight underflows.

## 0.3.1

- Fix integer overflow and mixed-precision scratch storage in log-simplex
  concentration sums, and preserve derivatives through floating-point centering
  at zero. Existing Float64 calls retain their allocation-free storage path.
- Add `dirichlet_log_simplex!(log_values, x; alpha, centering=0, init)` for a
  Dirichlet whose concentration is a model parameter. It writes `log w` of the
  simplex from `K-1` coordinates, takes a vector or scalar concentration, and
  returns the Dirichlet log density plus log Jacobian, normalizer included,
  threaded through `(lp, pos)`. The default stick frame is fully non-centred,
  `logit V_k = log σ(s_k)/a_k - log σ(-s_k)/b_k`, which removes the funnel
  between a weight and a small sampled concentration. `centering` takes a
  number or a function of the concentration (`1` is the centred logistic stick).
  The density is accumulated per stick without forming the weights, so it stays
  finite and exact where they underflow, and it is differentiable in the
  concentration. This matches StanBlocks' `dirichlet_stick_log_simplex` /
  `dirichlet_stick_lpdf`.

## 0.3.0

Breaking rebuild as the reparametrization primitives used by BayesianRegressionModels
and WarmupHMC:

- Retain `advance!!` for read-only parameter views.
- Add `lkj_cholesky!(L, x; eta, init)` and `simplex!(values, x; alpha, init)`.
  Both accept caller-owned output storage, leave inputs unchanged, and return
  the accumulated `(lp, pos)`.
- Add `PartiallyCentered` and both scalar `reparam` forms, including coordinate
  gradient transport. Preserve the nonzero derivative at a zero centered residual.
- Accumulate remaining Cholesky row norms and simplex sticks in log space.
  Cholesky entries are differentiable at zero correlations, and saturated
  correlations/sticks no longer cause cancellation-driven infinite densities.
  The old `log_abs_tanh`/`log_square_tanh` helpers are no longer needed.
- Remove the unused `FusedTransform` hierarchy, `fused_logdensity`, `constrain`,
  `nparams`, `NormalTransform`, `LKJCholeskyTransform`, `AffineNormalTransform`,
  `CorrelatedEffectsTransform`, `scales_from_cholesky`, and the old web gallery.
- Replace the gallery-linked tests with package tests, including independent
  density/Jacobian checks, parity with BRM, and Enzyme regression tests.

The Cholesky density preserves BRM's convention: the LKJ normalizer and the
constant partial-correlation rescaling Jacobian are omitted. It is proportional
for fixed dimension and concentration; the simplex density includes its normalizer.
