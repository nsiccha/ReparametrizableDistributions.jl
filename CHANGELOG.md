# Changelog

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
