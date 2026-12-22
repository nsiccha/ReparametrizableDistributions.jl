# Reparametrization primitives

ReparametrizableDistributions provides the small numerical kernels used by
BayesianRegressionModels and WarmupHMC. Version 0.3 replaces the old transform
hierarchy and gallery with explicit functions on caller-owned buffers.

## Covariance Cholesky factors

```julia
using ReparametrizableDistributions, LinearAlgebra
L = LowerTriangular(zeros(2, 2))
lp, pos = lkj_cholesky!(L, [0.2, -0.1, 0.4]; eta=1.0)
```

For row `i`, the first coordinate is a log scale with a standard normal prior.
The remaining coordinates become partial correlations `tanh(xij / sqrt(n-j))`.
Each off-diagonal entry is the partial correlation times the row scale and
remaining row norm; the diagonal completes that norm. The remaining squared
norm is accumulated in log space, avoiding subtraction near unit correlation.

The result includes the log-scale priors and correlation Jacobian. The LKJ
normalizer and constant correlation-rescaling Jacobian are omitted, preserving
BRM's convention for fixed `eta` and dimension. This API is not a normalized
density for inferring `eta`.

Only the lower triangle of `L` is written. Matrix views are supported. Inputs
must not alias output storage; input vectors are never changed.

## Simplexes

```julia
weights = zeros(3)
lp, pos = simplex!(weights, [0.3, -0.2]; alpha=1.0)
```

At step `i`, the logit is shifted by `log(K-i)` so zero inputs give uniform
weights. Both portions of the remaining stick are evaluated in log space.
The returned value includes the symmetric Dirichlet normalizer and Jacobian.

When the concentration is itself a parameter, use `dirichlet_log_simplex!`. It
takes a scalar or one concentration per component and writes the logarithms of
the weights:

```julia
log_weights = zeros(3)
lp, pos = dirichlet_log_simplex!(log_weights, [0.3, -0.2]; alpha=[0.01, 0.5, 2.0])
```

The default sticks are non-centred in the concentration, so a small sampled
concentration forms no funnel with its weights, and the normalized density stays
finite where a weight underflows. `centering=1` gives the centred logistic stick.
Loading ReactiveKernels alongside this package also lets its JAX and C++ emitters
translate the transform.

All concentrations must be positive and finite. The three mutating transforms
thread `(lp, pos)` through the optional `init` keyword.

## Partial centering

```julia
source, target = PartiallyCentered(0.0), PartiallyCentered(1.0)
logjac, y = reparam(target, source, 0.5, 2.0, log(3.0))
```

A coordinate with centering `c` is `c*loc + exp(c*log_scale)*z`. Therefore
`reparam` computes `logjac = (target.c-source.c)*log_scale` and
`y = target.c*loc + (x-source.c*loc)*exp(logjac)`. Plain multiplication preserves
the nonzero derivative when the centered residual is exactly zero.

The overload accepting `g` returns `g/exp(logjac)` as a third value. This is
coordinate-gradient transport with fixed location and scale. Adaptive centering
selection and differentiation of parameter-dependent locations/scales stay in
the consumer.

## Migration

Use `lkj_cholesky!` in place of `LKJCholeskyTransform` plus `fused_logdensity`.
Use `PartiallyCentered` and `reparam` for the scalar affine map, and
Distributions.jl for normal log densities. The unused transform wrappers,
`constrain`, `nparams`, and web gallery were removed in 0.3.0.
