# Reparametrization primitives

ReparametrizableDistributions provides the small numerical kernels used by
BayesianRegressionModels and WarmupHMC: a log-space Dirichlet simplex on a
caller-owned buffer, and scalar partial centering.

## Dirichlet simplex

`dirichlet_log_simplex!` takes a scalar or one concentration per component, which
may itself be a parameter, and writes the logarithms of the weights:

```julia
using ReparametrizableDistributions
log_weights = zeros(3)
lp, pos = dirichlet_log_simplex!(log_weights, [0.3, -0.2]; alpha=[0.01, 0.5, 2.0])
```

The default sticks are non-centred in the concentration, so a small sampled
concentration forms no funnel with its weights, and the normalized density stays
finite where a weight underflows. `centering=1` gives the centred logistic stick.
Loading ReactiveKernels alongside this package registers the transform for
export. With current ReactiveKernels, also load `ReactiveKernelsJAX` for JAX
or `ReactiveKernelsCpp` for C++ from the same commit as ReactiveKernels.

All concentrations must be positive and finite. The optional `init` keyword
threads `(lp, pos)` through several transforms of one parameter vector. The
output must not alias the input, which is never changed.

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

Version 0.4 removes `lkj_cholesky!`, `simplex!` and `advance!!`. The
[README](https://github.com/nsiccha/ReparametrizableDistributions.jl#migrating-from-03)
shows how `dirichlet_log_simplex!` replaces `simplex!`.
