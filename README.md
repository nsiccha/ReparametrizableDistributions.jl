# ReparametrizableDistributions.jl

Small reparametrization primitives shared by BayesianRegressionModels.jl and
WarmupHMC.jl. Version 0.3 replaces the former transform-object API.

```julia
using ReparametrizableDistributions, LinearAlgebra

x = [0.2, -0.1, 0.4]
L = LowerTriangular(zeros(2, 2))
lp, pos = lkj_cholesky!(L, x)  # covariance Cholesky factor, consumes 3 values

weights = zeros(3)
lp, pos = simplex!(weights, [0.3, -0.2])  # simplex, consumes 2 values

source, target = PartiallyCentered(0.0), PartiallyCentered(1.0)
logjac, y = reparam(target, source, 0.5, 2.0, log(3.0))
# y == 3.5, logjac == log(3.0)
```

Both mutating transforms accept `init=(lp, pos)` to consume part of a larger
parameter vector and return the updated pair. Allocate their output buffers
independently from the input. `lkj_cholesky!` accepts a dense matrix, matrix
view, or `LowerTriangular` and writes only the lower triangle.

`lkj_cholesky!` preserves BRM's proportional-density convention: it includes
standard-normal log-scale priors and correlation Jacobians, but omits the LKJ
normalizer and the constant Jacobian of correlation rescaling. Use it with
fixed dimension and `eta`, not to compare or infer `eta`. `simplex!` includes
the symmetric Dirichlet normalizer.

`reparam(target, source, x, g, loc, log_scale)` also returns the coordinate
gradient `g / exp(logjac)` for fixed location and scale. Sampler adaptation,
model grouping, and distribution selection belong to the consumers.

The package also exports read-only parameter views via `advance!!`.

## Migrating from 0.2

Replace `LKJCholeskyTransform`/`fused_logdensity` with `lkj_cholesky!` on your
own output buffer. For scalar partial centering, replace `AffineNormalTransform`
with `PartiallyCentered` and `reparam`; evaluate any needed normal density
with Distributions.jl. The remaining transform wrappers and gallery are removed.

Consumers require `[compat] ReparametrizableDistributions = "0.3"`. Until
registration, pin the approved 0.3.0 commit on the repository's `dev` branch
using a git source; a version in Project.toml alone does not register a release.

## Tests

```sh
julia --project=test -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=test test/runtests.jl
```

Tests use Distributions, FiniteDifferences and Enzyme to check densities,
Jacobians, input preservation, matrix views, extreme coordinates and zero-point
gradients. No sampler or web app is required.
