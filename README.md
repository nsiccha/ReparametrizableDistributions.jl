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
All simplex and LKJ concentrations must be finite and positive. Invalid
concentrations raise `DomainError` before any coordinates are read or output
is written, including for a one-component simplex or an empty factor.

`lkj_cholesky!` preserves BRM's proportional-density convention: it includes
standard-normal log-scale priors and correlation Jacobians, but omits the LKJ
normalizer and the constant Jacobian of correlation rescaling. Use it with
fixed dimension and `eta`, not to compare or infer `eta`. `simplex!` includes
the symmetric Dirichlet normalizer.

When the Dirichlet concentration is itself a parameter, use
`dirichlet_log_simplex!` instead. It takes a vector (or scalar) concentration
and writes the simplex's logarithms rather than the weights:

```julia
log_weights = zeros(3)
lp, pos = dirichlet_log_simplex!(log_weights, [0.3, -0.2]; alpha=[0.01, 0.5, 2.0])
```

Its default stick frame is non-centred in the concentration, so a small sampled
concentration does not form a funnel with its weights. Its density, normalizer
included, stays finite where `exp.(log_weights)` underflows. `centering=1` gives
the centred logistic stick, and a function such as `a -> a^2 / (a^2 + 1)`
centres each stick by its concentration.

For JAX or C++ emission, load ReactiveKernels alongside
ReparametrizableDistributions. The extension registers the Julia source
automatically. This traceable helper returns the density, position and log
weights for a scalar concentration or a vector of them.

```julia
using ReparametrizableDistributions, ReactiveKernels

@traceable function log_sticks(s, a)
    lw = similar(s, length(s) + 1)
    lp, pos = dirichlet_log_simplex!(lw, s; alpha=a)
    (lp, pos, lw)
end
```

`reparam(target, source, x, g, loc, log_scale)` also returns the coordinate
gradient `g / exp(logjac)` for fixed location and scale. Integer arithmetic
widens before subtraction. In particular, 128-bit integer operands can
promote results to `BigFloat` through `BigInt`. Sampler adaptation,
model grouping, and distribution selection belong to the consumers.

The package also exports read-only parameter views via `advance!!`.

## Migrating from 0.2

Replace `LKJCholeskyTransform`/`fused_logdensity` with `lkj_cholesky!` on your
own output buffer. For scalar partial centering, replace `AffineNormalTransform`
with `PartiallyCentered` and `reparam`; evaluate any needed normal density
with Distributions.jl. The remaining transform wrappers and gallery are removed.

Consumers require `[compat] ReparametrizableDistributions = "0.3"`, or `"0.3.1"`
for `dirichlet_log_simplex!`. JAX emission starts at version 0.3.2 with
ReactiveKernels 0.1.672. To allow both ReactiveKernels 0.1 and 0.2, use
`ReparametrizableDistributions = "0.3.4"` and `ReactiveKernels = "0.1.672, 0.2"`.
Vector concentrations need 0.3.6 for either target. C++ emission does not work
with version 0.3.5 of this package; it was checked with ReactiveKernels 0.2.225.
Until registration, pin the approved commit on the repository's `dev` branch
using a git source. A version in Project.toml alone does not register a release.

## Tests

The public setup supports Julia 1.10 on Ubuntu 24.04 x86_64. It selects the
reviewed Enzyme source and matching native artifact, verifies the downloaded
libraries, and keeps EnzymeCore in the same checkout. Keep that checkout for
the lifetime of the test environment.

```sh
enzyme_dir="$(mktemp -d)/Enzyme.jl"
julia --startup-file=no test/setup_ci.jl "$enzyme_dir"
julia --startup-file=no --project=test "$enzyme_dir/deps/dogfood-libenzyme/canaries.jl"
julia --startup-file=no --project=test test/runtests.jl
```

The canaries check the loaded library hashes and declared native build before
the package tests. Other Julia versions and platforms need matching published
native artifacts before they can use this setup.

Tests use Distributions, FiniteDifferences and Enzyme to check densities,
Jacobians, input preservation, matrix views, extreme coordinates and zero-point
gradients. No sampler or web app is required.

To exercise the optional extension, run `test/reactivekernels.jl` in a test
environment that also contains ReactiveKernels. Set `RK_JAX_PYTHON` to a
Python interpreter with JAX to compare the emitted values and derivatives
with Julia and Enzyme. With a C++17 compiler on the path, the emitted C++ is
compiled and its values compared too. The main test runner includes these checks
when ReactiveKernels is available.
