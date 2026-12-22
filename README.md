# ReparametrizableDistributions.jl

Small reparametrization primitives shared by BayesianRegressionModels.jl and
WarmupHMC.jl: a log-space Dirichlet simplex and scalar partial centering.

```julia
using ReparametrizableDistributions

log_weights = zeros(3)  # Dirichlet simplex, consumes 2 values
lp, pos = dirichlet_log_simplex!(log_weights, [0.3, -0.2]; alpha=[0.01, 0.5, 2.0])

source, target = PartiallyCentered(0.0), PartiallyCentered(1.0)
logjac, y = reparam(target, source, 0.5, 2.0, log(3.0))
# y == 3.5, logjac == log(3.0)
```

`dirichlet_log_simplex!` takes one concentration per component or a scalar, and
the concentration may itself be a parameter. It writes the logarithms of the
weights into an output buffer that you allocate separately from the input.
`init=(lp, pos)` consumes part of a larger parameter vector; the updated pair is
returned. Concentrations must be finite and positive: others raise `DomainError`
before any coordinate is read or output is written, including for a
one-component simplex.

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

## Migrating from 0.3

Version 0.4 removes `lkj_cholesky!`, `simplex!` and `advance!!`.
`dirichlet_log_simplex!`, `PartiallyCentered` and `reparam` are unchanged.

`dirichlet_log_simplex!` covers `simplex!(weights, x; alpha)`. Shift the
coordinates so that zeros still give uniform weights:

```julia
K = length(weights)
lp, pos = dirichlet_log_simplex!(log_weights, x .- log.(K-1:-1:1); alpha, centering=1)
weights .= exp.(log_weights)
```

The weights and density agree with `simplex!` up to rounding, which grows with
the concentration: the error in `lp` is about 3e-7 at `alpha=1e8` and 0.004 at
`1e12`, where `simplex!` used a separate formula.

`lkj_cholesky!` has no replacement here. Stay on 0.3.6, or copy
[its source](https://github.com/nsiccha/ReparametrizableDistributions.jl/blob/a1f0c58eae73ba9dc2e7bd03b653231c49881bab/src/lkj_cholesky.jl).

Consumers require `[compat] ReparametrizableDistributions = "0.4"`, and
`ReactiveKernels = "0.1.672, 0.2"` for JAX or C++ emission. C++ emission was
checked with ReactiveKernels 0.2.225.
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
Jacobians, input preservation, output views, extreme coordinates and zero-point
gradients. No sampler or web app is required.

To exercise the optional extension, run `test/reactivekernels.jl` in a test
environment that also contains ReactiveKernels. Set `RK_JAX_PYTHON` to a
Python interpreter with JAX to compare the emitted values and derivatives
with Julia and Enzyme. With a C++17 compiler on the path, the emitted C++ is
compiled and its values compared too. The main test runner includes these checks
when ReactiveKernels is available.
