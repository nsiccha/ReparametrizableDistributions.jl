using Test, Random, LinearAlgebra, Distributions, LogExpFunctions
using FiniteDifferences, Enzyme, TOML
using ReparametrizableDistributions

const FD = central_fdm(5, 1)

# Independent probability-space construction of the centred sticks, for moderate
# coordinates only: stick i takes logistic(x[i]) of what the earlier ones left.
function reference_simplex(x)
    K = length(x) + 1
    y = zeros(K)
    remaining = 1.0
    for i in 1:K-1
        v = logistic(x[i])
        y[i] = remaining * v
        remaining *= 1 - v
    end
    y[K] = remaining
    y
end

# Independent construction of the Dirichlet stick frame from its definition:
# logit V_k from s_k, then log w_k = log V_k + sum(log(1 - V_j), j < k).
# Run in BigFloat, where neither a weight nor its complement rounds away.
reference_log_sigmoid(t) = -log1p(exp(-t))

function reference_log_stick(s, a, b, centering)
    A, B = a^(1 - centering(a)), b^(1 - centering(b))
    t = reference_log_sigmoid(s) / A - reference_log_sigmoid(-s) / B  # logit V
    reference_log_sigmoid(t), reference_log_sigmoid(-t)               # log V, log(1 - V)
end

# Dirichlet log density of the reference weights plus the log Jacobian of their
# first K-1 entries. log w_k depends on s_1..s_k only, so
# log|det dw/ds| = sum(log w_k) + sum(log|d log V_k / d s_k|), each derivative
# by central differences in 512-bit precision. Differentiating log V_k alone
# keeps its relative precision where log(1 - V_j) of an earlier stick dominates.
function reference_dirichlet_lp(s, a, centering)
    setprecision(BigFloat, 512) do
        ab, K, h = big.(a), length(a), big(10)^-40
        suffix = reverse(cumsum(reverse(ab)))
        lw = zeros(BigFloat, K)
        log_jac = rest = big(0)
        for k in 1:K-1
            sk, b = big(s[k]), suffix[k+1]
            log_v, log_1mv = reference_log_stick(sk, ab[k], b, centering)
            lw[k] = rest + log_v
            rest += log_1mv
            dlog_v = (reference_log_stick(sk + h, ab[k], b, centering)[1] -
                      reference_log_stick(sk - h, ab[k], b, centering)[1]) / 2h
            log_jac += lw[k] + log(abs(dlog_v))
        end
        lw[K] = rest
        lp = logpdf(Dirichlet(ab), exp.(lw)) + log_jac
        Float64(lp), Float64.(lw)
    end
end

concentration_centering(a) = a^2 / (a^2 + 1)
const DIRICHLET_CENTERINGS = (0, 1, 0.4, concentration_centering)
constant_centering(c::Real) = _ -> c
constant_centering(c) = c

@testset "Dirichlet log simplex density against a BigFloat reference" begin
    rng = MersenneTwister(11)
    for K in 2:6, centering in DIRICHLET_CENTERINGS
        a = exp.(range(log(1e-4), log(10.), length=K))[randperm(rng, K)]
        for s in (zeros(K-1), randn(rng, K-1), 4randn(rng, K-1))
            lw = zeros(K)
            lp, pos = dirichlet_log_simplex!(lw, s; alpha=a, centering)
            lp_ref, lw_ref = reference_dirichlet_lp(s, a, constant_centering(centering))
            @test pos == K-1
            @test lp ≈ lp_ref rtol=1e-10 atol=1e-9
            @test lw ≈ lw_ref rtol=1e-10
        end
    end
    # Weights far below floatmin, and a large concentration between small ones
    # (total-minus-prefix tail sums would lose b_3 = 1e-6 entirely).
    for (a, s) in (([1e-4, 1., 2., 1e-3], zeros(3)),
                   ([1e-6, 1e10, 1e-6, 1e-6], [0.3, -0.7, 1.1]),
                   (fill(1e-4, 5), [-2., 0., 2., 0.5]))
        lw = zeros(length(a))
        lp, _ = dirichlet_log_simplex!(lw, s; alpha=a)
        lp_ref, lw_ref = reference_dirichlet_lp(s, a, constant_centering(0))
        @test isfinite(lp)
        @test all(isfinite, lw)
        @test lp ≈ lp_ref rtol=1e-10 atol=1e-9
        @test lw ≈ lw_ref rtol=1e-10
    end
    lw = zeros(4)
    lp, _ = dirichlet_log_simplex!(lw, zeros(3); alpha=[1e-4, 1., 2., 1e-3])
    @test exp(lw[1]) == 0  # the weight underflows; its logarithm and lp do not
    @test lw[1] < log(floatmin())
end

@testset "Dirichlet log simplex density and Jacobian in Float64" begin
    rng = MersenneTwister(12)
    for K in 2:6, centering in DIRICHLET_CENTERINGS
        a = 0.3 .+ 3rand(rng, K)
        s = randn(rng, K-1)
        lw = zeros(K)
        lp, _ = dirichlet_log_simplex!(lw, s; alpha=a, centering)
        w = exp.(lw)
        @test sum(w) ≈ 1
        f(s) = (v = zeros(K); dirichlet_log_simplex!(v, s; alpha=a, centering); exp.(v[1:K-1]))
        jac = FiniteDifferences.jacobian(FD, f, s)[1]
        @test lp ≈ logpdf(Dirichlet(a), w) + logabsdet(jac)[1] atol=1e-8
    end
end

@testset "Dirichlet log simplex storage, threading and errors" begin
    rng = MersenneTwister(13)
    for K in 1:6, alpha in (0.05, 1., 2, 3.5)
        x = randn(rng, K-1)
        saved = copy(x)
        storage = fill(7., K + 2)
        lw = view(storage, 2:K+1)
        threaded = vcat([8.], x, [9.])
        threaded_before = copy(threaded)
        lp, pos = dirichlet_log_simplex!(lw, threaded; alpha, init=(5., 1))
        @test threaded == threaded_before
        @test pos == K
        @test storage[[1, end]] == [7., 7.]
        @test x == saved
        @test sum(exp, lw) ≈ 1
        # A scalar concentration is the symmetric Dirichlet(K, alpha).
        a = fill(float(alpha), K)
        a_before = copy(a)
        lw_vec = zeros(K)
        lp_vec, pos_vec = dirichlet_log_simplex!(lw_vec, x; alpha=a)
        @test lp_vec ≈ lp - 5
        @test pos_vec == K-1
        @test lw_vec ≈ lw
        @test a == a_before
        lw_c = zeros(K)
        dirichlet_log_simplex!(lw_c, x; alpha, centering=1)
        @test exp.(lw_c) ≈ reference_simplex(x)
        # Shifting stick i by log(K-i) puts the uniform simplex at zero.
        dirichlet_log_simplex!(lw_c, -log.(K-1:-1:1); alpha, centering=1)
        @test exp.(lw_c) ≈ fill(1/K, K)
    end
    @test dirichlet_log_simplex!(zeros(1), Float64[]; alpha=[2.], init=(3., 4)) == (3., 4)
    lw = fill(5., 1)
    dirichlet_log_simplex!(lw, Float64[]; alpha=0.1)
    @test lw == [0.]
    @test_throws ArgumentError dirichlet_log_simplex!(Float64[], Float64[]; alpha=1.)
    @test_throws DimensionMismatch dirichlet_log_simplex!(zeros(3), zeros(2); alpha=ones(2))
    for bad in (0., -1., Inf, NaN)
        @test_throws DomainError dirichlet_log_simplex!(zeros(3), zeros(2); alpha=bad)
        @test_throws DomainError dirichlet_log_simplex!(zeros(3), zeros(2); alpha=[1., bad, 1.])
    end
    for s in ([1000., -1000.], [-1000., 1000.], [40., 40.])
        lw = zeros(3)
        lp, _ = dirichlet_log_simplex!(lw, s; alpha=[1e-3, 0.5, 2.])
        @test isfinite(lp)
        @test all(isfinite, lw)
    end
end

@testset "invalid concentrations fail before reading or writing" begin
    init = (2., 1)
    for bad in (Inf, -Inf, NaN, 0., -1.), K in (1, 3), alpha in (bad, [fill(1., K-1); bad])
        lw = fill(17., K)
        # With only the prefix present, reading a coordinate would raise
        # BoundsError. Also check with enough input for the whole transform.
        for x in ([8.], [8., 0., 0.])
            saved = copy(x)
            @test_throws DomainError dirichlet_log_simplex!(lw, x; alpha, init)
            @test x == saved
            @test all(==(17.), lw)
        end
    end
end

function start_allocations(lw, x, alpha, init)
    dirichlet_log_simplex!(lw, x; alpha, init)
    @allocated dirichlet_log_simplex!(lw, x; alpha, init)
end

# A start such as (0, 0) must not change type inside the loop, which allocates,
# nor come back unchanged from a transform that consumes nothing.
@testset "density start types" begin
    for K in 1:3, alpha in (0.7, fill(0.7, K))
        lw, x = zeros(K), fill(0.3, K-1)
        expected = dirichlet_log_simplex!(lw, x; alpha, init=(2.0, 0))
        for start in (2, 2f0, 2.0)
            result = @inferred dirichlet_log_simplex!(lw, x; alpha, init=(start, 0))
            @test result === expected
            @test start_allocations(lw, x, alpha, (start, 0)) == 0
        end
    end
end

@testset "partial centering and gradient transport" begin
    loc, log_scale, z = 1.3, log(2.7), -0.6
    for a in (0., 0.3, 1.), b in (0., 0.7, 1.)
        source, target = PartiallyCentered(a), PartiallyCentered(b)
        x = a * loc + exp(a * log_scale) * z
        ljac, y = reparam(target, source, x, loc, log_scale)
        @test y ≈ b * loc + exp(b * log_scale) * z
        @test ljac == (b-a) * log_scale
        backjac, back = reparam(source, target, y, loc, log_scale)
        @test back ≈ x
        @test backjac == -ljac
        _, yg, gy = reparam(target, source, x, 0.8, loc, log_scale)
        @test yg == y
        @test gy ≈ 0.8exp(-ljac)
        @test logpdf(Normal(b*loc, exp(b*log_scale)), y) + ljac ≈
              logpdf(Normal(a*loc, exp(a*log_scale)), x)
    end
end

include("autodiff.jl")
include("partial_centering.jl")
include("dirichlet_contracts.jl")
include("changelog.jl")

if Base.find_package("ReactiveKernels") !== nothing
    include("reactivekernels.jl")
end
