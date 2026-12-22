using Test, Random, LinearAlgebra, Distributions, LogExpFunctions, SpecialFunctions
using FiniteDifferences, Enzyme, TOML
using ReparametrizableDistributions

const FD = central_fdm(5, 1)

# Independent probability-space construction, for moderate coordinates only.
function reference_cholesky(x, n, eta)
    L = zeros(n, n)
    lp = 0.0
    pos = 0
    for i in 1:n
        pos += 1
        scale = exp(x[pos])
        lp += logpdf(Normal(), x[pos])
        remaining = 1.0
        for j in 1:i-1
            pos += 1
            rho = tanh(x[pos] / sqrt(n - j))
            L[i, j] = scale * sqrt(remaining) * rho
            lp += log(remaining) / 2 + log1p(-rho^2)
            remaining *= 1 - rho^2
        end
        L[i, i] = scale * sqrt(remaining)
        lp += (n - i + 2eta - 2) * log(remaining) / 2
    end
    L, lp
end

# Likewise for the centred sticks: stick i takes logistic(x[i] - log(K - i))
# of what the earlier ones left.
function reference_simplex(x)
    K = length(x) + 1
    y = zeros(K)
    remaining = 1.0
    for i in 1:K-1
        v = logistic(x[i] - log(K - i))
        y[i] = remaining * v
        remaining *= 1 - v
    end
    y[K] = remaining
    y
end

@testset "parameter views" begin
    x = [1., 2., 3., 4.]
    saved = copy(x)
    @test advance!!(x, 1) == (2., 2)
    v, pos = advance!!(x, 1, 2)
    @test v == [2., 3.]
    @test parent(v) === x
    @test pos == 3
    @test advance!!(x, 4, 0) == (Float64[], 4)
    @test x == saved

end

@testset "LKJ Cholesky, storage and threading" begin
    rng = MersenneTwister(42)
    for n in 1:6, eta in (0.4, 1.0, 2.3)
        x = 0.5randn(rng, n * (n + 1) ÷ 2)
        saved = copy(x)
        expected, lp_ref = reference_cholesky(x, n, eta)
        for L in (fill(17., n, n), LowerTriangular(zeros(n, n)),
                  view(fill(17., n, n, 3), :, :, 2))
            threaded = vcat([9., 8.], x, [7.])
            threaded_before = copy(threaded)
            lp, pos = lkj_cholesky!(L, threaded; eta, init=(3., 2))
            @test threaded == threaded_before
            @test pos == length(x) + 2
            @test lp ≈ lp_ref + 3
            @test Matrix(LowerTriangular(L)) ≈ expected
            @test isposdef(Symmetric(expected * expected'))
            if !(L isa LowerTriangular)
                @test all(L[i, j] == 17 for j in 2:n for i in 1:j-1)
            end
        end
        @test x == saved
    end
    @test lkj_cholesky!(zeros(0, 0), Float64[]; init=(2., 3)) == (2., 3)
    L = zeros(3, 3)
    lp, pos = lkj_cholesky!(L, zeros(6))
    @test L == Matrix{Float64}(I, 3, 3)
    @test lp ≈ 3logpdf(Normal(), 0.)
    @test pos == 6
    @test_throws DimensionMismatch lkj_cholesky!(zeros(2, 3), zeros(6))
    @test_throws DomainError lkj_cholesky!(L, zeros(6); eta=0)
    for z in (-1000., -20., 20., 1000.)
        lp, _ = lkj_cholesky!(L, [0., 0., z, 0., z, -z])
        @test isfinite(lp)
        @test all(isfinite, L)
        @test all(norm(L[i, 1:i]) ≈ 1 for i in 1:3)
    end
end

@testset "LKJ density and Jacobian independently" begin
    # n=2 has one correlation rho=tanh(z). The LKJ density on rho is
    # proportional to (1-rho^2)^(eta-1); its Jacobian adds one power.
    eta = 1.7
    for z in (-1.2, 0., 0.8)
        L = zeros(2, 2)
        lp, _ = lkj_cholesky!(L, [0.2, -0.3, z]; eta)
        expected = logpdf(Normal(), 0.2) + logpdf(Normal(), -0.3) + eta * log1p(-tanh(z)^2)
        @test lp ≈ expected
    end
    # n=3: differentiate the three free entries of the correlation factor.
    # The LKJ Cholesky density depends on its diagonal, independently of
    # our row recursion. Add only the rescaling constants omitted by RD.
    x = [0.2, -0.3, 0.4]
    function corr_entries(x)
        local L = zeros(3, 3)
        lkj_cholesky!(L, [0., 0., x[1], 0., x[2], x[3]]; eta)
        [L[2, 1], L[3, 1], L[3, 2]]
    end
    L = zeros(3, 3)
    lp, _ = lkj_cholesky!(L, [0., 0., x[1], 0., x[2], x[3]]; eta)
    jac = FiniteDifferences.jacobian(FD, corr_entries, x)[1]
    prior = sum((3-i+2eta-2) * log(L[i, i]) for i in 2:3)
    @test lp ≈ 3logpdf(Normal(), 0.) + prior + logabsdet(jac)[1] + log(2) atol=1e-8
end

@testset "simplex density, Jacobian and threading" begin
    rng = MersenneTwister(7)
    for K in 2:7, alpha in (0.3, 1., 2.2)
        x = randn(rng, K-1)
        saved = copy(x)
        storage = zeros(K + 2)
        y = view(storage, 2:K+1)
        threaded = vcat([8.], x, [9.])
        threaded_before = copy(threaded)
        lp, pos = simplex!(y, threaded; alpha, init=(5., 1))
        @test threaded == threaded_before
        @test pos == K
        @test all(>(0), y)
        @test sum(y) ≈ 1
        @test storage[[1, end]] == zeros(2)
        @test x == saved
        @test y ≈ reference_simplex(x)
        # The determinant of the first K-1 constrained coordinates is prod(y).
        f(x) = (v = zeros(K); simplex!(v, x; alpha); v[1:K-1])
        jac = FiniteDifferences.jacobian(FD, f, x)[1]
        @test lp - 5 ≈ logpdf(Dirichlet(K, alpha), y) + logabsdet(jac)[1] atol=1e-8
    end
    for K in 1:7
        y = zeros(K)
        _, pos = simplex!(y, zeros(K-1))
        @test y ≈ fill(1/K, K)
        @test pos == K-1
    end
    y = zeros(1)
    @test simplex!(y, Float64[]; alpha=2., init=(3., 4)) == (3., 4)
    @test y == [1.]
    @test_throws ArgumentError simplex!(Float64[], Float64[])
    @test_throws DomainError simplex!(zeros(2), [0.]; alpha=0)
    for x in ([1000., -1000.], [-1000., 1000.], [40., 40.])
        y = zeros(3)
        lp, _ = simplex!(y, x)
        @test isfinite(lp)
        @test all(isfinite, y)
        @test sum(y) ≈ 1
    end
end

@testset "concentrations whose doubles overflow" begin
    # K=2 gives a Beta density and its logistic Jacobian. At n=2 the
    # LKJ prior and correlation Jacobian combine into one power of 1-rho².
    for a in (typemax(Int), typemax(UInt), Float16(40000))
        c = BigFloat(a)
        p = inv(1 + exp(big"-2.0"))
        expected = c * log(p * (1 - p)) - logbeta(c, c)
        lp, pos = simplex!(zeros(2), [2.]; alpha=a)
        @test pos == 1
        @test lp ≈ expected rtol=1e-12

        for z in (1e-9, -1., 1.)
            lp, pos = lkj_cholesky!(zeros(2, 2), [0., 0., z]; eta=a)
            @test pos == 3
            @test lp ≈ 2logpdf(Normal(), 0.) + c * log1p(-tanh(BigFloat(z))^2) rtol=1e-12
        end
    end
end

@testset "simplex at high concentration" begin
    # With only the first coordinate nonzero, weights are proportional
    # to [exp(x), 1, …, 1]. Evaluate their log product independently.
    for a in (1e12, typemax(Int), typemax(UInt)), K in (2, 4, 9)
        c = BigFloat(a)
        log_normalizer = loggamma(K * c) - K * loggamma(c)
        for x in (0., 1e-9, -1f-6, -1000., 1000.)
            xb = BigFloat(x)
            expected = log_normalizer + c * (xb - K * log(exp(xb) + (K - 1)))
            coords = zeros(typeof(x), K - 1)
            coords[1] = x
            lp, pos = simplex!(zeros(K), coords; alpha=a, init=(3., 0))
            @test pos == K - 1
            @test lp ≈ 3 + expected rtol=1e-12
        end
    end
end

@testset "invalid concentrations fail before reading or writing" begin
    init = (2., 1)
    for bad in (Inf, -Inf, NaN, 0., -1.), n in (0, 2)
        w = fill(17., max(1, n))
        L = fill(17., n, n)
        # With only the prefix present, reading a coordinate would raise
        # BoundsError. Also check with enough input for the whole transform.
        for x in ([8.], [8., 0., 0., 0.])
            saved = copy(x)
            @test_throws DomainError simplex!(w, x; alpha=bad, init)
            @test_throws DomainError lkj_cholesky!(L, x; eta=bad, init)
            @test x == saved
            @test all(==(17.), w)
            @test all(==(17.), L)
        end
    end
    x = [8., 0., 0., 0.]
    w, L = fill(17., 2), fill(17., 2, 2)
    lp, pos = simplex!(w, x; alpha=2., init)
    @test isfinite(lp) && pos == 2
    @test w == [0.5, 0.5]
    lp, pos = lkj_cholesky!(L, x; eta=2., init)
    @test isfinite(lp) && pos == 4
    @test L == [1. 17.; 0. 1.]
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
        # centering=1 is the centred logistic stick; simplex! shifts stick i
        # by log(K-i) so that zero coordinates give the uniform simplex.
        lw_c = zeros(K)
        lp_c, _ = dirichlet_log_simplex!(lw_c, x .- log.(K-1:-1:1); alpha, centering=1)
        y = zeros(K)
        lp_s, _ = simplex!(y, x; alpha)
        @test lp_c ≈ lp_s
        @test exp.(lw_c) ≈ y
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

function start_allocations(f::F, out, x, init) where {F}
    f(out, x; init)
    @allocated f(out, x; init)
end
default_dirichlet!(lw, x; init) = dirichlet_log_simplex!(lw, x; alpha=0.7, init)

# A start such as (0, 0) must not change type inside the loop, which allocates,
# nor come back unchanged from a transform that consumes nothing.
@testset "density start types" begin
    for n in 0:2, (f, out, x) in ((simplex!, zeros(n + 1), fill(0.3, n)),
                                  (default_dirichlet!, zeros(n + 1), fill(0.3, n)),
                                  (lkj_cholesky!, zeros(n, n), fill(0.3, n * (n + 1) ÷ 2)))
        expected = f(out, x; init=(2.0, 0))
        for start in (2, 2f0, 2.0)
            result = @inferred f(out, x; init=(start, 0))
            @test result === expected
            @test start_allocations(f, out, x, (start, 0)) == 0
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
