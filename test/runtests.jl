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

# The former BRM algorithm is retained only as an extraction parity oracle.
include("legacy_parity.jl")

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
        legacy_L = zeros(n, n)
        @test lp_ref ≈ legacy_cholesky!(legacy_L, x; eta)
        @test expected ≈ legacy_L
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
        ref = zeros(K)
        @test lp ≈ 5 + legacy_simplex!(ref, x; alpha)
        @test y ≈ ref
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
include("changelog.jl")
