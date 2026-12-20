function reverse_gradient(f, x)
    dx = zero(x)
    Enzyme.autodiff(Reverse, Const(f), Active, Duplicated(x, dx))
    dx
end

function cholesky_objective(x)
    L = zeros(3, 3)
    lp, _ = lkj_cholesky!(L, x; eta=1.7)
    lp + sum(L)
end

function simplex_objective(x)
    y = zeros(length(x) + 1)
    lp, _ = simplex!(y, x; alpha=0.7)
    lp + sum(abs2, y)
end

concentrated_simplex(x) = first(simplex!(zeros(2), x; alpha=1e12))

# v = [s; log concentrations]: the concentration is a model parameter.
function dirichlet_objective(v, centering)
    K = (length(v) + 1) ÷ 2
    lw = zeros(eltype(v), K)
    lp, _ = dirichlet_log_simplex!(lw, view(v, 1:K-1); alpha=exp.(v[K:end]), centering)
    lp + sum(lw)
end
dirichlet_objective(v) = dirichlet_objective(v, 0)
dirichlet_objective_centred(v) = dirichlet_objective(v, a -> a^2 / (a^2 + 1))

# v = [s; log concentration] of the symmetric Dirichlet(K, alpha).
function symmetric_dirichlet_objective(v)
    lw = zeros(eltype(v), length(v))
    lp, _ = dirichlet_log_simplex!(lw, view(v, 1:length(v)-1); alpha=exp(v[end]))
    lp + sum(lw)
end

# All five arguments participate in the derivative, including at a zero residual.
function centering_objective(v)
    ljac, y = reparam(PartiallyCentered(v[1]), PartiallyCentered(v[2]), v[3], v[4], v[5])
    y + ljac
end

function integer_centering_objective(v)
    logjac, y = reparam(PartiallyCentered(UInt8(0)), PartiallyCentered(UInt8(1)),
                        v[1], v[2], v[3])
    logjac + y
end

@testset "Enzyme derivatives" begin
    for x in (zeros(6), [0.2, -0.1, 0.3, 0.4, -0.2, 0.7],
              [0., 0., 40., 0., -40., 40.])
        ad = reverse_gradient(cholesky_objective, x)
        fd = FiniteDifferences.grad(FD, cholesky_objective, x)[1]
        @test all(isfinite, ad)
        @test ad ≈ fd rtol=1e-7 atol=1e-8
    end
    # At zero correlations, dL21/dx21 and dL31/dx31 are 1/sqrt(2),
    # dL32/dx32 is 1: sign(x)*exp(log(abs(tanh(x)))) loses these derivatives.
    @test reverse_gradient(cholesky_objective, zeros(6)) ≈ [1., 1., 1/sqrt(2), 1., 1/sqrt(2), 1.]
    for x in (zeros(3), [0.2, -0.5, 0.8], [1000., -1000., 0.])
        ad = reverse_gradient(simplex_objective, x)
        fd = FiniteDifferences.grad(FD, simplex_objective, x)[1]
        @test all(isfinite, ad)
        @test ad ≈ fd rtol=1e-7 atol=1e-8
    end
    # At K=2 the gradient is alpha * (1 - 2*logistic(x)).
    for x in (0., 1e-9, -0.5, 2.)
        @test only(reverse_gradient(concentrated_simplex, [x])) ≈ -1e12 * tanh(x / 2)
    end
    # Includes concentrations 1e-4..1e-3, where the first weights underflow,
    # and zeros, where the last stick's two log-sums tie (a == b, A == B).
    for v in (zeros(7), [0.2, -0.5, 0.8, log(0.3), 0., log(2.), log(5.)],
              [0., 1.5, -0.4, log(1e-4), log(0.5), log(2.), log(1e-3)])
        for f in (dirichlet_objective, dirichlet_objective_centred)
            ad = reverse_gradient(f, v)
            fd = FiniteDifferences.grad(FD, f, v)[1]
            @test all(isfinite, ad)
            @test ad ≈ fd rtol=1e-6 atol=1e-8
        end
    end
    # zeros: the last stick has a == b and A == B, so both log-sums tie at s = 0.
    for v in (zeros(3), [0.3, -0.2, 0.], [0.3, -0.2, 0.5, log(1e-3)])
        ad = reverse_gradient(symmetric_dirichlet_objective, v)
        fd = FiniteDifferences.grad(FD, symmetric_dirichlet_objective, v)[1]
        @test ad ≈ fd rtol=1e-6 atol=1e-8
    end
    for a in (0., 0.3, 1.), b in (0., 0.7, 1.)
        loc, ls = 1.7, log(2.3)
        for x in (a*loc, a*loc + 0.2)
            v = [b, a, x, loc, ls]
            ad = reverse_gradient(centering_objective, v)
            fd = FiniteDifferences.grad(FD, centering_objective, v)[1]
            @test ad ≈ fd rtol=1e-7 atol=1e-8
            @test ad[3] ≈ exp((b-a)*ls)
        end
    end
    # Reproduce WarmupHMC's regression: source.c == 0, x == 0.
    # There must be a nonzero gradient even though the scaled residual is zero.
    for (f, v, coordinate, expected) in
        ((centering_objective, [1., 0., 0., 0.7, log(1.8)], 3, 1.8),
         (centering_objective, [0.7, 0.3, 0.39, 1.3, log(2.)], 3, 2.0^0.4),
         (integer_centering_objective, [1., 1., log(2.)], 1, 0.5),
         (integer_centering_objective, [2., 1., log(2.)], 1, 0.5))
        ad = reverse_gradient(f, v)
        @test ad ≈ FiniteDifferences.grad(FD, f, v)[1] rtol=1e-7 atol=1e-8
        @test ad[coordinate] ≈ expected
    end
end
