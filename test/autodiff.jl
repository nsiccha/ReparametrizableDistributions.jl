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

# All five arguments participate in the derivative, including at a zero residual.
function centering_objective(v)
    ljac, y = reparam(PartiallyCentered(v[1]), PartiallyCentered(v[2]), v[3], v[4], v[5])
    y + ljac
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
    v = [1., 0., 0., 0.7, log(1.8)]
    @test reverse_gradient(centering_objective, v)[3] ≈ 1.8
end
