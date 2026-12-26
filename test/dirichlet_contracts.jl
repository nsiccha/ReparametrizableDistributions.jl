using Test, Enzyme, FiniteDifferences
using ReparametrizableDistributions

@testset "integer stick coordinates" begin
    for T in (UInt8, UInt16, UInt32, UInt64, UInt128, Int8, Int16, Int32, Int64, Int128),
        c in (0, 1)
        s = T <: Unsigned ? one(T) : typemin(T)
        input = T[9, 8, s, 7]
        saved = copy(input)
        storage = fill(17., 5)
        lw = view(storage, 2:2:4)
        lp, pos = dirichlet_log_simplex!(lw, view(input, 2:4);
                                         alpha=1., centering=c, init=(3., 1))
        # With a uniform prior both frames give the logistic weight, and the
        # density is just its Jacobian. Compare in log space even at Int128.
        z = float(s)
        tail = log1p(exp(-abs(z)))
        @test lw[1] ≈ min(z, 0.) - tail
        @test lw[2] ≈ min(-z, 0.) - tail
        @test lp ≈ 3 - abs(z) - 2tail
        @test pos == 2
        @test input == saved
        @test storage[1:2:end] == fill(17., 3)

        # Unequal concentrations exercise both scales and the beta normalizer.
        ref = zeros(2)
        a = [2., 3.]
        lp_ref, _ = dirichlet_log_simplex!(ref, [z]; alpha=a, centering=c)
        actual, _ = dirichlet_log_simplex!(lw, [s]; alpha=a, centering=c)
        @test actual ≈ lp_ref
        @test lw ≈ ref
        @test a == [2., 3.]
        if c == 1
            @test actual ≈ log(12.) + 2lw[1] + 3lw[2]
        end
    end
end

function stick_concentration_objective(a, x, c)
    lw = zeros(2)
    lp, _ = dirichlet_log_simplex!(lw, x; alpha=a, centering=c)
    lp + lw[1]
end

@testset "concentration gradients with integer coordinates" begin
    for x in (UInt8[1], Int8[-128]), c in (0, 1)
        a = [2., 3.]
        da = zero(a)
        Enzyme.autodiff(Reverse, Const(stick_concentration_objective), Active,
                        Duplicated(a, da), Const(x), Const(c))
        f(v) = stick_concentration_objective(v, float.(x), c)
        @test da ≈ FiniteDifferences.grad(central_fdm(5, 1), f, a)[1] rtol=1e-7
    end
end

@testset "Dirichlet concentration arithmetic and output precision" begin
    s = [0.2, -0.3]
    for a in (Int8[1, 100, 100], UInt8[1, 200, 200],
              fill(typemax(Int), 3), typemax(Int), Float16(40000), fill(Float16(40000), 3))
        reference = zeros(3)
        expected = dirichlet_log_simplex!(reference, s; alpha=Float64.(a))
        actual = zeros(3)
        saved = copy(a)
        result = dirichlet_log_simplex!(actual, s; alpha=a)
        @test all(isfinite, actual)
        @test isfinite(result[1])
        @test result[1] ≈ expected[1]
        @test result[2] == expected[2]
        @test actual ≈ reference
        @test a == saved
    end

    # Even a finite suffix can lose a small concentration. Only the stored
    # weights should round when the output is narrower than the density.
    for a in (fill(Float16(40000), 3), Float16[0.25, 0.75, 2048],
              Float16[1, 0.2, 0.1], Float32[1, 0.2, 0.1])
        reference = zeros(3)
        narrow = similar(a)
        expected = dirichlet_log_simplex!(reference, s; alpha=Float64.(a))
        @test dirichlet_log_simplex!(narrow, s; alpha=a) == expected
        @test narrow == eltype(a).(reference)
    end

    # Repeated addition of one in Float16 stops changing at 2^precision.
    K = 2^precision(Float16) + 17
    coords = zeros(K-1)
    narrow = zeros(Float16, K)
    reference = zeros(K)
    expected = dirichlet_log_simplex!(reference, coords; alpha=1.0)
    @test dirichlet_log_simplex!(narrow, coords; alpha=ones(Float16, K)) == expected
    @test narrow == Float16.(reference)

    # These log weights fit comfortably in Float32, even though the
    # concentration suffixes do not: output storage is not a scratch-type limit.
    a = [1., 1e-50, 1e-50]
    saved_a, saved_s = copy(a), copy(s)
    reference = zeros(3)
    expected = dirichlet_log_simplex!(reference, s; alpha=a, centering=1)
    storage = fill(7f0, 7)
    output = view(storage, 2:2:6)
    lp, pos = dirichlet_log_simplex!(output, s; alpha=a, centering=1)
    @test pos == 2
    @test isfinite(lp)
    @test lp ≈ expected[1]
    @test output ≈ Float32.(reference)
    @test storage[1:2:7] == fill(7f0, 4)
    @test a == saved_a
    @test s == saved_s
end

function zero_centering_objective(v)
    lw = zeros(3)
    lp, _ = dirichlet_log_simplex!(lw, [0.2, -0.3]; alpha=[0.7, 1.3, 2.], centering=v[1])
    lp + sum(lw)
end

function zero_function_centering_objective(v)
    lw = zeros(2)
    # At a == 2, this function is zero but its derivative is not zero.
    lp, _ = dirichlet_log_simplex!(lw, [0.2]; alpha=v, centering=a -> (a - 2) / 4)
    lp + sum(lw)
end

@testset "Dirichlet derivatives through zero centering" begin
    for (f, v) in ((zero_centering_objective, [0.]),
                   (zero_function_centering_objective, [2., 3.]))
        dv = zero(v)
        Enzyme.autodiff(Reverse, Const(f), Active, Duplicated(v, dv))
        expected = FiniteDifferences.grad(central_fdm(5, 1), f, v)[1]
        @test all(isfinite, dv)
        @test dv ≈ expected rtol=1e-7 atol=1e-8
        @test abs(expected[1]) > 1e-3
    end
end

function dirichlet_contract_allocations(lw, s, alpha, centering::C, init=(0.0, 0)) where {C}
    dirichlet_log_simplex!(lw, s; alpha, centering, init)
    @allocated dirichlet_log_simplex!(lw, s; alpha, centering, init)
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
            @test dirichlet_contract_allocations(lw, x, alpha, 0, (start, 0)) == 0
        end
    end
end

@testset "Dirichlet allocation contract" begin
    for (s, concentrations) in (([0.2, -0.3], [0.3, 0.7, 2.]),
                                ([-1., 0., 0.2, 1.5], [1e-3, 0.5, 2., 0.1, 3.]))
        lw = zeros(length(concentrations))
        for a in (0.3, concentrations), c in (0, 0.0, 1, 0.4, a -> a^2 / (a^2 + 1))
            @test dirichlet_contract_allocations(lw, s, a, c) == 0
        end
    end
end
