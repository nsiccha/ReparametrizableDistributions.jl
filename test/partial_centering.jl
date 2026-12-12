using Test, ReparametrizableDistributions, Enzyme, FiniteDifferences

@testset "partial centering integer representations" begin
    # Endpoint centerings describe the same frames in every integer type.
    for T in (Bool, Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64,
              Int128, UInt128, BigInt)
        source, target = PartiallyCentered(T(1)), PartiallyCentered(T(0))
        logjac, y, gy = reparam(target, source, 2.0, 3.0, 1.0, log(2.0))
        @test logjac ≈ -log(2.0)
        @test y ≈ 0.5
        @test gy ≈ 6.0
        backjac, back = reparam(source, target, y, 1.0, log(2.0))
        @test backjac ≈ -logjac
        @test back ≈ 2.0

        # A negative residual is valid even when every supplied value is unsigned.
        logjac, y = reparam(target, source, T(0), T(1), T(0))
        @test iszero(logjac)
        @test y == -1
    end

    for T in (Int8, Int16, Int32, Int64, Int128)
        source, target = PartiallyCentered(T(1)), PartiallyCentered(T(0))
        _, y = reparam(target, source, typemin(T), typemax(T), T(0))
        @test y ≈ BigInt(typemin(T)) - BigInt(typemax(T))
    end
    for (a, b) in ((UInt64(0), Int64(1)), (Int64(0), UInt64(1)))
        logjac, y = reparam(PartiallyCentered(a), PartiallyCentered(b), 2., 1., log(2.))
        @test logjac ≈ -log(2.)
        @test y ≈ 0.5
    end

    # Casting all operands to Float64 before subtraction would lose this residual.
    @test reparam(PartiallyCentered(0), PartiallyCentered(1),
                  2^53 + 1, 2^53, 0) == (0, 1.0)
    for (T, n) in ((Float32, 2^24), (Float64, 2^53)), i in (-1, 1)
        p, q = PartiallyCentered(zero(T)), PartiallyCentered(one(T))
        @test reparam(p, q, n + i, n, zero(T))[2] == i
        @test reparam(p, q, n + i, n, log(T(2)))[2] ≈ i / 2
    end
    wide = typemax(UInt128)
    _, residual = reparam(PartiallyCentered(0.), PartiallyCentered(1.), wide, wide - 1, 0.)
    @test residual isa BigFloat
    @test residual == 1
end

function partial_centering_allocations(target, source, x, loc, log_scale)
    reparam(target, source, x, loc, log_scale)
    reparam(target, source, x, x, loc, log_scale)
    @allocated begin
        reparam(target, source, x, loc, log_scale)
        reparam(target, source, x, x, loc, log_scale)
    end
end

@testset "partial centering floating precision and allocation" begin
    for T in (Float32, Float64), (a, b) in ((T(0.3), T(0.7)), (0, 1), (UInt8(1), UInt8(0)))
        source, target = PartiallyCentered(a), PartiallyCentered(b)
        loc, log_scale, z = T(1.3), log(T(2.7)), T(-0.6)
        x = T(a) * loc + exp(T(a) * log_scale) * z
        result = @inferred reparam(target, source, x, loc, log_scale)
        @test result isa Tuple{T,T}
        @test result[1] ≈ (T(b) - T(a)) * log_scale
        @test result[2] ≈ T(b) * loc + exp(T(b) * log_scale) * z
        @test partial_centering_allocations(target, source, x, loc, log_scale) == 0
    end

    setprecision(BigFloat, 256) do
        a, b, loc, log_scale, z = big"0.3", big"0.7", big"1.3", big"0.9", big"-0.6"
        x = a * loc + exp(a * log_scale) * z
        logjac, y = reparam(PartiallyCentered(b), PartiallyCentered(a), x, loc, log_scale)
        @test logjac ≈ (b - a) * log_scale
        @test y ≈ b * loc + exp(b * log_scale) * z
    end
end

function reference_reparam(t, s, x, g, loc, log_scale)
    setprecision(BigFloat, 256) do
        a, b, u, v, m, l = BigFloat.((t, s, x, g, loc, log_scale))
        j = (a - b) * l
        (j, a * m + (u - b * m) * exp(j), v / exp(j))
    end
end

@testset "partial centering across scales" begin
    for T in (Float32, Float64)
        tiny, large, up, down = T === Float32 ?
            (1f-35, 1f35, 90f0, 105f0) : (1e-300, 1e300, 710., 746.)
        z, u = zero(T), one(T)
        for (t, s, x, g, loc, l) in (
                (u, u, u, T(3), T(1e16), log(T(1e16))),
                (u, prevfloat(u), u, T(3), T === Float32 ? T(1e7) : T(1e16), u),
                (u, z, tiny, large, u, up),
                (z, u, large, tiny, z, down),
                (z, u, large, tiny, z, down - T(6)),
                (u, z, -tiny, -large, z, up),
                (z, u, -large, -tiny, z, down),
                (u, z, z, large, u, up),
                (z, u, u, z, u, down))
            p, q = PartiallyCentered(t), PartiallyCentered(s)
            expected = T.(reference_reparam(t, s, x, g, loc, l))
            actual = @inferred reparam(p, q, x, g, loc, l)
            @test actual isa Tuple{T,T,T}
            @test all(isfinite, actual)
            @test all(isapprox.(actual, expected; rtol=8eps(T)))
            j, y, gy = actual
            @test reparam(p, q, x, loc, l) == (j, y)
            back = reparam(q, p, y, gy, loc, l)
            @test all(isapprox.(back, (-j, x, g); rtol=16eps(T)))
        end
        # The subtraction alone overflows, yet the contracted residual fits.
        p, q = PartiallyCentered(z), PartiallyCentered(u)
        _, y = reparam(p, q, -floatmax(T), floatmax(T), T(2))
        @test y ≈ -floatmax(T) * (2exp(T(-2)))
        @test reparam(q, p, z, z, u, T(4000)) == (T(4000), u, z)
    end
    # Float32 log scale, Float64 operands and results.
    mixed = reparam(PartiallyCentered(1f0), PartiallyCentered(0f0), 1e-300, 1e300, 0., 600f0)
    @test mixed[2] ≈ 1e-300 * exp(600.)
    @test mixed[3] ≈ 1e300 * exp(-600.)
end

function extreme_log_ratio(v)
    _, y, gy = reparam(PartiallyCentered(1.), PartiallyCentered(0.),
                       1e-300, 1e300, 0., v[1])
    log(y) - log(gy)
end

@testset "derivative through extreme scaling" begin
    # log(y / gy) = log(x / g) + 2logjac, even when exp(logjac) overflows.
    dv = zeros(1)
    Enzyme.autodiff(Reverse, Const(extreme_log_ratio), Active, Duplicated([710.], dv))
    @test dv[1] ≈ 2
end

function frame_coordinate(v)
    reparam(PartiallyCentered(v[1]), PartiallyCentered(v[2]), v[3], 8., 2.)[2]
end

function frame_gradient(v)
    reparam(PartiallyCentered(v[1]), PartiallyCentered(v[2]), v[3], -3., 8., 2.)[3]
end

@testset "independent centering derivatives at equality" begin
    for (f, expected) in ((frame_coordinate, [14., -14., 1.]), (frame_gradient, [6., -6., 0.]))
        v = [0.25, 0.25, 5.]
        dv = zero(v)
        Enzyme.autodiff(Reverse, Const(f), Active, Duplicated(v, dv))
        @test dv ≈ expected
    end
end

function integer_centering_objective(v)
    logjac, y = reparam(PartiallyCentered(UInt8(0)), PartiallyCentered(UInt8(1)),
                        v[1], v[2], v[3])
    logjac + y
end

function floating_centering_objective(v)
    logjac, y = reparam(PartiallyCentered(v[1]), PartiallyCentered(v[2]), v[3], v[4], v[5])
    logjac + y
end

@testset "partial centering derivatives at zero and nonzero residuals" begin
    for (f, v, coordinate, expected) in
        ((integer_centering_objective, [1., 1., log(2.)], 1, 0.5),
         (integer_centering_objective, [2., 1., log(2.)], 1, 0.5),
         (floating_centering_objective, [1., 0., 0., 0.7, log(1.8)], 3, 1.8),
         (floating_centering_objective, [0.7, 0.3, 0.39, 1.3, log(2.)], 3, 2.0^0.4))
        derivative = zero(v)
        Enzyme.autodiff(Reverse, Const(f), Active, Duplicated(v, derivative))
        finite_difference = FiniteDifferences.grad(central_fdm(5, 1), f, v)[1]
        @test derivative ≈ finite_difference rtol=1e-7 atol=1e-8
        @test derivative[coordinate] ≈ expected
    end
end
