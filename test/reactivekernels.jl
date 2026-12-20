module ReactiveKernelsTests

using Test, Enzyme, ReactiveKernels, ReparametrizableDistributions

# Read the written buffer as well as both return values in the caller.
@traceable function sticks(s, alpha)
    lw = similar(s, length(s) + 1)
    lp, pos = dirichlet_log_simplex!(lw, s; alpha=alpha)
    (lp, pos, lw)
end

@kernel stick_kernel(s::Vector{Float64}, alpha::Float64) = begin
    result = sticks(s, alpha)
    return result
end

# The first call must work in the same function that prepared the kernel.
function first_sticks(s, alpha)
    kernel = prepare(stick_kernel)
    kernel(s, alpha)
end

function component(v, i)
    lp, _, lw = sticks(view(v, 1:length(v)-1), v[end])
    i == 0 ? lp : lw[i]
end

function check_jax(source, python)
    # Each input packs the stick coordinates followed by a live concentration.
    cases = ([1.2], [0.3, -0.5, 1.2], [-1.5, -1.5, 0.001], [0., 0., 1.])
    lines = mktempdir() do dir
        write(joinpath(dir, "model.py"), source)
        write(joinpath(dir, "check.py"), """
        import sys
        import jax
        import jax.numpy as jnp
        jax.config.update('jax_enable_x64', True)
        import model

        def values(v):
            lp, pos, lw = model.kernel(v[:-1], v[-1])
            return jnp.append(lp, lw), pos

        jacobian = jax.jit(jax.jacrev(values, has_aux=True))
        for case in sys.argv[1:]:
            v = jnp.array([float(x) for x in case.split(',')])
            y, _ = values(v)
            jac, pos = jacobian(v)
            print(int(pos), *y.tolist(), *jac.ravel().tolist())
        """)
        inputs = [join(v, ',') for v in cases]
        readlines(`$python $(joinpath(dir, "check.py")) $inputs`)
    end
    @test length(lines) == length(cases)
    covered_underflow = false
    for (line, v) in zip(lines, cases)
        K = length(v)
        lp, pos, lw = sticks(v[1:end-1], v[end])
        result = parse.(Float64, split(line))
        @test all(isfinite, result)
        @test result[1] == pos == K - 1
        @test result[2] ≈ lp rtol=1e-10 atol=1e-10
        @test all(isapprox.(result[3:K+2], lw; rtol=1e-10, atol=1e-10))
        underflow = iszero.(exp.(lw))
        @test iszero.(exp.(result[3:K+2])) == underflow
        covered_underflow |= any(underflow)
        gradients = reshape(result[K+3:end], K, K+1)
        for i in 0:K
            dv = zero(v)
            Enzyme.autodiff(Reverse, Const(component), Active, Duplicated(v, dv), Const(i))
            @test all(isapprox.(gradients[:, i+1], dv; rtol=1e-8, atol=1e-9))
        end
    end
    @test covered_underflow
end

@testset "ReactiveKernels Dirichlet log simplex" begin
    @test Base.get_extension(ReparametrizableDistributions, :ReactiveKernelsExt) !== nothing
    s = collect(range(-1.3, 1.3; length=7))
    @test first_sticks(s, 0.23) == sticks(s, 0.23)
    source = jax_source(stick_kernel; have=(:s, :alpha), want=:result)
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "Set RK_JAX_PYTHON to run the JAX comparisons"
    else
        check_jax(source, python)
    end
end

end
