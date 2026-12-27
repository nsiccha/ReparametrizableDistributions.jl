module ReactiveKernelsTests

using Test, Libdl, Enzyme, ReactiveKernels, ReparametrizableDistributions

# Load each exporter from the first release that ships it separately.
if pkgversion(ReactiveKernels) >= v"0.2.346"
    import ReactiveKernelsCpp
end
if pkgversion(ReactiveKernels) >= v"0.2.395"
    import ReactiveKernelsJAX
end
const CPP_TUPLE = isdefined(@__MODULE__, :ReactiveKernelsCpp) &&
                  pkgversion(ReactiveKernelsCpp) >= v"0.1.11"

# Read the written buffer as well as both return values in the caller.
@traceable function sticks(s, alpha)
    lw = similar(s, length(s) + 1)
    lp, pos = dirichlet_log_simplex!(lw, s; alpha=alpha)
    (lp, pos, lw)
end
# Older C++ exporters require one array instead of a tuple containing one.
@traceable function packed_sticks(s, alpha)
    lw = similar(s, length(s) + 1)
    lp, _ = dirichlet_log_simplex!(lw, s; alpha=alpha)
    out = similar(s, length(lw) + 1)
    out[1] = lp
    for k in eachindex(lw)
        out[k+1] = lw[k]
    end
    out
end

@kernel scalar_kernel(s::Vector{Float64}, alpha::Float64) = begin
    result = sticks(s, alpha)
    packed = packed_sticks(s, alpha)
    return result
end
@kernel vector_kernel(s::Vector{Float64}, alpha::Vector{Float64}) = begin
    result = sticks(s, alpha)
    packed = packed_sticks(s, alpha)
    return result
end

# The first call must work in the same function that prepared the kernel.
function first_sticks(kernel, s, alpha)
    prepared = prepare(kernel)
    prepared(s, alpha)
end

# Each input packs the stick coordinates followed by the live concentrations.
scalar_inputs(v) = view(v, 1:length(v)-1), v[end]
vector_inputs(v) = (n = length(v) ÷ 2; (view(v, 1:n), view(v, n+1:length(v))))
const SCALAR_CASES = ([1.2], [0.3, -0.5, 1.2], [-1.5, -1.5, 0.001], [0., 0., 1.])
const VECTOR_CASES = ([1.2], [0.3, -0.5, 1.2, 0.4, 2.], [-1.5, -1.5, 0.001, 0.5, 0.001], [0., 0., 1., 1., 1.])

function component(inputs::F, v, i) where {F}
    lp, _, lw = sticks(inputs(v)...)
    i == 0 ? lp : lw[i]
end

function check_jax(source, python, inputs, cases, python_inputs)
    lines = mktempdir() do dir
        write(joinpath(dir, "model.py"), source)
        write(joinpath(dir, "check.py"), """
        import sys
        import jax
        import jax.numpy as jnp
        jax.config.update('jax_enable_x64', True)
        import model

        def values(v):
            lp, pos, lw = model.kernel($python_inputs)
            return jnp.append(lp, lw), pos

        jacobian = jax.jit(jax.jacrev(values, has_aux=True))
        for case in sys.argv[1:]:
            v = jnp.array([float(x) for x in case.split(',')])
            y, _ = values(v)
            jac, pos = jacobian(v)
            print(int(pos), *y.tolist(), *jac.ravel().tolist())
        """)
        arguments = [join(v, ',') for v in cases]
        readlines(`$python $(joinpath(dir, "check.py")) $arguments`)
    end
    @test length(lines) == length(cases)
    covered_underflow = false
    for (line, v) in zip(lines, cases)
        lp, pos, lw = sticks(inputs(v)...)
        K = length(lw)
        result = parse.(Float64, split(line))
        @test all(isfinite, result)
        @test result[1] == pos == K - 1
        @test result[2] ≈ lp rtol=1e-10 atol=1e-10
        @test all(isapprox.(result[3:K+2], lw; rtol=1e-10, atol=1e-10))
        underflow = iszero.(exp.(lw))
        @test iszero.(exp.(result[3:K+2])) == underflow
        covered_underflow |= any(underflow)
        gradients = reshape(result[K+3:end], length(v), K+1)
        for i in 0:K
            dv = zero(v)
            Enzyme.autodiff(Reverse, Const(component), Active, Const(inputs), Duplicated(v, dv), Const(i))
            @test all(isapprox.(gradients[:, i+1], dv; rtol=1e-8, atol=1e-9))
        end
    end
    @test covered_underflow
end

owned(x::Real) = x
owned(x::AbstractVector) = collect(x)

# Both C++ runtimes behind one signature: a status, and the length by reference.
cpp_formals(::Float64) = ("const double* s, int64_t ns, double alpha", "s, ns, alpha")
cpp_formals(::Vector{Float64}) = ("const double* s, int64_t ns, const double* alpha, int64_t na", "s, ns, alpha, na")
function cpp_unit(kernel, alpha, runtime)
    formals, names = cpp_formals(alpha)
    want = CPP_TUPLE ? :result : :packed
    source = string(cpp_source(kernel; have=(:s, :alpha), want, name=:log_sticks, runtime))
    body = if CPP_TUPLE
        # Use the same result as Julia and JAX. Write the weights directly
        # after the density in the test buffer and check the position too.
        call = runtime === :portable ? "if (log_sticks(&inputs, &outputs)) return 1;" :
            "try { log_sticks(&inputs, &outputs); } catch (...) { return 1; }"
        """
        if (capacity < 1) return 1;
        log_sticks_inputs inputs{$names};
        log_sticks_outputs outputs{};
        auto& result = outputs.rk_result;
        result.item_3.data = out + 1;
        result.item_3.capacity = capacity - 1;
        $call
        if (result.item_2 != ns) return 1;
        out[0] = result.item_1;
        *length = result.item_3.length + 1;
        return 0;
        """
    else
        runtime === :portable ? "return log_sticks($names, out, capacity, length);" :
            "try { *length = log_sticks($names, out, capacity); return 0; } catch (...) { return 1; }"
    end
    source * """

    extern "C" int checked($formals, double* out, int64_t capacity, int64_t* length) {
      $body
    }
    """
end

function call_cpp(entry, s, alpha::Float64)
    out, len = fill(NaN, length(s) + 2), Ref(Int64(-1))
    status = ccall(entry, Cint, (Ptr{Float64}, Int64, Float64, Ptr{Float64}, Int64, Ref{Int64}),
                   s, length(s), alpha, out, length(out), len)
    status, len[], out
end
function call_cpp(entry, s, alpha::Vector{Float64})
    out, len = fill(NaN, length(s) + 2), Ref(Int64(-1))
    status = ccall(entry, Cint, (Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ref{Int64}),
                   s, length(s), alpha, length(alpha), out, length(out), len)
    status, len[], out
end

function check_cpp(source, compiler, inputs, cases, invalid)
    mktempdir() do dir
        file, library = joinpath(dir, "unit.cpp"), joinpath(dir, "unit." * Libdl.dlext)
        write(file, source)
        run(`$compiler -std=c++17 -O1 -fPIC -shared $file -o $library`)
        Libdl.dlopen(library) do handle
            entry = Libdl.dlsym(handle, :checked)
            for v in cases
                s, alpha = owned.(inputs(v))
                lp, _, lw = sticks(s, alpha)
                status, len, out = call_cpp(entry, s, alpha)
                @test status == 0
                @test len == length(out)
                @test all(isapprox.(out, [lp; lw]; rtol=1e-10, atol=1e-10))
            end
            @test first(call_cpp(entry, [0.3], invalid)) != 0
        end
    end
end

@testset "ReactiveKernels Dirichlet log simplex" begin
    @test Base.get_extension(ReparametrizableDistributions, :ReactiveKernelsExt) !== nothing
    python = get(ENV, "RK_JAX_PYTHON", "")
    compiler = Sys.which("c++")
    s = collect(range(-1.3, 1.3; length=7))
    @testset "$name concentration" for (name, kernel, alpha, invalid, inputs, cases, python_inputs) in (
            ("scalar", scalar_kernel, 0.23, -1.0, scalar_inputs, SCALAR_CASES, "v[:-1], v[-1]"),
            ("vector", vector_kernel, collect(range(0.02, 2.; length=8)), [0.5, -1.0], vector_inputs, VECTOR_CASES,
             "v[:len(v) // 2], v[len(v) // 2:]"))
        @test first_sticks(kernel, s, alpha) == sticks(s, alpha)
        jax = jax_source(kernel; have=(:s, :alpha), want=:result)
        # C++ translation of similar and logbeta first shipped in 0.2.141.
        cpp = if pkgversion(ReactiveKernels) >= v"0.2.141"
            [cpp_unit(kernel, alpha, runtime) for runtime in (:exceptions, :portable)]
        end
        if isempty(python)
            @test_skip "Set RK_JAX_PYTHON to run the JAX comparisons"
        else
            check_jax(jax, python, inputs, cases, python_inputs)
        end
        if cpp === nothing
            @test_skip "Dirichlet C++ export requires ReactiveKernels 0.2.141 or later"
        elseif compiler === nothing
            @test_skip "Install a C++17 compiler to run the C++ comparisons"
        else
            foreach(source -> check_cpp(source, compiler, inputs, cases, invalid), cpp)
        end
    end
end

end
