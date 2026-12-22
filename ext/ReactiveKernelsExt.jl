module ReactiveKernelsExt

import ReparametrizableDistributions as RD
using ReactiveKernels: TraceableSource, register_source_provider!

# The methods the emitters cannot read from lowered code, because they loop or
# write a buffer they were given, each with the argument types that select it.
const SOURCES = IdDict{Any,Tuple{Type,TraceableSource}}(
    RD.dirichlet_log_simplex! => (Tuple{AbstractVector,AbstractVector},
        TraceableSource((:log_values, :x), RD._dirichlet_body, RD;
                        keywords=(:alpha, :(centering=0), :(init=(0.0, 0))))),
    RD._check_concentrations => (Tuple{AbstractVector,Any},
        TraceableSource((:alpha, :K), RD._check_body, RD)),
    RD._tail_concentrations => (Tuple{AbstractVector{Float64},AbstractVector{Float64}},
        TraceableSource((:log_values, :alpha), RD._tails_body, RD)),
    RD._sum_tails! => (Tuple{Any,Any},
        TraceableSource((:tails, :alpha), RD._sum_tails_body, RD)))

function dirichlet_source(f, argtypes)
    haskey(SOURCES, f) || return nothing
    signature, source = SOURCES[f]
    argtypes <: signature ? source : nothing
end

function __init__()
    register_source_provider!(dirichlet_source)
end

end
