module ReactiveKernelsExt

import ReparametrizableDistributions as RD
using ReactiveKernels: TraceableSource, register_source_provider!

function dirichlet_source(f, argtypes)
    f === RD.dirichlet_log_simplex! || return nothing
    argtypes <: Tuple{AbstractVector,AbstractVector} || return nothing
    TraceableSource((:log_values, :x), RD._dirichlet_body, RD;
                    keywords=(:alpha, :(centering=0), :(init=(0.0, 0))))
end

function __init__()
    register_source_provider!(dirichlet_source)
end

end
