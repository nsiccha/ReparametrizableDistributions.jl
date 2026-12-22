module ReparametrizableDistributions

using LogExpFunctions: log1pexp
using SpecialFunctions: logbeta

export dirichlet_log_simplex!, PartiallyCentered, reparam

include("dirichlet_simplex.jl")
include("partial_centering.jl")

end
