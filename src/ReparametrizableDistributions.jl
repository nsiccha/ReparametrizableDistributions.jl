module ReparametrizableDistributions

using Distributions: Normal, logpdf
using LinearAlgebra: checksquare
using LogExpFunctions: log1pexp
using SpecialFunctions: loggamma, logbeta

export advance!!, lkj_cholesky!, simplex!, dirichlet_log_simplex!, PartiallyCentered, reparam

"""
    advance!!(x, pos)
    advance!!(x, pos, n)

Read the next element, or a view of the next `n` elements, from `x` after
position `pos`. Return `(value_or_view, new_pos)`. The view aliases `x`;
callers must treat it as read-only. Positions count consumed elements of a
one-based vector; neither method changes the vector.
"""
@inline advance!!(x, pos) = x[pos + 1], pos + 1
@inline advance!!(x, pos, n) = view(x, pos + 1:pos + n), pos + n

include("lkj_cholesky.jl")
include("simplex.jl")
include("dirichlet_simplex.jl")
include("partial_centering.jl")

end
