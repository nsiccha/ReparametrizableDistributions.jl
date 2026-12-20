module ReparametrizableDistributions

using Distributions: Normal, logpdf
using LinearAlgebra: checksquare
using LogExpFunctions: log1pexp, log1pmx
using SpecialFunctions: loggamma, logbeta, stirling_error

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

_valid_concentration(a) = 0 < a < Inf
_check_dirichlet_concentration(a) =
    _valid_concentration(a) || throw(DomainError(a, "Dirichlet concentration must be positive and finite"))

# Products and logs need at least the working precision of the default density.
_working_concentration(a) = convert(promote_type(Float64, typeof(a)), a)

# log σ(x) and log σ(-x) differ by x. Compute the larger one directly,
# then subtract to get the smaller. Select the same side at zero for
# both results so their derivatives there are +1/2 and -1/2.
@inline function _log_stick(x)
    positive = x > 0
    hi = -log1pexp(ifelse(positive, -x, x))
    ifelse(positive, hi, hi + x), ifelse(positive, hi - x, hi)
end

include("lkj_cholesky.jl")
include("simplex.jl")
include("dirichlet_simplex.jl")
include("partial_centering.jl")

end
