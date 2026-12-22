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

# Products, logs and the accumulated density need at least Float64 precision.
_working_precision(a) = convert(promote_type(Float64, typeof(a)), a)
# ReactiveKernels' C++ emitter does not translate promote_type.
_working_precision(a::Float64) = a

# Every transform starts from `init` here, so that `init=(0, 0)` or a Float32
# density neither changes the accumulator's type in the first step nor makes
# the returned type depend on whether there was one.
_start(init) = (_working_precision(init[1]), init[2])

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
