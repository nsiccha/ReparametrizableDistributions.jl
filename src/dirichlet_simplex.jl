_valid_concentration(a) = 0 < a < Inf
_check_dirichlet_concentration(a) =
    _valid_concentration(a) || throw(DomainError(a, "Dirichlet concentration must be positive and finite"))

# Products, logs and the accumulated density need at least Float64 precision.
_working_precision(a) = convert(promote_type(Float64, typeof(a)), a)
# ReactiveKernels' C++ emitter does not translate promote_type.
_working_precision(a::Float64) = a

# log σ(x) and log σ(-x) differ by x. Compute the larger one directly,
# then subtract to get the smaller. Select the same side at zero for
# both results so their derivatives there are +1/2 and -1/2.
@inline function _log_stick(x)
    positive = x > 0
    hi = -log1pexp(ifelse(positive, -x, x))
    ifelse(positive, hi, hi + x), ifelse(positive, hi - x, hi)
end

# `centering::C` makes Julia specialize on a function-valued centring, which
# it otherwise passes through to `_stick_scale` unspecialized.
"""
    dirichlet_log_simplex!(log_values, x; alpha, centering=0, init=(0.0, 0)) -> (lp, pos)

Write `log w` of a `K`-component simplex `w ~ Dirichlet(alpha)` into
`log_values`, from `K-1` unconstrained coordinates of `x`, and return the log
density of those coordinates threaded through `(lp, pos)` in `init`. Use it
when the concentration is a model parameter: the weights are never formed, so
the density stays finite and exact where they underflow, and the frame removes
the funnel between a weight and a small sampled concentration.

`alpha` is a vector of `K` concentrations or one scalar for the symmetric
`Dirichlet(K, alpha)`; every concentration must be positive and finite. `alpha`
may depend on other parameters, and the result is differentiable in it.
`log_values` is caller-owned output and must not alias `x` or `alpha`. Use
`exp.(log_values)` when you need the weights themselves. For a floating-point
type `T`, `floatmin(T)` is the smallest positive normal number. Exponentiation
can yield a smaller positive number (a subnormal) or round to zero even when
the log weight and log density are finite.

Stick `k` is `V_k ~ Beta(a_k, b_k)`, with `b_k = a_{k+1} + … + a_K`, and
`w_k = V_k * prod((1 - V_j) for j < k)`. Coordinate `s_k` gives it through

    logit V_k = log σ(s_k) / A_k - log σ(-s_k) / B_k

with stick scales `A_k = a_k^(1-c)` and `B_k = b_k^(1-c)`. The default
`centering=0` is the fully non-centred frame, `A_k = a_k` and `B_k = b_k`: the
standard deviation of `s_k` stays between about 1.35 and 2 for stick
concentrations `a_k`, `b_k` from 0.005 to 1.3, so a small sampled concentration
does not rescale its coordinate.
`centering=1` gives `logit V_k = s_k`, the centred logistic stick. `centering`
may also be a function from a concentration to its centring, applied to
`a_k` and `b_k` separately. For example, `a -> a^2 / (a^2 + 1)` keeps sticks
with large, informative concentrations centred and leaves small ones
non-centred.

`lp` adds, per stick, `log Beta(V_k | a_k, b_k) + log |dV_k/ds_k|`, computed
without forming `V_k`. Their sum equals
`logpdf(Dirichlet(alpha), w) + log|det(dw[1:K-1]/ds)|`, including the
normalizer. It is not split into those two terms, because both grow like
`log σ(s_k) / a_k` and cancel at small concentrations.

The cost is linear in `K`. The suffix sums `b_k` are accumulated from the end
in floating-point arithmetic, so an earlier large concentration never swamps
a later small one. They reuse `log_values` when its element type can hold the
promoted concentration type; otherwise a temporary vector preserves their
precision and range. `K ≥ 1`; `K = 1` writes `log_values[1] = 0` and
consumes nothing. The same frame, with this default, is StanBlocks'
`dirichlet_stick_log_simplex`/`dirichlet_stick_lpdf` for Stan programs.
"""
function dirichlet_log_simplex!(log_values::AbstractVector, x::AbstractVector;
                                alpha, centering::C=0, init=(0.0, 0)) where {C}
    Base.require_one_based_indexing(log_values, x, alpha)
    _dirichlet_sticks!(log_values, x, alpha, centering, init)
end

# Preserve a Julia body for the optional ReactiveKernels source provider, which
# needs one for every method that loops or passes on a buffer to be written. The
# emitters already implement Julia's one-based indexing for their arrays, but
# translate no stepped range.
macro _save_body(name, def)
    esc(quote
        const $name = $(QuoteNode(def.args[2]))
        $def
    end)
end

@_save_body _dirichlet_body function _dirichlet_sticks!(log_values, x, alpha, centering::C, init) where {C}
    K = length(log_values)
    K > 0 || throw(ArgumentError("a simplex needs at least one component"))
    _check_concentrations(alpha, K)
    tails = _tail_concentrations(log_values, alpha)
    # Fix the density's type before the loop: `init=(0, 0)` or a Float32 density
    # must neither change type in the first step nor come back unchanged at K = 1.
    lp, pos = _working_precision(init[1]), init[2]
    log_rest = zero(lp)
    for k in 1:K-1
        pos += 1
        # Negation wraps for unsigned integers and signed minima.
        s = float(x[pos])
        a = _concentration(alpha, k)
        b = _tail_concentration(tails, log_values, alpha, k, K)
        A, log_A = _stick_scale(centering, a)
        B, log_B = _stick_scale(centering, b)
        log_sig, log_sig_neg = _log_stick(s)
        t = log_sig / A - log_sig_neg / B                   # logit V_k
        log_v, log_1mv = _log_stick(t)                      # log V_k, log(1 - V_k)
        log_values[k] = log_rest + log_v
        log_rest += log_1mv
        # Beta(V_k | a, b) |dV_k/ds_k|, with dV/ds = V (1 - V) dt/ds and
        # log(dt/ds) = log(σ(-s)/A + σ(s)/B) = log σ(-s) - log A + log1pexp(s + log A - log B).
        # Every step is log1pexp, smooth at the ties p == q and A == B where
        # an AD of logaddexp's tie branch loses half the derivative.
        lp += a * log_v + b * log_1mv - logbeta(a, b) +
              log_sig_neg - log_A + log1pexp(s + log_A - log_B)
    end
    log_values[K] = log_rest
    lp, pos
end

_check_concentrations(alpha::Real, K) = _check_dirichlet_concentration(alpha)

@_save_body _check_body function _check_concentrations(alpha::AbstractVector, K)
    length(alpha) == K || throw(DimensionMismatch(
        "a $K-component simplex needs $K concentrations, got $(length(alpha))"))
    for a in alpha
        _valid_concentration(a) || throw(DomainError(alpha, "Dirichlet concentrations must be positive and finite"))
    end
    nothing
end

_concentration(alpha::Real, k) = alpha
_concentration(alpha::AbstractVector, k) = alpha[k]

# b_k = a_{k+1} + … + a_K. A symmetric concentration needs no storage; a
# vector's suffix sums normally reuse log_values[1:K-1]. Do not wrap integer
# sums or narrow the concentrations just because the output has lower precision.
_tail_concentrations(log_values, alpha::Real) = nothing
function _tail_concentrations(log_values, alpha::AbstractVector)
    T = float(promote_type(eltype(log_values), eltype(alpha)))
    tails = T === eltype(log_values) ? log_values : similar(log_values, T, length(log_values) - 1)
    _sum_tails!(tails, alpha)
    # All concentrations are positive. If the largest suffix overflows
    # narrow storage, recompute in working precision before using any tail.
    W = promote_type(Float64, T)
    if W !== T && length(alpha) > 1 && !isfinite(tails[1])
        wide = similar(log_values, W, length(alpha) - 1)
        _sum_tails!(wide, alpha)
        return wide
    end
    tails
end
# Float64 storage already has the working precision and range, so the sums stay
# in log_values. The C++ emitter lets no helper return an array it was given.
@_save_body _tails_body function _tail_concentrations(log_values::AbstractVector{Float64},
                                                      alpha::AbstractVector{Float64})
    _sum_tails!(log_values, alpha)
    nothing
end
@_save_body _sum_tails_body function _sum_tails!(tails, alpha)
    K = length(alpha)
    tail = zero(eltype(tails))
    for i in 1:K-1
        k = K - i
        tail += alpha[k+1]
        tails[k] = tail
    end
    nothing
end
_tail_concentration(tails, log_values, alpha::Real, k, K) = (K - k) * _working_precision(alpha)
_tail_concentration(tails, log_values, alpha::AbstractVector, k, K) = _working_precision(tails[k])
_tail_concentration(::Nothing, log_values, alpha::AbstractVector, k, K) = log_values[k]

# Stick scale concentration^(1-c) and its logarithm. The integer default
# returns the concentration exactly. A floating-point centering must keep its
# derivative at zero, including when a concentration-dependent function returns 0.
@inline function _stick_scale(c::Real, concentration)
    a = _working_precision(concentration)
    c isa Integer && iszero(c) && return (a, log(a))
    log_scale = (1 - c) * log(a)
    exp(log_scale), log_scale
end
@inline _stick_scale(c, concentration) = _stick_scale(c(concentration), concentration)
