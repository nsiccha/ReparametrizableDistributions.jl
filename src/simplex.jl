# At uniform weights the log density includes -K*a*log(K). Cancel that
# against the leading terms of the log gammas before evaluating them.
function _simplex_peak(K, a::Float64)
    ((K - 1) * (log(a) - log(2π)) - log(K)) / 2 +
        stirling_error(K * a) - K * stirling_error(a)
end

# Change from the uniform stick, with r components left after this one.
# The two ratios are 1+r*d and 1-d. Their linear terms cancel, so sum
# log1p(u)-u near zero. Farther away, use the unsaturated log probabilities.
function _stick_logratio(x, r, log_v, log_1mv)
    if -1 < x < 1
        t = expm1(oftype(log_v, x))
        d = t / (r + 1 + t)
        return log1pmx(r * d) + r * log1pmx(-d)
    end
    log_v + log(r + 1) + r * (log_1mv + log1p(1 / r))
end

"""
    simplex!(values, x; alpha=1.0, init=(0.0, 0)) -> (lp, pos)

Write a `K`-component simplex into `values` by centered logistic stick breaking
of `K-1` unconstrained coordinates from `x`. Return the symmetric
Dirichlet(`alpha`) log density plus the transform's log Jacobian, including
the Dirichlet normalizing constant, threaded through `(lp, pos)` in `init`.
Zero coordinates map to the uniform simplex. `K ≥ 1` and `alpha` must be
positive and finite.
Only `values` is mutated; it must not alias `x`.

Both portions of each stick are computed in log space. The log density stays
finite for large finite coordinates even if a stored component underflows.
"""
function simplex!(values::AbstractVector, x::AbstractVector; alpha=1.0, init=(0.0, 0))
    K = length(values)
    K > 0 || throw(ArgumentError("a simplex needs at least one component"))
    _check_dirichlet_concentration(alpha)
    Base.require_one_based_indexing(values, x)
    # Match the precision of the log(K - i) shift before multiplying by K.
    # Integer products can wrap and narrow floats can overflow first.
    a = _working_precision(alpha)
    # Once multiplying by a can cost half the significand, measure the
    # density relative to its peak. Ordinary concentrations need no extra logs.
    if a isa Float64 && a >= inv(sqrt(eps(Float64)))
        return _simplex_sticks!(values, x, a, init, true)
    end
    _simplex_sticks!(values, x, a, init, false)
end

# Inline the constant choice above so it stays outside the stick loop.
@inline function _simplex_sticks!(values, x, a, init, relative)
    K = length(values)
    lp, pos = _start(init)
    log_remaining = zero(lp)
    for i in 1:K-1
        xi, pos = advance!!(x, pos)
        r = K - i
        z = xi - log(r)
        log_v, log_1mv = _log_stick(z)
        log_value = log_remaining + log_v
        values[i] = exp(log_value)
        lp += a * (relative ? _stick_logratio(xi, r, log_v, log_1mv) : log_value)
        log_remaining += log_1mv
    end
    values[K] = exp(log_remaining)
    lp += relative ? _simplex_peak(K, a) : a * log_remaining + loggamma(K * a) - K * loggamma(a)
    lp, pos
end
