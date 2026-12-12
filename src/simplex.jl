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
    0 < alpha < Inf || throw(DomainError(alpha, "Dirichlet concentration must be positive and finite"))
    Base.require_one_based_indexing(values, x)
    lp, pos = init
    log_remaining = zero(lp)
    for i in 1:K-1
        xi, pos = advance!!(x, pos)
        z = xi - log(K - i)
        log_value = log_remaining - log1pexp(-z)
        values[i] = exp(log_value)
        lp += alpha * log_value
        log_remaining -= log1pexp(z)
    end
    values[K] = exp(log_remaining)
    lp += alpha * log_remaining + loggamma(K * alpha) - K * loggamma(alpha)
    lp, pos
end
