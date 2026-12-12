"""
    lkj_cholesky!(L, x; eta=1.0, init=(0.0, 0)) -> (lp, pos)

Write the lower triangle of an `n × n` covariance Cholesky factor `L` from
`n(n+1)/2` unconstrained coordinates. `L` may be a matrix, a matrix view, or
a `LowerTriangular`. Only its lower triangle is written; ignore its upper
triangle when using an ordinary matrix. Inputs and output must not alias.

Coordinates are consumed row by row: a log scale with a standard normal
prior, then `i-1` unconstrained partial correlations for row `i`. Partial
correlation `j` is `tanh(xij / sqrt(n-j))`. Thus row `i` has norm
`exp(log_scale_i)`, and its normalized factor has an LKJ(`eta`) prior.

Return the log prior plus correlation-transform Jacobian, added to `init[1]`,
and the new position after `init[2]`. As in BRM's original transform, omit
the LKJ normalizing constant and the constant Jacobian of the `sqrt(n-j)`
rescaling. This is a proportional density for **fixed** `n` and `eta`, not
a normalized density for comparing or inferring `eta`.

`eta` must be positive and finite. An empty factor consumes nothing. The remaining
squared row norm is accumulated in log space, preserving finite densities
and derivatives at zero correlations and at saturated `tanh` values.
"""
function lkj_cholesky!(L::AbstractMatrix, x::AbstractVector; eta=1.0, init=(0.0, 0))
    n = checksquare(L)
    0 < eta < Inf || throw(DomainError(eta, "LKJ concentration must be positive and finite"))
    Base.require_one_based_indexing(L, x)
    lp, pos = init
    for i in 1:n
        log_scale, pos = advance!!(x, pos)
        lp += logpdf(Normal(), log_scale)
        log_remaining = zero(log_scale)
        for j in 1:i-1
            xi, pos = advance!!(x, pos)
            z = xi / sqrt(n - j)
            L[i, j] = exp(log_scale + log_remaining / 2) * tanh(z)
            # log(1 - tanh(z)^2), without subtracting nearly equal numbers.
            # log1pexp's derivative is regular at zero, unlike log(abs(tanh(z))).
            log_sech2 = 2 * (log(2) - z - log1pexp(-2 * z))
            lp += log_remaining / 2 + log_sech2
            log_remaining += log_sech2
        end
        L[i, i] = exp(log_scale + log_remaining / 2)
        lp += (n - i + 2 * eta - 2) * log_remaining / 2
    end
    lp, pos
end
