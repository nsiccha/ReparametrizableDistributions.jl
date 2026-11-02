# Parity oracle from BRM 9b56261dbb2d6140c8c1040be9663b9c87a53e38.
# Kept solely to verify the extraction; probability/Jacobian tests are independent.
legacy_log_abs_tanh(x) = log1mexp(-2abs(x)) - log1pexp(-2abs(x))

legacy_cholesky!(L, x; eta=1.0) = begin
    n = LinearAlgebra.checksquare(L)
    pos = 0
    lprior = 0.0
    log_scale, pos = advance!!(x, pos)
    lprior += logpdf(Normal(), log_scale)
    L[1, 1] = exp(log_scale)
    for i in 2:n
        log_scale, pos = advance!!(x, pos)
        lprior += logpdf(Normal(), log_scale)
        xi, pos = advance!!(x, pos)
        tmp = legacy_log_abs_tanh(xi / sqrt(n-1))
        L[i, 1] = sign(xi) * exp(log_scale + tmp)
        log_sos = 2 * tmp
        lprior += log1mexp(log_sos)
        for j in 2:i-1
            xi, pos = advance!!(x, pos)
            tmp1 = .5 * log1mexp(log_sos)
            lprior += tmp1
            tmp2 = legacy_log_abs_tanh(xi / sqrt(n-j))
            lprior += log1mexp(2*tmp2)
            tmp = tmp1 + tmp2
            L[i, j] = sign(xi) * exp(log_scale + tmp)
            log_sos = logaddexp(log_sos, 2*tmp)
        end
        L[i, i] = exp(log_scale + .5 * log1mexp(log_sos))
        lprior += (n - i + 2*eta-2) * .5 * log1mexp(log_sos)
    end
    lprior
end


legacy_simplex!(values, x; alpha=1.0) = begin
    K = length(values)
    lp = 0.0
    log_cum_prod = 0.0
    for i in 1:K-1
        log_zi = -log1pexp(-(x[i] - log(K - i)))
        log_xi = log_cum_prod + log_zi
        values[i] = exp(log_xi)
        lp += alpha * log_xi
        log_cum_prod += log1mexp(log_zi)
    end
    values[K] = exp(log_cum_prod)
    lp += alpha * log_cum_prod
    lp += loggamma(K * alpha) - K * loggamma(alpha)
    lp
end
