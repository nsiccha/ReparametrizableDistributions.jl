"""
    PartiallyCentered(c)

A scalar normal location/scale coordinate system with centering `c`:
`x = c * loc + exp(c * log_scale) * z` for standardized `z`.
`c = 0` is non-centered; `c = 1` is centered. Intermediate centerings
interpolate continuously. The object stores only `c`; adaptation belongs
to the sampler. Use floating-point `c` when a sampler will update it.
"""
struct PartiallyCentered{C}
    c::C
end

# Real-valued affine arithmetic must not inherit machine integers' modular
# subtraction. Widen integer operands before arithmetic, keeping exact integer
# residuals (including adjacent large integers) and floating-point types intact.
@inline _reparam_operand(x) = x
@inline _reparam_operand(x::Union{Signed,Unsigned}) = signed(widen(x))

# A floating endpoint would convert adjacent large integers to the same float
# before subtraction. Keep the correction term for the derivative in c.
@inline _residual(x, c, loc) = x - c * loc
@inline function _residual(x::Integer, c::AbstractFloat, loc::Integer)
    isone(c) ? (x - loc) + (1 - c) * loc : x - c * loc
end

# Scale in steps when the exponential alone would overflow or lose precision
# in the subnormal range. Even the ratio of the largest to the smallest
# nonzero float fits as four normal factors. Multiply into x at each step,
# including at zero, so its derivative is preserved.
@inline function _scale_exp(x, logjac, offset=zero(x))
    v, j, b = promote(x, float(logjac), offset)
    if j isa Union{Float16,Float32,Float64} && abs(j) > -log(floatmin(typeof(j)))
        factor = exp(j / 4)
        isinf(factor) && iszero(v) && return b
        return muladd(v * factor * factor * factor, factor, b)
    end
    muladd(v, exp(j), b)
end

"""
    reparam(target::PartiallyCentered, source::PartiallyCentered,
            x::Real, loc::Real, log_scale::Real) -> (logjac, y)
    reparam(target, source, x, g::Real, loc, log_scale) -> (logjac, y, gy)

Map a scalar from `source` to `target` coordinates. `logjac` is
`log(abs(dy/dx)) = (target.c - source.c) * log_scale`. With `g`, also
transport a coordinate gradient to `gy = g / exp(logjac)`, treating the
location and scale as fixed. Parameter-dependent gradient terms belong to
the caller's density differentiation. Machine integers are widened before
affine arithmetic. Widening 128-bit integers uses `BigInt`, so results can
promote to `BigFloat` even with some floating-point arguments.
"""
@inline function reparam(target::PartiallyCentered, source::PartiallyCentered,
                         x::Real, loc::Real, log_scale::Real)
    target_c, source_c = _reparam_operand(target.c), _reparam_operand(source.c)
    x, loc, log_scale = _reparam_operand(x), _reparam_operand(loc), _reparam_operand(log_scale)
    delta = target_c - source_c
    logjac = log_scale * delta
    if abs(delta) <= abs(source_c) / 2 && abs(logjac) <= 0.5
        # Near identity, subtract the two offsets before multiplying by loc.
        # Returning x at equality would drop both centering derivatives.
        change = expm1(logjac)
        y = x + (x * change + (delta - source_c * change) * loc)
    else
        residual = _residual(x, source_c, loc)
        offset = target_c * loc
        if isinf(residual) && logjac < 0
            # Opposite signs can overflow the subtraction before a contraction.
            y = _scale_exp(x, logjac, offset) - _scale_exp(source_c * loc, logjac)
        else
            y = _scale_exp(residual, logjac, offset)
        end
    end
    logjac, y
end

@inline function reparam(target::PartiallyCentered, source::PartiallyCentered,
                         x::Real, g::Real, loc::Real, log_scale::Real)
    logjac, y = reparam(target, source, x, loc, log_scale)
    logjac, y, _scale_exp(g, -logjac)
end
