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

"""
    reparam(target::PartiallyCentered, source::PartiallyCentered,
            x::Real, loc::Real, log_scale::Real) -> (logjac, y)
    reparam(target, source, x, g::Real, loc, log_scale) -> (logjac, y, gy)

Map a scalar from `source` to `target` coordinates. `logjac` is
`log(abs(dy/dx)) = (target.c - source.c) * log_scale`. With `g`, also
transport a coordinate gradient to `gy = g / exp(logjac)`, treating the
location and scale as fixed. Parameter-dependent gradient terms belong to
the caller's density differentiation.
"""
@inline function reparam(target::PartiallyCentered, source::PartiallyCentered,
                         x::Real, loc::Real, log_scale::Real)
    target_c, source_c = _reparam_operand(target.c), _reparam_operand(source.c)
    x, loc, log_scale = _reparam_operand(x), _reparam_operand(loc), _reparam_operand(log_scale)
    logjac = log_scale * (target_c - source_c)
    # Keep plain multiplication: xexpy returns a constant zero at a zero
    # residual, erasing the nonzero coordinate derivative exp(logjac).
    y = target_c * loc + (x - source_c * loc) * exp(logjac)
    logjac, y
end

@inline function reparam(target::PartiallyCentered, source::PartiallyCentered,
                         x::Real, g::Real, loc::Real, log_scale::Real)
    logjac, y = reparam(target, source, x, loc, log_scale)
    logjac, y, g / exp(logjac)
end
