# A coordinate of the source, in the units and order used by the caller.
# Bounds are in numerical order. Direction affects comparisons, not membership.
const _GradeValue = Union{QQ,AlgebraicReal}

struct _GradeAxis
    integer::Bool
    direction::Int
    lower::Union{Nothing,_GradeValue}
    upper::Union{Nothing,_GradeValue}
    left_closed::Bool
    right_closed::Bool

    function _GradeAxis(; integer=false, direction=1, lower=nothing, upper=nothing,
                          left_closed=false, right_closed=false)
        direction in (-1, 1) || throw(ArgumentError("expected direction +1 or -1"))
        lo = lower === nothing ? nothing : _grade_value(lower)
        hi = upper === nothing ? nothing : _grade_value(upper)
        (lo === nothing && left_closed || hi === nothing && right_closed) &&
            throw(ArgumentError("infinite endpoints must be open"))
        if integer
            all(x -> x === nothing || isinteger(x), (lo, hi)) ||
                throw(ArgumentError("integer axes require integral endpoints"))
        end
        if lo !== nothing && hi !== nothing
            nonempty = integer ? lo + !left_closed <= hi - !right_closed :
                       lo < hi || (lo == hi && left_closed && right_closed)
            nonempty || throw(ArgumentError("empty source interval"))
        end
        new(integer, direction, lo, hi, left_closed, right_closed)
    end
end

_grade_value(x::AlgebraicReal) = x
_grade_value(x::Real) = _grade_convert(QQ, x)
_orient(direction, x) = direction == 1 ? x : -x
function _orient(direction, x::BigFloat)
    direction == 1 && return x
    # Julia rounds even unary negation at the working precision.
    return setprecision(() -> -x, BigFloat, precision(x))
end
_orient(direction, x::Rational{<:Base.BitInteger}) = direction == 1 ? x : -QQ(x)
function _orient(direction, x::Base.BitInteger)
    direction == 1 && return x
    # The opposite of typemin(Int) or an unsigned value may need more bits.
    return x isa Unsigned || x == typemin(typeof(x)) ? -big(x) : -x
end
_axis_precedes(direction, x, y) = direction == 1 ? x <= y : x >= y

function _in_axis(a::_GradeAxis, x)
    a.integer && !isinteger(x) && return false
    a.lower !== nothing && (x < a.lower || (!a.left_closed && x == a.lower)) && return false
    a.upper !== nothing && (x > a.upper || (!a.right_closed && x == a.upper)) && return false
    return true
end

# Cut tests always advance in the increasing index order. Normalize open
# integer endpoints to the first and last permitted integer for these tests.
function _oriented_bounds(a::_GradeAxis)
    lo, hi = a.lower, a.upper
    lc, rc = a.left_closed, a.right_closed
    if a.integer
        if lo !== nothing && !lc
            lo += 1
            lc = true
        end
        if hi !== nothing && !rc
            hi -= 1
            rc = true
        end
    end
    a.direction == 1 && return lo, hi, lc, rc
    return hi === nothing ? nothing : -hi, lo === nothing ? nothing : -lo, rc, lc
end

_axis_description(a::_GradeAxis) =
    (; type=a.integer ? :integer : :real, direction=a.direction == 1 ? :ascending : :descending,
       lower=a.lower, upper=a.upper, left_closed=a.left_closed, right_closed=a.right_closed)
