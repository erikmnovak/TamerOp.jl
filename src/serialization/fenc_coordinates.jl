# Source records and axis tests. Convert to increasing coordinates only for
# the cut index. Polynomial cases and source queries use the original values.

function _fenc_coordinate(s, integer)
    if integer
        occursin(r"\A[+-]?[0-9]+\z", s) || _fenc_error("expected an integer coordinate")
    end
    startswith(s, "root[") || return _fringe_scalar(QQField(), s)
    m = match(r"\Aroot\[([0-9]+)\]\(([^()]+)\)\z", s)
    m === nothing && _fenc_error("invalid algebraic root")
    tokens = split(m[2], ',')
    length(tokens) >= 2 && all(t -> occursin(r"\A[+-]?[0-9]+\z", t), tokens) ||
        _fenc_error("expected integer coefficients of a nonconstant polynomial")
    coefficients = parse.(BigInt, tokens)
    !iszero(last(coefficients)) || _fenc_error("zero leading coefficient")
    index = parse(BigInt, m[1])
    1 <= index < length(coefficients) || _fenc_error("invalid real root index")
    roots = _coordinate_roots(_COORDINATE_POLYNOMIAL_RING(coefficients))
    index <= length(roots) || _fenc_error("no such distinct real root")
    return AlgebraicReal(roots[Int(index)])
end

function _fenc_parameter(words)
    length(words) in 2:4 && words[2] in ("integer", "real") ||
        _fenc_error("expected a name, type, optional interval and direction")
    integer = words[2] == "integer"
    explicit = last(words) in ("ascending", "descending")
    direction = last(words) == "descending" ? -1 : 1
    count = length(words) - explicit
    count == 2 && return _GradeAxis(; integer, direction)
    count == 3 || _fenc_error("unexpected parameter fields")
    # The commas within a root belong to its polynomial.
    m = match(r"\A([(\[])([^,()]+(?:\([^()]*\))?),([^,()]+(?:\([^()]*\))?)([)\]])\z", words[3])
    m === nothing && _fenc_error("invalid parameter interval")
    lower = m[2] == "-inf" ? nothing : _fenc_coordinate(m[2], integer)
    upper = m[3] == "inf" ? nothing : _fenc_coordinate(m[3], integer)
    return _GradeAxis(; integer, direction, lower, upper,
                      left_closed=m[1]=="[", right_closed=m[4]=="]")
end

function _fenc_parameters(io, domain)
    if domain !== :product
        names = _fringe_list(_fenc_record(io), "parameters")
        _fringe_parameters(names)
        return names, fill(_GradeAxis(integer=domain === :lattice), length(names))
    end
    names, source = String[], _GradeAxis[]
    while true
        start = position(io)
        line = _fenc_record(io)
        if first(split(line)) != "parameter"
            seek(io, start)
            break
        end
        words = _fringe_words(line, "parameter")
        push!(source, _fenc_parameter(words))
        push!(names, first(words))
    end
    _fringe_parameters(names)
    return names, source
end

# After ordering the tests it suffices to check the two outer cells. An
# inclusive cut at a closed upper bound can leave exactly one point there.
function _fenc_check_ends(axis, name, first_cut, first_strict, last_cut, last_strict)
    lo, hi, lc, rc = _oriented_bounds(axis)
    lo === nothing || first_cut > lo || (lc && first_strict && first_cut == lo) ||
        _fenc_error("empty first cell on $name")
    hi === nothing || last_cut < hi || (rc && !last_strict && last_cut == hi) ||
        _fenc_error("empty last cell on $name")
end

function _fenc_axis(io, name, axis)
    line = _fenc_record(io)
    words = _fringe_words(line, "axis")
    !isempty(words) && words[1] == name || _fenc_error("expected axis $name")
    if length(words) == 5 && words[2] == "range"
        start = _orient(axis.direction, _fenc_coordinate(words[3], axis.integer))
        step = _fenc_coordinate(words[4], axis.integer)
        n = _fringe_nat(words[5])
        step > 0 && n > 0 || _fenc_error("range requires a positive step and count")
        _fenc_check_ends(axis, name, start, false, start + (n-1)*step, false)
        values = start isa QQ ? QQ[start] : _GradeValue[start]
        return _FencAxis(values, falses(0), step, Base.checked_add(n, 1))
    end
    # Strip just the list delimiters. Root tokens contain their own parentheses.
    tests = join(@view(words[2:end]), ' ')
    if startswith(tests, '(')
        endswith(tests, ')') || _fenc_error("unclosed axis list")
        tests = strip(chop(tests; head=1, tail=1))
        isempty(tests) && _fenc_error("empty axis list")
    end
    tokens = split(tests)
    iseven(length(tokens)) || _fenc_error("expected threshold tests")
    values = occursin("root[", tests) ? _GradeValue[] : QQ[]
    strict = BitVector()
    written = axis.integer ? BitVector() : strict
    operators = axis.direction == 1 ? (">", ">=") : ("<", "<=")
    for k in 1:2:length(tokens)
        tokens[k] in operators || _fenc_error("invalid comparison on $name")
        open = tokens[k] == first(operators)
        axis.integer && push!(written,open)
        t = _orient(axis.direction, _fenc_coordinate(tokens[k+1], axis.integer))
        if axis.integer && open
            t += 1
            open = false
        end
        isempty(values) || (last(values),last(strict)) < (t,open) ||
            _fenc_error("axis $name has an empty cell")
        push!(values, t)
        push!(strict, open)
    end
    isempty(values) || _fenc_check_ends(axis, name, first(values), first(strict), last(values), last(strict))
    return _FencAxis(values, strict, zero(QQ), length(values)+1,written)
end

function _fenc_axis_index(a, x)
    if !iszero(a.step)
        q = (x - first(a.values)) / a.step
        return 1 + Int(clamp(floor(BigInt, q)+1, 0, a.size-1))
    end
    # A strict test follows the inclusive test at the same threshold.
    lo, hi = 1, a.size
    while lo < hi
        k = lo + ((hi-lo) >> 1)
        passes = a.strict[k] ? x > a.values[k] : x >= a.values[k]
        passes ? (lo=k+1) : (hi=k)
    end
    return lo
end

_fenc_index(d, i, x) = _fenc_axis_index(d.axes[i], _orient(d.source[i].direction, x))
