# Source records and axis tests. Convert to increasing coordinates only for
# the cut index. Polynomial cases and source queries use the original values.

function _fenc_coordinate(s, integer)
    if integer
        occursin(r"\A[+-]?[0-9]+\z", s) || _encoding_error("expected an integer coordinate")
    end
    startswith(s, "root[") || return _fringe_scalar(QQField(), s)
    m = match(r"\Aroot\[([0-9]+)\]\(([^()]+)\)\z", s)
    m === nothing && _encoding_error("invalid algebraic root")
    tokens = split(m[2], ',')
    length(tokens) >= 2 && all(t -> occursin(r"\A[+-]?[0-9]+\z", t), tokens) ||
        _encoding_error("expected integer coefficients of a nonconstant polynomial")
    coefficients = parse.(BigInt, tokens)
    !iszero(last(coefficients)) || _encoding_error("zero leading coefficient")
    index = parse(BigInt, m[1])
    1 <= index < length(coefficients) || _encoding_error("invalid real root index")
    roots = _coordinate_roots(_COORDINATE_POLYNOMIAL_RING(coefficients))
    index <= length(roots) || _encoding_error("no such distinct real root")
    return AlgebraicReal(roots[Int(index)])
end

function _fenc_parameter(words)
    length(words) in 2:4 && words[2] in ("integer", "real") ||
        _encoding_error("expected a name, type, optional interval and direction")
    integer = words[2] == "integer"
    explicit = last(words) in ("ascending", "descending")
    direction = last(words) == "descending" ? -1 : 1
    count = length(words) - explicit
    count == 2 && return _GradeAxis(; integer, direction)
    count == 3 || _encoding_error("unexpected parameter fields")
    # The commas within a root belong to its polynomial.
    m = match(r"\A([(\[])([^,()]+(?:\([^()]*\))?),([^,()]+(?:\([^()]*\))?)([)\]])\z", words[3])
    m === nothing && _encoding_error("invalid parameter interval")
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
function _fenc_axis(io, name, axis)
    line = _fenc_record(io)
    words = _fringe_words(line, "axis")
    !isempty(words) && words[1] == name || _encoding_error("expected axis $name")
    if length(words) == 5 && words[2] == "range"
        start = _orient(axis.direction, _fenc_coordinate(words[3], axis.integer))
        step = _fenc_coordinate(words[4], axis.integer)
        n = _fringe_nat(words[5])
        return _range_axis(axis, name, start, step, n)
    end
    # Strip just the list delimiters. Root tokens contain their own parentheses.
    tests = join(@view(words[2:end]), ' ')
    if startswith(tests, '(')
        endswith(tests, ')') || _encoding_error("unclosed axis list")
        tests = strip(chop(tests; head=1, tail=1))
        isempty(tests) && _encoding_error("empty axis list")
    end
    tokens = split(tests)
    iseven(length(tokens)) || _encoding_error("expected threshold tests")
    values = occursin("root[", tests) ? _GradeValue[] : QQ[]
    strict = BitVector()
    operators = axis.direction == 1 ? (">", ">=") : ("<", "<=")
    for k in 1:2:length(tokens)
        tokens[k] in operators || _encoding_error("invalid comparison on $name")
        push!(strict, tokens[k] == first(operators))
        push!(values, _orient(axis.direction, _fenc_coordinate(tokens[k+1], axis.integer)))
    end
    return _cut_axis(axis, name, values, strict)
end
