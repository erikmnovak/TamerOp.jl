# Parse region expressions as data. Parameter references are positions in
# the preamble. No Julia expressions or user-defined functions are executed.

"""A Fringe language, operation or resource requirement that TamerOp cannot handle."""
struct UnsupportedFringe <: Exception
    reason::String
end
Base.showerror(io::IO, e::UnsupportedFringe) = print(io, "Fringe: ", e.reason)

_fringe_error(msg) = throw(ArgumentError("Fringe: $msg"))
_fringe_unsupported(msg) = throw(UnsupportedFringe(msg))

const _FRINGE_RESERVED = ("true", "false", "and", "or", "not")
_fringe_name(s) = occursin(r"\A[A-Za-z_][A-Za-z_0-9]*\z", s) && !(s in _FRINGE_RESERVED)

struct _FringeExpr
    op::Symbol
    value::Union{Int,BigInt}
    args::Vector{_FringeExpr}
end

_fringe_node(op, args...) = _FringeExpr(op, 0, _FringeExpr[args...])
_fringe_literal(op, val) = _FringeExpr(op, val, _FringeExpr[])
_fringe_boolean(e) = e.op in (:true_value, :false_value, :and, :or, :not, :exists,
                              :(<), :(<=), :(==), :(>=), :(>))

mutable struct _FringeParser
    tokens::Vector{String}
    cursor::Int
    vars::Dict{String,Int}
    analytic::Bool
    region::String
end

_fringe_token(p) = p.cursor > length(p.tokens) ? "" : p.tokens[p.cursor]
_fringe_syntax(p, msg) = _fringe_error("region $(p.region), token $(p.cursor): $msg")
function _fringe_take!(p)
    s = _fringe_token(p)
    isempty(s) && _fringe_syntax(p, "incomplete expression")
    p.cursor += 1
    return s
end
function _fringe_expect!(p, token)
    _fringe_token(p) == token || _fringe_syntax(p, "expected '$token'")
    p.cursor += 1
end

# Precedence climbing resolves both parenthesized sums and parenthesized
# conditions without backtracking. Only a primary may take a power.
const _FRINGE_PRECEDENCE = Dict("or"=>1, "and"=>2,
    "<"=>4, "<="=>4, "=="=>4, ">="=>4, ">"=>4, "+"=>5, "-"=>5, "*"=>6, "/"=>6)

function _fringe_primary!(p, depth)
    s = _fringe_take!(p)
    if s == "("
        expr = _fringe_expr!(p, 1, depth+1)
        _fringe_expect!(p, ")")
        return expr
    elseif s == "true" || s == "false"
        return _fringe_node(s == "true" ? :true_value : :false_value)
    elseif occursin(r"\A[0-9]+\z", s)
        return _fringe_literal(:number, parse(BigInt, s))
    elseif p.analytic && _fringe_token(p) == "(" && s in ("rexp", "rsin", "rcos", "exists")
        _fringe_expect!(p, "(")
        if s == "exists"
            name = _fringe_take!(p)
            _fringe_name(name) && !haskey(p.vars, name) ||
                _fringe_syntax(p, "invalid or shadowed variable '$name'")
            _fringe_expect!(p, ",")
            p.vars[name] = length(p.vars)+1
            arg = _fringe_expr!(p, 1, depth+1)
            delete!(p.vars, name)
            _fringe_boolean(arg) || _fringe_syntax(p, "expected a condition in exists")
        else
            arg = _fringe_expr!(p, 1, depth+1)
            _fringe_boolean(arg) && _fringe_syntax(p, "expected a numeric argument")
        end
        _fringe_expect!(p, ")")
        return _fringe_node(Symbol(s), arg)
    end
    haskey(p.vars, s) || _fringe_syntax(p, "unexpected token or undeclared variable '$s'")
    return _fringe_literal(:var, p.vars[s])
end

function _fringe_expr!(p, minprec, depth)
    depth <= 256 || _fringe_unsupported("region $(p.region) exceeds the nesting limit")
    s = _fringe_token(p)
    if s == "not"
        _fringe_take!(p)
        a = _fringe_expr!(p, 3, depth+1)
        _fringe_boolean(a) || _fringe_syntax(p, "expected a condition after not")
        left = _fringe_node(:not, a)
    else
        neg = false
        signed = false
        while _fringe_token(p) in ("+", "-")
            neg = xor(neg, _fringe_take!(p) == "-")
            signed = true
        end
        left = _fringe_primary!(p, depth)
        if _fringe_token(p) == "^"
            _fringe_boolean(left) && _fringe_syntax(p, "expected a numeric base")
            _fringe_take!(p)
            power = _fringe_take!(p)
            occursin(r"\A[0-9]+\z", power) || _fringe_syntax(p, "expected a natural exponent")
            n = tryparse(Int, power)
            n === nothing && _fringe_unsupported("exponent exceeds the Int range")
            left = n == 0 ? _fringe_literal(:number, big(1)) : _FringeExpr(:^, n, [left])
        end
        signed && _fringe_boolean(left) && _fringe_syntax(p, "expected a numeric term")
        neg && (left = _fringe_node(:neg, left))
    end
    while true
        op = _fringe_token(p)
        prec = get(_FRINGE_PRECEDENCE, op, 0)
        prec >= minprec || return left
        _fringe_take!(p)
        if op == "/"
            d = _fringe_take!(p)
            occursin(r"\A[0-9]+\z", d) && parse(BigInt, d) > 0 ||
                _fringe_syntax(p, "expected a positive integer divisor")
            right = _fringe_literal(:number, parse(BigInt, d))
        else
            right = _fringe_expr!(p, prec+1, depth+1)
        end
        (_fringe_boolean(left) == _fringe_boolean(right) == (prec <= 2)) ||
            _fringe_syntax(p, "wrong operand type for '$op'")
        left = _fringe_node(Symbol(op), left, right)
    end
end

function _fringe_formula(text, name, params, analytic)
    tokens = String[]
    for m in eachmatch(r"[A-Za-z_][A-Za-z_0-9]*|[0-9]+|<=|==|>=|[^ \t]", text)
        push!(tokens, m.match)
    end
    parser = _FringeParser(tokens, 1, copy(params), analytic, name)
    expr = _fringe_expr!(parser, 1, 1)
    isempty(_fringe_token(parser)) || _fringe_syntax(parser, "unexpected '$(_fringe_token(parser))'")
    _fringe_boolean(expr) || _fringe_syntax(parser, "expected a condition")
    return expr
end

# Membership at a specified grade uses exact Julia arithmetic. Even when the
# matrix is over a prime field, coordinates and polynomial constants are real.
function _fringe_eval(e::_FringeExpr, x)
    op = e.op
    op === :number && return QQ(e.value)
    op === :var && return x[e.value]
    op === :true_value && return true
    op === :false_value && return false
    a = _fringe_eval(e.args[1], x)
    op === :neg && return -a
    op === :^ && return a^e.value
    op === :not && return !a
    op === :and && return (a && _fringe_eval(e.args[2], x))
    op === :or && return (a || _fringe_eval(e.args[2], x))
    b = _fringe_eval(e.args[2], x)
    op === :+ && return a+b
    op === :- && return a-b
    op === :* && return a*b
    op === :/ && return a/b
    op === :(<) && return a < b
    op === :(<=) && return a <= b
    op === :(==) && return a == b
    op === :(>=) && return a >= b
    op === :(>) && return a > b
    _fringe_unsupported("cannot evaluate $op")
end
