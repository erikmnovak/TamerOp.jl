# Polynomial predicates are expression trees with positional variables.
# Solving a system of predicates does not require a file grammar.
struct _FringeExpr
    op::Symbol
    value::Union{Int,BigInt}
    args::Vector{_FringeExpr}
end

_fringe_node(op, args...) = _FringeExpr(op, 0, _FringeExpr[args...])
_fringe_literal(op, val) = _FringeExpr(op, val, _FringeExpr[])
_fringe_boolean(e) = e.op in (:true_value, :false_value, :and, :or, :not, :exists,
                              :(<), :(<=), :(==), :(>=), :(>))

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


function _fringe_solver(f)
    cfg = ccall((:Z3_mk_config, libz3), Ptr{Cvoid}, ())
    ctx = ccall((:Z3_mk_context, libz3), Ptr{Cvoid}, (Ptr{Cvoid},), cfg)
    ccall((:Z3_del_config, libz3), Cvoid, (Ptr{Cvoid},), cfg)
    try
        # Report errors through the result below. The default handler exits.
        ccall((:Z3_set_error_handler, libz3), Cvoid, (Ptr{Cvoid}, Ptr{Cvoid}), ctx, C_NULL)
        return f(ctx)
    finally
        ccall((:Z3_del_context, libz3), Cvoid, (Ptr{Cvoid},), ctx)
    end
end

function _fringe_query(ctx, command)
    answer = ccall((:Z3_eval_smtlib2_string, libz3), Cstring,
                   (Ptr{Cvoid}, Cstring), ctx, command)
    answer == C_NULL && _fringe_unsupported("no response from Z3")
    return strip(unsafe_string(answer))
end

function _fringe_assert(ctx, command)
    result = _fringe_query(ctx, command)
    isempty(result) || _fringe_unsupported("Z3 rejected a geometric query: $result")
end

function _fringe_sat(ctx, condition)
    result = _fringe_query(ctx, "(push)(assert $condition)(check-sat-using qfnra-nlsat)(pop)")
    result == "sat" && return true
    result == "unsat" && return false
    _fringe_unsupported("Z3 could not decide a geometric query: $result")
end

# Emit only fixed operators, parsed integers and internal variable numbers.
# Neither the formula text nor any identifier from the file enters a command.
function _fringe_smt(io, e, prefix)
    op = e.op
    op === :var && return print(io, prefix, e.value)
    op === :number && return print(io, e.value, ".0")
    op === :true_value && return print(io, "true")
    op === :false_value && return print(io, "false")
    print(io, '(', op === :(==) ? "=" : op === :neg ? "-" : string(op))
    for a in e.args
        print(io, ' ')
        _fringe_smt(io, a, prefix)
    end
    op === :^ && print(io, ' ', e.value)
    print(io, ')')
end

function _fringe_declarations(n, exprs; set_logic=true)
    io = IOBuffer()
    set_logic && print(io, "(set-logic QF_NRA)")
    for prefix in ("x", "y")
        for j in 1:n
            print(io, "(declare-const $prefix$j Real)")
        end
        for (i, e) in enumerate(exprs)
            print(io, "(define-fun $(prefix)r$i () Bool ")
            _fringe_smt(io, e, prefix)
            print(io, ")")
        end
    end
    return String(take!(io))
end
