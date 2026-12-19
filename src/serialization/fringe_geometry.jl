# PolynomialQQ conditions are quantifier-free formulas over the reals. An
# intersection or a violation of monotonicity is an existential query. Give
# each operation its own Z3 context, including on concurrent reads.
using z3_jll: libz3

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

function _fringe_declarations(n, exprs)
    io = IOBuffer()
    print(io, "(set-logic QF_NRA)")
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

function _fringe_geometry(d, spec; max_regions=nothing)
    isempty(spec.names) && return [falses(0)]
    _fringe_solver() do ctx
        n = length(d.parameters)
        _fringe_assert(ctx, _fringe_declarations(n, spec.exprs))
        # x <= y. An upset cannot lose membership and a downset cannot
        # gain membership. Check each role even if they share a name.
        _fringe_assert(ctx, "(push)" * join("(assert (<= x$j y$j))" for j in 1:n))
        for i in unique(spec.cols)
            _fringe_sat(ctx, "(and xr$i (not yr$i))") &&
                _fringe_error("column region '$(spec.names[i])' is not an upset")
        end
        for i in unique(spec.rows)
            _fringe_sat(ctx, "(and yr$i (not xr$i))") &&
                _fringe_error("row region '$(spec.names[i])' is not a downset")
        end
        _fringe_assert(ctx, "(pop)")
        checked = Set{Tuple{Int,Int}}()
        for j in eachindex(spec.cols), k in nzrange(d.matrix, j)
            iszero(nonzeros(d.matrix)[k]) && continue
            i = rowvals(d.matrix)[k]
            a, b = spec.rows[i], spec.cols[j]
            (a,b) in checked && continue
            _fringe_sat(ctx, "(and xr$a xr$b)") ||
                _fringe_error("entry ($i, $j) is nonzero but '$(d.rows[i])' and '$(d.columns[j])' are disjoint")
            push!(checked, (a,b))
        end
        max_regions === nothing && return nothing
        return _fringe_patterns(ctx, length(spec.exprs), max_regions)
    end
end

# Extend a feasible prefix by one membership decision. Keep the prefix in
# the solver, prune infeasible branches and visit false before true. An
# explicit stack accommodates long lists without enumerating a Boolean cube.
function _fringe_patterns(ctx, n, limit)
    found = BitVector[]
    bits = falses(n)
    next = zeros(Int, n)
    i = 1
    while i > 0
        if i > n || next[i] == 2
            if i > n
                length(found) < limit || _fringe_unsupported("encoding exceeds max_regions=$limit")
                push!(found, copy(bits))
            else
                next[i] = 0
            end
            i -= 1
            i > 0 && _fringe_assert(ctx, "(pop)")
            continue
        end
        bits[i] = next[i] == 1
        next[i] += 1
        term = bits[i] ? "xr$i" : "(not xr$i)"
        if _fringe_sat(ctx, term)
            _fringe_assert(ctx, "(push)(assert $term)")
            i += 1
        end
    end
    return found
end
