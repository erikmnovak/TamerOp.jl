# Build polynomial predicates on the source variables. The same expression
# is evaluated at a point, passed to the solver or rendered for inspection.
_variable(i) = _fringe_literal(:var, i)
function _coefficient(x)
    q = QQ(x)
    n = numerator(q)
    expr = _fringe_literal(:number, abs(n))
    denominator(q) == 1 || (expr = _fringe_node(:/,expr,_fringe_literal(:number,denominator(q))))
    return n < 0 ? _fringe_node(:neg,expr) : expr
end

# Balance long sums and conjunctions to keep the evaluation stack short.
function _combine(op, terms, lo=firstindex(terms), hi=lastindex(terms))
    lo == hi && return terms[lo]
    mid = lo + div(hi-lo, 2)
    return _fringe_node(op, _combine(op, terms, lo, mid), _combine(op, terms, mid+1, hi))
end

_conjunction(terms) = isempty(terms) ? _fringe_node(:true_value) : _combine(:and, terms)

function _polyhedron_predicate(h)
    faces = _FringeExpr[]
    for i in eachindex(h.b)
        terms = [_fringe_node(:*,_coefficient(h.A[i,j]),_variable(j))
                 for j in axes(h.A,2) if !iszero(h.A[i,j])]
        lhs = isempty(terms) ? _coefficient(0) : _combine(:+, terms)
        # HPoly shifts a strict facet inward. Compare with the original bound.
        strict = h.strict_mask[i]
        bound = strict ? h.b[i] + h.strict_eps : h.b[i]
        push!(faces, _fringe_node(strict ? :(<) : :(<=),lhs,_coefficient(bound)))
    end
    return _conjunction(faces)
end

# A sign test inside a rational isolating interval selects precisely one
# real root. The other roots determine the sign on its right.
function _cut_predicate(variable,t,strict)
    op = strict ? :(>) : :(>=)
    if t isa QQ || Nemo.is_rational(t.value)
        return _fringe_node(op,variable,_coefficient(t))
    end
    p,roots,k = _coordinate_root_data(t)
    lo,hi = _isolate_root(t,roots,k)
    sign = isodd(length(roots)-k) ? -1 : 1
    Nemo.leading_coefficient(p) < 0 && (sign = -sign)
    terms = _FringeExpr[]
    for i in 0:Nemo.degree(p)
        c = sign*Nemo.coeff(p,i)
        iszero(c) && continue
        power = _FringeExpr(:^, i, [variable])
        push!(terms, i == 0 ? _coefficient(BigInt(c)) :
              _fringe_node(:*,_coefficient(BigInt(c)),power))
    end
    polynomial = _combine(:+, terms)
    inside = _conjunction([_fringe_node(:(>),variable,_coefficient(lo)),
                           _fringe_node(:(<),variable,_coefficient(hi)),
                           _fringe_node(op,polynomial,_coefficient(0))])
    return _fringe_node(:or,_fringe_node(:(>=),variable,_coefficient(hi)),inside)
end

function _predicate_text(e,params)
    op = e.op
    op === :var && return params[e.value]
    op === :number && return string(e.value)
    op === :true_value && return "true"
    op === :false_value && return "false"
    a = _predicate_text(first(e.args),params)
    op === :neg && return "(-$a)"
    op === :not && return "(not $a)"
    op === :^ && return "($a^$(e.value))"
    b = _predicate_text(last(e.args),params)
    return "($a $op $b)"
end

function _region_case(i, predicate, params)
    return _RegionCase(i, _predicate_text(predicate,params), predicate)
end
