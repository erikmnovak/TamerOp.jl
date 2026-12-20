# Queries in the original grading domain. Distinct, even incomparable, grades
# can have the same label in a finite encoding.
function _fringe_grade(P::_FiniteGrades, x)
    if isnothing(P.labels)
        x isa Integer && !(x isa Bool) && 1 <= x <= P.n ||
            _fringe_error("expected a vertex index in 1..$(P.n)")
        return Int(x)
    end
    x isa AbstractString || _fringe_error("expected a vertex name")
    return _fringe_vertex(P, x)
end

function _fringe_coordinates(n, x, lattice)
    (x isa Tuple || x isa AbstractVector) && length(x) == n ||
        throw(DimensionMismatch("expected $n coordinates"))
    if lattice
        all(t -> t isa Integer && !(t isa Bool), x) ||
            _fringe_error("lattice coordinates must be integers")
        return x
    end
    all(t -> t isa Real && isfinite(t), x) || _fringe_error("expected finite real coordinates")
    return map(t -> t isa AlgebraicReal ? t : QQ(t), x)
end

function _fringe_pair(d, spec, x, y)
    if d.domain === :finite
        p, q = _fringe_grade(spec.order, x), _fringe_grade(spec.order, y)
        _fringe_leq(spec.order, p, q) || _fringe_error("expected source <= target")
        return p, q
    end
    return _fringe_coordinate_pair(length(d.parameters), d.domain === :lattice, x, y)
end

function _fringe_coordinate_pair(n, lattice, x, y)
    p = _fringe_coordinates(n, x, lattice)
    q = _fringe_coordinates(n, y, lattice)
    all(i -> p[i] <= q[i], 1:n) || _fringe_error("expected source <= target")
    return p, q
end

function _fringe_bits(spec, p)
    P = spec.order
    if P isa _FiniteGrades && isempty(P.sizes)
        # Two traversals suffice for all families on an arbitrary graph.
        below = _fringe_reachable(P.pred, (p,))
        above = _fringe_reachable(P.succ, (p,))
        return BitVector(e.kind === :all ||
                         any(in(e.kind === :up ? below : above), e.generators)
                         for e in spec.exprs)
    end
    return BitVector(_fringe_contains(P, e, p) for e in spec.exprs)
end
_fringe_contains(::Nothing, e::_FringeExpr, x) = _fringe_eval(e, x)

function _fringe_selected(d, x, y)
    spec = _fringe_checked(d)
    p, q = _fringe_pair(d, spec, x, y)
    a = _fringe_bits(spec, p)
    b = p == q ? a : _fringe_bits(spec, q)
    return a[spec.cols], b[spec.rows]
end

"""
    fringe_coefficients(doc::FringeDocument; source=nothing, target=nothing)

Return the coefficient matrix. For `source <= target`, supply both grades to
view the columns present at the source restricted to the rows at the target.
Each such column is its image under the coordinate projection.
"""
function fringe_coefficients(d::FringeDocument; source=nothing, target=nothing)
    isnothing(source) && isnothing(target) && return d.matrix
    (isnothing(source) || isnothing(target)) && _fringe_error("supply both source and target")
    cols, rows = _fringe_selected(d, source, target)
    return view(d.matrix, findall(rows), findall(cols))
end

function _fringe_rank(d, x, y)
    return _fringe_selected_rank(d, _fringe_selected(d,x,y)...)
end

function _fringe_selected_rank(d, cols, rows)
    A = d.matrix
    any(cols) && any(rows) || return 0
    if A isa _FringeMatrix
        A.form === :constant && return Int(!iszero(only(A.values)))
        return count(i -> cols[i] && rows[i] && !iszero(A[i,i]), 1:min(size(A)...))
    end
    return FieldLinAlg.rank(d.field, A[findall(rows), findall(cols)])
end
