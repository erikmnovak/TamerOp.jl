# Queries that resolve regions of a Fringe document.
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

# A retained Fringe source can impose integer coordinates on a native grid.
function FiniteEncodings._source_grade(d::FringeDocument,pi,x)
    d.domain === :finite && return EncodingCore._rank_grade(pi,x)
    return _fringe_coordinates(length(d.parameters),x,d.domain === :lattice)
end
