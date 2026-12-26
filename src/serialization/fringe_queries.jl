function _fringe_selected(d, x, y)
    spec = _fringe_checked(d)
    return _fringe_selection(spec, _fringe_pair(d, spec, x, y)...)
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
