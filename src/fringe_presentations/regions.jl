# Integer lattice regions and the shared checks for discrete orders.
struct _LatticeRegion
    flat::Bool
    bounds::Vector{Union{Nothing,BigInt}}
end

# A downset used as a column (or an upset used as a row) is valid exactly
# when its closure also holds in the other direction.
function _fringe_role(P, e::_FiniteRegion, column)
    e.kind === (column ? :down : :up) || return true
    if !isempty(P.sizes)
        return _fringe_contains(P, e, column ? P.n : 1)
    end
    members = _fringe_reachable(column ? P.pred : P.succ, e.generators)
    edges = column ? P.succ : P.pred
    return all(v -> !haskey(edges,v) || all(in(members), edges[v]), members)
end

function _fringe_intersect(P, u::_FiniteRegion, d::_FiniteRegion)
    (P.n == 0 || u.kind === :empty || d.kind === :empty) && return false
    (u.kind === :all || d.kind === :all) && return true
    # For a shared vertex, some column generator lies below it, hence
    # belongs to the downset. A column generated downward has also passed
    # the upset test. Its generators then lie in the same order components.
    if u.kind === :down && d.kind === :down
        return any(v -> _fringe_contains(P, u, v), d.generators)
    end
    return any(v -> _fringe_contains(P, d, v), u.generators)
end

function _fringe_contains(::Nothing, e::_LatticeRegion, x)
    return all(eachindex(e.bounds)) do i
        b = e.bounds[i]
        isnothing(b) || (e.flat ? b <= x[i] : x[i] <= b)
    end
end

_fringe_role(::Nothing, e::_LatticeRegion, column) =
    e.flat == column || all(isnothing, e.bounds)

function _fringe_intersect(::Nothing, u::_LatticeRegion, d::_LatticeRegion)
    return all(eachindex(u.bounds)) do i
        a, b = u.bounds[i], d.bounds[i]
        isnothing(a) || isnothing(b) || a <= b
    end
end

function _fringe_discrete_checks(d, spec)
    P = spec.order
    for c in unique(spec.cols)
        _fringe_role(P, spec.exprs[c], true) ||
            _fringe_error("column region '$(spec.names[c])' is not an upset")
    end
    for r in unique(spec.rows)
        _fringe_role(P, spec.exprs[r], false) ||
            _fringe_error("row region '$(spec.names[r])' is not a downset")
    end
    # Check before constructing a native flange, which drops disjoint entries.
    _fringe_overlaps(d.matrix, spec) do i, j, r, c
        _fringe_intersect(P, spec.exprs[c], spec.exprs[r]) ||
            _fringe_error("entry ($i, $j) is nonzero but '$(spec.names[r])' and '$(spec.names[c])' are disjoint")
    end
end
