# A nonzero diagonal entry on a chain contributes one independent interval.
# Store its endpoints. Dimensions and ranks then need no matrices of maps.
mutable struct _FringeIntervals{K,F,P}
    field::F
    Q::P
    intervals::Vector{UnitRange{Int}}
    dims::Vector{Int}
    cached_module::Union{Nothing,PModule{K}}
end

_result_payload_poset(M::_FringeIntervals) = M.Q
_module_materialized(M::_FringeIntervals) = !isnothing(M.cached_module)

function _fringe_intervals(d, spec, P)
    n = nvertices(P)
    changes = zeros(Int, n+1)
    intervals = UnitRange{Int}[]
    # A downset that is also an upset on a chain is empty or full.
    # A nonzero entry and the overlap check rule out the empty case.
    birth(u) = u.kind === :up ? minimum(u.generators) : 1
    death(v) = v.kind === :down ? maximum(v.generators) : n
    if d.matrix.form === :constant
        # All columns coincide. The vector of ones projects to the vector
        # of ones as long as at least one row remains.
        if !isempty(d.matrix) && !iszero(only(d.matrix.values))
            a = minimum(c -> birth(spec.exprs[c]), spec.cols)
            b = maximum(r -> death(spec.exprs[r]), spec.rows)
            push!(intervals, a:b)
        end
    else
        _fringe_entries(d.matrix) do i, j, _
            a = birth(spec.exprs[spec.cols[j]])
            b = death(spec.exprs[spec.rows[i]])
            push!(intervals, a:b)
        end
    end
    for r in intervals
        changes[first(r)] += 1
        changes[last(r)+1] -= 1
    end
    pop!(changes)
    cumsum!(changes, changes)
    return _FringeIntervals{eltype(d.matrix),typeof(d.field),typeof(P)}(
        d.field, P, intervals, changes, nothing)
end

# In the interval bases a cover map keeps exactly the continuing summands.
# Reuse the sparse identity while the basis remains unchanged.
function materialize_module(M::_FringeIntervals{K}) where K
    M.cached_module !== nothing && return M.cached_module
    n = length(M.dims)
    starts = [Int[] for _ in 1:n]
    stops = [Int[] for _ in 1:n]
    for (id,r) in enumerate(M.intervals)
        push!(starts[first(r)], id)
        push!(stops[last(r)], id)
    end
    active = BitSet(starts[1])
    maps = Dict{Tuple{Int,Int},SparseMatrixCSC{K,Int}}()
    identities = Dict{Int,SparseMatrixCSC{K,Int}}()
    for p in 1:n-1
        if isempty(stops[p]) && isempty(starts[p+1])
            maps[p,p+1] = get!(identities, M.dims[p]) do
                spdiagm(0 => fill(one(K), M.dims[p]))
            end
            continue
        end
        prev = collect(active)
        setdiff!(active, stops[p])
        union!(active, starts[p+1])
        next = collect(active)
        rows = Int[]
        cols = Int[]
        for (j,id) in enumerate(prev)
            id in active || continue
            push!(rows, searchsortedfirst(next, id))
            push!(cols, j)
        end
        maps[p,p+1] = sparse(rows, cols, fill(one(K),length(rows)), length(next), length(prev))
    end
    M.cached_module = PModule{K}(M.Q, copy(M.dims), maps; field=M.field)
    return M.cached_module
end
