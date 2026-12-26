# A nonzero diagonal entry on a chain contributes one independent interval.
# Store its endpoints. Dimensions and ranks then need no matrices of maps.
mutable struct _FringeIntervals{K,P} <: Modules._ImplicitDiagram
    Q::P
    intervals::Vector{UnitRange{Int}}
    dims::Vector{Int}
    cached_module::Union{Nothing,PModule{K}}
end

@inline Base.getproperty(M::_FringeIntervals{K}, name::Symbol) where {K} =
    _coefficient_property(M, name, K)
Base.propertynames(M::_FringeIntervals, private::Bool=false) =
    (fieldnames(typeof(M))..., :field)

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
    return _FringeIntervals{eltype(d.matrix),typeof(P)}(
        P, intervals, changes, nothing)
end

# Each ordered basis lists the original summand IDs, including repetitions
# of an interval. A map keeps precisely the IDs present at both endpoints.
function _interval_arrow(::Type{K}, source, target) where K
    rows, cols = Int[], Int[]
    i = 1
    for (j,id) in enumerate(source)
        while i <= length(target) && target[i] < id
            i += 1
        end
        i > length(target) && break
        if target[i] == id
            push!(rows, i)
            push!(cols, j)
        end
    end
    return sparse(rows, cols, ones(K,length(rows)), length(target), length(source))
end

_interval_basis(M::_FringeIntervals, v) = findall(r -> v in r, M.intervals)

function Modules.structure_map(M::_FringeIntervals{K}; source::Integer, target::Integer) where K
    a = Modules._diagram_vertex(M.Q,source)
    b = Modules._diagram_vertex(M.Q,target)
    a <= b || throw(ArgumentError("expected ordered target vertices"))
    a == b && return spdiagm(0 => ones(K,M.dims[a]))
    return _interval_arrow(K, _interval_basis(M,a), _interval_basis(M,b))
end

function Modules._restricted_diagram(M::_FringeIntervals{K}, P, labels) where K
    bases = [_interval_basis(M,v) for v in labels]
    maps = Dict{Tuple{Int,Int},SparseMatrixCSC{K,Int}}()
    for (a,b) in FiniteFringe.cover_edges(P)
        maps[a,b] = _interval_arrow(K, bases[a], bases[b])
    end
    return PModule{K}(P, M.dims[labels], maps)
end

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
        maps[p,p+1] = _interval_arrow(K, prev, collect(active))
    end
    M.cached_module = PModule{K}(M.Q, copy(M.dims), maps)
    return M.cached_module
end

# For p <= q, an interval contributes exactly when it contains both grades.
function _vertex_rank(M::_FringeIntervals, p::Int, q::Int)
    1 <= p <= q <= length(M.dims) || throw(ArgumentError("expected 1 <= source <= target <= n"))
    p == q && return M.dims[p]
    return count(r -> first(r) <= p && q <= last(r), M.intervals)
end
