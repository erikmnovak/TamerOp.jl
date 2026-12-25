# Sampled density superlevels and radius sublevels, with the observation
# basis of unreduced H0. Grade labels run through cutoffs first.

_component_list(x) = x isa Union{AbstractVector,Tuple}

function _component_key(g)
    g isa Tuple && length(g) == 2 ||
        throw(ArgumentError("Each grade must be a (cutoff, radius) pair."))
    q = _component_number(g[1], "cutoff")
    r = _component_number(g[2], "radius")
    r >= 0 || throw(ArgumentError("Connection radii must be nonnegative."))
    return (q,r)
end

function _component_sample(cutoffs, radii, grades, budget, n)
    if grades === nothing
        _component_list(cutoffs) && _component_list(radii) ||
            throw(ArgumentError("Supply both cutoffs and radii, or supply grades."))
        count = big(length(cutoffs)) * length(radii)
        iter = ((q,r) for r in radii for q in cutoffs)
    else
        cutoffs === nothing && radii === nothing && _component_list(grades) ||
            throw(ArgumentError("Supply grades alone as a collection of (cutoff, radius) pairs."))
        count = length(grades)
        iter = grades
    end
    0 < count <= div(typemax(Int),n) ||
        throw(ArgumentError("Choose a nonempty sample that fits the observation table."))
    bytes = budget.memory_budget_bytes
    bytes !== nothing && sizeof(Int)*big(n)*count > bytes &&
        throw(ArgumentError("Component membership table exceeds memory_budget_bytes."))
    values = Tuple{Real,Real}[]
    keys = NTuple{2,QQ}[]
    for g in iter
        push!(keys, _component_key(g))
        push!(values, g)
    end
    order = sortperm(keys; by=g -> (g[2], -g[1]))
    keys, values = keys[order], values[order]
    allunique(keys) || throw(ArgumentError("Repeated component grade."))
    rs = unique(last.(keys))
    nq = length(unique(first.(keys)))
    groups = UnitRange{Int}[]
    start = 1
    for i in eachindex(keys)
        if i == length(keys) || keys[i][2] != keys[i+1][2]
            push!(groups, start:i)
            start = i+1
        end
    end
    if length(keys) == big(nq) * length(rs)
        poset = ProductOfChainsPoset((nq,length(rs)))
    else
        # Only the requested grades belong to this poset, including across
        # holes in the grid. The relation is a restriction of a product order.
        bytes !== nothing && cld(big(count)^2,8) + sizeof(Int)*big(n)*count > bytes &&
            throw(ArgumentError("Sampled grade order exceeds memory_budget_bytes."))
        relation = falses(length(keys),length(keys))
        for j in eachindex(keys), i in 1:j
            relation[i,j] = keys[i][1] >= keys[j][1]
        end
        poset = FinitePoset(relation; check=false)
    end
    return (; grades=values, keys, radii=rs, groups, poset)
end

# Count storage for the requested memberships, the spatial index and the
# sparse forest. Exact scalar payloads and Julia allocator overhead vary.
function _component_edge_limit(budget, n, d, sample)
    limit = something(budget.max_edges, typemax(Int))
    if budget.max_simplices !== nothing
        budget.max_simplices >= n || throw(ArgumentError("Observations exceed max_simplices."))
        limit = min(limit, budget.max_simplices - n)
    end
    if budget.memory_budget_bytes !== nothing
        g = length(sample.grades)
        # The module caches the cover relation. A restricted poset also
        # keeps the order and its own copy of the cover adjacency.
        order = cld(big(g)^2,8) * (sample.poset isa FinitePoset ? 3 : 1)
        base = order + sizeof(Int)*big(n)*(12 + 10d + 2g)
        remaining = budget.memory_budget_bytes - base
        remaining >= 0 || throw(ArgumentError("Component construction exceeds memory_budget_bytes."))
        limit = min(limit, Int(div(remaining,4 * sizeof(Int))))
    end
    return limit
end

"""
    ComponentFiltration

The sampled graph filtration returned by [`component_filtration`](@ref).
Rows of the input cloud are observation IDs, even when coordinates coincide.
Component numbers index a basis at one grade. Use [`component_map`](@ref)
to follow that basis to another grade. Treat retained arrays as read-only.
"""
struct ComponentFiltration{T,S,M}
    metric::_ComponentMetric{T}
    periods::Vector{Union{Nothing,Real}}
    scores::Vector{QQ}
    sample::S
    labels::Matrix{Int}
    reps::Vector{Vector{Int}}
    edges::Vector{NTuple{2,Int}}
    stages::Vector{Int}
    H0::M
end

function _component_matrix(::Type{K}, rows, nrows) where K
    m = length(rows)
    return SparseMatrixCSC(nrows, m, collect(1:m+1), rows, fill(one(K),m))
end

function _component_module(P, labels, reps, field)
    K = coeff_type(field)
    maps = Dict{NTuple{2,Int},SparseMatrixCSC{K,Int}}()
    for (u,v) in cover_edges(P)
        rows = labels[reps[u],v]
        maps[u,v] = _component_matrix(K, rows, length(reps[v]))
    end
    return PModule{K}(P, length.(reps), maps; field)
end

function _component_build(metric, periods, scores, sample, field, edge_limit)
    result = _component_sweep(metric, sample, scores, edge_limit)
    M = _component_module(sample.poset, result.labels, result.reps, field)
    return ComponentFiltration(metric, periods, scores, sample, result.labels,
        result.reps, result.edges, result.stages, M)
end

function _component_scores(scores, n)
    _component_list(scores) && length(scores) == n ||
        throw(ArgumentError("Supply one density score per observation."))
    return QQ[_component_number(s,"score") for s in scores]
end

"""
    component_filtration(cloud::PointCloud; scores, periods=nothing,
                         cutoffs, radii, field=PrimeField(2), budget=ConstructionBudget())
    component_filtration(cloud::PointCloud; scores, periods=nothing, grades, ...)

Compute unreduced H0 at a grid of density cutoffs and connection radii, or
at just the supplied `grades=[(cutoff, radius), ...]`. At `(q,r)` keep rows
with score at least `q` and connect pairs at distance at most `r`. Scores are
fixed across the filtration. Lowering `q` or raising `r` gives an inclusion.

Specify one positive period per circular coordinate and `nothing` per linear
coordinate. By default all coordinates are linear. Distance is the Euclidean
norm of the shortest coordinate differences. Integer, rational and finite
floating point inputs are compared at their exact represented values.

A spatial tree searches for edges joining distinct components. The retained
graph has at most `n-1` new edges per radius for `n` observations. It preserves
H0 and its maps at every requested grade. Higher homology can change.
The membership table uses one integer per observation and sampled grade.
The module caches covers in a bit matrix on grades. An irregular sample
also stores its order. `budget.max_edges`
bounds retained edges, `max_simplices` counts those edges and all observations,
and `memory_budget_bytes` guards estimated storage for the search and table.

```julia
using TamerOp

x = PointCloud([359 0; 1 0; 0 0])
h = component_filtration(x; periods=(360,nothing), scores=[9,9,4],
                         cutoffs=[9,4], radii=[1,2])
components_at(h; grade=(9,1))
@assert merge_grades(h; peaks=(1,2)) == [(4,1), (9,2)]
```
"""
function component_filtration(cloud::PointCloud; scores, periods=nothing,
                              cutoffs=nothing, radii=nothing, grades=nothing,
                              field::AbstractCoeffField=PrimeField(2),
                              budget::ConstructionBudget=ConstructionBudget())
    n, d = size(point_matrix(cloud))
    n > 0 && d > 0 || throw(ArgumentError("Supply a nonempty cloud with at least one coordinate."))
    periods === nothing && (periods = fill(nothing,d))
    _component_list(periods) && length(periods) == d ||
        throw(ArgumentError("Supply one period or nothing per coordinate."))
    sample = _component_sample(cutoffs, radii, grades, budget, n)
    limit = _component_edge_limit(budget, n, d, sample)
    density = _component_scores(scores,n)
    metric = _component_metric(cloud, periods, sample.radii)
    return _component_build(metric, Union{Nothing,Real}[periods...], density, sample, field, limit)
end

"""Return the number of observations, sparse edges and grades, metric periods and field."""
component_summary(h::ComponentFiltration) = (; kind=:component_filtration, observations=length(h.scores),
    edges=length(h.edges), grades=length(h.sample.grades), periods=copy(h.periods),
    field=h.H0.field, orientation=(-1,1))
describe(h::ComponentFiltration) = component_summary(h)
Base.show(io::IO,h::ComponentFiltration) = print(io, "ComponentFiltration(",length(h.scores),
    " observations, ",length(h.sample.grades)," grades, ",length(h.edges)," edges)")

"""Return the sampled pairs in module order, by increasing radius and then decreasing cutoff."""
component_grades(h::ComponentFiltration) = copy(h.sample.grades)

"""Return the finite poset label of a sampled `(cutoff, radius)` for use with module operations."""
function grade_index(h::ComponentFiltration, grade)
    key = _component_key(grade)
    i = searchsortedfirst(h.sample.keys,key; by=g -> (g[2],-g[1]))
    i <= length(h.sample.keys) && h.sample.keys[i] == key ||
        throw(ArgumentError("The grade $grade was not sampled."))
    return i
end

"""Return the `PModule` in the basis of observed components, ordered by least row ID at each grade."""
component_module(h::ComponentFiltration) = h.H0

"""Count the connected components at a sampled grade, including isolated active vertices."""
component_count(h::ComponentFiltration; grade) = length(h.reps[grade_index(h,grade)])

"""Return one basis index per observation, with zero for rows below the cutoff."""
component_labels(h::ComponentFiltration; grade) = h.labels[:,grade_index(h,grade)]

"""Return the partition at `grade` as records with a local basis index and the original row IDs."""
function components_at(h::ComponentFiltration; grade)
    g = grade_index(h,grade)
    groups = [(;component=k, vertices=Int[]) for k in eachindex(h.reps[g])]
    for i in eachindex(h.scores)
        k = h.labels[i,g]
        iszero(k) || push!(groups[k].vertices,i)
    end
    return groups
end

"""Return the observation IDs of basis vector `component` at the sampled `grade`."""
function component_members(h::ComponentFiltration; grade, component)
    g = grade_index(h,grade)
    component isa Integer && !(component isa Bool) && 1 <= component <= length(h.reps[g]) ||
        throw(ArgumentError("Choose a component index at the selected grade."))
    return findall(==(component),view(h.labels,:,g))
end

"""
    component_map(h; source, target)

Entry `j` is the basis index at `target` of the component containing
component `j` at `source`. Repeated entries describe a merger. The indices
are the rows of the ones in the columns of the H0 structure map.
"""
function component_map(h::ComponentFiltration; source, target)
    u, v = grade_index(h,source), grade_index(h,target)
    leq(h.sample.poset,u,v) || throw(ArgumentError("The source must precede the target."))
    return h.labels[h.reps[u],v]
end

"""Return the active witness edges as pairs of original row IDs. These span every component."""
function component_edges(h::ComponentFiltration; grade)
    g = grade_index(h,grade)
    r = h.sample.keys[g][2]
    return [(i,j) for (e,(i,j)) in enumerate(h.edges) if h.sample.radii[h.stages[e]] <= r &&
            h.labels[i,g] != 0 && h.labels[j,g] != 0]
end

"""
    merge_grades(h; peaks=(i,j))

Return all minimal sampled grades where rows `i` and `j` are active and
belong to the same component. At such a grade their H0 classes agree.
An empty result means no sampled grade connected both rows. For a repeated
row the result gives its minimal grades of appearance.
"""
function merge_grades(h::ComponentFiltration; peaks)
    peaks isa Tuple && length(peaks) == 2 &&
        all(i -> i isa Integer && !(i isa Bool) && 1 <= i <= length(h.scores), peaks) ||
        throw(ArgumentError("Supply two observation IDs as peaks=(i,j)."))
    a, b = peaks
    result = empty(h.sample.grades)
    best = nothing
    # Earlier grades have no larger radius. A previous merger dominates
    # exactly when its cutoff is at least the current one.
    for g in eachindex(h.sample.keys)
        q = h.sample.keys[g][1]
        best !== nothing && q <= best && continue
        if h.labels[a,g] != 0 && h.labels[a,g] == h.labels[b,g]
            push!(result, h.sample.grades[g])
            best = q
        end
    end
    return result
end

"""
    h0_presentation(h::ComponentFiltration; syzygies=false, max_witness_entries=10_000_000)

Compute the minimal presentation from the sparse edges on a full grid.
The first axis runs through decreasing cutoffs. The second runs through
increasing radii. On an irregular sample a vertex can have several minimal
grades, so this graph presentation requires the full product.
"""
function h0_presentation(h::ComponentFiltration; syzygies::Bool=false,
                         max_witness_entries::Int=10_000_000)
    P = h.sample.poset
    P isa ProductOfChainsPoset ||
        throw(ArgumentError("Use a full cutoff and radius grid for h0_presentation."))
    cutoffs = first.(h.sample.keys[first(h.sample.groups)])
    keep = findall(>=(last(cutoffs)), h.scores)
    ids = zeros(Int,length(h.scores))
    ids[keep] = eachindex(keep)
    vg = [searchsortedfirst(cutoffs,h.scores[i]; rev=true) for i in keep]
    edges = [(ids[i],ids[j]) for (i,j) in h.edges]
    eg = [max(vg[i],vg[j]) + (h.stages[e]-1)*length(cutoffs)
          for (e,(i,j)) in enumerate(edges)]
    return h0_presentation(P; vertex_grades=vg, edges, edge_grades=eg,
        field=h.H0.field, syzygies, max_witness_entries)
end

"""
    check_component_filtration(h; throw=false)

Rebuild the partitions from the retained metric and scores and check the
witnesses, bases and every cover map. Return a `SourceValidationSummary`.
"""
function check_component_filtration(h::ComponentFiltration; throw::Bool=false)
    return _source_validation(:component_filtration,throw) do
        n = length(h.scores)
        size(h.metric.points) == (length(h.periods),n) ||
            error("Point, score and period counts disagree.")
        sample = _component_sample(nothing,nothing,h.sample.grades,ConstructionBudget(),n)
        sample.keys == h.sample.keys && sample.radii == h.sample.radii &&
            sample.groups == h.sample.groups && sample.grades == h.sample.grades ||
            error("Inconsistent sampled grades.")
        h.H0.Q === h.sample.poset && nvertices(h.H0.Q) == length(sample.keys) &&
            collect(cover_edges(h.H0.Q)) == collect(cover_edges(sample.poset)) ||
            error("The module has a different grade order.")
        ref = _component_sweep(h.metric,sample,h.scores,typemax(Int))
        ref.edges == h.edges && ref.stages == h.stages || error("Inconsistent forest edges.")
        ref.labels == h.labels && ref.reps == h.reps || error("Inconsistent component memberships.")
        Modules.check_module(h.H0; throw=true)
        h.H0.dims == length.(h.reps) || error("Inconsistent component counts.")
        for (u,v) in cover_edges(h.H0.Q)
            rows = h.labels[h.reps[u],v]
            expected = _component_matrix(coeff_type(h.H0.field),rows,h.H0.dims[v])
            h.H0.edge_maps[u,v] == expected || error("Wrong component map on cover ($u,$v).")
        end
    end
end
