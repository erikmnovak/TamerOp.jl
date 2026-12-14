# Maps of sampled point clouds and their actions in the observation bases.

# Check the entire source graph, including edges omitted by the spanning
# forests. At fixed radius it suffices to check the least restrictive cutoff.
function _check_component_edges(s, i, node, first, last)
    last <= s.tree.position[i] && return
    _component_near_box(s.from,i,s.tree.low,s.tree.high,node,s.r2) || return
    if first == last
        j = s.tree.ids[first]
        s.labels[j] == 0 && return
        a, b = s.ids[i], s.ids[j]
        _component_near_box(s.to,a,s.to.points,s.to.points,b,s.t2) ||
            throw(ArgumentError("Edge ($i,$j) has no image edge at grade $(s.grade)."))
        return
    end
    mid = div(first + last,2)
    _check_component_edges(s,i,node+1,first,mid)
    _check_component_edges(s,i,node+2*(mid-first+1),mid+1,last)
end

function _component_morphism(source, target, ids)
    M = source.H0
    # Independently constructed diagrams may have equal indexing orders
    # but distinct poset objects. PMorphism needs the same object on both sides.
    N = M.Q === target.H0.Q ? target.H0 :
        _component_module(M.Q, target.labels, target.reps, M.field)
    K = coeff_type(M.field)
    maps = SparseMatrixCSC{K,Int}[]
    for g in eachindex(source.sample.keys)
        rows = zeros(Int,M.dims[g])
        for i in eachindex(ids)
            a = source.labels[i,g]
            a == 0 && continue
            b = target.labels[ids[i],g]
            b != 0 || throw(ArgumentError("Observation $i maps to an inactive row at grade $(source.sample.grades[g])."))
            rows[a] in (0,b) || throw(ArgumentError("The image of component $a splits at grade $(source.sample.grades[g])."))
            rows[a] = b
        end
        push!(maps,_component_matrix(K,rows,N.dims[g]))
    end
    # Every column comes from the same observation map at every grade.
    # Hence both routes around a square send [i] to [ids[i]] in the target.
    return PMorphism(M,N,maps)
end

"""
    component_morphism(source, target; vertex_map)

Induce a `PMorphism` on H0 from a vector of target row IDs, one per source
row. Both filtrations must use the same sampled grades and coefficient field.
At every grade, active rows must remain active and every source edge must map
to an edge or collapse to a vertex. The check streams through the source
edges, including those omitted from the sparse forests. Dense graphs can
require quadratic work. Use [`project_components`](@ref) for a coordinate
projection, where the distance inequality holds by construction.

The result uses the source poset with the target's basis order. Its matrix
at label `g` has one column per source component and one row per target
component. See `Advanced.component(f,g)` and `Advanced.check_morphism(f)`.
"""
function component_morphism(source::ComponentFiltration, target::ComponentFiltration; vertex_map)
    source.sample.keys == target.sample.keys || throw(ArgumentError("Sampled grades must match."))
    source.H0.field == target.H0.field || throw(ArgumentError("Coefficient fields must match."))
    n = length(source.scores)
    _component_list(vertex_map) && length(vertex_map) == n &&
        all(i -> i isa Integer && !(i isa Bool) && 1 <= i <= length(target.scores), vertex_map) ||
        throw(ArgumentError("Supply one valid target row ID per source observation."))
    ids = collect(Int,vertex_map)
    f = _component_morphism(source,target,ids)
    tree = _component_tree(source.metric)
    for (stage,group) in enumerate(source.sample.groups)
        g = last(group)
        s = (; tree, ids, labels=view(source.labels,:,g), grade=source.sample.grades[g],
               from=source.metric, to=target.metric, r2=source.metric.radii[stage]^2,
               t2=target.metric.radii[stage]^2)
        for i in 1:n
            s.labels[i] == 0 || _check_component_edges(s,i,1,1,n)
        end
    end
    return f
end

"""
    project_components(source; coordinates, scores=nothing, budget=ConstructionBudget())

Keep the distinct coordinate columns in `coordinates` and return
`(; target, morphism)`. The target retains the same row IDs, periods on the
selected axes, grades and coefficient field. By default it uses the original
scores. Replacement scores must retain every active observation at every
sampled grade. Dropping coordinates can only decrease distance, so every
source edge survives and no enumeration of all source pairs is necessary.

For example, `p = project_components(h; coordinates=(1,2))` forgets the
third angle of a cloud with three columns. Inspect `components_at(p.target;
grade)` and `Advanced.component(p.morphism, grade_index(h,grade))` together.
"""
function project_components(source::ComponentFiltration; coordinates, scores=nothing,
                            budget::ConstructionBudget=ConstructionBudget())
    n, d = length(source.scores), length(source.periods)
    _component_list(coordinates) && !isempty(coordinates) &&
        all(i -> i isa Integer && !(i isa Bool) && 1 <= i <= d, coordinates) &&
        allunique(coordinates) || throw(ArgumentError("Choose distinct coordinate indices in 1:$d."))
    cols = collect(Int,coordinates)
    limit = _component_edge_limit(budget,n,length(cols),source.sample)
    density = scores === nothing ? source.scores : _component_scores(scores,n)
    metric = source.metric
    reduced = _ComponentMetric(metric.points[cols,:],metric.periods[cols],metric.radii)
    target = _component_build(reduced,source.periods[cols],density,source.sample,source.H0.field,limit)
    return (; target, morphism=_component_morphism(source,target,1:n))
end
