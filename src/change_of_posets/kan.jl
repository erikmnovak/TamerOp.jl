# A left Kan fiber is the inverse image of a principal downset. A right
# Kan fiber is the inverse image of a principal upset. Each is convex,
# so its covers are precisely the source covers with both endpoints in it.

struct _KanFiber
    vertices::Vector{Int}
    edges::Vector{Tuple{Int,Int}}
    extremum::Int                  # local index, zero if absent
    batch::Union{Nothing,MapLeqQueryBatch}
end

struct _KanPlan{P,L}
    pi::P
    side::Symbol
    fibers::Vector{_KanFiber}
    layout::L
    embeddings::Vector{Vector{Vector{Int}}}
end

function _extremum(Q, vertices, side)
    isempty(vertices) && return 0
    precedes(a,b) = side === :left ? leq(Q,a,b) : leq(Q,b,a)
    candidate = 1
    for i in 2:length(vertices)
        precedes(vertices[candidate], vertices[i]) && (candidate = i)
    end
    return all(q -> precedes(q, vertices[candidate]), vertices) ? candidate : 0
end

function _kan_fiber(pi, side, p, inverse, covers, positions)
    labels = side === :left ? downset_indices(pi.P, p) : upset_indices(pi.P, p)
    vertices = Int[]
    for v in labels
        append!(vertices, view(inverse.data, inverse.ptr[v]:inverse.ptr[v+1]-1))
    end
    edges = Tuple{Int,Int}[]
    i = _extremum(pi.Q, vertices, side)
    if i != 0
        # At a terminal or initial object the universal maps are already
        # structure maps. No equations or incidence lists are needed.
        e = vertices[i]
        pairs = [side === :left ? (q,e) : (e,q) for q in vertices if q != e]
        return _KanFiber(vertices, edges, i, _prepare_map_leq_batch_owned(pairs))
    end
    for (j,q) in enumerate(vertices)
        positions[q] = j
    end
    for (j,q) in enumerate(vertices), r in _succs(covers, q)
        positions[r] == 0 || push!(edges, (j, positions[r]))
    end
    for q in vertices
        positions[q] = 0
    end
    return _KanFiber(vertices, edges, 0, nothing)
end

# Along u -> v the inclusion of vertex sets is I_u -> I_v or J_v -> J_u.
# Group by the larger set to build its inverse numbering only once.
function _fiber_embeddings(side, fibers, layout, positions)
    embeddings = [Vector{Vector{Int}}(undef, length(s)) for s in layout.succs]
    neighbors = side === :left ? layout.preds : layout.succs
    for large in eachindex(fibers)
        for (i,q) in enumerate(fibers[large].vertices)
            positions[q] = i
        end
        for (j,small) in enumerate(neighbors[large])
            u, slot = side === :left ? (small, _succ_slots_of_pred(layout.cache, large)[j]) : (large,j)
            embeddings[u][slot] = positions[fibers[small].vertices]
        end
    end
    return embeddings
end

function _kan_plan(pi, side, cache)
    return _cached_translation(cache, (:kan_plan, side, pi)) do
        inverse = _build_inverse_fiber_plan(pi)
        positions = zeros(Int, nvertices(pi.Q))
        covers = _get_cover_cache(pi.Q)
        fibers = [_kan_fiber(pi, side, p, inverse, covers, positions) for p in 1:nvertices(pi.P)]
        layout = _cover_layout(pi.P)
        _KanPlan(pi, side, fibers, layout, _fiber_embeddings(side, fibers, layout, positions))
    end
end

function _fiber_coordinates(M::PModule{K}, side, fiber) where {K}
    vertices = fiber.vertices
    offsets = cumsum([0; M.dims[vertices]])
    if fiber.extremum != 0
        i = fiber.extremum
        rows = collect(offsets[i]+1:offsets[i+1])
        B = zeros(K, last(offsets), length(rows))
        for (j,r) in enumerate(rows)
            B[r,j] = one(K)
        end
        if !isempty(rows) && length(vertices) > 1
            # M may live on a structurally equal copy of the source.
            maps = map_leq_many(M, fiber.batch)
            for j in eachindex(vertices)
                j == i && continue
                A = maps[j < i ? j : j-1]
                B[offsets[j]+1:offsets[j+1],:] = side === :left ? transpose(A) : A
            end
        end
        return _DiagramCoordinates(offsets, B, rows)
    end
    arrows = ((i,j,M.edge_maps[vertices[i],vertices[j]]) for (i,j) in fiber.edges)
    orientation = side === :left ? _colimit_arrow : _limit_arrow
    return only(_diagram_coordinates(K, offsets, arrows, orientation))
end

# For a limit the induced map is S_target * F * B_source, where S selects
# the free rows. Transposing the colimit equation gives the same formula
# with source and target exchanged and F transposed. Each selected row
# meets just one stalk. Never construct the ambient block matrix F.
function _selected_map(fillrow!, side, S::_DiagramCoordinates{K}, width) where {K}
    left = side === :left
    n = length(S.rows)
    result = left ? zeros(K, width, n) : zeros(K, n, width)
    iszero(width) && return result
    for (j,r) in enumerate(S.rows)
        i = searchsortedfirst(S.offsets, r) - 1
        out = left ? view(result,:,j) : view(result,j,:)
        fillrow!(out, i, r - S.offsets[i])
    end
    return result
end

function _transport(block, side, input, output)
    B, S = side === :left ? (output, input) : (input, output)
    return _selected_map(side, S, length(B.rows)) do out, i, row
        col, A = block(i)
        start = B.offsets[col]
        if A === I
            @views out .= B.basis[start+row,:]
        else
            # Only the selected row of A acts on the block of B.
            for k in axes(A,2)
                a = A[row,k]
                iszero(a) && continue
                for t in eachindex(out)
                    b = B.basis[start+k,t]
                    iszero(b) || (out[t] += a*b)
                end
            end
        end
    end
end

# Keep the coordinates with the translated module. Its structure maps,
# natural transformations and the two adjunctions use the same bases.
struct _KanImage{K}
    value::PModule{K}
    coordinates::Vector{_DiagramCoordinates{K}}
end

function _kan_image(plan, M::PModule{K}, cache, threads) where {K}
    return _cached_translation(cache, (:kan_image, plan.side, plan.pi, M)) do
        coordinates = Vector{_DiagramCoordinates{K}}(undef, length(plan.fibers))
        _foreach_workchunk(length(coordinates); threads) do range, _
            for p in range
                coordinates[p] = _fiber_coordinates(M, plan.side, plan.fibers[p])
            end
        end
        dims = [length(c.rows) for c in coordinates]
        maps = _outgoing_cover_maps(SparseMatrixCSC{K,Int}, plan.layout.succs) do u, v, slot
            embedding = plan.embeddings[u][slot]
            A = _transport(plan.side, coordinates[u], coordinates[v]) do i
                (embedding[i], I)
            end
            sparse(A)
        end
        out = _module_on_covers(plan.pi.P, plan.layout, dims, maps)
        _KanImage(out, coordinates)
    end
end

function _kan_morphism(plan, f::PMorphism{K}, dom, cod, threads) where {K}
    comps = Vector{Matrix{K}}(undef, length(plan.fibers))
    _foreach_workchunk(length(comps); threads) do range, _
        for p in range
            vertices = plan.fibers[p].vertices
            comps[p] = _transport(plan.side, dom.coordinates[p], cod.coordinates[p]) do i
                A = f.comps[vertices[i]]
                (i, plan.side === :left ? transpose(A) : A)
            end
        end
    end
    return PMorphism(dom.value, cod.value, comps)
end

_push(plan, M::PModule, cache, threads) = _kan_image(plan, M, cache, threads).value

function _push(plan, f::PMorphism, cache, threads)
    return _cached_translation(cache, (:kan_morphism, plan.side, plan.pi, f)) do
        dom = _kan_image(plan, f.dom, cache, threads)
        cod = f.dom === f.cod ? dom : _kan_image(plan, f.cod, cache, threads)
        _kan_morphism(plan, f, dom, cod, threads)
    end
end

function _pushforward(pi, object, side; check::Bool=true, threads::Bool=Threads.nthreads()>1,
                      session_cache::Union{Nothing,SessionCache}=nothing)
    check && _check_translation(pi, object, pi.Q)
    cache = _translation_cache(session_cache, pi)
    return _push(_kan_plan(pi, side, cache), object, cache, threads)
end

"""
    pushforward_left(pi::EncodingMap, object; check=true, threads=Threads.nthreads()>1, session_cache=nothing)

Left Kan extension (left pushforward) of a module or morphism along `pi: Q -> P`.

At `p in P` this is the colimit over the fiber downset:

    I_p = { q in Q | pi(q) <= p }.

This is left adjoint to `pullback(pi, -)`.

Notation policy
- `pushforward_left` is the canonical notebook-facing name.
- [`left_kan_extension`](@ref) is the categorical alias for the same kernel.

Cache semantics
- with `session_cache=nothing`, this is a one-shot left Kan computation,
- with `session_cache=sc::SessionCache`, translation plans and intermediate
  colimit data are reused across repeated calls.

Cheap-first workflow
- start with `describe(pushforward_left(pi, M))`,
- only then feed the result into heavier derived or Hom calculations.

Fast path: if `I_p` has a maximum element, the colimit equals `M(max)`.

# Examples

```jldoctest
julia> using TamerOp

julia> const CO = TamerOp.ChangeOfPosets;

julia> const EN = TamerOp.Encoding;

julia> const FF = TamerOp.FiniteFringe;

julia> const IR = TamerOp.IndicatorResolutions;

julia> field = TamerOp.CoreModules.QQField();

julia> Q = FF.FinitePoset(Bool[1 1; 0 1]);

julia> P = FF.FinitePoset(Bool[1;;]);

julia> pi = EN.EncodingMap(Q, P, [1, 1]);

julia> M = IR.pmodule_from_fringe(FF.one_by_one_fringe(Q,
                                                      FF.principal_upset(Q, 1),
                                                      FF.principal_downset(Q, 2),
                                                      1//1; field=field));

julia> L = CO.pushforward_left(pi, M);

julia> TamerOp.describe(L).vertices
1
```
"""
pushforward_left(pi::EncodingMap, object::Union{PModule,PMorphism}; kwargs...) =
    _pushforward(pi, object, :left; kwargs...)

"""Categorical name for [`pushforward_left`](@ref) on a module."""
left_kan_extension(pi::EncodingMap, M::PModule; kwargs...) = pushforward_left(pi, M; kwargs...)

"""
    pushforward_right(pi::EncodingMap, object; check=true, threads=Threads.nthreads()>1, session_cache=nothing)

Right Kan extension (right pushforward) along `pi: Q -> P`.

At `p in P` this is the limit over the fiber upset:

    J_p = { q in Q | p <= pi(q) }.

This is right adjoint to `pullback(pi, -)`.

Notation policy
- `pushforward_right` is the canonical notebook-facing name.
- [`right_kan_extension`](@ref) is the categorical alias for the same kernel.

Cache semantics
- with `session_cache=nothing`, this is a one-shot right Kan computation,
- with `session_cache=sc::SessionCache`, translation plans and intermediate
  limit data are reused across repeated calls.

Cheap-first workflow
- start with `describe(pushforward_right(pi, M))`,
- then move on to heavier derived constructions only if needed.

Fast path: if `J_p` has a minimum element, the limit equals `M(min)`.

# Examples

```jldoctest
julia> using TamerOp

julia> const CO = TamerOp.ChangeOfPosets;

julia> const EN = TamerOp.Encoding;

julia> const FF = TamerOp.FiniteFringe;

julia> const IR = TamerOp.IndicatorResolutions;

julia> field = TamerOp.CoreModules.QQField();

julia> Q = FF.FinitePoset(Bool[1 1; 0 1]);

julia> P = FF.FinitePoset(Bool[1;;]);

julia> pi = EN.EncodingMap(Q, P, [1, 1]);

julia> M = IR.pmodule_from_fringe(FF.one_by_one_fringe(Q,
                                                      FF.principal_upset(Q, 1),
                                                      FF.principal_downset(Q, 2),
                                                      1//1; field=field));

julia> R = CO.pushforward_right(pi, M);

julia> TamerOp.describe(R).vertices
1
```
"""
pushforward_right(pi::EncodingMap, object::Union{PModule,PMorphism}; kwargs...) =
    _pushforward(pi, object, :right; kwargs...)

"""Categorical name for [`pushforward_right`](@ref) on a module."""
right_kan_extension(pi::EncodingMap, M::PModule; kwargs...) = pushforward_right(pi, M; kwargs...)
