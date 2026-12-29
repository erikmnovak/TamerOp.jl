"""
Explicit resolutions, minimality checks and lifts of morphisms. IndicatorResolutions
constructs the successive covers and hulls and supplies their generator coordinates.
"""
module Resolutions
    import ..DerivedFunctors: provenance

    using LinearAlgebra
    using SparseArrays
    import Base.Threads

    using ...CoreModules: ResolutionCache, ResolutionKey2, _resolution_key2,
                          _CoefficientObject, _append_scaled_triplets!,
                          ProjectiveResolutionPayload, InjectiveResolutionPayload
    using ...Options: ResolutionOptions
    using ...Modules: PModule, PMorphism, zero_pmodule, zero_morphism, id_morphism, _get_cover_cache
    using ...FiniteFringe: AbstractPoset, FringeModule, Upset, cover_edges, is_subset,
                           leq, nvertices, poset_equal, upset_indices, downset_indices
    using ...AbelianCategories: _zero_composition
    using ...IndicatorResolutions: pmodule_from_fringe, _incoming_image_basis, _socle_basis,
                                  _resolution_work, _start_resolution, _extend_resolution!,
                                  _generator_bases, _generator_matrix
    import ...IndicatorResolutions: resolution_length
    import ...FieldLinAlg
    using ...FieldLinAlg: solve_particular


    import ...Modules: pointwise_dual, _pointwise_dual, _dual_morphism
    import ...FiniteFringe: opposite_poset, _check_opposite_poset

    import ..Utils: compose
    import ..DerivedFunctors: resolution_terms, resolution_differentials, augmentation_map,
                              coaugmentation_map, source_module, resolution_summary,
                              check_projective_resolution, check_injective_resolution,
                              _derived_validation_report, _throw_invalid_derived_functor

    # ----------------------------
    # Poset comparison utility
    # ----------------------------

    function _same_poset(Q1::AbstractPoset, Q2::AbstractPoset)::Bool
        return poset_equal(Q1, Q2)
    end

    # Internal A/B knobs for cache-only microbenchmarks. Keep enabled in normal runs.
    const PROJECTIVE_PRIMARY_CACHE_ENABLED = Ref(true)
    const INJECTIVE_PRIMARY_CACHE_ENABLED = Ref(true)

    @inline function _projective_primary_dict(cache::ResolutionCache, ::Type{R}) where {R}
        PROJECTIVE_PRIMARY_CACHE_ENABLED[] || return nothing
        cache.projective_primary_type === R || return nothing
        primary = cache.projective_primary
        primary === nothing && return nothing
        isempty(primary) && return nothing
        return primary::Dict{ResolutionKey2,R}
    end

    @inline function _reset_projective_promotion_state!(cache::ResolutionCache)
        cache.projective_promotion_type = nothing
        cache.projective_promotion_hits = 0
        return nothing
    end

    @inline function _note_projective_fallback_hit_locked!(cache::ResolutionCache, ::Type{R}) where {R}
        PROJECTIVE_PRIMARY_CACHE_ENABLED[] || return false
        if cache.projective_primary_type !== nothing &&
           cache.projective_primary !== nothing &&
           !isempty(cache.projective_primary) &&
           cache.projective_primary_type !== R
            return false
        end
        if cache.projective_promotion_type === R
            cache.projective_promotion_hits += 1
        else
            cache.projective_promotion_type = R
            cache.projective_promotion_hits = 1
        end
        return cache.projective_promotion_hits >= 2
    end

    @inline function _promote_projective_primary_locked!(cache::ResolutionCache, ::Type{R}) where {R}
        PROJECTIVE_PRIMARY_CACHE_ENABLED[] || return nothing
        if cache.projective_primary_type === R
            primary = cache.projective_primary
            primary === nothing && return nothing
            _reset_projective_promotion_state!(cache)
            return primary::Dict{ResolutionKey2,R}
        end
        isempty(cache.projective) && return nothing
        if cache.projective_primary_type !== nothing && !isempty(cache.projective_primary)
            return nothing
        end
        primary = Dict{ResolutionKey2,R}()
        for (k, payload) in cache.projective
            v = payload.value
            if !(v isa R)
                _reset_projective_promotion_state!(cache)
                return nothing
            end
            primary[k] = v
        end
        cache.projective_primary_type = R
        cache.projective_primary = primary
        empty!(cache.projective)
        _reset_projective_promotion_state!(cache)
        return primary
    end

    @inline function _cache_projective_get(cache::ResolutionCache, key::ResolutionKey2, ::Type{R}) where {R}
        return lock(cache.lock) do
            primary = _projective_primary_dict(cache, R)
            primary === nothing || return get(primary, key, nothing)
            payload = get(cache.projective, key, nothing)
            payload === nothing && return nothing
            if _note_projective_fallback_hit_locked!(cache, R)
                primary = _promote_projective_primary_locked!(cache, R)
                primary === nothing || return get(primary, key, nothing)
            end
            return payload.value::R
        end
    end

    @inline function _cache_projective_store!(cache::ResolutionCache, key::ResolutionKey2, val::R) where {R}
        return lock(cache.lock) do
            primary = _projective_primary_dict(cache, R)
            primary === nothing || return get!(primary, key, val)
            payload = get(cache.projective, key, nothing)
            payload === nothing || return payload.value::R
            _reset_projective_promotion_state!(cache)
            cache.projective[key] = ProjectiveResolutionPayload(val)
            return val
        end
    end

    @inline function _injective_primary_dict(cache::ResolutionCache, ::Type{R}) where {R}
        INJECTIVE_PRIMARY_CACHE_ENABLED[] || return nothing
        cache.injective_primary_type === R || return nothing
        primary = cache.injective_primary
        primary === nothing && return nothing
        isempty(primary) && return nothing
        return primary::Dict{ResolutionKey2,R}
    end

    @inline function _reset_injective_promotion_state!(cache::ResolutionCache)
        cache.injective_promotion_type = nothing
        cache.injective_promotion_hits = 0
        return nothing
    end

    @inline function _note_injective_fallback_hit_locked!(cache::ResolutionCache, ::Type{R}) where {R}
        INJECTIVE_PRIMARY_CACHE_ENABLED[] || return false
        if cache.injective_primary_type !== nothing &&
           cache.injective_primary !== nothing &&
           !isempty(cache.injective_primary) &&
           cache.injective_primary_type !== R
            return false
        end
        if cache.injective_promotion_type === R
            cache.injective_promotion_hits += 1
        else
            cache.injective_promotion_type = R
            cache.injective_promotion_hits = 1
        end
        return cache.injective_promotion_hits >= 2
    end

    @inline function _promote_injective_primary_locked!(cache::ResolutionCache, ::Type{R}) where {R}
        INJECTIVE_PRIMARY_CACHE_ENABLED[] || return nothing
        if cache.injective_primary_type === R
            primary = cache.injective_primary
            primary === nothing && return nothing
            _reset_injective_promotion_state!(cache)
            return primary::Dict{ResolutionKey2,R}
        end
        isempty(cache.injective) && return nothing
        if cache.injective_primary_type !== nothing && !isempty(cache.injective_primary)
            return nothing
        end
        primary = Dict{ResolutionKey2,R}()
        for (k, payload) in cache.injective
            v = payload.value
            if !(v isa R)
                _reset_injective_promotion_state!(cache)
                return nothing
            end
            primary[k] = v
        end
        cache.injective_primary_type = R
        cache.injective_primary = primary
        empty!(cache.injective)
        _reset_injective_promotion_state!(cache)
        return primary
    end

    @inline function _cache_injective_get(cache::ResolutionCache, key::ResolutionKey2, ::Type{R}) where {R}
        return lock(cache.lock) do
            primary = _injective_primary_dict(cache, R)
            primary === nothing || return get(primary, key, nothing)
            payload = get(cache.injective, key, nothing)
            payload === nothing && return nothing
            if _note_injective_fallback_hit_locked!(cache, R)
                primary = _promote_injective_primary_locked!(cache, R)
                primary === nothing || return get(primary, key, nothing)
            end
            return payload.value::R
        end
    end

    @inline function _cache_injective_store!(cache::ResolutionCache, key::ResolutionKey2, val::R) where {R}
        return lock(cache.lock) do
            primary = _injective_primary_dict(cache, R)
            primary === nothing || return get!(primary, key, val)
            payload = get(cache.injective, key, nothing)
            payload === nothing || return payload.value::R
            _reset_injective_promotion_state!(cache)
            cache.injective[key] = InjectiveResolutionPayload(val)
            return val
        end
    end


    # ----------------------------
    # Projective resolution (explicit summands + coefficient matrices)
    # ----------------------------

    struct ProjectiveResolution{K} <: _CoefficientObject{K}
        M::PModule{K}
        # Accept vectors with concrete matrix storage and poset types.
        Pmods::Vector{<:PModule{K}}                  # P_0 .. P_L
        gens::Vector{Vector{Int}}                    # base vertex per summand (same order as summands)
        d_mor::Vector{<:PMorphism{K}}                # d_a : P_a -> P_{a-1}, a=1..L
        d_mat::Vector{SparseMatrixCSC{K, Int}}       # coefficient matrices (rows cod summands, cols dom summands)
        aug::PMorphism{K}                            # P_0 -> M
    end

    # Equality of generator labels alone does not identify the chain coordinates:
    # differentials and the augmentation can change under a basis change while
    # those labels stay fixed. Independent deterministic builds may nevertheless
    # represent exactly the same model, so do not require object identity.
    function _same_projective_resolution_model(A::ProjectiveResolution{K},
                                               B::ProjectiveResolution{K}) where {K}
        A === B && return true
        A.M.field == B.M.field || return false
        poset_equal(A.M.Q, B.M.Q) || return false
        A.M.dims == B.M.dims || return false
        for (u, v) in cover_edges(A.M.Q)
            A.M.edge_maps[u, v] == B.M.edge_maps[u, v] || return false
        end
        A.gens == B.gens || return false
        A.d_mat == B.d_mat || return false
        length(A.aug.comps) == length(B.aug.comps) || return false
        return all(A.aug.comps[v] == B.aug.comps[v] for v in eachindex(A.aug.comps))
    end

    @inline resolution_terms(res::ProjectiveResolution) = copy(res.Pmods)
    @inline resolution_differentials(res::ProjectiveResolution) = copy(res.d_mor)
    @inline augmentation_map(res::ProjectiveResolution) = res.aug
    @inline source_module(res::ProjectiveResolution) = res.M
    @inline resolution_length(res::ProjectiveResolution) = length(res.d_mor)

    """
        resolution_summary(res::ProjectiveResolution) -> NamedTuple

    Cheap-first summary of a `ProjectiveResolution`.

    This reports the source field, ambient poset size, degree range, total size
    of each projective term, and the number of stored generators in each
    degree, without materializing any new lifts or comparison data.

    Start with this or `resolution_length(res)` in notebook and REPL work. Ask
    for `resolution_terms(res)`, `resolution_differentials(res)`, or explicit
    comparison maps only when you need the full chain-level data.
    """
    @inline function resolution_summary(res::ProjectiveResolution)
        return (
            kind=:projective_resolution,
            provenance=provenance(res),
            side=:projective,
            field=res.field,
            nvertices=nvertices(res.M.Q),
            degree_range=0:resolution_length(res),
            resolution_length=resolution_length(res),
            term_dimensions=Tuple(sum(P.dims) for P in res.Pmods),
            generator_counts=Tuple(length(g) for g in res.gens),
        )
    end


    struct _PackedActiveIndexPlan
        data::Vector{Int}
        ptr::Vector{Int}
        base_pos::Vector{Int}
        base_data::Vector{Int}
        base_ptr::Vector{Int}
    end

    const _ACTIVE_INDEX_PLAN_LOCK = ReentrantLock()
    const _ACTIVE_INDEX_PLAN_CACHE = Dict{Tuple{UInt,UInt64,Bool},_PackedActiveIndexPlan}()
    const _RESOLUTIONS_USE_PROJECTIVE_LIFT_STRUCTURE_CACHE = Ref(true)

    @inline function _active_index_plan_key(P::AbstractPoset, base_vertices::Vector{Int}, upset_side::Bool)
        return (hash(P, zero(UInt64)), hash(base_vertices, zero(UInt64)), upset_side)
    end

    function _build_packed_active_index_plan(P::AbstractPoset, base_vertices::Vector{Int}, upset_side::Bool)
        n = nvertices(P)
        ns = length(base_vertices)
        counts = zeros(Int, n)
        base_counts = zeros(Int, n)

        @inbounds for i in 1:ns
            v = base_vertices[i]
            1 <= v <= n || throw(ArgumentError("summand vertex $v outside 1:$n"))
            base_counts[v] += 1
            verts = upset_side ? upset_indices(P, v) : downset_indices(P, v)
            for u in verts
                counts[u] += 1
            end
        end

        ptr = Vector{Int}(undef, n + 1)
        ptr[1] = 1
        @inbounds for u in 1:n
            ptr[u + 1] = ptr[u] + counts[u]
        end

        base_ptr = Vector{Int}(undef, n + 1)
        base_ptr[1] = 1
        @inbounds for u in 1:n
            base_ptr[u + 1] = base_ptr[u] + base_counts[u]
        end

        data = Vector{Int}(undef, ptr[end] - 1)
        base_data = Vector{Int}(undef, base_ptr[end] - 1)
        next_ptr = copy(ptr)
        next_base_ptr = copy(base_ptr)
        base_pos = Vector{Int}(undef, ns)

        @inbounds for i in 1:ns
            v = base_vertices[i]
            p = next_base_ptr[v]
            base_data[p] = i
            next_base_ptr[v] = p + 1

            verts = upset_side ? upset_indices(P, v) : downset_indices(P, v)
            for u in verts
                p = next_ptr[u]
                data[p] = i
                next_ptr[u] = p + 1
                if u == v
                    base_pos[i] = p - ptr[u] + 1
                end
            end
        end

        return _PackedActiveIndexPlan(data, ptr, base_pos, base_data, base_ptr)
    end

    function _cached_packed_active_index_plan(P::AbstractPoset, base_vertices::Vector{Int}, upset_side::Bool)
        key = _active_index_plan_key(P, base_vertices, upset_side)
        lock(_ACTIVE_INDEX_PLAN_LOCK)
        try
            get!(_ACTIVE_INDEX_PLAN_CACHE, key) do
                _build_packed_active_index_plan(P, base_vertices, upset_side)
            end
        finally
            unlock(_ACTIVE_INDEX_PLAN_LOCK)
        end
    end

    @inline _packed_active_upset_plan(P::AbstractPoset, base_vertices::Vector{Int}) =
        _cached_packed_active_index_plan(P, base_vertices, true)

    @inline _packed_active_downset_plan(P::AbstractPoset, base_vertices::Vector{Int}) =
        _cached_packed_active_index_plan(P, base_vertices, false)

    function _active_upset_indices(P::AbstractPoset, base_vertices::Vector{Int})
        plan = _packed_active_upset_plan(P, base_vertices)
        active = [Int[] for _ in 1:nvertices(P)]
        @inbounds for u in 1:nvertices(P)
            start = plan.ptr[u]
            stop = plan.ptr[u + 1] - 1
            if start <= stop
                active[u] = plan.data[start:stop]
            end
        end
        return active
    end



    @inline _active_indices(plan::_PackedActiveIndexPlan, u) =
        @view plan.data[plan.ptr[u]:plan.ptr[u+1]-1]
    @inline _active_indices(lists, u) = lists[u]

    # Across a cover the active summands of the smaller stalk form a
    # subsequence of the larger one. Upsets include it, downsets project onto it.
    function _summand_plan(E::PModule, gens::Vector{Int}, upset::Bool)
        length(E.dims) == nvertices(E.Q) ||
            throw(DimensionMismatch("expected one stalk dimension per vertex"))
        plan = _cached_packed_active_index_plan(E.Q, gens, upset)
        for u in eachindex(E.dims)
            E.dims[u] == length(_active_indices(plan, u)) ||
                throw(DimensionMismatch("generators disagree with the stalk at $u"))
        end
        for (u, v) in cover_edges(E.Q)
            A = E.edge_maps[u, v]
            small = _active_indices(plan, upset ? u : v)
            large = _active_indices(plan, upset ? v : u)
            inclusion = upset ? A : transpose(A)
            entries = A isa SparseMatrixCSC ? nonzeros(A) : A
            size(inclusion) == (length(large), length(small)) &&
                count(!iszero, entries) == length(small) &&
                all(i -> isone(inclusion[searchsortedfirst(large, small[i]), i]), eachindex(small)) ||
                throw(ArgumentError("expected the principal summands in generator order on $u -> $v"))
        end
        return plan
    end

    _downset_plan(E, gens) = _summand_plan(E, gens, false)

    # The coefficient at (i,j) gives a map P_dom[j] -> P_cod[i]. It is
    # visible at every vertex above dom[j]. A forbidden pair may never be
    # active together, so its coefficient must be checked separately.
    function _check_projective_coordinates(res::ProjectiveResolution, n::Int)
        P = res.M.Q
        length(res.Pmods) >= n+1 && length(res.gens) >= n+1 &&
            length(res.d_mor) >= n && length(res.d_mat) >= n ||
            throw(ArgumentError("incomplete projective resolution data through degree $n"))
        plans = map(1:n+1) do i
            term = res.Pmods[i]
            poset_equal(term.Q, P) ||
                throw(ArgumentError("projective term in degree $(i-1) has a different poset"))
            _summand_plan(term, res.gens[i], true)
        end
        for a in 1:n
            d, C = res.d_mor[a], res.d_mat[a]
            dom, cod = res.gens[a+1], res.gens[a]
            d.dom == res.Pmods[a+1] && d.cod == res.Pmods[a] ||
                throw(ArgumentError("d_$a has the wrong endpoints"))
            size(C) == (length(cod), length(dom)) ||
                throw(ArgumentError("coefficient matrix $a has the wrong dimensions"))
            for j in eachindex(dom), k in nzrange(C, j)
                iszero(nonzeros(C)[k]) && continue
                i = rowvals(C)[k]
                leq(P, cod[i], dom[j]) ||
                    throw(ArgumentError("coefficient ($i, $j) of d_$a violates the summand order"))
            end
            length(d.comps) == nvertices(P) ||
                throw(ArgumentError("d_$a must have one component per vertex"))
            for u in eachindex(d.comps)
                rows = _active_indices(plans[a], u)
                cols = _active_indices(plans[a+1], u)
                C[rows, cols] == d.comps[u] ||
                    throw(ArgumentError("coefficient matrix $a disagrees with d_$a at vertex $u"))
            end
        end
        return nothing
    end

    struct _BaseVertexGroupsKey
        qid::UInt
        bases_id::UInt
    end

    const _BASE_VERTEX_GROUPS_CACHE = Dict{_BaseVertexGroupsKey,Any}()
    const _BASE_VERTEX_GROUPS_LOCK = ReentrantLock()
    const _ACTIVE_UPSET_VECTOR_CACHE = Dict{_BaseVertexGroupsKey,Any}()
    const _ACTIVE_UPSET_VECTOR_LOCK = ReentrantLock()

    @inline function _base_vertex_groups(P::AbstractPoset, base_vertices::Vector{Int})
        if !_RESOLUTIONS_USE_PROJECTIVE_LIFT_STRUCTURE_CACHE[]
            groups = [Int[] for _ in 1:nvertices(P)]
            @inbounds for i in eachindex(base_vertices)
                push!(groups[base_vertices[i]], i)
            end
            return groups
        end
        key = _BaseVertexGroupsKey(UInt(objectid(P)), UInt(objectid(base_vertices)))
        lock(_BASE_VERTEX_GROUPS_LOCK)
        try
            return get!(_BASE_VERTEX_GROUPS_CACHE, key) do
                groups = [Int[] for _ in 1:nvertices(P)]
                @inbounds for i in eachindex(base_vertices)
                    push!(groups[base_vertices[i]], i)
                end
                groups
            end
        finally
            unlock(_BASE_VERTEX_GROUPS_LOCK)
        end
    end

    @inline function _active_upset_indices_cached(P::AbstractPoset, base_vertices::Vector{Int})
        if !_RESOLUTIONS_USE_PROJECTIVE_LIFT_STRUCTURE_CACHE[]
            return _active_upset_indices(P, base_vertices)
        end
        key = _BaseVertexGroupsKey(UInt(objectid(P)), UInt(objectid(base_vertices)))
        lock(_ACTIVE_UPSET_VECTOR_LOCK)
        try
            return get!(_ACTIVE_UPSET_VECTOR_CACHE, key) do
                _active_upset_indices(P, base_vertices)
            end
        finally
            unlock(_ACTIVE_UPSET_VECTOR_LOCK)
        end
    end


    """
        _coeff_matrix_downsets(P, dom_bases, cod_bases, f) -> SparseMatrixCSC{K,Int}

    Extract the scalar coefficient matrix of a morphism between direct sums of
    principal downsets.

    Inputs:
    - `dom_bases`: base vertices of the domain summands (each summand is k[Dn(v)]).
    - `cod_bases`: base vertices of the codomain summands (each summand is k[Dn(w)]).
    - `f`: a `PMorphism{K}` whose domain/codomain are those direct sums.

    Output:
    - A sparse matrix C of size (length(cod_bases) x length(dom_bases)) such that
    C[row, col] is the scalar multiplying the unique (up to scalar) map

        k[Dn(dom_bases[col])] -> k[Dn(cod_bases[row])].

    Implementation detail:
    - For downsets, the distinguished generator of k[Dn(w)] lives at vertex w.
    To read the scalar for a map into k[Dn(w)], evaluate at u = w (the codomain
    base vertex), where the codomain generator is visible.
    """
    function _coeff_matrix_downsets(P::AbstractPoset,
                                    dom_bases::Vector{Int},
                                    cod_bases::Vector{Int},
                                    f::PMorphism{K}) where {K}
        dom_plan = _packed_active_downset_plan(P, dom_bases)
        cod_plan = _packed_active_downset_plan(P, cod_bases)
        return _coeff_matrix_downsets(dom_plan, cod_plan, cod_bases, f)
    end

    function _coeff_matrix_downsets(dom_plan::_PackedActiveIndexPlan, cod_plan::_PackedActiveIndexPlan,
                                    cod_bases, f::PMorphism{K}) where {K}
        n_dom = length(dom_plan.base_pos)
        n_cod = length(cod_bases)

        I = Int[]
        J = Int[]
        V = K[]
        sizehint!(I, n_cod)
        sizehint!(J, n_cod)
        sizehint!(V, n_cod)

        for row in 1:n_cod
            u = cod_bases[row]
            pos_row = cod_plan.base_pos[row]
            Fu = f.comps[u]
            start = dom_plan.ptr[u]
            stop = dom_plan.ptr[u + 1] - 1
            local_col = 1
            for idx in start:stop
                col = dom_plan.data[idx]
                val = Fu[pos_row, local_col]
                if !iszero(val)
                    push!(I, row)
                    push!(J, col)
                    push!(V, val)
                end
                local_col += 1
            end
        end

        return sparse(I, J, V, n_cod, n_dom)
    end

    """
        _coeff_matrix_upsets(P, dom_bases, cod_bases, f) -> SparseMatrixCSC{K,Int}

    Extract the coefficient matrix of a morphism `f` between direct sums of principal
    upsets, where those direct sums are indexed by lists of base vertices.

    Interpretation:

    - `dom_bases[i]` is the base vertex of the i-th domain summand (a principal upset).
    - `cod_bases[j]` is the base vertex of the j-th codomain summand.

    The coefficient C[j,i] is read at the *domain base vertex* u = dom_bases[i].
    At that vertex, the domain summand i is guaranteed active, and any codomain
    summand j that can receive a nonzero map is also active there.

    This is the "upset-side" analog of `_coeff_matrix_downsets`, but it is
    column-driven (read at domain base vertices) rather than row-driven.

    Performance notes:
    - Uses precomputed active-index lists at each vertex.
    - Uses `searchsortedfirst` instead of a closure-based `findfirst` to avoid
    allocations and to exploit sorted active lists.
    - Assembles as sparse triplets, then calls `sparse(...)` once.
    """
    function _coeff_matrix_upsets(P::AbstractPoset,
                                dom_bases::Vector{Int},
                                cod_bases::Vector{Int},
                                f::PMorphism{K}) where {K}
        n_dom = length(dom_bases)
        n_cod = length(cod_bases)

        dom_plan = _packed_active_upset_plan(P, dom_bases)
        cod_plan = _packed_active_upset_plan(P, cod_bases)

        I = Int[]
        J = Int[]
        V = K[]

        # A mild sizehint: in many resolutions, differentials are relatively sparse.
        sizehint!(I, n_dom)
        sizehint!(J, n_dom)
        sizehint!(V, n_dom)

        @inbounds for col in 1:n_dom
            u = dom_bases[col]
            pos_col = dom_plan.base_pos[col]
            Fu = f.comps[u]  # (#active cod at u) x (#active dom at u)

            # Read the image of the domain generator at u as a column of Fu.
            start = cod_plan.ptr[u]
            stop = cod_plan.ptr[u + 1] - 1
            pos_row = 1
            for idx in start:stop
                row = cod_plan.data[idx]
                val = Fu[pos_row, pos_col]
                if !iszero(val)
                    push!(I, row)
                    push!(J, col)
                    push!(V, val)
                end
                pos_row += 1
            end
        end

        return sparse(I, J, V, n_cod, n_dom)
    end


    # Extract coefficient matrix for a morphism between sums of principal upsets.
    # Domain and codomain are direct sums of principal upsets indexed by base vertex lists.
    function _coeff_matrix_upsets(dom_bases::AbstractVector{<:Upset},
                                  cod_bases::AbstractVector{<:Upset},
                                  ::Type{K}) where {K}
        n_dom = length(dom_bases)
        n_cod = length(cod_bases)

        I = Int[]
        J = Int[]
        V = K[]

        @inbounds for i in 1:n_dom
            Ui = dom_bases[i]
            for j in 1:n_cod
                Uj = cod_bases[j]
                # Nonzero iff cod upset is contained in dom upset.
                if is_subset(Uj, Ui)
                    push!(I, j)
                    push!(J, i)
                    push!(V, one(K))
                end
            end
        end

        return sparse(I, J, V, n_cod, n_dom)
    end


    # The explicit representation keeps every morphism. The maps already
    # contain the terms, with their exact objects and their original bases.
    function _explicit_resolution(side, M::PModule{K}, maxlen, threads) where {K}
        work = _resolution_work(M, side, maxlen, threads)
        state = _start_resolution(side, M, work, PMorphism{K})
        _extend_resolution!(state, work, maxlen) do _, step, _
            compose(step.left, step.right)
        end
        return state, work.ws
    end

    function _projective_resolution_impl(M::PModule{K}, maxlen::Int;
                                         threads::Bool = (Threads.nthreads() > 1),
                                         pad::Bool = true) where {K}
        state, ws = _explicit_resolution(Val(:upset), M, maxlen, threads)
        ds = state.differentials
        terms = PModule{K}[state.initial.dom]
        append!(terms, (d.dom for d in ds))
        gens = _generator_bases.(state.plans)
        # A projective matrix has rows in the previous term, unlike delta.
        matrices = SparseMatrixCSC{K,Int}[
            _generator_matrix(state.plans[i+1], state.plans[i], ds[i], ws; transpose_result=true)
            for i in eachindex(ds)]
        res = ProjectiveResolution{K}(M, terms, gens, ds, matrices, state.initial)
        pad && _pad_resolution!(res, maxlen)
        return res
    end

    # Finite-poset incidence algebras have global dimension at most |P|-1.
    # Use that stopping bound without materializing its unused zero tail.
    # The negative cache key is distinct from every explicit resolution budget.
    function _complete_projective_resolution(M::PModule{K};
                                             threads::Bool = (Threads.nthreads() > 1),
                                             cache::Union{Nothing,ResolutionCache}=nothing) where {K}
        key = _resolution_key2(M, -1)
        R = cache === nothing ? nothing : _cache_projective_get(cache, key, ProjectiveResolution{K})
        R === nothing || return R
        R = _projective_resolution_impl(M, max(0, nvertices(M.Q) - 1); threads=threads, pad=false)
        _resolution_is_complete(R) || error("projective resolution did not terminate within the finite-poset bound")
        return cache === nothing ? R : _cache_projective_store!(cache, key, R)
    end

    """
        projective_resolution(M, res::ResolutionOptions) -> ProjectiveResolution
        projective_resolution(F::FringeModule, res::ResolutionOptions) -> ProjectiveResolution

    Build a projective resolution of `M`

        ... -> P_2 -> P_1 -> P_0 -> M -> 0

    up to degree `res.maxlen`.

    Cheap-first workflow
    - Start with `resolution_summary(resolution)` or `resolution_length(resolution)`.
    - Use `betti_table(resolution)` for multiplicity data before inspecting
      explicit terms or differentials.

    Heavier data
    - Use `resolution_terms(resolution)` and
      `resolution_differentials(resolution)` when you need the actual modules and
      morphisms.
    - Use `check_projective_resolution(resolution)` when validating a hand-built
      or externally cross-checked resolution.
    """
    # Public entrypoint: require ResolutionOptions.
    function projective_resolution(M::PModule{K}, res::ResolutionOptions;
                                   threads::Bool = (Threads.nthreads() > 1),
                                   cache::Union{Nothing,ResolutionCache}=nothing) where {K}
        key = _resolution_key2(M, res.maxlen)
        R = cache === nothing ? nothing : _cache_projective_get(cache, key, ProjectiveResolution{K})
        if R === nothing
            R = _projective_resolution_impl(M, res.maxlen; threads=threads)
            cache === nothing || (R = _cache_projective_store!(cache, key, R))
        end
        if res.check
            check_projective_resolution(R; throw=true)
            res.minimal && assert_minimal(R; check_cover=true)
        end
        return R
    end

    """
        projective_resolution(F::FringeModule, res::ResolutionOptions) -> ProjectiveResolution

    Convenience overload that first converts the fringe presentation to its
    associated `PModule`.
    """
    # Convenience overload for fringe modules.
    function projective_resolution(M::FringeModule{K}, res::ResolutionOptions;
                                   threads::Bool = (Threads.nthreads() > 1),
                                   cache::Union{Nothing,ResolutionCache}=nothing) where {K}
        key = _resolution_key2(M, res.maxlen)
        R = cache === nothing ? nothing : _cache_projective_get(cache, key, ProjectiveResolution{K})
        if R !== nothing
            if res.check
                check_projective_resolution(R; throw=true)
                res.minimal && assert_minimal(R; check_cover=true)
            end
            return R
        end
        R = projective_resolution(pmodule_from_fringe(M), res; threads=threads, cache=cache)
        cache === nothing || _cache_projective_store!(cache, key, R)
        return R
    end

    # =============================================================================
    # Betti and Bass numbers (multiplicities of indecomposable summands)
    # =============================================================================

    # Trim trailing all-zero rows (but keep at least 1 row if the table is nonempty).
    function _trim_trailing_zero_rows(B::AbstractMatrix{<:Integer})
        r, c = size(B)
        if r == 0 || c == 0
            return B
        end
        last = r
        while last > 1
            allzero = true
            for j in 1:c
                if B[last, j] != 0
                    allzero = false
                    break
                end
            end
            if allzero
                last -= 1
            else
                break
            end
        end
        return B[1:last, :]
    end

    function _pad_or_truncate_rows(B::AbstractMatrix{T}, nrows::Int) where {T<:Integer}
        r, c = size(B)
        if nrows == r
            return Matrix{T}(B)
        elseif nrows < r
            return Matrix{T}(B[1:nrows, :])
        else
            out = zeros(T, nrows, c)
            out[1:r, :] .= B
            return out
        end
    end

    """
        betti(res::ProjectiveResolution{K}) -> Dict{Tuple{Int,Int},Int}

    Return the Betti numbers of a projective resolution.

    Interpretation:
    - `res.Pmods[a+1]` is the projective in homological degree `a`.
    - Each term splits as a direct sum of indecomposable projectives k[Up(v)].
    - `res.gens[a+1]` stores the base vertex `v` for each summand, with repetition.

    Output convention:
    - The dictionary key `(a, v)` means "homological degree a, vertex v".
    - The value is the multiplicity of k[Up(v)] in P_a.
    - Only positive multiplicities appear as keys.

    This is the poset-module analogue of multigraded Betti numbers in commutative algebra.
    It is *not* a polynomial-ring Betti table unless you have explicitly modeled a
    polynomial-ring module as a poset module and computed its resolution in that category.
    """
    function betti(res::ProjectiveResolution{K}) where {K}
        out = Dict{Tuple{Int,Int},Int}()
        L = length(res.Pmods) - 1
        for a in 0:L
            for v in res.gens[a+1]
                key = (a, v)
                out[key] = get(out, key, 0) + 1
            end
        end
        return out
    end


    """
        betti_table(res::ProjectiveResolution{K}) -> Matrix{Int}

    Return a dense Betti table B.

    - Rows are homological degrees a = 0,1,2,...
    - Columns are vertices v = 1,...,nvertices(Q)
    - Entry B[a+1, v] is the multiplicity of k[Up(v)] in P_a.

    This is purely a formatting/convenience layer over `betti(res)`.
    """
    function betti_table(res::ProjectiveResolution{K}; pad_to::Union{Nothing,Int}=nothing) where {K}
        Q = res.M.Q
        L = length(res.Pmods) - 1
        B = zeros(Int, L + 1, nvertices(Q))
        for a in 0:L
            for v in res.gens[a + 1]
                B[a + 1, v] += 1
            end
        end

        if pad_to === nothing
            return _trim_trailing_zero_rows(B)
        else
            pad_to >= 0 || error("betti_table: pad_to must be >= 0")
            return _pad_or_truncate_rows(B, pad_to + 1)
        end
    end


    """
        betti(M::PModule{K}, res::ResolutionOptions) -> Dict{Tuple{Int,Int},Int}

    Convenience wrapper:
    - build `projective_resolution(M, res)`,
    - return its Betti numbers.

    If you need full control over the chosen resolution object, call
    `projective_resolution` yourself and then call `betti(resolution)`.
    """
    function betti(M::PModule{K}, res::ResolutionOptions) where {K}
        return betti(projective_resolution(M, res))
    end

    """
        injective_resolution(F::FringeModule, res::ResolutionOptions) -> InjectiveResolution

    Convenience overload that first converts the fringe presentation to its
    associated `PModule`.
    """
    # Convenience overload for fringe modules.
    function betti(M::FringeModule{K}, res::ResolutionOptions) where {K}
        return betti(pmodule_from_fringe(M), res)
    end

    # ----------------------------
    # Minimality diagnostics for projective resolutions
    # ----------------------------

    """
        _vertex_counts(bases::Vector{Int}, nverts::Int) -> Vector{Int}

    Return the multiplicity vector of vertices in `bases`.

    If `bases` is the list of base vertices for a direct sum of principal upsets,
    then the output c satisfies:

        c[v] = number of copies of k[Up(v)].

    We use this for minimality certification, since multiplicities are the canonical
    data of a minimal resolution (up to isomorphism).
    """
    function _vertex_counts(bases::Vector{Int}, nverts::Int)
        c = zeros(Int, nverts)
        for v in bases
            c[v] += 1
        end
        return c
    end


    """
        ProjectiveMinimalityReport

    Returned by `minimality_report(res::ProjectiveResolution{K})`.

    Fields:
    - `minimal`:
        True iff all requested checks passed.

    - `cover_ok`:
        True iff the augmentation P0 -> M is a projective cover, checked by comparing
        vertex multiplicities with a freshly computed cover of M.

    - `cover_expected`, `cover_actual`:
        Multiplicity vectors of principal upsets in a projective cover of M and in
        the resolution's P0.

    - `diagonal_violations`:
        A list of tuples (a, v, row, col, val) witnessing non-minimality in higher
        degrees. Interpretation:
        - a is the homological degree of the differential d_a : P_a -> P_{a-1},
        - v is the vertex,
        - (row, col) is an entry in the coefficient matrix of d_a,
        - val is the nonzero scalar coefficient,
        - and the entry corresponds to a map k[Up(v)] -> k[Up(v)].
        Any such nonzero scalar is an isomorphism on that indecomposable summand,
        hence it splits off a contractible subcomplex. Minimal projective resolutions
        forbid this.
    """
    struct ProjectiveMinimalityReport{K}
        minimal::Bool
        cover_ok::Bool
        cover_expected::Vector{Int}
        cover_actual::Vector{Int}
        diagonal_violations::Vector{Tuple{Int,Int,Int,Int,K}}
    end


    """
        minimality_report(res::ProjectiveResolution{K}; check_cover=true) -> ProjectiveMinimalityReport

    Certify minimality of a projective resolution in the standard finite-dimensional
    algebra sense (incidence algebra / poset representation sense).

    Checks performed:

    1. (Optional) `check_cover`:
    Verify that P0 -> M is a projective cover by comparing multiplicities of
    principal upsets against the local generator multiplicities of `M`.

    2. Verify the "no units on diagonal" condition:
    For every differential d_a : P_a -> P_{a-1}, there is no nonzero coefficient
    from a k[Up(v)] summand in P_a to a k[Up(v)] summand in P_{a-1}.
    """
    function minimality_report(res::ProjectiveResolution{K}; check_cover::Bool=true) where {K}
        Q = res.M.Q
        n = nvertices(Q)

        cover_actual = _vertex_counts(res.gens[1], n)
        cover_expected = copy(cover_actual)
        cover_ok = true

        if check_cover
            # The checker needs top multiplicities, not a newly assembled cover.
            cc = _get_cover_cache(Q)
            cover_expected = [res.M.dims[v] - size(_incoming_image_basis(res.M, v; cache=cc), 2) for v in 1:n]
            cover_ok = (cover_expected == cover_actual)
        end

        # Detect forbidden k[Up(v)] -> k[Up(v)] coefficients in the differentials.
        violations = Tuple{Int,Int,Int,Int,K}[]
        for a in 1:length(res.d_mat)
            D = res.d_mat[a]
            dom = res.gens[a+1]   # bases in P_a
            cod = res.gens[a]     # bases in P_{a-1}

            for col in 1:size(D, 2)
                for ptr in D.colptr[col]:(D.colptr[col+1] - 1)
                    row = D.rowval[ptr]
                    val = D.nzval[ptr]
                    if !iszero(val) && (cod[row] == dom[col])
                        v = dom[col]
                        push!(violations, (a, v, row, col, val))
                    end
                end
            end
        end

        minimal = cover_ok && isempty(violations)
        return ProjectiveMinimalityReport{K}(minimal, cover_ok, cover_expected, cover_actual, violations)
    end


    """
        is_minimal(res::ProjectiveResolution{K}; check_cover=true) -> Bool

    Return `true` iff `minimality_report(res; check_cover=check_cover).minimal` is true.
    """
    function is_minimal(res::ProjectiveResolution{K}; check_cover::Bool=true) where {K}
        return minimality_report(res; check_cover=check_cover).minimal
    end


    """
        assert_minimal(res::ProjectiveResolution{K}; check_cover=true) -> true

    Throw a descriptive error if the resolution fails minimality checks.
    Return `true` otherwise.

    This is intended for:
    - test suites,
    - defensively checking assumptions before extracting "minimal Betti invariants".
    """
    function assert_minimal(res::ProjectiveResolution{K}; check_cover::Bool=true) where {K}
        R = minimality_report(res; check_cover=check_cover)
        if R.minimal
            return true
        end

        if !R.cover_ok
            error("Projective resolution is not minimal: P0 -> M is not a projective cover. " *
                "Expected cover multiplicities = $(R.cover_expected), got = $(R.cover_actual).")
        end

        if !isempty(R.diagonal_violations)
            (a, v, row, col, val) = R.diagonal_violations[1]
            error("Projective resolution is not minimal: differential d_$a has a nonzero coefficient " *
                "val = $val from k[Up($v)] in P_$a (column $col) to k[Up($v)] in P_$(a-1) (row $row).")
        end

        error("Projective resolution failed minimality checks for an unknown reason.")
    end

    # =============================================================================
    # Injective resolutions
    # =============================================================================

    """
    Injective resolution of a module N:
        0 -> N -> E^0 -> E^1 -> ...

    The field `gens[b+1]` stores the base vertices of the indecomposable injective
    summands k[Dn(v)] appearing in E^b, with repetition. At each vertex u,
    the stalk basis consists of the summands with u <= v in this order.

    This makes it possible to extract Bass-type multiplicity data (injective summands
    by vertex and cohomological degree) in a canonical, user-facing way.
    """
    struct InjectiveResolution{K} <: _CoefficientObject{K}
        N::PModule{K}
        # Same UnionAll issue as ProjectiveResolution.Pmods.
        Emods::Vector{<:PModule{K}}       # E^0, E^1, ...
        gens::Vector{Vector{Int}}         # base vertices per injective summand in each E^b
        d_mor::Vector{<:PMorphism{K}}     # E^b -> E^{b+1}
        iota0::PMorphism{K}               # N -> E^0
    end

    """
        pointwise_dual(res::Union{ProjectiveResolution,InjectiveResolution}; opposite=...)

    Transport an existing finite-poset resolution through linear duality,
    exchanging projective and injective terms. Summand labels, truncation length
    and minimality are preserved. No new elimination or resolution construction
    is required; an injective-to-projective conversion also reads the coefficient
    matrices in the transported summand bases.
    """
    function pointwise_dual(R::ProjectiveResolution{K};
                            opposite::AbstractPoset=opposite_poset(R.M.Q)) where {K}
        _check_opposite_poset(R.M.Q, opposite)
        N = _pointwise_dual(R.M, opposite)
        E = [_pointwise_dual(M, opposite) for M in R.Pmods]
        ds = PMorphism{K}[_dual_morphism(f, E[i], E[i+1]) for (i,f) in enumerate(R.d_mor)]
        return InjectiveResolution{K}(N, E, deepcopy(R.gens), ds, _dual_morphism(R.aug,N,E[1]))
    end

    function pointwise_dual(R::InjectiveResolution{K};
                            opposite::AbstractPoset=opposite_poset(R.N.Q)) where {K}
        _check_opposite_poset(R.N.Q, opposite)
        M = _pointwise_dual(R.N, opposite)
        P = [_pointwise_dual(N, opposite) for N in R.Emods]
        ds = PMorphism{K}[_dual_morphism(f, P[i+1], P[i]) for (i,f) in enumerate(R.d_mor)]
        gs = deepcopy(R.gens)
        mats = SparseMatrixCSC{K,Int}[_coeff_matrix_upsets(opposite, gs[i+1], gs[i], d) for (i,d) in enumerate(ds)]
        return ProjectiveResolution{K}(M, P, gs, ds, mats, _dual_morphism(R.iota0,P[1],M))
    end

    @inline resolution_terms(res::InjectiveResolution) = copy(res.Emods)
    @inline resolution_differentials(res::InjectiveResolution) = copy(res.d_mor)
    @inline coaugmentation_map(res::InjectiveResolution) = res.iota0
    @inline source_module(res::InjectiveResolution) = res.N
    @inline resolution_length(res::InjectiveResolution) = length(res.d_mor)

    # Terminal exactness of a genuine resolution, not a replacement for the
    # structural validators. A zero final term certifies completion cheaply.
    function _resolution_is_complete(res::ProjectiveResolution)
        all(iszero, last(res.Pmods).dims) && return true
        d = isempty(res.d_mor) ? res.aug : last(res.d_mor)
        return all(v -> FieldLinAlg.rank(d.comps[v]) == d.dom.dims[v],
                   eachindex(d.dom.dims))
    end

    function _resolution_is_complete(res::InjectiveResolution)
        all(iszero, last(res.Emods).dims) && return true
        d = isempty(res.d_mor) ? res.iota0 : last(res.d_mor)
        return all(v -> FieldLinAlg.rank(d.comps[v]) == d.cod.dims[v],
                   eachindex(d.cod.dims))
    end

    """
        resolution_summary(res::InjectiveResolution) -> NamedTuple

    Cheap-first summary of an `InjectiveResolution`.

    This reports the source field, ambient poset size, degree range, total size
    of each injective term, and the number of stored generators in each
    degree, without materializing any new lifts or comparison data.

    Start with this or `resolution_length(res)` in notebook and REPL work. Ask
    for `resolution_terms(res)`, `resolution_differentials(res)`, or explicit
    coaugmentation data only when you need the full chain-level object.
    """
    @inline function resolution_summary(res::InjectiveResolution)
        return (
            kind=:injective_resolution,
            provenance=provenance(res),
            side=:injective,
            field=res.field,
            nvertices=nvertices(res.N.Q),
            degree_range=0:resolution_length(res),
            resolution_length=resolution_length(res),
            term_dimensions=Tuple(sum(E.dims) for E in res.Emods),
            generator_counts=Tuple(length(g) for g in res.gens),
        )
    end

    function Base.show(io::IO, res::ProjectiveResolution)
        d = resolution_summary(res)
        print(io, "ProjectiveResolution(length=", d.resolution_length,
              ", field=", d.field,
              ", generator_counts=", repr(d.generator_counts), ")")
    end

    function Base.show(io::IO, ::MIME"text/plain", res::ProjectiveResolution)
        d = resolution_summary(res)
        print(io, "ProjectiveResolution",
              "\n  field: ", d.field,
              "\n  nvertices: ", d.nvertices,
              "\n  degree_range: ", repr(d.degree_range),
              "\n  resolution_length: ", d.resolution_length,
              "\n  term_dimensions: ", repr(d.term_dimensions),
              "\n  generator_counts: ", repr(d.generator_counts))
    end

    function Base.show(io::IO, res::InjectiveResolution)
        d = resolution_summary(res)
        print(io, "InjectiveResolution(length=", d.resolution_length,
              ", field=", d.field,
              ", generator_counts=", repr(d.generator_counts), ")")
    end

    function Base.show(io::IO, ::MIME"text/plain", res::InjectiveResolution)
        d = resolution_summary(res)
        print(io, "InjectiveResolution",
              "\n  field: ", d.field,
              "\n  nvertices: ", d.nvertices,
              "\n  degree_range: ", repr(d.degree_range),
              "\n  resolution_length: ", d.resolution_length,
              "\n  term_dimensions: ", repr(d.term_dimensions),
              "\n  generator_counts: ", repr(d.generator_counts))
    end


    function _injective_resolution_impl(N::PModule{K}, maxlen::Int;
                                        threads::Bool = (Threads.nthreads() > 1)) where {K}
        state, _ = _explicit_resolution(Val(:downset), N, maxlen, threads)
        terms = PModule{K}[state.initial.cod]
        append!(terms, (d.cod for d in state.differentials))
        gens = _generator_bases.(state.plans)
        res = InjectiveResolution{K}(N, terms, gens, state.differentials, state.initial)
        return _pad_resolution!(res, maxlen)
    end

    # Convenience overload for fringe modules.
    # This mirrors the existing projective_resolution(::FringeModule) overload and
    # matters because encoding layers (Zn and PL/Rn) naturally produce FringeModule data.
    function injective_resolution(N::FringeModule{K}, res::ResolutionOptions;
                                  threads::Bool = (Threads.nthreads() > 1),
                                  cache::Union{Nothing,ResolutionCache}=nothing) where {K}
        key = _resolution_key2(N, res.maxlen)
        R = cache === nothing ? nothing : _cache_injective_get(cache, key, InjectiveResolution{K})
        if R !== nothing
            if res.check
                check_injective_resolution(R; throw=true)
                res.minimal && assert_minimal(R; check_hull=true)
            end
            return R
        end
        R = injective_resolution(pmodule_from_fringe(N), res; threads=threads, cache=cache)
        cache === nothing || _cache_injective_store!(cache, key, R)
        return R
    end

    """
        injective_resolution(N, res::ResolutionOptions) -> InjectiveResolution
        injective_resolution(F::FringeModule, res::ResolutionOptions) -> InjectiveResolution

    Build an injective resolution of `N`

        0 -> N -> E^0 -> E^1 -> E^2 -> ...

    up to degree `res.maxlen`.

    Cheap-first workflow
    - Start with `resolution_summary(resolution)` or `resolution_length(resolution)`.
    - Use `bass_table(resolution)` for multiplicity data before inspecting
      explicit terms or differentials.

    Heavier data
    - Use `resolution_terms(resolution)` and
      `resolution_differentials(resolution)` when you need the actual modules and
      morphisms.
    - Use `check_injective_resolution(resolution)` when validating a hand-built
      or externally cross-checked resolution.
    """
    function injective_resolution(N::PModule{K}, res::ResolutionOptions;
                                  threads::Bool = (Threads.nthreads() > 1),
                                  cache::Union{Nothing,ResolutionCache}=nothing) where {K}
        key = _resolution_key2(N, res.maxlen)
        R = cache === nothing ? nothing : _cache_injective_get(cache, key, InjectiveResolution{K})
        if R === nothing
            R = _injective_resolution_impl(N, res.maxlen; threads=threads)
            cache === nothing || (R = _cache_injective_store!(cache, key, R))
        end
        if res.check
            check_injective_resolution(R; throw=true)
            res.minimal && assert_minimal(R; check_hull=true)
        end
        return R
    end




    """
        bass(res::InjectiveResolution{K}) -> Dict{Tuple{Int,Int},Int}

    Bass numbers for an injective resolution.

    Interpretation:
    - `res.Emods[b+1]` is the injective in cohomological degree b (i.e. E^b).
    - Each E^b splits as a direct sum of indecomposable injectives k[Dn(v)].
    - `res.gens[b+1]` stores the base vertex v for each summand, with repetition.

    Output convention:
    - Key `(b, v)` means "cohomological degree b, vertex v".
    - Value is multiplicity of k[Dn(v)] in E^b.
    """
    function bass(res::InjectiveResolution{K}) where {K}
        out = Dict{Tuple{Int,Int},Int}()
        L = length(res.Emods) - 1
        for b in 0:L
            for v in res.gens[b+1]
                key = (b, v)
                out[key] = get(out, key, 0) + 1
            end
        end
        return out
    end


    """
        bass_table(res::InjectiveResolution{K}) -> Matrix{Int}

    Dense Bass table, analogous to `betti_table`:

    - Rows are cohomological degrees b = 0,1,2,...
    - Columns are vertices v = 1,...,nvertices(Q)
    - Entry B[b+1, v] is the multiplicity of k[Dn(v)] in E^b.
    """
    function bass_table(res::InjectiveResolution{K}; pad_to::Union{Nothing,Int}=nothing) where {K}
        Q = res.N.Q
        L = length(res.Emods) - 1
        B = zeros(Int, L + 1, nvertices(Q))
        for b in 0:L
            for v in res.gens[b + 1]
                B[b + 1, v] += 1
            end
        end

        if pad_to === nothing
            return _trim_trailing_zero_rows(B)
        else
            pad_to >= 0 || error("bass_table: pad_to must be >= 0")
            return _pad_or_truncate_rows(B, pad_to + 1)
        end
    end


    """
        bass(N::PModule{K}, res::ResolutionOptions) -> Dict{Tuple{Int,Int},Int}

    Convenience wrapper:
    - build `injective_resolution(N, res)`,
    - return its Bass numbers.
    """
    function bass(N::PModule{K}, res::ResolutionOptions) where {K}
        return bass(injective_resolution(N, res))
    end

    function bass(N::FringeModule{K}, res::ResolutionOptions) where {K}
        return bass(pmodule_from_fringe(N), res)
    end


    # ----------------------------
    # Minimality diagnostics for injective resolutions
    # ----------------------------

    """
        InjectiveMinimalityReport

    Returned by `minimality_report(res::InjectiveResolution{K})`.

    Fields mirror `ProjectiveMinimalityReport`, but for injective resolutions:

    - `hull_ok` compares multiplicities in E^0 against the local socle multiplicities.
    - `diagonal_violations` records nonzero coefficients k[Dn(v)] -> k[Dn(v)] in the
    differentials E^{b-1} -> E^b. Such coefficients split off contractible summands
    and are forbidden in a minimal injective resolution.
    """
    struct InjectiveMinimalityReport{K}
        minimal::Bool
        hull_ok::Bool
        hull_expected::Vector{Int}
        hull_actual::Vector{Int}
        diagonal_violations::Vector{Tuple{Int,Int,Int,Int,K}}
    end


    """
        minimality_report(res::InjectiveResolution{K}; check_hull=true) -> InjectiveMinimalityReport

    Certify minimality of an injective resolution in the standard finite-dimensional
    algebra sense.

    Checks performed:

    1. (Optional) `check_hull`:
    Verify that N -> E^0 is an injective hull by comparing multiplicities of principal
    downsets against the local socle multiplicities of `N`.

    2. Verify the "no units on diagonal" condition:
    For every differential d^b : E^{b-1} -> E^b, there is no nonzero coefficient
    k[Dn(v)] -> k[Dn(v)].
    """
    function minimality_report(res::InjectiveResolution{K}; check_hull::Bool=true) where {K}
        Q = res.N.Q
        n = nvertices(Q)

        hull_actual = _vertex_counts(res.gens[1], n)
        hull_expected = copy(hull_actual)
        hull_ok = true

        if check_hull
            cc = _get_cover_cache(Q)
            hull_expected = [size(_socle_basis(res.N,v;cache=cc),2) for v in 1:n]
            hull_ok = (hull_expected == hull_actual)
        end

        violations = Tuple{Int,Int,Int,Int,K}[]
        for b in 1:length(res.d_mor)
            dom = res.gens[b]     # bases in E^{b-1}
            cod = res.gens[b+1]   # bases in E^b

            D = _coeff_matrix_downsets(Q, dom, cod, res.d_mor[b])

            for col in 1:size(D, 2)
                for ptr in D.colptr[col]:(D.colptr[col+1] - 1)
                    row = D.rowval[ptr]
                    val = D.nzval[ptr]
                    if !iszero(val) && (cod[row] == dom[col])
                        v = dom[col]
                        push!(violations, (b, v, row, col, val))
                    end
                end
            end
        end

        minimal = hull_ok && isempty(violations)
        return InjectiveMinimalityReport{K}(minimal, hull_ok, hull_expected, hull_actual, violations)
    end


    """
        is_minimal(res::InjectiveResolution{K}; check_hull=true) -> Bool
    """
    function is_minimal(res::InjectiveResolution{K}; check_hull::Bool=true) where {K}
        return minimality_report(res; check_hull=check_hull).minimal
    end


    """
        assert_minimal(res::InjectiveResolution{K}; check_hull=true) -> true

    Throw a descriptive error if the injective resolution fails minimality checks.
    """
    function assert_minimal(res::InjectiveResolution{K}; check_hull::Bool=true) where {K}
        R = minimality_report(res; check_hull=check_hull)
        if R.minimal
            return true
        end

        if !R.hull_ok
            error("Injective resolution is not minimal: N -> E0 is not an injective hull. " *
                "Expected hull multiplicities = $(R.hull_expected), got = $(R.hull_actual).")
        end

        if !isempty(R.diagonal_violations)
            (b, v, row, col, val) = R.diagonal_violations[1]
            error("Injective resolution is not minimal: differential d^$b has a nonzero coefficient " *
                "val = $val from k[Dn($v)] in E_$(b-1) (column $col) to k[Dn($v)] in E_$b (row $row).")
        end

        error("Injective resolution failed minimality checks for an unknown reason.")
    end

    """
        check_projective_resolution(res; check_cover=false, throw=false) -> NamedTuple

    Validate the structural resolution data of a `ProjectiveResolution`.

    This check is intended for hand-built or externally cross-checked resolution
    objects. It checks the principal summands in generator order and compares
    each coefficient matrix with the differential at every vertex. It also
    verifies degree alignment and `d_a * d_(a+1) = 0`. When `check_cover=true`,
    the report also records whether the built-in minimality diagnostics certify
    the cover stage, but a nonminimal resolution is not treated as invalid.
    """
    function check_projective_resolution(
        res::ProjectiveResolution{K};
        check_cover::Bool=false,
        throw::Bool=false,
    ) where {K}
        issues = String[]
        nverts = nvertices(res.M.Q)

        length(res.Pmods) == length(res.gens) ||
            push!(issues, "number of term modules must match number of generator blocks.")
        length(res.d_mor) == length(res.d_mat) ||
            push!(issues, "number of differentials must match number of coefficient matrices.")
        length(res.Pmods) == length(res.d_mor) + 1 ||
            push!(issues, "projective resolution must have one more term than differential.")
        isempty(res.Pmods) || res.aug.dom == first(res.Pmods) ||
            push!(issues, "augmentation domain must equal P_0.")
        res.aug.cod == res.M || push!(issues, "augmentation codomain must equal the source module.")

        for (a, gens_a) in enumerate(res.gens)
            all(1 <= u <= nverts for u in gens_a) ||
                push!(issues, "generator block $a contains a vertex outside 1:$nverts.")
        end

        if isempty(issues)
            try
                _check_projective_coordinates(res, length(res.d_mor))
            catch err
                err isa Union{ArgumentError,DimensionMismatch} || rethrow()
                push!(issues, sprint(showerror, err))
            end
        end
        if isempty(issues)
            try
                for a in 1:max(0, length(res.d_mor) - 1)
                    _zero_composition(res.d_mor[a], res.d_mor[a + 1]) ||
                        push!(issues, "d_$a * d_$(a + 1) must vanish.")
                end

                isempty(res.d_mor) || _zero_composition(res.aug, res.d_mor[1]) ||
                    push!(issues, "augmentation must kill the first differential.")
            catch error
                push!(issues, "differential composition is malformed: " * sprint(showerror, error))
            end
        end

        minrep = isempty(issues) ? minimality_report(res; check_cover=check_cover) :
            (minimal=false, cover_ok=false)

        report = _derived_validation_report(
            :projective_resolution,
            isempty(issues);
            side=:projective,
            field=res.field,
            nvertices=nverts,
            resolution_length=resolution_length(res),
            generator_counts=Tuple(length(g) for g in res.gens),
            cover_checked=check_cover && isempty(issues),
            cover_ok=minrep.cover_ok,
            minimal=minrep.minimal,
            issues=issues,
        )
        throw && !report.valid && _throw_invalid_derived_functor(:check_projective_resolution, issues)
        return report
    end

    """
        check_injective_resolution(res; check_hull=false, throw=false) -> NamedTuple

    Validate the structural resolution data of an `InjectiveResolution`.

    This check is intended for hand-built or externally cross-checked resolution
    objects. It verifies degree alignment, the stalk bases and projections
    of the indicated downsets, differential shapes, and the chain relation
    `d^(b+1) * d^b = 0`. When `check_hull=true`,
    the report also records whether the built-in minimality diagnostics certify
    the hull stage, but a nonminimal resolution is not treated as invalid.
    """
    function check_injective_resolution(
        res::InjectiveResolution{K};
        check_hull::Bool=false,
        throw::Bool=false,
    ) where {K}
        issues = String[]
        nverts = nvertices(res.N.Q)

        length(res.Emods) == length(res.gens) ||
            push!(issues, "number of term modules must match number of generator blocks.")
        length(res.Emods) == length(res.d_mor) + 1 ||
            push!(issues, "injective resolution must have one more term than differential.")
        isempty(res.Emods) || res.iota0.cod == first(res.Emods) ||
            push!(issues, "coaugmentation codomain must equal E^0.")
        res.iota0.dom == res.N || push!(issues, "coaugmentation domain must equal the source module.")

        for (b, gens_b) in enumerate(res.gens)
            if !all(1 <= u <= nverts for u in gens_b)
                push!(issues, "generator block $b contains a vertex outside 1:$nverts.")
            elseif b <= length(res.Emods)
                try
                    _downset_plan(res.Emods[b], gens_b)
                catch err
                    err isa Union{ArgumentError,DimensionMismatch} || rethrow()
                    push!(issues, "term $b: " * sprint(showerror, err))
                end
            end
        end

        if isempty(issues)
            for b in eachindex(res.d_mor)
                d = res.d_mor[b]
                d.dom == res.Emods[b] || push!(issues, "d^$((b - 1)) domain must equal E^$((b - 1)).")
                d.cod == res.Emods[b + 1] || push!(issues, "d^$((b - 1)) codomain must equal E^$b.")
            end
        end
        if isempty(issues)
            try
                for b in 1:max(0, length(res.d_mor) - 1)
                    _zero_composition(res.d_mor[b + 1], res.d_mor[b]) ||
                        push!(issues, "d^$b * d^$((b - 1)) must vanish.")
                end

                isempty(res.d_mor) || _zero_composition(res.d_mor[1], res.iota0) ||
                    push!(issues, "first differential must kill the coaugmentation.")
            catch error
                push!(issues, "differential composition is malformed: " * sprint(showerror, error))
            end
        end

        minrep = isempty(issues) ? minimality_report(res; check_hull=check_hull) :
            (minimal=false, hull_ok=false)

        report = _derived_validation_report(
            :injective_resolution,
            isempty(issues);
            side=:injective,
            field=res.field,
            nvertices=nverts,
            resolution_length=resolution_length(res),
            generator_counts=Tuple(length(g) for g in res.gens),
            hull_checked=check_hull && isempty(issues),
            hull_ok=minrep.hull_ok,
            minimal=minrep.minimal,
            issues=issues,
        )
        throw && !report.valid && _throw_invalid_derived_functor(:check_injective_resolution, issues)
        return report
    end


    # ---------------------------------------------------------------------------
    # Injective chain-map lifting
    # ---------------------------------------------------------------------------

    # Injective resolutions constructed by `injective_resolution` are explicit direct sums
    # of principal downset modules. Each summand is determined by a base vertex b, and the
    # summand contributes a 1-dimensional fiber at u iff u <= b.
    #
    # A morphism between such sums is determined by coefficients between summands. A map
    # Dn(v) -> Dn(w) can be nonzero only when w <= v. This restriction is essential for the
    # resulting fiberwise matrices to commute with structure maps (edges).
    #
    # The helpers below solve Phi o f = g for Phi between downset sums, then package Phi as a
    # genuine PMorphism. The public API is `lift_injective_chainmap`.

    # Package-image training must not retain fixture-specific identities or
    # numerical workspaces. Also used by focused cache-lifecycle validation.
    function _clear_resolution_plan_caches!()
        for (store, cache_lock) in ((_ACTIVE_INDEX_PLAN_CACHE, _ACTIVE_INDEX_PLAN_LOCK),
                                    (_BASE_VERTEX_GROUPS_CACHE, _BASE_VERTEX_GROUPS_LOCK),
                                    (_ACTIVE_UPSET_VECTOR_CACHE, _ACTIVE_UPSET_VECTOR_LOCK))
            lock(() -> empty!(store), cache_lock)
        end
        return nothing
    end

    # Restrict coefficients to the summands active at each vertex, in the
    # order used by both projective covers and injective hulls.
    @inline function _gather_component_matrix(C::AbstractMatrix{K},
                                              rows::AbstractVector{Int},
                                              cols::AbstractVector{Int}) where {K}
        nr = length(rows)
        nc = length(cols)
        M = Matrix{K}(undef, nr, nc)
        @inbounds for j in 1:nc
            cj = cols[j]
            for i in 1:nr
                M[i, j] = C[rows[i], cj]
            end
        end
        return M
    end

    function _summand_morphism(dom::PModule{K}, cod::PModule{K}, active_dom, active_cod,
                                C::AbstractMatrix{K}) where {K}
        comps = [_gather_component_matrix(C, _active_indices(active_cod, u), _active_indices(active_dom, u))
                 for u in 1:nvertices(dom.Q)]
        return PMorphism(dom, cod, comps)
    end

    function _projective_component(dom::ProjectiveResolution, cod::ProjectiveResolution, i, C)
        active_dom = _active_upset_indices_cached(dom.M.Q, dom.gens[i])
        active_cod = _active_upset_indices_cached(cod.M.Q, cod.gens[i])
        return _summand_morphism(dom.Pmods[i], cod.Pmods[i], active_dom, active_cod, C)
    end

    # To solve Phi * f = g, a row ending at v is determined at v.
    # Naturality then gives the same equation below v. Solve all rows
    # ending there together, using only the source summands active at v.
    function _solve_downset_postcompose_coeff(f::PMorphism{K}, g::PMorphism{K},
                                               source::_PackedActiveIndexPlan,
                                               target::_PackedActiveIndexPlan) where {K}
        I, J, V = Int[], Int[], K[]
        for v in eachindex(f.dom.dims)
            rows = @view target.base_data[target.base_ptr[v]:target.base_ptr[v+1]-1]
            isempty(rows) && continue
            cols = _active_indices(source, v)
            rhs = g.comps[v][target.base_pos[rows], :]
            X = solve_particular(copy(transpose(f.comps[v])), copy(transpose(rhs)))
            _append_scaled_triplets!(I, J, V, transpose(X), rows, cols)
        end
        return sparse(I, J, V, length(target.base_pos), length(source.base_pos))
    end

    # The identity on a chosen resolution lifts the identity on its module.
    # Distinct resolutions of the same module may use different coordinates.
    _identity_lift(dom, cod, f) = dom === cod && f.dom === f.cod && all(isone, f.comps)

    """
        lift_injective_chainmap(g, res_dom, res_cod; upto=nothing, check=true)

    Lift a module morphism `g : N -> Np` to a cochain map between chosen injective resolutions.

    If

        res_dom : 0 -> N  -> E0 -> E1 -> E2 -> ...
        res_cod : 0 -> Np -> F0 -> F1 -> F2 -> ...

    then the result is a vector `phis` with

        phis[k+1] : E_k -> F_k    (k = 0..upto)

    satisfying:

        phis[1] o res_dom.iota0 = res_cod.iota0 o g
        phis[k+1] o res_dom.d_mor[k] = res_cod.d_mor[k] o phis[k]   for k = 1..upto

    The lift exists because the `F_k` are injective. The identity on a module
    lifts to the identity when both arguments use the same resolution.
    Otherwise `FieldLinAlg.solve_particular` sets free variables to zero.

    Speed tip: reuse `res_dom` and `res_cod` when lifting many maps between the same modules.
    """
    function lift_injective_chainmap(g::PMorphism{K},
                                    res_dom::InjectiveResolution{K},
                                    res_cod::InjectiveResolution{K};
                                    upto::Union{Nothing, Int} = nothing,
                                    check::Bool = true) where {K}
        last = isnothing(upto) ? min(length(res_dom.d_mor), length(res_cod.d_mor)) : upto
        phis = PMorphism{K}[]
        _lift_injective_coefficients(g, res_dom, res_cod, last; check, phis)
        return phis
    end

    # A map of Ext groups needs only the last coefficient matrix. The public
    # chain map collects the morphisms, while RHom needs every coefficient matrix.
    function _lift_injective_coefficients(g::PMorphism{K}, dom::InjectiveResolution{K},
                                          cod::InjectiveResolution{K}, upto::Int;
                                          check::Bool=true, phis=nothing, coeffs=nothing) where {K}
        if check
            @assert g.dom === dom.N && g.cod === cod.N
            @assert 0 <= upto <= min(length(dom.d_mor), length(cod.d_mor))
        end
        if _identity_lift(dom, cod, g)
            if phis !== nothing
                append!(phis, (id_morphism(dom.Emods[i]) for i in 1:upto+1))
            end
            if coeffs !== nothing
                append!(coeffs, (spdiagm(0 => ones(K, length(dom.gens[i]))) for i in 1:upto+1))
                return last(coeffs)
            end
            return spdiagm(0 => ones(K, length(dom.gens[upto+1])))
        end

        previous = g
        for i in 1:upto+1
            f = i == 1 ? dom.iota0 : dom.d_mor[i-1]
            d = i == 1 ? cod.iota0 : cod.d_mor[i-1]
            rhs = compose(d, previous)
            source = _downset_plan(dom.Emods[i], dom.gens[i])
            target = dom === cod ? source : _downset_plan(cod.Emods[i], cod.gens[i])
            C = _solve_downset_postcompose_coeff(f, rhs, source, target)
            coeffs === nothing || push!(coeffs, C)
            if check || phis !== nothing || i <= upto
                previous = _summand_morphism(dom.Emods[i], cod.Emods[i], source, target, C)
                if check
                    @assert f.dom === rhs.dom && f.cod === previous.dom && rhs.cod === previous.cod
                    for u in eachindex(f.comps)
                        FieldLinAlg._matmul(previous.comps[u], f.comps[u]) == rhs.comps[u] ||
                            throw(FieldLinAlg.InconsistentSystem("injective lift failed in degree $(i-1) at vertex $u"))
                    end
                end
                phis === nothing || push!(phis, previous)
            end
            i == upto+1 && return C
        end
    end

    """
        lift_injective_chainmap(g; maxlen=3, check=true)

    Convenience wrapper:
    - builds injective resolutions of `g.dom` and `g.cod` up to `maxlen`
    - lifts `g` up to degree `maxlen`

    Returns a named tuple `(res_dom, res_cod, phis)`.
    """
    function lift_injective_chainmap(g::PMorphism{K}; maxlen::Int = 3, check::Bool = true) where {K}
        res_dom = injective_resolution(g.dom, ResolutionOptions(maxlen=maxlen))
        res_cod = g.dom === g.cod ? res_dom : injective_resolution(g.cod, ResolutionOptions(maxlen=maxlen))
        phis = lift_injective_chainmap(g, res_dom, res_cod; upto=maxlen, check=check)
        return (res_dom=res_dom, res_cod=res_cod, phis=phis)
    end

    # Only bounded explicit resolutions have a prescribed zero tail. No
    # further covers or hulls are needed once the remainder vanishes.
    function _pad_resolution!(res::Union{ProjectiveResolution{K},InjectiveResolution{K}}, maxdeg::Int) where {K}
        terms = res isa ProjectiveResolution ? res.Pmods : res.Emods
        while length(res.d_mor) < maxdeg
            previous = last(terms)
            term = zero_pmodule(previous.Q; field=res.field)
            if res isa ProjectiveResolution
                push!(res.d_mor, zero_morphism(term, previous))
                push!(res.d_mat, spzeros(K, length(last(res.gens)), 0))
            else
                push!(res.d_mor, zero_morphism(previous, term))
            end
            push!(terms, term)
            push!(res.gens, Int[])
        end
        return res
    end

import ...CoreModules: _register_runtime_cache!
_register_runtime_cache!(:resolution_active_indices, _ACTIVE_INDEX_PLAN_CACHE; retention=:until_reset, cache_lock=_ACTIVE_INDEX_PLAN_LOCK)
_register_runtime_cache!(:resolution_base_groups, _BASE_VERTEX_GROUPS_CACHE; retention=:until_reset, cache_lock=_BASE_VERTEX_GROUPS_LOCK)
_register_runtime_cache!(:resolution_active_upsets, _ACTIVE_UPSET_VECTOR_CACHE; retention=:until_reset, cache_lock=_ACTIVE_UPSET_VECTOR_LOCK)

end
