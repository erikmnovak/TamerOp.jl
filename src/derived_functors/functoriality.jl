# functoriality.jl -- derived maps and long exact sequence machinery

"""
Functoriality: maps induced on Hom/Ext/Tor by morphisms in either argument.
"""
module Functoriality
    import ..DerivedFunctors: provenance, _validate_native_derived_options

    using LinearAlgebra
    using SparseArrays

    using ...CoreModules: AbstractHomSystemCache
    using ...Options: ResolutionOptions, DerivedFunctorOptions
    using ...FieldLinAlg

    using ...Modules: PModule, PMorphism, id_morphism
    import ...FiniteFringe: nvertices, poset_equal
    using ...ChainComplexes
    import ...ChainComplexes: sequence_dimensions, sequence_maps, sequence_entry
    using ...AbelianCategories: ShortExactSequence

    using ...FieldLinAlg: ParticularSolvePlan, particular_solve_plan, solve_particular
    import ..ExtTorSpaces: ExtSpaceProjective, ExtSpaceInjective, ExtSpace,
        TorSpace, TorSpaceSecond, Ext, Tor, ExtInjective, HomSpace,
        _comparison_P2I, _comparison_I2P, _required_resolution_length,
        projective_model, injective_model, _block_offsets_for_gens
    import ..Resolutions: ProjectiveResolution, InjectiveResolution,
        projective_resolution, injective_resolution,
        _lift_injective_coefficients, _lift_projective_coefficients,
        _same_projective_resolution_model, _identity_lift
    import ..DerivedFunctors: derived_les_summary

    import ..GradedSpaces: degree_range, dim

    import ..ExtTorSpaces: _hom_on_projectives, _hom_on_injectives, _tensor_on_projectives,
        _map_on_summands, _precompose_injective, _complex_block, _ExtModel

    const _FUNCTORIALITY_USE_HOM_SOLVE_WORKSPACE_CACHE = Ref(true)
    const _FUNCTORIALITY_USE_HOM_BASIS_SOLVE_PLAN_CACHE = Ref(true)


    mutable struct _PrecomposeWorkspace{K}
        rhs::Matrix{K}
    end

    mutable struct _PostcomposeWorkspace{K}
        rhs::Matrix{K}
    end

    struct _HomSolveWorkspaceEntry{K}
        lock::ReentrantLock
        pre::Vector{_PrecomposeWorkspace{K}}
        post::Vector{_PostcomposeWorkspace{K}}
    end

    struct _HomSolvePlanEntry{K}
        plan::ParticularSolvePlan{K}
    end

    const _HOM_SOLVE_WORKSPACE_CACHE = Dict{UInt,Any}()
    const _HOM_SOLVE_WORKSPACE_LOCK = ReentrantLock()
    const _HOM_BASIS_SOLVE_PLAN_CACHE = Dict{UInt,Any}()
    const _HOM_BASIS_SOLVE_PLAN_LOCK = ReentrantLock()

    struct _HomSolveCacheEntry{E}
        basis::WeakRef
        value::E
    end

    # An objectid may be reused after its matrix is collected. Retain a weak
    # reference to the actual matrix. Its identity also fixes its element type.
    function _hom_solve_cache_entry(build, store, cache_lock, H::HomSpace)
        basis = H.basis_matrix
        key = UInt(objectid(basis))
        cached = lock(cache_lock) do
            cached = get(store, key, nothing)
            if cached !== nothing && cached.basis.value === basis
                return cached.value
            end
            return nothing
        end
        cached === nothing || return cached
        # Plans can require substantial exact elimination. Concurrent misses
        # may build independently, but never hold the publication lock while
        # computing or expose partially initialized data.
        value = build()
        return lock(cache_lock) do
            cached = get(store, key, nothing)
            if cached !== nothing && cached.basis.value === basis
                return cached.value
            end
            store[key] = _HomSolveCacheEntry(WeakRef(basis), value)
            return value
        end
    end

    @inline function _rhs_buffer!(
        ::Nothing,
        ::Type{K},
        nrows::Int,
        ncols::Int,
    ) where {K}
        return zeros(K, nrows, ncols)
    end

    @inline function _rhs_buffer!(
        ws::Union{_PrecomposeWorkspace{K},_PostcomposeWorkspace{K}},
        ::Type{K},
        nrows::Int,
        ncols::Int,
    ) where {K}
        if ws === nothing
            return zeros(K, nrows, ncols)
        end
        rhs = ws.rhs
        if size(rhs, 1) != nrows || size(rhs, 2) != ncols
            rhs = zeros(K, nrows, ncols)
            ws.rhs = rhs
        else
            fill!(rhs, zero(K))
        end
        return rhs
    end

    @inline function _hom_solve_workspace_entry(H::HomSpace{K}) where {K}
        if !_FUNCTORIALITY_USE_HOM_SOLVE_WORKSPACE_CACHE[]
            return _HomSolveWorkspaceEntry{K}(ReentrantLock(), _PrecomposeWorkspace{K}[], _PostcomposeWorkspace{K}[])
        end
        return _hom_solve_cache_entry(_HOM_SOLVE_WORKSPACE_CACHE, _HOM_SOLVE_WORKSPACE_LOCK, H) do
            _HomSolveWorkspaceEntry{K}(ReentrantLock(), _PrecomposeWorkspace{K}[], _PostcomposeWorkspace{K}[])
        end::_HomSolveWorkspaceEntry{K}
    end

    @inline _hom_idle_workspaces(entry::_HomSolveWorkspaceEntry{K}, ::Type{_PrecomposeWorkspace{K}}) where {K} = entry.pre
    @inline _hom_idle_workspaces(entry::_HomSolveWorkspaceEntry{K}, ::Type{_PostcomposeWorkspace{K}}) where {K} = entry.post

    function _with_hom_workspace(f, H::HomSpace{K}, ::Type{W}) where {K,W}
        _FUNCTORIALITY_USE_HOM_SOLVE_WORKSPACE_CACHE[] || return f(nothing)
        entry = _hom_solve_workspace_entry(H)
        idle = _hom_idle_workspaces(entry, W)
        owned = lock(entry.lock) do
            isempty(idle) ? nothing : pop!(idle)
        end
        owned === nothing && (owned = W(zeros(K, 0, 0)))
        # Ownership follows this invocation, not a worker ID or task-local
        # singleton. Nested calls and yielding/migrating tasks take new leases.
        try
            return f(owned)
        finally
            lock(entry.lock) do
                push!(idle, owned)
            end
        end
    end

    @inline function _hom_solve_plan_entry(H::HomSpace{K}) where {K}
        if !_FUNCTORIALITY_USE_HOM_BASIS_SOLVE_PLAN_CACHE[]
            return _HomSolvePlanEntry{K}(
                particular_solve_plan(H.basis_matrix),
            )
        end
        return _hom_solve_cache_entry(_HOM_BASIS_SOLVE_PLAN_CACHE, _HOM_BASIS_SOLVE_PLAN_LOCK, H) do
            _HomSolvePlanEntry{K}(
                particular_solve_plan(H.basis_matrix),
            )
        end::_HomSolvePlanEntry{K}
    end

    # Clearing detaches idle pools. Active calls retain their own pool and
    # return leases there, so they cannot publish old scratch into a new pool.
    function _clear_functoriality_caches!()
        for (store, cache_lock) in ((_HOM_SOLVE_WORKSPACE_CACHE, _HOM_SOLVE_WORKSPACE_LOCK),
                                    (_HOM_BASIS_SOLVE_PLAN_CACHE, _HOM_BASIS_SOLVE_PLAN_LOCK))
            lock(() -> empty!(store), cache_lock)
        end
        return nothing
    end

    # ----------------------------
    # Functoriality in second argument: g : N -> N2 induces Ext(M,N) -> Ext(M,N2)
    # ----------------------------

    function ext_map_second(E1::ExtSpaceProjective{K}, E2::ExtSpaceProjective{K}, g::PMorphism{K}; t::Int) where {K}
        @assert E1.M === E2.M
        @assert g.dom === E1.N && g.cod === E2.N
        @assert 0 <= t <= min(E1.tmax, E2.tmax)
        F = if _same_projective_resolution_model(E1.res, E2.res)
            _map_on_summands(g, E1.res.gens[t+1], E1.offsets[t+1], E2.offsets[t+1])
        else
            # Hom is contravariant in the resolution: compare target to
            # source projectives, then apply the covariant module map.
            coefficients = _projective_comparison(E2.res, E1.res, t)
            target_gens, source_gens = E2.res.gens[t+1], E1.res.gens[t+1]
            middle_offsets = _block_offsets_for_gens(E1.N, target_gens)
            comparison = _hom_on_projectives(
                E1.N, target_gens, source_gens, middle_offsets, E1.offsets[t+1], coefficients[t+1])
            _map_on_summands(g, target_gens, middle_offsets, E2.offsets[t+1]) * comparison
        end
        return ChainComplexes.induced_map_on_cohomology(E1.cohom[t+1], E2.cohom[t+1], F)
    end

    # -------------------------------------------------------------------------------------
    # Functoriality: Ext via projective resolutions
    # -------------------------------------------------------------------------------------

    # The caller has identified the two modules, possibly on distinct but
    # equally indexed posets. Their comparison starts with the augmentation.
    function _projective_comparison(dom::ProjectiveResolution, cod::ProjectiveResolution, upto::Int)
        return _lift_projective_coefficients(dom, cod, 0, upto) do u, cols, positions
            dom.aug.comps[u][:, positions[cols]]
        end
    end

    """
        lift_chainmap(res_dom, res_cod, f; maxlen, check=true)

    Lift a module morphism `f` to the chosen projective resolutions through
    degree `maxlen`. Both resolutions must contain terms through this degree.

    The sparse matrix `F[k+1]` has one column per source summand and one
    row per target summand in degree `k`. Restrict it to the summands active
    at a vertex to recover the map there. With `check=true`, verify that
    the coefficient matrices commute with the differentials.

    The identity on a single resolution lifts to the identity. In general
    the initial cocycle is `f` composed with the source augmentation. Its
    lift need not be unique.
    """
    function lift_chainmap(dom::ProjectiveResolution{K}, cod::ProjectiveResolution{K},
                           f::PMorphism{K}; maxlen::Int, check::Bool=true) where {K}
        @assert f.dom === dom.M && f.cod === cod.M
        @assert 0 <= maxlen <= min(length(dom.d_mor), length(cod.d_mor))
        if _identity_lift(dom, cod, f)
            return [spdiagm(0 => ones(K, length(dom.gens[i]))) for i in 1:maxlen+1]
        end
        F = _lift_projective_coefficients(dom, cod, 0, maxlen) do u, cols, positions
            FieldLinAlg._matmul(f.comps[u], dom.aug.comps[u][:, positions[cols]])
        end
        if check
            for k in 1:maxlen
                cod.d_mat[k] * F[k+1] == F[k] * dom.d_mat[k] ||
                    error("projective lift does not commute with the differential in degree $k")
            end
        end
        return F
    end

    """
        ext_map_first(EMN::ExtSpaceProjective{K}, EMPN::ExtSpaceProjective{K}, f::PMorphism{K}; t::Int)

    Contravariant map in the first argument for the projective-resolution Ext model.

    Given a morphism `f : M -> Mp` and a fixed module `N`, this returns the induced map

        Ext^t(Mp, N) -> Ext^t(M, N)

    with respect to the bases stored in `EMPN` (source) and `EMN` (target).

    This method:
    1. Lifts `f` to a chain map between the stored projective resolutions
    `P(M) -> P(Mp)` (deterministically, using the same lifting routine as the Yoneda product).
    2. Applies `Hom(-,N)` to obtain a cochain map
    `Hom(P(Mp),N) -> Hom(P(M),N)`.
    3. Passes to cohomology in degree `t`.

    See also: `ext_map_second`.
    """
    function ext_map_first(
        EMN::ExtSpaceProjective{K},
        EMPN::ExtSpaceProjective{K},
        f::PMorphism{K};
        t::Int
    ) where {K}
        @assert EMN.N === EMPN.N
        @assert EMN.res.M === f.dom
        @assert EMPN.res.M === f.cod
        @assert t >= 0
        @assert t <= EMN.tmax
        @assert t <= EMPN.tmax

        # Lift f to a chain map between the chosen projective resolutions up to degree t.
        coeffs = lift_chainmap(EMN.res, EMPN.res, f; maxlen=t, check=false)
        coeff_t = coeffs[t+1]  # P_t(M) -> P_t(Mp)

        # The induced cochain map at degree t is precomposition:
        # Hom(P_t(Mp), N) -> Hom(P_t(M), N).
        dom_gens = EMN.res.gens[t+1]    # generators of P_t(M)
        cod_gens = EMPN.res.gens[t+1]   # generators of P_t(Mp)

        F = _hom_on_projectives(
            EMN.N,
            dom_gens,
            cod_gens,
            EMN.offsets[t+1],
            EMPN.offsets[t+1],
            coeff_t
        )

        return ChainComplexes.induced_map_on_cohomology(EMPN.cohom[t+1], EMN.cohom[t+1], F)
    end

    # Yoneda composition uses the unshifted tail convention
    # d_M F_k = F_{k-1} d_L. A closed map in the signed Hom complex
    # would instead have components (-1)^(q*k) F_k.
    function _lift_cocycle_to_chainmap_coeff(dom::ProjectiveResolution{K},
                                             cod::ProjectiveResolution{K},
                                             E::ExtSpaceProjective{K}, q::Int,
                                             alpha::AbstractVecOrMat{K}; upto::Int=0) where {K}
        size(alpha, 2) == 1 || throw(ArgumentError("expected one cocycle column"))
        0 <= q <= E.tmax || throw(ArgumentError("cocycle degree outside the Ext model"))
        offsets = E.offsets[q+1]
        length(alpha) == last(offsets) || throw(DimensionMismatch("wrong cocycle length"))
        return _lift_projective_coefficients(dom, cod, q, upto) do _, cols, _
            # Summands at the same vertex need not be consecutive.
            stack(i -> view(alpha, offsets[i]+1:offsets[i+1]), cols)
        end
    end

    # f : M -> Mp induces Ext^t(Mp,N) -> Ext^t(M,N).
    function ext_map_first(EMN::ExtSpaceInjective{K}, EMPN::ExtSpaceInjective{K}, f::PMorphism{K}; t::Int) where {K}
        @assert EMN.N === EMPN.N
        @assert EMN.M === f.dom && EMPN.M === f.cod
        @assert 0 <= t <= min(EMN.tmax, EMPN.tmax)
        i = t + 1
        gens = EMPN.res.gens[i]
        shared = EMN.res === EMPN.res
        mid = shared ? EMN.offsets[i] : _block_offsets_for_gens(EMN.M, gens)
        F = _precompose_injective(f, gens, mid, EMPN.offsets[i])
        if !shared
            # Matching generator labels do not identify the two resolutions.
            C = _lift_injective_coefficients(id_morphism(EMN.N), EMPN.res, EMN.res, t)
            F = _hom_on_injectives(EMN.M, gens, EMN.res.gens[i], mid, EMN.offsets[i], C) * F
        end
        return ChainComplexes.induced_map_on_cohomology(EMPN.cohom[i], EMN.cohom[i], F)
    end

    """
        ext_map_second(EMN, EMNp, g; t, check=true)

    Lift `g : N -> Np` through degree `t` and apply its coefficients to
    the dual stalks of M to compute `Ext^t(M,N) -> Ext^t(M,Np)`.
    """
    function ext_map_second(EMN::ExtSpaceInjective{K}, EMNp::ExtSpaceInjective{K},
                            g::PMorphism{K}; t::Int, check::Bool=true) where {K}
        @assert EMN.M === EMNp.M
        @assert g.dom === EMN.N && g.cod === EMNp.N
        @assert 0 <= t <= min(EMN.tmax, EMNp.tmax)
        i = t + 1
        C = _lift_injective_coefficients(g, EMN.res, EMNp.res, t; check)
        F = _hom_on_injectives(EMN.M, EMN.res.gens[i], EMNp.res.gens[i],
                               EMN.offsets[i], EMNp.offsets[i], C)
        return ChainComplexes.induced_map_on_cohomology(EMN.cohom[i], EMNp.cohom[i], F)
    end

    # -----------------------------------------------------------------------------
    # Internal helper: precomposition matrices on Hom spaces
    # -----------------------------------------------------------------------------

    """
        _precompose_matrix(Hdom, Hcod, f) -> Matrix{K}

    Given a morphism f: A -> B and Hom spaces

    - Hcod = Hom(B, E)
    - Hdom = Hom(A, E)

    return the matrix of the linear map
        f^* : Hom(B, E) -> Hom(A, E),   g |-> g circ f
    in the bases stored inside the HomSpace objects.
    """
    function _precompose_matrix(Hdom::HomSpace{K},
                                Hcod::HomSpace{K},
                                f::PMorphism{K}) where {K}
        ncols = dim(Hcod)
        nrows = dim(Hdom)
        if ncols == 0 || nrows == 0
            return zeros(K, nrows, ncols)
        end

        plan_entry = if _FUNCTORIALITY_USE_HOM_BASIS_SOLVE_PLAN_CACHE[]
            _hom_solve_plan_entry(Hdom)
        else
            nothing
        end
        return _with_hom_workspace(Hdom, _PrecomposeWorkspace{K}) do owned
            _precompose_matrix_owned(Hdom, Hcod, f, owned, plan_entry, ncols)
        end
    end

    function _precompose_matrix_owned(Hdom::HomSpace{K}, Hcod::HomSpace{K},
                                       f::PMorphism{K}, workspace, plan_entry, ncols::Int) where {K}
        rhs = _rhs_buffer!(workspace, K, size(Hdom.basis_matrix, 1), ncols)
        @inbounds for i in 1:nvertices(Hdom.dom.Q)
            ai = Hdom.dom.dims[i]
            bi = Hcod.dom.dims[i]
            ei = Hdom.cod.dims[i]
            if ai == 0 || bi == 0 || ei == 0
                continue
            end

            src_rng = (Hcod.offsets[i] + 1):Hcod.offsets[i + 1]
            dst_rng = (Hdom.offsets[i] + 1):Hdom.offsets[i + 1]
            src_view = reshape(@view(Hcod.basis_matrix[src_rng, :]), ei, bi * ncols)
            dst_view = reshape(@view(rhs[dst_rng, :]), ei, ai * ncols)
            fi = f.comps[i]

            for a in 1:ai
                for b in 1:bi
                    coeff = fi[b, a]
                    iszero(coeff) && continue
                    src_col = b
                    dst_col = a
                    for j in 1:ncols
                        @simd for r in 1:ei
                            dst_view[r, dst_col] += coeff * src_view[r, src_col]
                        end
                        src_col += bi
                        dst_col += ai
                    end
                end
            end
        end
        if plan_entry !== nothing
            return solve_particular(plan_entry.plan, rhs)
        end
        return FieldLinAlg.solve_fullcolumn(Hdom.basis_matrix, rhs)
    end

    """
        _postcompose_matrix(Hdom, Hcod, g)

    Return the matrix representing postcomposition with `g` on Hom spaces.

    If
    * `Hcod == Hom(M, E)` and
    * `Hdom == Hom(M, Eprime)` and
    * `g : E -> Eprime`,
    then this returns the matrix of the linear map

        g_* : Hom(M, E) -> Hom(M, Eprime),   phi |-> g circ phi.

    The basis used is the one stored in `Hcod` and `Hdom`.
    """
    function _postcompose_matrix(Hdom::HomSpace{K},
                                 Hcod::HomSpace{K},
                                 g::PMorphism{K}) where {K}
        # Sanity checks: all Hom spaces must share the same domain module.
        @assert Hdom.dom === Hcod.dom
        @assert Hcod.cod === g.dom
        @assert Hdom.cod === g.cod

        ncols = dim(Hcod)
        nrows = dim(Hdom)
        if ncols == 0 || nrows == 0
            return zeros(K, nrows, ncols)
        end

        plan_entry = if _FUNCTORIALITY_USE_HOM_BASIS_SOLVE_PLAN_CACHE[]
            _hom_solve_plan_entry(Hdom)
        else
            nothing
        end
        return _with_hom_workspace(Hdom, _PostcomposeWorkspace{K}) do owned
            _postcompose_matrix_owned(Hdom, Hcod, g, owned, plan_entry, ncols)
        end
    end

    function _postcompose_matrix_owned(Hdom::HomSpace{K}, Hcod::HomSpace{K},
                                       g::PMorphism{K}, workspace, plan_entry, ncols::Int) where {K}
        rhs = _rhs_buffer!(workspace, K, size(Hdom.basis_matrix, 1), ncols)
        M = Hdom.dom
        @inbounds for i in 1:nvertices(M.Q)
            mi = M.dims[i]
            src_dim = Hcod.cod.dims[i]
            dst_dim = Hdom.cod.dims[i]
            if mi == 0 || src_dim == 0 || dst_dim == 0
                continue
            end
            src_rng = (Hcod.offsets[i] + 1):Hcod.offsets[i + 1]
            dst_rng = (Hdom.offsets[i] + 1):Hdom.offsets[i + 1]
            src_view = reshape(@view(Hcod.basis_matrix[src_rng, :]), src_dim, mi * ncols)
            dst_view = reshape(@view(rhs[dst_rng, :]), dst_dim, mi * ncols)
            mul!(dst_view, g.comps[i], src_view)
        end

        if plan_entry !== nothing
            return solve_particular(plan_entry.plan, rhs)
        end
        return FieldLinAlg.solve_fullcolumn(Hdom.basis_matrix, rhs)
    end

    """
        ext_map_first(EMN, EMPN, f; t, backend=:projective)

    Induced map on Ext in degree t, contravariant in the first argument:
    given f: M -> Mp, returns f^*: Ext^t(Mp,N) -> Ext^t(M,N).
    Thus `EMN` is the target and `EMPN` is the source of the induced map.

    The matrix is always returned in the CANONICAL bases of EMN and EMPN.

    `backend` chooses which realization is used for computation. `:projective` is always
    available and is the default.
    A missing realization is constructed on demand. Independently constructed
    injective resolutions are compared by lifting the identity of `N`.
    """
    function ext_map_first(
        EMN::ExtSpace{K},
        EMPN::ExtSpace{K},
        f::PMorphism{K};
        t::Int,
        backend::Symbol=:projective
    ) where {K}
        @assert EMN.N === EMPN.N
        @assert EMN.canon === EMPN.canon

        if backend === :projective || backend === :auto
            Aproj = ext_map_first(projective_model(EMN), projective_model(EMPN), f; t=t)
            if EMN.canon === :projective
                return Aproj
            else
                return _comparison_P2I(EMN, t) * Aproj * _comparison_I2P(EMPN, t)
            end
        elseif backend === :injective
            Ainj = ext_map_first(injective_model(EMN), injective_model(EMPN), f; t=t)
            if EMN.canon === :injective
                return Ainj
            else
                return _comparison_I2P(EMN, t) * Ainj * _comparison_P2I(EMPN, t)
            end
        else
            error("ext_map_first(::ExtSpace): unknown backend=$(backend)")
        end
    end

    """
        ext_map_second(EMN, EMNp, g; t, backend=:projective)

    Induced map on Ext in degree t, covariant in the second argument:
    given g: N -> Np, returns g_*: Ext^t(M,N) -> Ext^t(M,Np).

    The matrix is always returned in the CANONICAL bases of EMN and EMNp.

    `backend=:projective` is fastest and always available.
    `backend=:injective` uses the symmetric injective functoriality layer.
    Both backends work on a fresh lazy `ExtSpace`; no preliminary model or
    comparison access is required.
    """
    function ext_map_second(
        EMN::ExtSpace{K},
        EMNp::ExtSpace{K},
        g::PMorphism{K};
        t::Int,
        backend::Symbol=:projective
    ) where {K}
        @assert EMN.M === EMNp.M
        @assert EMN.canon === EMNp.canon

        if backend === :projective || backend === :auto
            Aproj = ext_map_second(projective_model(EMN), projective_model(EMNp), g; t=t)
            if EMN.canon === :projective
                return Aproj
            else
                return _comparison_P2I(EMNp, t) * Aproj * _comparison_I2P(EMN, t)
            end
        elseif backend === :injective
            Ainj = ext_map_second(injective_model(EMN), injective_model(EMNp), g; t=t)
            if EMN.canon === :injective
                return Ainj
            else
                return _comparison_I2P(EMNp, t) * Ainj * _comparison_P2I(EMN, t)
            end
        else
            error("ext_map_second(::ExtSpace): unknown backend=$(backend)")
        end
    end

    # ----------------------------------------------------------------------
    # Functoriality helpers (shared by TorSpace and TorSpaceSecond)
    # ----------------------------------------------------------------------

    # A map in the unresolved tensor variable still needs a comparison when
    # the two objects use different coordinates in the fixed resolution.
    function _tensor_map_with_resolution_comparison(f::PMorphism{K},
            source::ProjectiveResolution{K}, target::ProjectiveResolution{K},
            source_offsets, target_offsets, s::Int;
            cache::Union{Nothing,AbstractHomSystemCache}=nothing) where {K}
        @assert source.M === target.M
        source_gens, target_gens = source.gens[s+1], target.gens[s+1]
        if _same_projective_resolution_model(source, target)
            return _map_on_summands(f, source_gens, source_offsets, target_offsets)
        end
        coefficients = _projective_comparison(source, target, s)
        middle_offsets = _block_offsets_for_gens(f.cod, source_gens)
        variable_map = _map_on_summands(f, source_gens, source_offsets, middle_offsets)
        comparison = _tensor_on_projectives(
            f.cod, source_gens, target_gens, middle_offsets, target_offsets, coefficients[s+1]; cache=cache)
        return comparison * variable_map
    end

    """
        tor_map_first(T1, T2, f; s)

    For `TorSpaceSecond` objects, the first-variable map is block diagonal when
    the chosen resolutions agree. Otherwise an identity lift compares them.

    Here `f : Rop -> Rop'` is a P^op-module map (right module map).
    The output is the induced linear map:
        Tor_s(Rop, L) -> Tor_s(Rop', L)
    in the chosen homology bases.
    """
    function tor_map_first(T1::TorSpaceSecond{K}, T2::TorSpaceSecond{K}, f::PMorphism{K};
        s::Union{Nothing,Int}=nothing,
        n::Union{Nothing,Int}=nothing
    ) where {K}
        s === nothing && (s = n)
        s === nothing && error("tor_map_first: provide s or n")
        @assert f.dom === T1.Rop && f.cod === T2.Rop
        @assert 0 <= s < min(length(T1.homol), length(T2.homol))
        F = _tensor_map_with_resolution_comparison(f, T1.resL, T2.resL,
            T1.offsets[s+1], T2.offsets[s+1], s)
        return ChainComplexes.induced_map_on_homology(T1.homol[s + 1], T2.homol[s + 1], F)
    end

    tor_map_first(f::PMorphism{K}, T1::TorSpaceSecond{K}, T2::TorSpaceSecond{K};
        s::Union{Nothing,Int}=nothing,
        n::Union{Nothing,Int}=nothing
    ) where {K} = tor_map_first(T1, T2, f; s=s, n=n)

    """
        tor_map_second(T1, T2, g; s)

    For `TorSpaceSecond` objects, functoriality in the second argument requires lifting the module map
    to a chain map between projective resolutions, and then tensoring with the fixed right module.

    Here `g : L -> L'` is a P-module map.
    The output is the induced linear map:
        Tor_s(Rop, L) -> Tor_s(Rop, L')
    in the chosen homology bases.
    """
    function tor_map_second(T1::TorSpaceSecond{K}, T2::TorSpaceSecond{K}, g::PMorphism{K};
        s::Union{Nothing,Int}=nothing,
        n::Union{Nothing,Int}=nothing,
        cache::Union{Nothing,AbstractHomSystemCache}=nothing,
    ) where {K}
        s === nothing && (s = n)
        s === nothing && error("tor_map_second: provide s or n")
        @assert poset_equal(T1.Rop.Q, T2.Rop.Q)
        @assert poset_equal(g.dom.Q, T1.resL.M.Q)
        @assert poset_equal(g.cod.Q, T2.resL.M.Q)

        # Lift g to a chain map between the chosen projective resolutions.
        coeffs = lift_chainmap(T1.resL, T2.resL, g; maxlen=s, check=false)
        coeff = coeffs[s + 1]  # rows=cod gens, cols=dom gens

        dom_bases = T1.resL.gens[s + 1]
        cod_bases = T2.resL.gens[s + 1]
        F = _tensor_on_projectives(
            T1.Rop, dom_bases, cod_bases, T1.offsets[s + 1], T2.offsets[s + 1], coeff; cache=cache
        )
        return ChainComplexes.induced_map_on_homology(T1.homol[s + 1], T2.homol[s + 1], F)
    end

    tor_map_second(g::PMorphism{K}, T1::TorSpaceSecond{K}, T2::TorSpaceSecond{K};
        s::Union{Nothing,Int}=nothing,
        n::Union{Nothing,Int}=nothing,
        cache::Union{Nothing,AbstractHomSystemCache}=nothing
    ) where {K} = tor_map_second(T1, T2, g; s=s, n=n, cache=cache)

    # ============================================================
    # Functoriality for TorSpace (resolve FIRST variable)
    # ============================================================

    """
        tor_map_second(T1::TorSpace{K}, T2::TorSpace{K}, g::PMorphism{K}; s::Int) -> Matrix{K}

    Induced map on Tor_s in the second variable, when Tor was computed by resolving
    the first variable (i.e. using `model=:first`).

    Mathematically: if g : L -> L' is a morphism of P-modules, then there is an induced map
    Tor_s(Rop, L) -> Tor_s(Rop, L').

    Implementation notes:
    - The chain-level map applies g_u on each resolution summand.
    - Independently chosen projective resolutions of Rop are compared by
      lifting its identity; equal generator labels alone do not identify them.
    """
    function tor_map_second(T1::TorSpace{K}, T2::TorSpace{K}, g::PMorphism{K};
        s::Union{Nothing,Int}=nothing,
        n::Union{Nothing,Int}=nothing,
        cache::Union{Nothing,AbstractHomSystemCache}=nothing,
    ) where {K}
        s === nothing && (s = n)
        s === nothing && error("tor_map_second: provide s or n")
        @assert g.dom === T1.L && g.cod === T2.L
        @assert 0 <= s < min(length(T1.homol), length(T2.homol))
        F = _tensor_map_with_resolution_comparison(g, T1.resRop, T2.resRop,
            T1.offsets[s+1], T2.offsets[s+1], s; cache=cache)
        return ChainComplexes.induced_map_on_homology(T1.homol[s+1], T2.homol[s+1], F)
    end

    tor_map_second(g::PMorphism{K}, T1::TorSpace{K}, T2::TorSpace{K};
        s::Union{Nothing,Int}=nothing,
        n::Union{Nothing,Int}=nothing,
        cache::Union{Nothing,AbstractHomSystemCache}=nothing
    ) where {K} = tor_map_second(T1, T2, g; s=s, n=n, cache=cache)

    """
        tor_map_first(T1::TorSpace{K}, T2::TorSpace{K}, f::PMorphism{K}; s::Int) -> Matrix{K}

    Induced map on Tor_s in the first variable, when Tor was computed by resolving
    the first variable (i.e. using `model=:first`).

    Mathematically: if f : Rop -> Rop' is a morphism of P^op-modules, then there is an induced map
    Tor_s(Rop, L) -> Tor_s(Rop', L).

    Implementation strategy:
    - Lift f to a chain map between projective resolutions (coefficient matrices)
    - Tensor that chain map with L (using the same helper as the Tor boundary construction)
    - Pass to induced map on homology.
    """
    function tor_map_first(T1::TorSpace{K}, T2::TorSpace{K}, f::PMorphism{K};
        s::Union{Nothing,Int}=nothing,
        n::Union{Nothing,Int}=nothing,
        cache::Union{Nothing,AbstractHomSystemCache}=nothing,
    ) where {K}
        s === nothing && (s = n)
        s === nothing && error("tor_map_first: provide s or n")
        # Lift f to a chain map between the two resolutions (must be compatible).
        coeffs = lift_chainmap(T1.resRop, T2.resRop, f; maxlen=s, check=false)
        coeff = coeffs[s+1]

        dom_bases = T1.resRop.gens[s + 1]
        cod_bases = T2.resRop.gens[s + 1]

        F = _tensor_on_projectives(
            T1.L, dom_bases, cod_bases, T1.offsets[s + 1], T2.offsets[s + 1], coeff; cache=cache
        )

        return ChainComplexes.induced_map_on_homology(T1.homol[s+1], T2.homol[s+1], F)
    end

    tor_map_first(f::PMorphism{K}, T1::TorSpace{K}, T2::TorSpace{K};
        s::Union{Nothing,Int}=nothing,
        n::Union{Nothing,Int}=nothing,
        cache::Union{Nothing,AbstractHomSystemCache}=nothing
    ) where {K} = tor_map_first(T1, T2, f; s=s, n=n, cache=cache)

    # After applying the functor, write the short exact sequence of complexes
    # as X -> Y -> Z. Lift all representatives in Z at once, differentiate in
    # Y, then take the preimages in X modulo boundaries.
    function _connecting_map(source, target, projection::AbstractMatrix{K},
                             differential, inclusion) where {K}
        source.dimH == 0 && return zeros(K, target.dimH, 0)
        lifts = solve_particular(projection, ChainComplexes.basis(source))
        cycles = solve_particular(inclusion, differential * lifts)
        return ChainComplexes.coordinates(target, cycles)
    end

    function _check_sequence_modules(A, B, C, i, p)
        i.dom === A && i.cod === B && p.dom === B && p.cod === C ||
            throw(ArgumentError("Expected the maps A -> B -> C of the supplied short exact sequence."))
    end

    # k is the storage index of degree k-1. For an injective resolution
    # _complex_block precomposes, reversing the arrow on the input modules.
    _sequence_block(res, X, Y, f, k) =
        _complex_block(res, f, res.gens[k], X.offsets[k], Y.offsets[k])

    function _connecting_ext(X, Y, Z, inclusion, projection, t)
        X.res === Y.res === Z.res ||
            throw(ArgumentError("The three Ext spaces must share one resolution."))
        t in degree_range(Z) ||
            throw(ArgumentError("The connecting map needs source Ext in degree $t."))
        t < length(Y.complex.d) ||
            throw(ArgumentError("The middle complex needs the differential out of degree $t."))
        t < X.tmax ||
            throw(ArgumentError("The connecting map needs target Ext one degree above $t."))
        k = t + 1
        q = _sequence_block(Y.res, Y, Z, projection, k)
        j = _sequence_block(Y.res, X, Y, inclusion, k+1)
        return _connecting_map(Z.cohom[k], X.cohom[k+1], q, Y.complex.d[k], j)
    end

    """
        connecting_hom(EA, EB, EC, i, p; t)

    For a short exact sequence `A -> B -> C` in the second argument, compute
    `Ext^t(M,C) -> Ext^(t+1)(M,A)` in the stored bases. Use a shared projective
    resolution of `M`. Compute `EC` and `EB` through degree `t` and `EA` through
    degree `t+1`. The middle complex retains the differential out of degree `t`.
    """
    function connecting_hom(EA::ExtSpaceProjective{K}, EB::ExtSpaceProjective{K}, EC::ExtSpaceProjective{K},
                            i::PMorphism{K}, p::PMorphism{K}; t::Int) where {K}
        _check_sequence_modules(EA.N, EB.N, EC.N, i, p)
        return _connecting_ext(EA, EB, EC, i, p, t)
    end

    """
        connecting_hom_first(EA, EB, EC, i, p; t)
        connecting_hom_first(EA, EB, EC, ses; t)

    For a short exact sequence `A -> B -> C` in the first argument, compute
    `Ext^t(A,N) -> Ext^(t+1)(C,N)` in the stored bases. Use a shared injective
    resolution of `N`. Compute `EA` and `EB` through degree `t` and `EC` through
    degree `t+1`. Precomposition gives the sequence of complexes in reverse order.
    """
    function connecting_hom_first(EA::ExtSpaceInjective{K}, EB::ExtSpaceInjective{K},
                                  EC::ExtSpaceInjective{K}, i::PMorphism{K},
                                  p::PMorphism{K}; t::Int) where {K}
        _check_sequence_modules(EA.M, EB.M, EC.M, i, p)
        return _connecting_ext(EC, EB, EA, p, i, t)
    end

    function connecting_hom_first(EA::ExtSpaceInjective{K}, EB::ExtSpaceInjective{K},
                                  EC::ExtSpaceInjective{K}, ses::ShortExactSequence{K}; t::Int) where {K}
        return connecting_hom_first(EA, EB, EC, ses.i, ses.p; t=t)
    end

    # A connecting map uses the projection in its own degree and the
    # inclusion in the target degree. Visit Ext downwards and Tor upwards
    # so that one adjacent inclusion suffices and each block is built once.
    function _long_exact_maps(res, X, Y, Z, inclusion::PMorphism{K}, projection, maxdeg) where {K}
        n = maxdeg + 1
        iH = Vector{Matrix{K}}(undef, n)
        pH, delta = similar(iH), similar(iH)
        if Y isa _ExtModel
            HX, HY, HZ = X.cohom, Y.cohom, Z.cohom
            induced = ChainComplexes.induced_map_on_cohomology
            maps, shift, order = Y.complex.d, 1, n:-1:1
            adjacent = _sequence_block(res, X, Y, inclusion, n+1)
        else
            HX, HY, HZ = X.homol, Y.homol, Z.homol
            induced = ChainComplexes.induced_map_on_homology
            maps, shift, order = Y.bd, -1, 1:n
            adjacent = nothing
        end
        for k in order
            j = _sequence_block(res, X, Y, inclusion, k)
            q = _sequence_block(res, Y, Z, projection, k)
            iH[k] = induced(HX[k], HY[k], j)
            pH[k] = induced(HY[k], HZ[k], q)
            target = k + shift
            # Both chain and cochain differentials are indexed by the lower
            # of their two slots. Tor in degree zero maps to the zero space.
            delta[k] = target == 0 ? zeros(K, 0, HZ[k].dimH) :
                _connecting_map(HZ[k], HX[target], q, maps[min(k, target)], adjacent)
            adjacent = j
        end
        return iH, pH, delta
    end

    """
        ExtLongExactSequenceSecond(M, A, B, C, i, p, df::DerivedFunctorOptions)
        ExtLongExactSequenceSecond(M, ses, df::DerivedFunctorOptions)

    For a short exact sequence `A -> B -> C`, use one projective resolution
    of `M` to compute the maps in degrees `0:df.maxdeg` with model `:projective`
    or `:auto`. The entry `delta[t+1]` maps `Ext^t(M,C)` to `Ext^(t+1)(M,A)`.
    """
    struct ExtLongExactSequenceSecond{K}
        tmin::Int
        tmax::Int
        EA::ExtSpaceProjective{K}
        EB::ExtSpaceProjective{K}
        EC::ExtSpaceProjective{K}
        iH::Vector{Matrix{K}}      # Ext^t(M,A) -> Ext^t(M,B), index t+1
        pH::Vector{Matrix{K}}      # Ext^t(M,B) -> Ext^t(M,C), index t+1
        delta::Vector{Matrix{K}}  # Ext^t(M,C) -> Ext^{t+1}(M,A), index t+1
    end

    function ExtLongExactSequenceSecond(M::PModule{K}, A::PModule{K}, B::PModule{K}, C::PModule{K},
                                        i::PMorphism{K}, p::PMorphism{K}, df::DerivedFunctorOptions) where {K}
        _validate_native_derived_options(df, "ExtLongExactSequenceSecond", :projective)
        _check_sequence_modules(A, B, C, i, p)
        # The last target needs its own outgoing differential.
        target = _required_resolution_length(df.maxdeg)
        res = projective_resolution(M, ResolutionOptions(maxlen=_required_resolution_length(target)))
        EA, EB, EC = map(U -> Ext(res, U; maxdeg=target), (A, B, C))
        maps = _long_exact_maps(res, EA, EB, EC, i, p, df.maxdeg)
        return ExtLongExactSequenceSecond{K}(0, df.maxdeg, EA, EB, EC, maps...)
    end

    function ExtLongExactSequenceSecond(M::PModule{K}, ses::ShortExactSequence{K}, df::DerivedFunctorOptions) where {K}
        return ExtLongExactSequenceSecond(M, ses.A, ses.B, ses.C, ses.i, ses.p, df)
    end

    """
        ExtLongExactSequenceFirst(A, B, C, N, i, p, df::DerivedFunctorOptions)
        ExtLongExactSequenceFirst(ses, N, df::DerivedFunctorOptions)

    For a short exact sequence `A -> B -> C`, use one injective resolution of
    `N` to compute the maps in degrees `0:df.maxdeg` with model `:injective` or
    `:auto`. The entry `delta[t+1]` maps `Ext^t(A,N)` to `Ext^(t+1)(C,N)`.
    """
    struct ExtLongExactSequenceFirst{K}
        tmin::Int
        tmax::Int
        EA::ExtSpaceInjective{K}  # Ext^*(A, N)
        EB::ExtSpaceInjective{K}  # Ext^*(B, N)
        EC::ExtSpaceInjective{K}  # Ext^*(C, N)

        # Maps on Ext in degree t are stored at index t+1.
        # pH[t+1] : Ext^t(C,N) -> Ext^t(B,N)
        # iH[t+1] : Ext^t(B,N) -> Ext^t(A,N)
        # delta[t+1] : Ext^t(A,N) -> Ext^(t+1)(C,N)
        pH::Vector{Matrix{K}}
        iH::Vector{Matrix{K}}
        delta::Vector{Matrix{K}}
    end

    function ExtLongExactSequenceFirst(A::PModule{K}, B::PModule{K}, C::PModule{K}, N::PModule{K},
                                       i::PMorphism{K}, p::PMorphism{K}, df::DerivedFunctorOptions) where {K}
        _validate_native_derived_options(df, "ExtLongExactSequenceFirst", :injective)
        _check_sequence_modules(A, B, C, i, p)
        target = _required_resolution_length(df.maxdeg)
        res = injective_resolution(N, ResolutionOptions(maxlen=_required_resolution_length(target)))
        EA, EB, EC = map(U -> ExtInjective(U, res; maxdeg=target), (A, B, C))
        # Hom(-, I) reverses the sequence, so the maps are pH, iH, delta.
        maps = _long_exact_maps(res, EC, EB, EA, p, i, df.maxdeg)
        return ExtLongExactSequenceFirst{K}(0, df.maxdeg, EA, EB, EC, maps...)
    end

    function ExtLongExactSequenceFirst(ses::ShortExactSequence{K}, N::PModule{K}, df::DerivedFunctorOptions) where {K}
        return ExtLongExactSequenceFirst(ses.A, ses.B, ses.C, N, ses.i, ses.p, df)
    end

    function _tor_sequence(T, model, fixed, i, p, df)
        _validate_native_derived_options(df, string(nameof(T)), model)
        A, B, C = i.dom, i.cod, p.cod
        _check_sequence_modules(A, B, C, i, p)
        poset_equal(B.Q, A.Q) && poset_equal(B.Q, C.Q) ||
            throw(ArgumentError("The short exact sequence must use a common poset."))

        res = projective_resolution(fixed, ResolutionOptions(maxlen=_required_resolution_length(df.maxdeg)))
        opts = DerivedFunctorOptions(maxdeg=df.maxdeg, model=model)
        TA, TB, TC = map((A, B, C)) do U
            model === :first ? Tor(fixed, U, opts; res) : Tor(U, fixed, opts; res)
        end
        maps = _long_exact_maps(res, TA, TB, TC, i, p, df.maxdeg)
        return T(fixed, A, B, C, i, p, TA, TB, TC, maps..., df.maxdeg)
    end

    """
        TorLongExactSequenceSecond(Rop, i, p, df::DerivedFunctorOptions)
        TorLongExactSequenceSecond(Rop, ses, df::DerivedFunctorOptions)

    For a short exact sequence `A -> B -> C`, resolve `Rop` once (model `:first`
    or `:auto`). For `s in 0:df.maxdeg`, `delta[s+1]` maps `Tor_s(Rop,C)` to
    `Tor_(s-1)(Rop,A)`. In degree zero the target is the zero space.
    """
    struct TorLongExactSequenceSecond{K}
        Rop::PModule{K}
        A::PModule{K}
        B::PModule{K}
        C::PModule{K}
        i::PMorphism{K}
        p::PMorphism{K}

        # Tor spaces (resolve the first variable).
        TorA::TorSpace{K}
        TorB::TorSpace{K}
        TorC::TorSpace{K}

        iH::Vector{Matrix{K}}
        pH::Vector{Matrix{K}}
        delta::Vector{Matrix{K}}

        maxdeg::Int
    end

    function TorLongExactSequenceSecond(Rop::PModule{K}, i::PMorphism{K}, p::PMorphism{K},
                                        df::DerivedFunctorOptions) where {K}
        return _tor_sequence(TorLongExactSequenceSecond{K}, :first, Rop, i, p, df)
    end

    function TorLongExactSequenceSecond(Rop::PModule{K}, ses::ShortExactSequence{K}, df::DerivedFunctorOptions) where {K}
        return TorLongExactSequenceSecond(Rop, ses.i, ses.p, df)
    end

    """
        TorLongExactSequenceFirst(L, i, p, df::DerivedFunctorOptions)
        TorLongExactSequenceFirst(L, ses, df::DerivedFunctorOptions)

    For a short exact sequence `A -> B -> C` on the opposite poset, resolve `L`
    once (model `:second` or `:auto`). For `s in 0:df.maxdeg`, `delta[s+1]` maps
    `Tor_s(C,L)` to `Tor_(s-1)(A,L)`. In degree zero the target is the zero space.
    """
    struct TorLongExactSequenceFirst{K}
        L::PModule{K}
        A::PModule{K}
        B::PModule{K}
        C::PModule{K}
        i::PMorphism{K}
        p::PMorphism{K}

        # Tor spaces (resolve the second variable).
        TorA::TorSpaceSecond{K}
        TorB::TorSpaceSecond{K}
        TorC::TorSpaceSecond{K}

        iH::Vector{Matrix{K}}
        pH::Vector{Matrix{K}}
        delta::Vector{Matrix{K}}

        maxdeg::Int
    end

    function TorLongExactSequenceFirst(L::PModule{K}, i::PMorphism{K}, p::PMorphism{K},
                                       df::DerivedFunctorOptions) where {K}
        return _tor_sequence(TorLongExactSequenceFirst{K}, :second, L, i, p, df)
    end

    function TorLongExactSequenceFirst(L::PModule{K}, ses::ShortExactSequence{K}, df::DerivedFunctorOptions) where {K}
        return TorLongExactSequenceFirst(L, ses.i, ses.p, df)
    end

    const _ExtSequence = Union{ExtLongExactSequenceFirst,ExtLongExactSequenceSecond}
    const _TorSequence = Union{TorLongExactSequenceFirst,TorLongExactSequenceSecond}
    const _DerivedSequence = Union{_ExtSequence,_TorSequence}

    degree_range(les::_ExtSequence) = les.tmin:les.tmax
    degree_range(les::_TorSequence) = 0:les.maxdeg

    @inline function sequence_dimensions(les::ExtLongExactSequenceSecond, degree::Int)
        return (
            A=dim(les.EA, degree),
            B=dim(les.EB, degree),
            C=dim(les.EC, degree),
            Ashift=dim(les.EA, degree + 1),
        )
    end

    @inline function sequence_dimensions(les::ExtLongExactSequenceFirst, degree::Int)
        return (
            C=dim(les.EC, degree),
            B=dim(les.EB, degree),
            A=dim(les.EA, degree),
            Cshift=dim(les.EC, degree + 1),
        )
    end

    @inline function sequence_dimensions(les::_TorSequence, degree::Int)
        return (
            A=dim(les.TorA, degree),
            B=dim(les.TorB, degree),
            C=dim(les.TorC, degree),
            Aprev=degree == 0 ? 0 : dim(les.TorA, degree - 1),
        )
    end

    function sequence_maps(les::_DerivedSequence, degree::Int)
        degrees = degree_range(les)
        degree in degrees || error("sequence access: degree $degree is outside $degrees.")
        k = degree - first(degrees) + 1
        if les isa ExtLongExactSequenceFirst
            return (p=les.pH[k], i=les.iH[k], delta=les.delta[k])
        end
        return (i=les.iH[k], p=les.pH[k], delta=les.delta[k])
    end

    sequence_entry(les::_DerivedSequence, degree::Int) =
        (; degree, sequence_dimensions(les, degree)..., sequence_maps(les, degree)...)
    sequence_dimensions(les::_DerivedSequence; degree::Int) = sequence_dimensions(les, degree)
    sequence_maps(les::_DerivedSequence; degree::Int) = sequence_maps(les, degree)
    sequence_entry(les::_DerivedSequence; degree::Int) = sequence_entry(les, degree)

    _les_field(les::_ExtSequence) = les.EA.M.field
    _les_field(les::_TorSequence) = les.A.field

    @inline function _les_summary(kind::Symbol, les)
        dr = degree_range(les)
        firstdeg = first(dr)
        lastdeg = last(dr)
        return (
            kind=kind,
            field=_les_field(les),
            provenance=provenance(les),
            degree_range=dr,
            first_entry=sequence_entry(les, firstdeg),
            last_entry=sequence_entry(les, lastdeg),
        )
    end

    """
        derived_les_summary(seq) -> NamedTuple

    Report the field, provenance, degree range and endpoint entries of a
    derived long exact sequence using the maps stored in `seq`.
    """
    @inline derived_les_summary(les::ExtLongExactSequenceSecond) = _les_summary(:ext_long_exact_sequence_second, les)
    @inline derived_les_summary(les::ExtLongExactSequenceFirst) = _les_summary(:ext_long_exact_sequence_first, les)
    @inline derived_les_summary(les::TorLongExactSequenceSecond) = _les_summary(:tor_long_exact_sequence_second, les)
    @inline derived_les_summary(les::TorLongExactSequenceFirst) = _les_summary(:tor_long_exact_sequence_first, les)

    function Base.show(io::IO, les::_DerivedSequence)
        print(io, nameof(typeof(les)), "(degrees=", repr(degree_range(les)), ")")
    end

    function Base.show(io::IO, ::MIME"text/plain", les::_DerivedSequence)
        d = derived_les_summary(les)
        print(io, nameof(typeof(les)),
              "\n  field: ", d.field,
              "\n  degree_range: ", repr(d.degree_range),
              "\n  first_entry: ", repr(d.first_entry),
              "\n  last_entry: ", repr(d.last_entry))
    end

import ...CoreModules: _register_runtime_cache!
_register_runtime_cache!(:hom_solve_workspaces, _HOM_SOLVE_WORKSPACE_CACHE; retention=:until_reset, cache_lock=_HOM_SOLVE_WORKSPACE_LOCK)
_register_runtime_cache!(:hom_basis_solve_plans, _HOM_BASIS_SOLVE_PLAN_CACHE; retention=:until_reset, cache_lock=_HOM_BASIS_SOLVE_PLAN_LOCK)

end
