# ext_tor_spaces.jl -- typed Hom/Ext/Tor spaces and constructors

"""
ExtTorSpaces: typed containers for Hom/Ext/Tor spaces and their constructors.

This submodule should define (move here incrementally):
- HomSpace, ExtSpaceProjective, ExtSpaceInjective, TorSpace, etc
- constructors like Hom, Ext, ExtInjective, Tor
- graded-space methods that expose dims/bases/representatives
"""
module ExtTorSpaces
    import ..DerivedFunctors: provenance, _validate_native_derived_options, _cache_lookup, _cache_store_or_get!
    using LinearAlgebra: rank, I, mul!
    using SparseArrays

    using ...CoreModules: _CoefficientObject, _coefficient_property, QQ, ResolutionCache, ResolutionKey3, ResolutionKey4,
                          ExtProjectivePayload, ExtInjectivePayload, ExtUnifiedPayload,
                          TorFirstPayload, TorSecondPayload,
                          _resolution_key3, _resolution_key4
    using ...Options: ResolutionOptions, DerivedFunctorOptions
    import ...CoreModules: _append_scaled_triplets!, _foreach_workchunk
    import ...FieldLinAlg
    import ...FieldLinAlg: _SparseRREF, SparseRow,
              _SparseRowAccumulator, _reset_sparse_row_accumulator!,
              _push_sparse_row_entry!, _materialize_sparse_row!,
              _nullspace_from_pivots

    using ...IndicatorTypes: UpsetPresentation, DownsetCopresentation
    using ...Modules: PModule, PMorphism, check_morphism, MapLeqQueryBatch, _prepare_map_leq_batch_owned,
                       _append_map_leq_many_scaled_triplets!, _accum_map_leq_many_scaled_sourcevec!
    using ...FiniteFringe: AbstractPoset, FringeModule, fiber_dimension, Upset, Downset,
                           poset_equal, poset_equal_opposite, nvertices
    using ...AbelianCategories: kernel_with_inclusion
    using ...IndicatorResolutions: pmodule_from_fringe, indicator_resolutions,
        minimal_upset_presentation_one_step, minimal_downset_copresentation_one_step,
        upset_resolution, downset_resolution, projective_cover,
        verify_upset_resolution, verify_downset_resolution

    using ...ChainComplexes

    import ..Utils: compose
    import ..HomExtEngine: ext_dims_via_resolutions
    import ..Resolutions: ProjectiveResolution, InjectiveResolution, _PackedActiveIndexPlan,
        _packed_active_upset_plan, _active_indices,
        _downset_plan, _coeff_matrix_downsets, _check_projective_coordinates,
        projective_resolution, injective_resolution
    import ..DerivedFunctors: source_module, target_module, nonzero_degrees, degree_dimensions,
                              total_dimension, hom_summary, ext_summary, tor_summary,
                              underlying_ext_space, underlying_tor_space, cached_product_degrees

    # Graded-space interface shared across derived objects.
    # Importing these names ensures that methods defined here extend the single shared function
    # objects (DerivedFunctors.GradedSpaces.*) rather than creating unrelated functions.
    import ..GradedSpaces: degree_range, dim, basis, representative, coordinates, cycles, boundaries

    @inline function _cache_ext_projective_get(cache::ResolutionCache, key::ResolutionKey3, ::Type{R}) where {R}
        if Threads.maxthreadid() == 1
            cached = get(cache.ext_projective, key, nothing)
            return cached === nothing ? nothing : (cached.value::R)
        end
        Base.lock(cache.lock)
        try
            cached = get(cache.ext_projective, key, nothing)
            return cached === nothing ? nothing : (cached.value::R)
        finally
            Base.unlock(cache.lock)
        end
    end

    @inline function _cache_ext_projective_store!(cache::ResolutionCache, key::ResolutionKey3, value::R) where {R}
        if Threads.maxthreadid() == 1
            cached = get(cache.ext_projective, key, nothing)
            cached === nothing || return (cached.value::R)
            cache.ext_projective[key] = ExtProjectivePayload(value)
            return value
        end
        Base.lock(cache.lock)
        try
            cached = get(cache.ext_projective, key, nothing)
            cached === nothing || return (cached.value::R)
            cache.ext_projective[key] = ExtProjectivePayload(value)
            return value
        finally
            Base.unlock(cache.lock)
        end
    end

    @inline function _cache_ext_injective_get(cache::ResolutionCache, key::ResolutionKey3, ::Type{R}) where {R}
        if Threads.maxthreadid() == 1
            cached = get(cache.ext_injective, key, nothing)
            return cached === nothing ? nothing : (cached.value::R)
        end
        Base.lock(cache.lock)
        try
            cached = get(cache.ext_injective, key, nothing)
            return cached === nothing ? nothing : (cached.value::R)
        finally
            Base.unlock(cache.lock)
        end
    end

    @inline function _cache_ext_injective_store!(cache::ResolutionCache, key::ResolutionKey3, value::R) where {R}
        if Threads.maxthreadid() == 1
            cached = get(cache.ext_injective, key, nothing)
            cached === nothing || return (cached.value::R)
            cache.ext_injective[key] = ExtInjectivePayload(value)
            return value
        end
        Base.lock(cache.lock)
        try
            cached = get(cache.ext_injective, key, nothing)
            cached === nothing || return (cached.value::R)
            cache.ext_injective[key] = ExtInjectivePayload(value)
            return value
        finally
            Base.unlock(cache.lock)
        end
    end

    @inline function _cache_ext_unified_get(cache::ResolutionCache, key::ResolutionKey4, ::Type{R}) where {R}
        if Threads.maxthreadid() == 1
            cached = get(cache.ext_unified, key, nothing)
            return cached === nothing ? nothing : (cached.value::R)
        end
        Base.lock(cache.lock)
        try
            cached = get(cache.ext_unified, key, nothing)
            return cached === nothing ? nothing : (cached.value::R)
        finally
            Base.unlock(cache.lock)
        end
    end

    @inline function _cache_ext_unified_store!(cache::ResolutionCache, key::ResolutionKey4, value::R) where {R}
        if Threads.maxthreadid() == 1
            cached = get(cache.ext_unified, key, nothing)
            cached === nothing || return (cached.value::R)
            cache.ext_unified[key] = ExtUnifiedPayload(value)
            return value
        end
        Base.lock(cache.lock)
        try
            cached = get(cache.ext_unified, key, nothing)
            cached === nothing || return (cached.value::R)
            cache.ext_unified[key] = ExtUnifiedPayload(value)
            return value
        finally
            Base.unlock(cache.lock)
        end
    end

    @inline function _cache_tor_first_get(cache::ResolutionCache, key::ResolutionKey3, ::Type{R}) where {R}
        if Threads.maxthreadid() == 1
            cached = get(cache.tor_first, key, nothing)
            return cached === nothing ? nothing : (cached.value::R)
        end
        Base.lock(cache.lock)
        try
            cached = get(cache.tor_first, key, nothing)
            return cached === nothing ? nothing : (cached.value::R)
        finally
            Base.unlock(cache.lock)
        end
    end

    @inline function _cache_tor_first_store!(cache::ResolutionCache, key::ResolutionKey3, value::R) where {R}
        if Threads.maxthreadid() == 1
            cached = get(cache.tor_first, key, nothing)
            cached === nothing || return (cached.value::R)
            cache.tor_first[key] = TorFirstPayload(value)
            return value
        end
        Base.lock(cache.lock)
        try
            cached = get(cache.tor_first, key, nothing)
            cached === nothing || return (cached.value::R)
            cache.tor_first[key] = TorFirstPayload(value)
            return value
        finally
            Base.unlock(cache.lock)
        end
    end

    @inline function _cache_tor_second_get(cache::ResolutionCache, key::ResolutionKey3, ::Type{R}) where {R}
        if Threads.maxthreadid() == 1
            cached = get(cache.tor_second, key, nothing)
            return cached === nothing ? nothing : (cached.value::R)
        end
        Base.lock(cache.lock)
        try
            cached = get(cache.tor_second, key, nothing)
            return cached === nothing ? nothing : (cached.value::R)
        finally
            Base.unlock(cache.lock)
        end
    end

    @inline function _cache_tor_second_store!(cache::ResolutionCache, key::ResolutionKey3, value::R) where {R}
        if Threads.maxthreadid() == 1
            cached = get(cache.tor_second, key, nothing)
            cached === nothing || return (cached.value::R)
            cache.tor_second[key] = TorSecondPayload(value)
            return value
        end
        Base.lock(cache.lock)
        try
            cached = get(cache.tor_second, key, nothing)
            cached === nothing || return (cached.value::R)
            cache.tor_second[key] = TorSecondPayload(value)
            return value
        finally
            Base.unlock(cache.lock)
        end
    end

    @inline _canon_tag(canon::Symbol) =
        canon === :projective ? UInt8(0x01) :
        canon === :injective ? UInt8(0x02) :
        error("_canon_tag: unsupported canon $(canon)")

    @inline _ext_unified_key(M, N, maxdeg::Int, canon::Symbol, check::Bool) =
        _resolution_key4(M, N, maxdeg, Int(_canon_tag(canon) | (check ? 0x10 : 0x00)))


    include("hom_generators.jl")

    struct _HomBasis{K,H} <: AbstractVector{PMorphism{K}}
        space::H
        entries::Dict{Int,PMorphism{K}}
    end

    """
        HomSpace{K}

    The space of natural transformations between two modules. Its free
    coordinates determine the dimension and the order of the basis.
    Use `basis(H)[j]` for one morphism and `basis_matrix(H)` for the
    complete matrix of vectorized vertex maps.
    """
    mutable struct HomSpace{K} <: _CoefficientObject{K}
        dom::PModule{K}
        cod::PModule{K}
        offsets::Vector{Int}
        algorithm::Symbol
        variables::Int
        system::Union{Nothing,_SparseRREF{K},FieldLinAlg._SparseQQEchelon}
        lift::Union{Nothing,Vector{SparseMatrixCSC{K,Int}},_HomGeneratorPlan{K}}
        free::Vector{Int} # positions in the system of equations
        rows::Vector{Int} # corresponding entries of the vertex maps
        basis::Union{Nothing,_HomBasis{K}}
        basis_matrix::Union{Nothing,Matrix{K}}
        change::Union{Nothing,FieldLinAlg.ParticularSolvePlan{K}}
        lock::ReentrantLock
    end

    function Base.getproperty(H::HomSpace{K}, s::Symbol) where {K}
        s === :basis && return basis(H)
        s === :basis_matrix && return basis_matrix(H)
        return _coefficient_property(H, s, K)
    end

    function _hom_offsets(M::PModule{K}, N::PModule{K}) where {K}
        Q = M.Q
        @assert N.Q === Q
        nq = nvertices(Q)
        offs = zeros(Int, nq + 1)
        for i in 1:nq
            offs[i+1] = offs[i] + N.dims[i] * M.dims[i]
        end
        return offs
    end

    function _vector_to_morphism(dom::PModule{K}, cod::PModule{K}, offs::Vector{Int}, x::AbstractVector{K}) where {K}
        Q = dom.Q
        nq = nvertices(Q)
        comps = Vector{Matrix{K}}(undef, nq)
        for i in 1:nq
            di = cod.dims[i]
            ei = dom.dims[i]
            if di == 0 || ei == 0
                comps[i] = zeros(K, di, ei)
                continue
            end
            s = offs[i] + 1
            t = offs[i+1]
            comps[i] = reshape(x[s:t], di, ei)
        end
        return PMorphism(dom, cod, comps)
    end

    """
        Hom(M::PModule{K}, N::PModule{K}) -> HomSpace{K}

    Compute the space of module morphisms from M to N. The dimension
    is the number of variables minus the rank of the relations. Neither
    `dim(H)` nor `hom_summary(H)` constructs a basis matrix.

    `basis(H)[j]` recovers one basis morphism. Use `representative(H, x)`
    for a linear combination and `coordinates(H, f)` for its inverse.
    The entries of `H.basis_matrix` are ordered by vertex, then by column
    and row of the vertex map. Treat the returned matrix as read-only.

    `hom_summary(H)` reports whether the equations use all vertex entries
    or only the images of generators. Projective sources on rooted forests
    admit a separate transport calculation over the rationals.
    """
    function Hom(M::PModule{K}, N::PModule{K}) where {K}
        offs = _hom_offsets(M, N)
        nvars = last(offs)
        if _hom_generator_candidate(M, N, nvars)
            plan = _hom_generator_plan(M, N)
            if 4 * last(plan.offsets) <= nvars
                if _hom_projective_forest(M, plan)
                    return _hom_space(M, N, offs, nothing; plan, lift=plan)
                end
                R, lifts = _hom_generator_system(M, N, plan)
                return _hom_space(M, N, offs, R; plan, lift=lifts)
            end
        end
        R = iszero(nvars) ? nothing : _hom_naturality_system(M, N, offs)
        return _hom_space(M, N, offs, R)
    end

    function _hom_space(M::PModule{K}, N, offs, R; plan=nothing, lift=nothing, matrix=nothing) where {K}
        n = plan === nothing ? last(offs) : last(plan.offsets)
        free = R === nothing ? collect(1:n) : findall(iszero, R.pivot_pos)
        rows = plan === nothing ? free : _hom_generator_rows(N, offs, plan)[free]
        algorithm = iszero(last(offs)) ? :zero : plan === nothing ? :naturality :
                    R === nothing ? :projective_forest : :generators
        return HomSpace{K}(M, N, offs, algorithm, n, R, lift, free, rows,
                           nothing, matrix, nothing, ReentrantLock())
    end

    function _hom_naturality_system(M::PModule{K}, N::PModule{K}, offs) where {K}
        Q = M.Q
        nvars = offs[end]
        dM = M.dims
        dN = N.dims

        # Stream the constraint row space; retain the ordered free-variable basis.
        R = K === QQ ? FieldLinAlg._SparseQQEchelon(nvars) : _SparseRREF{K}(nvars)
        row = SparseRow{K}()
        acc = _SparseRowAccumulator{K}(nvars)
        fullrank = false

        storeM = M.edge_maps
        storeN = N.edge_maps

        # Performance: iterate cover edges using the store-aligned adjacency
        # (succs + maps_to_succ) to avoid keyed lookups like store[(u,v)] in hot loops.
        succs = storeM.succs
        mapsM = storeM.maps_to_succ
        mapsN = storeN.maps_to_succ

        @inbounds for u in 1:nvertices(Q)
            su = succs[u]
            Mu = mapsM[u]
            Nu = mapsN[u]

            du = dM[u]
            dNu = dN[u]
            (du == 0) && continue

            for j in eachindex(su)
                v = su[j]

                dv = dM[v]
                dNv = dN[v]
                (dNv == 0) && continue

                Nuv = Nu[j]
                Muv = Mu[j]

                for ii in 1:dNv, jj in 1:du
                    _reset_sparse_row_accumulator!(acc)

                    # Nuv * F_u
                    for k in 1:dNu
                        c = Nuv[ii, k]
                        if !iszero(c)
                            col = offs[u] + k + (jj - 1) * dNu
                            _push_sparse_row_entry!(acc, col, c)
                        end
                    end

                    # -F_v * Muv
                    for l in 1:dv
                        c = Muv[l, jj]
                        if !iszero(c)
                            col = offs[v] + ii + (l - 1) * dNv
                            _push_sparse_row_entry!(acc, col, -c)
                        end
                    end

                    _materialize_sparse_row!(row, acc)
                    isempty(row.idx) && continue
                    FieldLinAlg._sparse_kernel_push!(R, row)

                    if length(R.pivot_cols) == nvars
                        fullrank = true
                        break
                    end
                end

                fullrank && break
            end
            fullrank && break
        end

        return R
    end

    Hom(H::FringeModule{K}, N::PModule{K}) where {K} =
        Hom(pmodule_from_fringe(H), N)
    Hom(M::PModule{K}, H::FringeModule{K}) where {K} =
        Hom(M, pmodule_from_fringe(H))
    Hom(H1::FringeModule{K}, H2::FringeModule{K}) where {K} =
        Hom(pmodule_from_fringe(H1), pmodule_from_fringe(H2))


    dim(H::HomSpace) = length(H.free)
    dimension(H::HomSpace) = dim(H)

    """
        basis_matrix(H::HomSpace)

    Materialize all columns of the basis in vertex order, with each vertex
    matrix stored column by column. Treat this cached matrix as read-only.
    """
    function basis_matrix(H::HomSpace{K}) where {K}
        lock(H.lock) do
            B = getfield(H, :basis_matrix)
            B === nothing || return B
            lift = H.lift
            B = if iszero(dim(H))
                zeros(K, last(H.offsets), 0)
            elseif lift isa _HomGeneratorPlan
                _hom_forest_basis(H.dom, H.cod, H.offsets, lift)
            else
                Z = _nullspace_from_pivots(H.system, H.variables)
                lift === nothing ? Z : _hom_expand(lift, H.offsets, sparse(Z))
            end
            setfield!(H, :basis_matrix, B)
        end
    end

    # A different basis B has change of coordinates B[rows,:] in the native
    # basis. Check that its columns are morphisms before using this restriction.
    function Base.setproperty!(H::HomSpace{K}, name::Symbol, value) where {K}
        name === :basis_matrix || return setfield!(H, name, value)
        value isa AbstractMatrix{K} || throw(ArgumentError("expected a Hom basis over $K"))
        size(value) == (last(H.offsets), dim(H)) || throw(DimensionMismatch("wrong Hom basis size"))
        B = convert(Matrix{K}, value)
        for column in eachcol(B)
            check_morphism(_vector_to_morphism(H.dom, H.cod, H.offsets, column); throw=true)
        end
        change = FieldLinAlg.particular_solve_plan(B[H.rows,:])
        length(change.pivots) == dim(H) || throw(ArgumentError("dependent Hom basis columns"))
        lock(H.lock) do
            cached = getfield(H, :basis)
            cached === nothing || empty!(cached.entries)
            setfield!(H, :change, change)
            setfield!(H, :basis_matrix, B)
        end
    end

    # One column and one linear combination both specify the free entries
    # of a single solution. Neither requires the other columns.
    function _hom_vector(H::HomSpace{K}, x) where {K}
        B = lock(() -> getfield(H, :basis_matrix), H.lock)
        B === nothing || return x isa Int ? view(B, :, x) : B * x
        iszero(dim(H)) && return zeros(K, last(H.offsets))
        y = zeros(K, H.variables)
        if x isa Int
            y[H.free[x]] = one(K)
        else
            y[H.free] = x
        end
        H.system === nothing || FieldLinAlg._complete_kernel!(y, H.system)
        lift = H.lift
        lift === nothing && return y
        lift isa _HomGeneratorPlan && return _hom_forest_image(H.dom, H.cod, H.offsets, lift, y)
        return _hom_expand(lift, H.offsets, y)
    end

    function basis(H::HomSpace{K}) where {K}
        lock(H.lock) do
            B = getfield(H, :basis)
            B === nothing || return B
            setfield!(H, :basis, _HomBasis(H, Dict{Int,PMorphism{K}}()))
        end
    end

    Base.size(B::_HomBasis) = (dim(B.space),)
    Base.IndexStyle(::Type{<:_HomBasis}) = IndexLinear()
    function Base.getindex(B::_HomBasis, j::Int)
        @boundscheck checkbounds(B, j)
        H = B.space
        lock(H.lock) do
            get!(B.entries, j) do
                _vector_to_morphism(H.dom, H.cod, H.offsets, _hom_vector(H, j))
            end
        end
    end

    """
        representative(H::HomSpace, x)
        representative(H::HomSpace, 0, x)

    Return the morphism with coordinates `x` in `basis(H)`.
    """
    function representative(H::HomSpace{K}, x::AbstractVector{K}) where {K}
        length(x) == dim(H) || throw(DimensionMismatch("wrong number of Hom coordinates"))
        return _vector_to_morphism(H.dom, H.cod, H.offsets, _hom_vector(H, x))
    end
    representative(H::HomSpace, j::Int) = basis(H)[j]

    # A free row is an entry (i,j) of the matrix at v. Zero stalks contribute
    # no entries, so the last offset strictly below the row identifies v.
    function _hom_entry(H::HomSpace, row)
        v = searchsortedlast(H.offsets, row-1)
        j, i = divrem(row-H.offsets[v]-1, H.cod.dims[v])
        return v, i+1, j+1
    end

    _hom_coordinates(H::HomSpace, Y) =
        H.change === nothing ? Y : FieldLinAlg.solve_particular(H.change, Y)

    """
        coordinates(H::HomSpace, f)
        coordinates(H::HomSpace, 0, f)

    Check that `f` is a morphism between the modules of `H` and return its
    coordinates in `basis(H)`. The native basis restricts to the identity
    on the free entries, so these entries give the coordinates directly.
    """
    function coordinates(H::HomSpace{K}, f::PMorphism{K}) where {K}
        f.dom === H.dom && f.cod === H.cod || throw(ArgumentError("wrong endpoints for Hom coordinates"))
        check_morphism(f; throw=true)
        y = Vector{K}(undef, dim(H))
        for (k,row) in enumerate(H.rows)
            v, i, j = _hom_entry(H, row)
            y[k] = f.comps[v][i,j]
        end
        return _hom_coordinates(H, y)
    end

    """
        hom_ext_first_page(F, E) -> (dimHom, dimExt1)

    Compute degree-0 and degree-1 dimensions (Hom and Ext^1) from full indicator
    resolutions associated to a pair of one-step (co)presentation objects.

    This uses the underlying fringe modules stored on the presentations and
    runs the full indicator-resolution Ext computation. It is intentionally
    correctness-first and does not use the indicator-only 2x2 approximation.

    This is a derived-functor driver and intentionally does not live in `IndicatorResolutions`.
    """
    function hom_ext_first_page(F::UpsetPresentation{K}, E::DownsetCopresentation{K}) where {K}
        if F.H === nothing || E.H === nothing
            error("hom_ext_first_page requires presentations built from FringeModule data.")
        end

        ext = ext_dimensions_via_indicator_resolutions(F.H, E.H; maxlen=2, verify=false)
        return get(ext, 0, 0), get(ext, 1, 0)
    end

    """
        ext_dimensions_via_indicator_resolutions(HM, HN; maxlen=10, verify=true, vertices=:all)

    High-level Ext-dimension computation via indicator resolutions.

    Builds indicator resolutions for `HM` and `HN`, optionally verifies them on selected vertices,
    then returns only the certified degrees via `ext_dims_via_resolutions`.
    `maxlen` is a resolution budget: if either resolution has not terminated,
    its boundary degree and higher degrees are omitted, not reported as zero.
    """
    function ext_dimensions_via_indicator_resolutions(HM::FringeModule{K},
                                                    HN::FringeModule{K};
                                                    maxlen::Int=10,
                                                    verify::Bool=true,
                                                    vertices::Symbol=:all,
                                                    cache::Union{Nothing,ResolutionCache}=nothing) where {K}
        maxlen >= 0 || throw(ArgumentError("maxlen must be nonnegative."))
        res = indicator_resolutions(HM, HN; maxlen=maxlen, cache=cache)
        F, dF, E, dE = res

        if verify
            verify_upset_resolution(F, dF; vertices=vertices)
            verify_downset_resolution(E, dE; vertices=vertices)
        end

        return ext_dims_via_resolutions(res)
    end

    # ----------------------------
    # Ext via projective resolution: explicit cochains, cycles, boundaries, basis
    # ----------------------------

    struct ExtSpaceProjective{K,QT<:AbstractPoset} <: _CoefficientObject{K}
        # Underlying poset/module data.
        #
        # NOTE: We store these as explicit fields (rather than via Base.getproperty shims)
        # so that field access stays type-stable and fast, and so the API has a single
        # canonical set of names.
        Q::QT
        M::PModule{K}

        # Projective resolution data and target module.
        res::ProjectiveResolution{K}
        N::PModule{K}

        # Cohomology computation data.
        complex::ChainComplexes.CochainComplex{K}
        offsets::Vector{Vector{Int}}
        cohom::Vector{ChainComplexes.CohomologyData{K}}

        # Degree range (stored explicitly to avoid getproperty runtime aliasing).
        tmin::Int
        tmax::Int
    end

    function ExtSpaceProjective(
        res::ProjectiveResolution{K},
        N::PModule{K},
        complex::ChainComplexes.CochainComplex{K},
        offsets::Vector{Vector{Int}},
        cohom::Vector{ChainComplexes.CohomologyData{K}}
    ) where {K}
        M = getfield(res, :M)
        Q = getfield(M, :Q)
        tmin = getfield(complex, :tmin)
        tmax = tmin + length(cohom) - 1
        return ExtSpaceProjective{K,typeof(Q)}(Q, M, res, N, complex, offsets, cohom, tmin, tmax)
    end

    include("projective_maps.jl")

    function _projective_ext_cochain_complex(res::ProjectiveResolution{K}, N::PModule{K};
                                             maxlen::Int=length(res.Pmods) - 1,
                                             threads::Bool=(Threads.nthreads() > 1)) where {K}
        dims, offsets, maps = _evaluate_resolution(
            _hom_on_projectives, res, N, maxlen; threads)
        return ChainComplexes.CochainComplex(0, maxlen, dims, maps), offsets
    end

    """
        Ext(M, N, df::DerivedFunctorOptions)

    Compute Ext^t(M,N) for 0 <= t <= df.maxdeg.
    Internally the resolution includes degree `df.maxdeg+1`. Queries with
    `dim` above the computed range throw `ArgumentError`; an uncomputed group
    is not assumed to vanish. Negative Ext degrees have dimension zero.

    The return type depends on df.model (interpreted for Ext):

    - :projective (or :auto): ExtSpaceProjective, computed from a projective resolution of M.
    - :injective: ExtSpaceInjective, computed from an injective resolution of N.
    - :unified: ExtSpace, containing both the projective and injective models with explicit comparison
    isomorphisms. The field df.canon chooses which coordinate basis is treated as canonical in the
    unified object (:projective or :injective; :auto is an alias for :projective).

    Cheap-first workflow
    - Start with `ext_summary(E)`, `nonzero_degrees(E)`, and
      `degree_dimensions(E)`.
    - Ask for `basis(E, t)` or `representative(E, t, ...)` only when you need
      explicit cocycles or comparison-level coordinates.

    Example
    -------
    A typical exploration pattern is:
    1. build `H = Hom(M, N)` and inspect `hom_summary(H)`,
    2. build `E = Ext(M, N, DerivedFunctorOptions(maxdeg=2))` and inspect
       `ext_summary(E)`,
    3. build `T = Tor(Rop, N, DerivedFunctorOptions(maxdeg=2))` and inspect
       `tor_summary(T)`,
    4. only then ask for `basis(E, t)`, `representative(E, t, ...)`, or
       `basis(T, s)` in the specific degrees you need.

    The options object is required; no keyword-based signature is provided.
    """
    function Ext(M::PModule{K}, N::PModule{K}, df::DerivedFunctorOptions;
                 cache::Union{Nothing,ResolutionCache}=nothing) where {K}
        maxdeg = df.maxdeg
        model = df.model === :auto ? :projective : df.model
        canon = df.canon

        if model === :projective
            _validate_native_derived_options(df, "Ext", :projective)
            return _call_ext_model(_Ext_projective, M, N; maxdeg=maxdeg, cache=cache)
        elseif model === :injective
            df_inj = DerivedFunctorOptions(maxdeg=maxdeg, model=:injective, canon=canon)
            return _call_ext_model(ExtInjective, M, N, df_inj; cache=cache)
        elseif model === :unified
            df_uni = DerivedFunctorOptions(maxdeg=maxdeg, model=:unified, canon=canon)
            return _call_ext_model(ExtSpace, M, N, df_uni; cache=cache)
        else
            throw(ArgumentError("Ext: unknown df.model=$(df.model). Supported for Ext: :projective, :injective, :unified, :auto."))
        end
    end

    # Resolution model choice happens before inference of its numerical work.
    Base.@constprop :none Base.@noinline Base.@nospecializeinfer function _call_ext_model(
        Base.@nospecialize(model), args...; kwargs...,
    )
        return model(args...; kwargs...)
    end

    function Ext(M::FringeModule{K}, N::FringeModule{K}, df::DerivedFunctorOptions;
                 cache::Union{Nothing,ResolutionCache}=nothing) where {K}
        Mp = pmodule_from_fringe(M)
        Np = pmodule_from_fringe(N)
        return Ext(Mp, Np, df; cache=cache)
    end

    # A derived group in degree d needs the resolution differential at d+1.
    # Keep this bound separate from the degrees exposed by the result object.
    function _required_resolution_length(maxdeg::Int)
        0 <= maxdeg < typemax(Int) || throw(ArgumentError("maxdeg must be nonnegative and less than typemax(Int)"))
        return maxdeg + 1
    end

    function _check_resolution_length(maxdeg::Int, available::Int)
        needed = _required_resolution_length(maxdeg)
        needed <= available || throw(ArgumentError(
            "computing through degree $maxdeg requires a resolution through degree $needed; supplied resolution ends at $available"))
        return needed
    end

    """
        Ext(res::ProjectiveResolution, N; maxdeg=resolution_length(res)-1, threads=true)

    Compute Ext in degrees `0:maxdeg` using a supplied projective resolution.
    The resolution must include degree `maxdeg+1` to determine the outgoing
    differential in the last requested cohomology group. By default, compute
    all degrees strictly below the last supplied resolution term. A resolution
    containing only degree zero is insufficient, even for Ext^0. Each
    coefficient matrix in the requested prefix must agree with the
    differential in the recorded summand order at every vertex.
    """
    function Ext(res::ProjectiveResolution{K}, N::PModule{K,MatT,QT};
                 maxdeg::Int=length(res.Pmods) - 2,
                 threads::Bool=(Threads.nthreads() > 1)) where {K,MatT<:AbstractMatrix{K},QT}
        maxlen = _check_resolution_length(maxdeg, length(res.Pmods) - 1)
        _check_projective_coordinates(res, maxlen)
        return _ext_from_resolution(res, N, maxlen; threads)
    end

    function _ext_from_resolution(res::ProjectiveResolution{K}, N::PModule{K}, maxlen::Int;
                                  threads::Bool) where {K}
        C, offs = _projective_ext_cochain_complex(res, N; maxlen=maxlen, threads=threads)
        cohom = ChainComplexes.cohomology_data(C; degrees=0:(maxlen-1))
        return ExtSpaceProjective(res, N, C, offs, cohom)
    end

    @inline function _Ext_projective_one_shot(
        M::PModule{K},
        N::PModule{K};
        maxdeg::Int=3,
        threads::Bool=(Threads.nthreads() > 1),
    ) where {K}
        local_cache = ResolutionCache()
        maxlen = _required_resolution_length(maxdeg)
        res = projective_resolution(M, ResolutionOptions(; maxlen); threads, cache=local_cache)
        return _ext_from_resolution(res, N, maxlen; threads)
    end

    # Internal helper: the traditional projective-resolution model of Ext.
    # This is the behavior that `Ext(M,N, DerivedFunctorOptions(...; model=:projective))` uses.
    function _Ext_projective(M::PModule{K}, N::PModule{K};
                             maxdeg::Int=3,
                             threads::Bool=(Threads.nthreads() > 1),
                             cache::Union{Nothing,ResolutionCache}=nothing) where {K}
        cache === nothing && return _Ext_projective_one_shot(M, N; maxdeg=maxdeg, threads=threads)
        if cache !== nothing
            key = _resolution_key3(M, N, maxdeg)
            cached = _cache_ext_projective_get(cache, key, ExtSpaceProjective{K})
            cached === nothing || return cached
        end
        maxlen = _required_resolution_length(maxdeg)
        res = projective_resolution(M, ResolutionOptions(; maxlen); threads, cache)
        E = _ext_from_resolution(res, N, maxlen; threads)
        return cache === nothing ? E : _cache_ext_projective_store!(cache, _resolution_key3(M, N, maxdeg), E)
    end

    function _derived_dimension(data::AbstractVector, degree::Int, first_degree::Int=0)
        degree < first_degree && return 0
        degree - first_degree < length(data) || throw(ArgumentError(
            "degree $degree is outside the computed range $first_degree:$(first_degree + length(data) - 1); increase maxdeg"))
        return data[degree - first_degree + 1].dimH
    end

    # Internal: encode a morphism P_t -> N as a cochain vector in C^t = Hom(P_t, N)
    # using the generator ordering stored in the projective resolution.
    function _cochain_vector_from_morphism(E::ExtSpaceProjective{K}, t::Int, f::PMorphism{K}) where {K}
        if t < 0 || t > E.tmax
            error("_cochain_vector_from_morphism: degree out of range.")
        end
        if f.dom !== E.res.Pmods[t+1] || f.cod !== E.N
            error("_cochain_vector_from_morphism: expected a morphism P_t -> N for the given Ext space.")
        end

        bases = E.res.gens[t+1]
        offs  = E.offsets[t+1]
        out = zeros(K, offs[end])
        plan = _packed_active_upset_plan(E.res.M.Q, bases)

        # For each summand i with base vertex u = bases[i],
        # locate the column position of i inside the fiber (P_t)_u,
        # then read off the image of that generator under f.
        for i in 1:length(bases)
            u = bases[i]
            du = E.N.dims[u]
            if du == 0
                continue
            end

            out[(offs[i]+1):offs[i+1]] = f.comps[u][:, plan.base_pos[i]]
        end

        return out
    end

    struct ExtSpaceInjective{K} <: _CoefficientObject{K}
        # Underlying modules.
        M::PModule{K}
        N::PModule{K}

        # Injective resolution data (of N) and the Hom(M, I^t) cochain complex.
        res::InjectiveResolution{K}
        offsets::Vector{Vector{Int}}
        complex::ChainComplexes.CochainComplex{K}
        cohom::Vector{ChainComplexes.CohomologyData{K}}

        # Degree range stored explicitly to avoid getproperty runtime aliasing.
        tmin::Int
        tmax::Int
    end

    function ExtSpaceInjective(
        M::PModule{K},
        res::InjectiveResolution{K},
        offsets::Vector{Vector{Int}},
        complex::ChainComplexes.CochainComplex{K},
        cohom::Vector{ChainComplexes.CohomologyData{K}}
    ) where {K}
        N = getfield(res, :N)
        tmin = getfield(complex, :tmin)
        tmax = tmin + length(cohom) - 1
        return ExtSpaceInjective{K}(M, N, res, offsets, complex, cohom, tmin, tmax)
    end


    # Either resolution supplies the same graded interface to its cohomology.
    const _ExtModel{K} = Union{ExtSpaceProjective{K},ExtSpaceInjective{K}}

    dim(E::_ExtModel, t::Int) = _derived_dimension(E.cohom, t, E.tmin)
    cycles(E::_ExtModel, t::Int) = E.cohom[t+1].K
    boundaries(E::_ExtModel, t::Int) = E.cohom[t+1].B

    # Ext and Tor expose independent vectors. The quotient owns a shared
    # matrix, so copy its columns at this interface.
    _representative_columns(R::AbstractMatrix{K}) where {K} =
        [Vector{K}(col) for col in eachcol(R)]

    basis(E::_ExtModel, t::Int) = _representative_columns(ChainComplexes.basis(E.cohom[t+1]))
    representative(E::_ExtModel, t::Int, i::Int) = ChainComplexes.basis(E.cohom[t+1])[:, i]

    """
        representative(E, t, coords)

    Lift Ext coordinates to a cocycle in degree `t` of the chosen Hom
    complex. A projective resolution uses `Hom(P_t, N)` and an injective
    resolution uses `Hom(M, I^t)`.
    """
    function representative(E::_ExtModel{K}, t::Int, coords::AbstractVector{K}) where {K}
        0 <= t <= E.tmax || error("representative: degree t must satisfy 0 <= t <= tmax.")
        return ChainComplexes.cohomology_representative(E.cohom[t+1], coords)
    end

    coordinates(E::_ExtModel, t::Int, z::AbstractVector) =
        vec(ChainComplexes.cohomology_coordinates(E.cohom[t+1], z))

    @inline function _empty_sparse_matrix!(cache::Dict{Tuple{Int,Int},SparseMatrixCSC{K,Int}},
                                           nrows::Int,
                                           ncols::Int) where {K}
        return get!(cache, (nrows, ncols)) do
            spzeros(K, nrows, ncols)
        end
    end

    """
        ExtInjective(M, N, df::DerivedFunctorOptions)

    Compute Ext^t(M,N) for 0 <= t <= df.maxdeg using an injective resolution of N.
    The resulting `ExtSpaceInjective` uses one functional on `M(v)` per
    principal injective summand ending at `v`, in resolution order.
    """
    function ExtInjective(M::PModule{K}, N::PModule{K}, df::DerivedFunctorOptions;
                          cache::Union{Nothing,ResolutionCache}=nothing) where {K}
        _validate_native_derived_options(df, "ExtInjective", :injective)
        if cache !== nothing
            key = _resolution_key3(M, N, df.maxdeg)
            cached = _cache_ext_injective_get(cache, key, ExtSpaceInjective{K})
            cached === nothing || return cached
        end
        threads = Threads.nthreads() > 1
        opts = ResolutionOptions(maxlen=_required_resolution_length(df.maxdeg))
        resN = injective_resolution(N, opts; threads, cache)
        E = ExtInjective(M, resN; maxdeg=df.maxdeg, threads)
        return cache === nothing ? E : _cache_ext_injective_store!(cache, key, E)
    end

    """
        ExtInjective(M, resN::InjectiveResolution; maxdeg=resolution_length(resN)-1, threads=true)

    Compute Ext in degrees `0:maxdeg` from an injective resolution of the target.
    Supply terms through degree `maxdeg+1`; the last term determines the kernel
    in degree `maxdeg` and is not itself reported as a computed Ext group.
    Each term must use the active summands in the order of `resN.gens`.
    A cocycle concatenates the corresponding functionals on the stalks of M.
    """
    function ExtInjective(M::PModule{K}, resN::InjectiveResolution{K};
                          maxdeg::Int=length(resN.Emods) - 2,
                          threads::Bool=(Threads.nthreads() > 1)) where {K}
        L = _check_resolution_length(maxdeg, length(resN.Emods) - 1)
        @assert M.Q === resN.N.Q
        gens = resN.gens
        plans = [_downset_plan(resN.Emods[i], gens[i]) for i in 1:L+1]
        dims, offsets, maps = _evaluate_resolution(gens, M, L; threads) do i, offsets
            d = resN.d_mor[i]
            @assert d.dom === resN.Emods[i] && d.cod === resN.Emods[i+1]
            C = _coeff_matrix_downsets(plans[i], plans[i+1], gens[i+1], d)
            _hom_on_injectives(M, gens[i], gens[i+1], offsets[i], offsets[i+1], C)
        end
        complex = ChainComplexes.CochainComplex(0, L, dims, maps)
        cohom = ChainComplexes.cohomology_data(complex; degrees=0:maxdeg)
        return ExtSpaceInjective(M, resN, offsets, complex, cohom)
    end

    # =============================================================================
    # Model-independent Ext layer: explicit comparison isomorphisms + coherent basis transport
    # =============================================================================

    # We build an explicit comparison between:
    #  - the projective model: Ext computed from a projective resolution of M, i.e. Hom(P_*, N)
    #  - the injective model:  Ext computed from an injective resolution of N, i.e. Hom(M, E^*)
    #
    # The bridge is the standard total complex Tot(Hom(P_*, E^*)), with explicit cochain maps:
    #   Hom(P_*, N)  -> Tot(Hom(P_*, E^*))  <- Hom(M, E^*)
    #
    # We then solve for basis transport on cohomology degree-by-degree.

    # Hom(M, I^t) -> Hom(P_0, I^t). For a summand ending at v, pair
    # its functional with each generator of P_0 active at v, using the
    # augmentation at v. Within each projective block the resulting rows
    # occur in injective summand order.
    function _precompose_to_projective_cochains_matrix(aug::PMorphism{K}, active::_PackedActiveIndexPlan,
                                                       offs, gens, source) where {K}
        rows, cols, vals = Int[], Int[], K[]
        nextrow = copy(offs)
        for (j, v) in enumerate(gens)
            A = aug.comps[v]
            for (pos, i) in enumerate(_active_indices(active, v))
                nextrow[i] += 1
                for k in axes(A, 1)
                    x = A[k, pos]
                    iszero(x) && continue
                    push!(rows, nextrow[i])
                    push!(cols, source[j] + k)
                    push!(vals, x)
                end
            end
        end
        return sparse(rows, cols, vals, offs[end], source[end])
    end

    """
        comparison_isomorphisms(Eproj, Einj; maxdeg=min(Eproj.tmax, Einj.tmax), check=true)

    Return explicit basis-transport matrices between the projective and injective models.

    The result is a pair `(P2I, I2P)` where, for each degree t:

    - `P2I[t+1]` maps coordinates in Ext^t(M,N) from the projective basis to the injective basis.
    - `I2P[t+1]` maps coordinates in Ext^t(M,N) from the injective basis to the projective basis.

    These matrices are computed by an explicit total-complex comparison
    Tot(Hom(P_*, E^*)) and are exact over exact fields.
    """
    function comparison_isomorphisms(
        Eproj::ExtSpaceProjective{K},
        Einj::ExtSpaceInjective{K};
        maxdeg::Int=min(Eproj.tmax, Einj.tmax),
        check::Bool=true
    ) where {K}
        return _comparison_projective_injective(Eproj, Einj; maxdeg=maxdeg, check=check)
    end

    # Internal engine: compute the comparison using Tot(Hom(P_*,E^*)).
    function _build_ext_comparison_context(
        Eproj::ExtSpaceProjective{K},
        Einj::ExtSpaceInjective{K},
        maxdeg::Int,
    ) where {K}
        @assert Eproj.M === Einj.M
        @assert Eproj.N === Einj.res.N

        maxdeg = min(maxdeg, Eproj.tmax, Einj.tmax)
        resP = Eproj.res
        resE = Einj.res
        Q = Eproj.M.Q

        # The total complex must also contain the outgoing differential at
        # maxdeg; a square ending at maxdeg can introduce artificial classes.
        amax = _check_resolution_length(maxdeg, length(resP.Pmods) - 1)
        bmax = _check_resolution_length(maxdeg, length(resE.Emods) - 1)

        offs_blocks = Array{Vector{Int}}(undef, amax + 1, bmax + 1)
        dims_blocks = zeros(Int, amax + 1, bmax + 1)

        for a in 0:amax
            gens_a = resP.gens[a + 1]
            for b in 0:bmax
                Eb = resE.Emods[b + 1]
                off = _block_offsets_for_gens(Eb, gens_a)
                offs_blocks[a + 1, b + 1] = off
                dims_blocks[a + 1, b + 1] = off[end]
            end
        end

        dv = Array{SparseMatrixCSC{K,Int}}(undef, amax + 1, bmax + 1)
        dh = Array{SparseMatrixCSC{K,Int}}(undef, amax + 1, bmax + 1)
        empty_boundary_cache = Dict{Tuple{Int,Int},SparseMatrixCSC{K,Int}}()

        for a in 0:amax
            gens_a = resP.gens[a + 1]
            # Every row of the comparison double complex uses this same
            # map of projectives, evaluated at the different injective terms.
            horizontal = a < amax ? _hom_blocks(resP.gens[a+2], gens_a, resP.d_mat[a+1]) : nothing
            for b in 0:bmax
                dom_dim = dims_blocks[a + 1, b + 1]
                if b < bmax
                    g = resE.d_mor[b + 1]
                    offs_src = offs_blocks[a + 1, b + 1]
                    offs_tgt = offs_blocks[a + 1, b + 2]
                    dv[a + 1, b + 1] = _map_on_summands(g, gens_a, offs_src, offs_tgt)
                else
                    dv[a + 1, b + 1] = _empty_sparse_matrix!(empty_boundary_cache, 0, dom_dim)
                end

                if a < amax
                    Eb = resE.Emods[b + 1]
                    H = _projective_matrix(Eb, horizontal, offs_blocks[a + 1, b + 1], offs_blocks[a + 2, b + 1])
                    if isodd(b)
                        H = -H
                    end
                    dh[a + 1, b + 1] = H
                else
                    dh[a + 1, b + 1] = _empty_sparse_matrix!(empty_boundary_cache, 0, dom_dim)
                end
            end
        end

        DC = ChainComplexes.DoubleComplex{K}(0, amax, 0, bmax, dims_blocks, dv, dh)
        Tot = ChainComplexes.total_complex(DC)
        active = _packed_active_upset_plan(Q, resP.gens[1])
        return (; maxdeg, Tot, offs_blocks, active)
    end

    # The two models must describe inverse changes of Ext coordinates.
    function _check_ext_comparison_inverses(P2I::Matrix{K}, I2P::Matrix{K}, t::Int) where {K}
        identity = Matrix{K}(I, size(P2I, 2), size(P2I, 2))
        for (left, right, label) in ((I2P, P2I, "I2P*P2I"), (P2I, I2P, "P2I*I2P"))
            product = left * right
            product == identity || error("comparison: $(label) != identity at t=$(t)")
        end
        return nothing
    end

    # Both lazy and full comparisons use the same two maps into the
    # total complex. Increasing projective degree puts (0,t) first and
    # (t,0) last. These coincide when t = 0.
    function _comparison_degree(P::ExtSpaceProjective{K}, E::ExtSpaceInjective{K},
                                ctx, cohomT, t, check) where {K}
        i = t + 1
        n = ctx.Tot.dims[i]
        proj = _map_on_summands(E.res.iota0, P.res.gens[i], P.offsets[i], ctx.offs_blocks[i, 1])
        inj = _precompose_to_projective_cochains_matrix(P.res.aug, ctx.active, ctx.offs_blocks[1, i],
                                                       E.res.gens[i], E.offsets[i])
        Fproj = vcat(spzeros(K, n - size(proj, 1), size(proj, 2)), proj)
        Finj = vcat(inj, spzeros(K, n - size(inj, 1), size(inj, 2)))
        mp = ChainComplexes.induced_map_on_cohomology(P.cohom[i], cohomT, Fproj)
        mi = ChainComplexes.induced_map_on_cohomology(E.cohom[i], cohomT, Finj)
        P2I = FieldLinAlg.solve_fullcolumn(mi, mp)
        I2P = FieldLinAlg.solve_fullcolumn(mp, mi)
        if check
            dp, di = dim(P, t), dim(E, t)
            dp == di || error("comparison: dim mismatch at t=$(t): projective=$(dp), injective=$(di)")
            _check_ext_comparison_inverses(P2I, I2P, t)
        end
        return P2I, I2P
    end

    function _comparison_projective_injective_degree(P::ExtSpaceProjective, E::ExtSpaceInjective,
                                                     t::Int; check::Bool=true)
        ctx = _build_ext_comparison_context(P, E, t)
        t <= ctx.maxdeg || error("comparison degree $t exceeds maximum $(ctx.maxdeg)")
        return _comparison_degree(P, E, ctx, ChainComplexes.cohomology_data(ctx.Tot, t), t, check)
    end

    function _comparison_projective_injective(P::ExtSpaceProjective{K}, E::ExtSpaceInjective{K};
                                              maxdeg::Int=min(P.tmax, E.tmax), check::Bool=true) where {K}
        ctx = _build_ext_comparison_context(P, E, maxdeg)
        cohomT = ChainComplexes.cohomology_data(ctx.Tot; degrees=0:ctx.maxdeg)
        P2I = Vector{Union{Nothing,Matrix{K}}}(undef, length(cohomT))
        I2P = similar(P2I)
        for i in eachindex(cohomT)
            P2I[i], I2P[i] = _comparison_degree(P, E, ctx, cohomT[i], i-1, check)
        end
        return P2I, I2P
    end

    """
        ExtSpace(M, N, df::DerivedFunctorOptions; check=true)

    A model-independent Ext object that contains BOTH:

    - the projective-resolution model of Ext(M,N), and
    - the injective-resolution model of Ext(M,N),

    together with explicit comparison isomorphisms between them.

    The field df.maxdeg sets the truncation degree (0 <= t <= df.maxdeg).
    The field df.canon chooses which coordinate basis is treated as canonical in the unified object:
    :projective or :injective (or :auto as alias for :projective).
    """
    mutable struct _ExtComparisonCache{K}
        P2I::Vector{Union{Nothing,Matrix{K}}}
        I2P::Vector{Union{Nothing,Matrix{K}}}
        check::Bool
        complete::Bool
    end

    mutable struct ExtSpace{K,QT<:AbstractPoset} <: _CoefficientObject{K}
        M::PModule{K}
        N::PModule{K}
        Eproj::Union{Nothing,ExtSpaceProjective{K,QT}}
        Einj::Union{Nothing,ExtSpaceInjective{K}}
        comparison::_ExtComparisonCache{K}
        canon::Symbol
        tmin::Int
        tmax::Int
        threads::Bool
        cache::Union{Nothing,ResolutionCache}
    end

    struct _ExtComparisonFamily{K,QT<:AbstractPoset}
        E::ExtSpace{K,QT}
        projective_to_injective::Bool
    end

    Base.IndexStyle(::Type{<:_ExtComparisonFamily}) = IndexLinear()
    Base.eltype(::Type{_ExtComparisonFamily{K,QT}}) where {K,QT} = Matrix{K}
    Base.length(F::_ExtComparisonFamily) = F.E.tmax - F.E.tmin + 1
    Base.size(F::_ExtComparisonFamily) = (length(F),)

    @inline function _new_ext_comparison_cache(::Type{K}, maxdeg::Int, check::Bool) where {K}
        slots = Union{Nothing,Matrix{K}}[nothing for _ in 0:maxdeg]
        return _ExtComparisonCache{K}(copy(slots), slots, check, false)
    end

    @inline function _ensure_ext_comparison_degree!(E::ExtSpace{K,QT}, t::Int) where {K,QT}
        cmp = E.comparison
        p2i = cmp.P2I[t + 1]
        i2p = cmp.I2P[t + 1]
        if p2i === nothing || i2p === nothing
            p2i_t, i2p_t = _comparison_projective_injective_degree(
                _ensure_ext_projective!(E),
                _ensure_ext_injective!(E),
                t;
                check=cmp.check,
            )
            cmp.P2I[t + 1] = p2i_t
            cmp.I2P[t + 1] = i2p_t
            p2i = p2i_t
            i2p = i2p_t
            cmp.complete = all(!isnothing, cmp.P2I) && all(!isnothing, cmp.I2P)
        end
        return (p2i::Matrix{K}, i2p::Matrix{K})
    end

    @inline function _ensure_ext_projective!(E::ExtSpace{K,QT}) where {K,QT}
        proj = E.Eproj
        if proj === nothing
            proj = _Ext_projective(E.M, E.N; maxdeg=E.tmax, threads=E.threads, cache=E.cache)
            E.Eproj = proj
        end
        return proj::ExtSpaceProjective{K,QT}
    end

    @inline function _ensure_ext_injective!(E::ExtSpace{K}) where {K}
        inj = E.Einj
        if inj === nothing
            # The native realization uses its own coordinates. The unified
            # object's canonical coordinates are transported by the comparison.
            df = DerivedFunctorOptions(maxdeg=E.tmax, model=:injective, canon=:injective)
            inj = ExtInjective(E.M, E.N, df; cache=E.cache)
            E.Einj = inj
        end
        return inj::ExtSpaceInjective{K}
    end

    @inline function _ensure_ext_comparison!(E::ExtSpace{K}) where {K}
        cmp = E.comparison
        if !cmp.complete
            P2I, I2P = _comparison_projective_injective(
                _ensure_ext_projective!(E),
                _ensure_ext_injective!(E);
                maxdeg=E.tmax,
                check=cmp.check,
            )
            cmp.P2I = P2I
            cmp.I2P = I2P
            cmp.complete = true
        end
        return (
            cmp.P2I::Vector{Union{Nothing,Matrix{K}}},
            cmp.I2P::Vector{Union{Nothing,Matrix{K}}},
        )
    end

    @inline _comparison_P2I(E::ExtSpace{K,QT}, t::Int) where {K,QT} = _ensure_ext_comparison_degree!(E, t)[1]
    @inline _comparison_I2P(E::ExtSpace{K,QT}, t::Int) where {K,QT} = _ensure_ext_comparison_degree!(E, t)[2]

    function Base.getindex(F::_ExtComparisonFamily{K,QT}, i::Int) where {K,QT}
        @boundscheck 1 <= i <= length(F) || throw(BoundsError(F, i))
        t = F.E.tmin + i - 1
        return copy(F.projective_to_injective ? _comparison_P2I(F.E, t) : _comparison_I2P(F.E, t))
    end

    function Base.iterate(F::_ExtComparisonFamily{K,QT}, state::Int=1) where {K,QT}
        state > length(F) && return nothing
        _ensure_ext_comparison!(F.E)
        return (F[state], state + 1)
    end


    function Base.show(io::IO, E::ExtSpace{K}) where {K}
        d = ext_summary(E)
        print(io, "ExtSpace(unified; canon=$(E.canon), nonzero_degrees=", repr(d.nonzero_degrees), ")")
    end

    function Base.show(io::IO, ::MIME"text/plain", E::ExtSpace)
        d = ext_summary(E)
        print(io, "ExtSpace",
              "\n  model: ", d.model,
              "\n  canon: ", E.canon,
              "\n  field: ", d.field,
              "\n  nvertices: ", d.nvertices,
              "\n  degree_range: ", repr(d.degree_range),
              "\n  nonzero_degrees: ", repr(d.nonzero_degrees),
              "\n  degree_dimensions: ", repr(d.degree_dimensions),
              "\n  total_dimension: ", d.total_dimension,
              "\n  projective_model_ready: ", E.Eproj !== nothing,
              "\n  injective_model_ready: ", E.Einj !== nothing)
    end

    """
        ExtSpace(M, N, df::DerivedFunctorOptions; check=true)

    Return the model-independent ExtSpace containing both the projective and injective models,
    together with explicit comparison isomorphisms.

    - df.maxdeg controls the truncation degree.
    - df.canon selects the canonical coordinate basis in the unified object (:projective or :injective;
    :auto is an alias for :projective).
    - df.model must be :unified or :auto.
    """
    function ExtSpace(M::PModule{K}, N::PModule{K}, df::DerivedFunctorOptions;
                      check::Bool=true,
                      cache::Union{Nothing,ResolutionCache}=nothing) where {K}
        df.maxdeg >= 0 || throw(ArgumentError("ExtSpace: maxdeg must be nonnegative."))
        if !(df.model === :auto || df.model === :unified)
            throw(ArgumentError("ExtSpace: df.model must be :unified or :auto, got $(df.model)"))
        end
        maxdeg = df.maxdeg
        canon = df.canon === :auto ? :projective : df.canon
        if !(canon === :projective || canon === :injective)
            throw(ArgumentError("ExtSpace: df.canon must be :projective or :injective (or :auto), got $(df.canon)"))
        end

        threads = Threads.nthreads() > 1
        cache_key = cache === nothing ? nothing : _ext_unified_key(M, N, maxdeg, canon, check)
        if cache_key !== nothing
            cached = _cache_ext_unified_get(cache, cache_key, ExtSpace{K,typeof(M.Q)})
            cached === nothing || return cached
        end
        Eproj = canon === :projective ? _Ext_projective(M, N; maxdeg=maxdeg, threads=threads, cache=cache) : nothing
        Einj = canon === :injective ? ExtInjective(M, N, DerivedFunctorOptions(maxdeg=maxdeg, model=:injective, canon=canon); cache=cache) : nothing
        cmp = _new_ext_comparison_cache(K, maxdeg, check)
        E = ExtSpace{K,typeof(M.Q)}(M, N, Eproj, Einj, cmp, canon, 0, maxdeg, threads, cache)
        return cache_key === nothing ? E : _cache_ext_unified_store!(cache, cache_key, E)
    end


    # Accessors for the two realizations
    projective_model(E::ExtSpace{K}) where {K} = _ensure_ext_projective!(E)
    injective_model(E::ExtSpace{K}) where {K}  = _ensure_ext_injective!(E)

    """
        forward, backward = comparison_isomorphisms(E::ExtSpace)

    In degree `t`, `forward[t+1]` takes projective coordinates to injective
    coordinates and `backward[t+1]` is its inverse. Indexing computes the
    comparison only for the requested degree. Iterating over either family
    computes all degrees. Both operations return copies of the cached
    matrices, so editing a result leaves the coordinates of `E` intact.
    """
    comparison_isomorphisms(E::ExtSpace{K,QT}) where {K,QT} =
        (_ExtComparisonFamily{K,QT}(E, true), _ExtComparisonFamily{K,QT}(E, false))

    """
        comparison_isomorphism(E, t; from=:projective, to=:injective)

    Return a copy of the change of basis in degree `t`. Editing the result
    leaves the comparison used by `representative` and `coordinates` intact.

    Allowed model symbols: :projective, :injective, :canonical.
    """
    function comparison_isomorphism(
        E::ExtSpace{K},
        t::Int;
        from::Symbol=:projective,
        to::Symbol=:injective
    ) where {K}
        @assert 0 <= t <= E.tmax

        if from === :canonical
            from = E.canon
        end
        if to === :canonical
            to = E.canon
        end

        if from === to
            d = dim(E, t)
            return Matrix{K}(I, d, d)
        end

        if from === :projective && to === :injective
            return copy(_comparison_P2I(E, t))
        elseif from === :injective && to === :projective
            return copy(_comparison_I2P(E, t))
        else
            error("comparison_isomorphism: from=$(from), to=$(to) not supported")
        end
    end

    function dim(E::ExtSpace{K}, t::Int) where {K}
        if E.Eproj !== nothing
            return dim(E.Eproj, t)
        elseif E.Einj !== nothing
            return dim(E.Einj, t)
        end
        return dim(_ensure_ext_projective!(E), t)
    end

    """
        representative(E, t, coords; model=:canonical)

    Return a cocycle representative of the Ext class given by `coords` (in the CANONICAL basis).

    The keyword `model` chooses the computational realization in which the cocycle is returned:
    - model = :canonical (default) returns a cocycle in the canonical model chosen by E.canon
    - model = :projective returns a cocycle in Hom(P_t, N)
    - model = :injective  returns a cocycle in Hom(M, E^t)

    The coordinates are always interpreted in the canonical basis.
    """
    function representative(
        E::ExtSpace{K},
        t::Int,
        coords::AbstractVector{K};
        model::Symbol=:canonical
    ) where {K}
        @assert 0 <= t <= E.tmax
        if model === :canonical
            model = E.canon
        end

        if model === :projective
            if E.canon === :projective
                return representative(_ensure_ext_projective!(E), t, coords)
            else
                # coords are canonical injective; convert to projective
                coordsP = _comparison_I2P(E, t) * coords
                return representative(_ensure_ext_projective!(E), t, coordsP)
            end
        elseif model === :injective
            if E.canon === :injective
                return representative(_ensure_ext_injective!(E), t, coords)
            else
                # coords are canonical projective; convert to injective
                coordsI = _comparison_P2I(E, t) * coords
                return representative(_ensure_ext_injective!(E), t, coordsI)
            end
        else
            error("representative(::ExtSpace): model must be :projective, :injective, or :canonical")
        end
    end

    """
        coordinates(E, t, cocycle; model=:canonical)

    Compute the coordinates (in the CANONICAL basis) of a cocycle representative.

    The keyword `model` specifies which cochain complex the cocycle lives in:
    - model = :canonical means the cocycle is in E.canon's complex
    - model = :projective means cocycle is in Hom(P_t, N)
    - model = :injective means cocycle is in Hom(M, E^t)
    """
    function coordinates(
        E::ExtSpace{K},
        t::Int,
        cocycle::AbstractVector{K};
        model::Symbol=:canonical
    ) where {K}
        @assert 0 <= t <= E.tmax
        if model === :canonical
            model = E.canon
        end

        if model === :projective
            coordsP = coordinates(_ensure_ext_projective!(E), t, cocycle)
            if E.canon === :projective
                return coordsP
            else
                return _comparison_P2I(E, t) * coordsP
            end
        elseif model === :injective
            coordsI = coordinates(_ensure_ext_injective!(E), t, cocycle)
            if E.canon === :injective
                return coordsI
            else
                return _comparison_I2P(E, t) * coordsI
            end
        else
            error("coordinates(::ExtSpace): model must be :projective, :injective, or :canonical")
        end
    end

    """
        basis(E, t; model=:canonical)

    Return a basis of Ext^t(M,N) as cocycle representatives in the requested model,
    ordered by the canonical coordinate basis.

    The vectors represent the same Ext classes in either model and are independent
    copies. Requesting the canonical model does not construct the other resolution.
    """
    function basis(E::ExtSpace{K}, t::Int; model::Symbol=:canonical) where {K}
        @assert 0 <= t <= E.tmax
        model === :canonical && (model = E.canon)
        model in (:projective, :injective) ||
            error("basis(::ExtSpace): model must be :projective, :injective, or :canonical")
        # An empty basis needs neither representatives nor a comparison map.
        d = dim(E, t)
        d == 0 && return Vector{Vector{K}}()
        if model === E.canon
            native = model === :projective ? _ensure_ext_projective!(E) : _ensure_ext_injective!(E)
            return basis(native, t)
        end

        # Native bases can have different coordinates and order. Transport the
        # entire canonical basis together, then copy its representative columns.
        transport = model === :projective ? _comparison_I2P(E, t) : _comparison_P2I(E, t)
        native = model === :projective ? _ensure_ext_projective!(E) : _ensure_ext_injective!(E)
        return _representative_columns(ChainComplexes.cohomology_representative(native.cohom[t+1], transport))
    end

    # ----------------------------
    # Tor for right module (as left module over opposite poset) vs left module
    # ----------------------------

    struct TorSpace{K} <: _CoefficientObject{K}
        resRop::ProjectiveResolution{K}    # projective resolution computed on P^op
        L::PModule{K}                      # left module on P
        bd::Vector{SparseMatrixCSC{K, Int}}  # includes bd_{maxdeg+1}
        dims::Vector{Int}                    # dim C_s through maxdeg+1
        offsets::Vector{Vector{Int}}         # offsets per degree
        homol::Vector{ChainComplexes.HomologyData{K}}  # homology data per degree
    end

    # Chain data include one extra degree for the last incoming boundary;
    # only homol determines the computed Tor degree range.

    # ----------------------------------------------------------------------
    # Alternative Tor model: resolve the second argument.
    # ----------------------------------------------------------------------

    """
        TorSpaceSecond

    A Tor computation obtained by resolving the *second* argument L (a P-module) and
    tensoring that projective resolution with the fixed right module Rop (a P^op-module).

    Chain groups:
        C_s = oplus_{u in gens_s(resL)} Rop_u

    The boundary matrices are built from the resolution differentials and the structure
    maps of Rop.

    This model is especially convenient for:
    - functoriality and long exact sequences in the *first* argument (Rop),
    - cap/actions of Ext(L,L) on Tor(Rop,L), where chain-level maps live on the L-resolution.
    """
    struct TorSpaceSecond{K} <: _CoefficientObject{K}
        resL::ProjectiveResolution{K}
        Rop::PModule{K}
        bd::Vector{SparseMatrixCSC{K, Int}}
        dims::Vector{Int}
        offsets::Vector{Vector{Int}}
        homol::Vector{ChainComplexes.HomologyData{K}}
    end

    # Small helper used for defensive checks when the user supplies a precomputed resolution.
    # (We avoid requiring object identity `===` and instead check structural equality.)
    function _same_pmodule(M::PModule{K}, N::PModule{K}) where {K}
        return poset_equal(M.Q, N.Q) && (M.dims == N.dims) && (M.edge_maps == N.edge_maps)
    end

    # In either variable, tensor the chosen resolution with the other
    # module. The incoming boundary in the last degree needs one extra term.
    function _tor_from_resolution(model, res::ProjectiveResolution{K}, M::PModule{K},
                                  maxdeg::Int; threads::Bool=true) where {K}
        len = _check_resolution_length(maxdeg, length(res.Pmods) - 1)
        dims, offsets, bd = _evaluate_resolution(_tensor_on_projectives, res, M, len; threads)
        homol = ChainComplexes.homology_data(bd; threads)
        return model(res, M, bd, dims, offsets, homol)
    end

    """
        Tor(Rop, L, df::DerivedFunctorOptions; res=nothing)

    Compute Tor_s(Rop, L) for 0 <= s <= df.maxdeg.
    `dim` above this range throws `ArgumentError` rather than treating an
    uncomputed group as zero. Negative Tor degrees have dimension zero.

    - Rop is a P^op-module (right module over P).
    - L is a P-module.

    df.model selects the computational model for Tor:
    - :first (or :auto): resolve Rop and tensor with L.
    - :second: resolve L and tensor with Rop.

    Cheap-first workflow
    - Start with `tor_summary(T)`, `nonzero_degrees(T)`, and
      `degree_dimensions(T)`.
    - Ask for `basis(T, s)` or `representative(T, s, ...)` only when you need
      explicit chain-level representatives.

    You may optionally supply a projective resolution via keyword `res`.
    It must include terms through degree `df.maxdeg+1`, providing the incoming
    boundary in the last requested homology group. `df.maxdeg` always controls
    the returned degree range, including when a longer resolution is supplied.
    The supplied coefficients are checked against the stalk maps through
    degree `df.maxdeg+1`.
    """
    function Tor(Rop::PModule{K}, L::PModule{K}, df::DerivedFunctorOptions;
                 res=nothing,
                 cache::Union{Nothing,ResolutionCache}=nothing) where {K}
        model = df.model === :auto ? :first : df.model
        model in (:first, :second) || throw(ArgumentError("Tor: model must be :auto, :first, or :second."))
        _validate_native_derived_options(df, "Tor", model)
        maxlen = _required_resolution_length(df.maxdeg)
        cache_key = cache === nothing || res !== nothing ? nothing : _resolution_key3(Rop, L, df.maxdeg)

        if res !== nothing && !(res isa ProjectiveResolution{K})
            error("Tor: res must be ProjectiveResolution{K} or nothing, got $(typeof(res))")
        end

        @assert poset_equal_opposite(Rop.Q, L.Q)
        first = model === :first
        resolved, fixed = first ? (Rop, L) : (L, Rop)
        result_type = first ? TorSpace{K} : TorSpaceSecond{K}
        if cache_key !== nothing
            lookup = first ? _cache_tor_first_get : _cache_tor_second_get
            cached = lookup(cache, cache_key, result_type)
            cached === nothing || return cached
        end
        threads = Threads.nthreads() > 1
        if res === nothing
            res = projective_resolution(resolved, ResolutionOptions(maxlen=maxlen); threads, cache)
        else
            @assert _same_pmodule(res.M, resolved)
            _check_projective_coordinates(res, maxlen)
        end
        T = _tor_from_resolution(result_type, res, fixed, df.maxdeg; threads)
        cache_key === nothing && return T
        store! = first ? _cache_tor_first_store! : _cache_tor_second_store!
        return store!(cache, cache_key, T)
    end

    # -------------------------------------------------------------------------
    # Graded-space API for Tor objects
    # -------------------------------------------------------------------------

    const _TorModel{K} = Union{TorSpace{K},TorSpaceSecond{K}}

    dim(T::_TorModel, s::Int) = _derived_dimension(T.homol, s)
    cycles(T::_TorModel, s::Int) = T.homol[s+1].Z
    boundaries(T::_TorModel, s::Int) = T.homol[s+1].B

    """Return a list of cycle representatives for a basis of Tor in degree s."""
    basis(T::_TorModel, s::Int) = _representative_columns(ChainComplexes.basis(T.homol[s+1]))

    """Lift the given coordinates to a cycle in degree s of the tensor complex."""
    representative(T::_TorModel{K}, s::Int, coords::AbstractVector) where {K} =
        ChainComplexes.homology_representative(T.homol[s+1], Vector{K}(coords))

    """Return the homology coordinates of a cycle in degree s of the tensor complex."""
    coordinates(T::_TorModel{K}, s::Int, z::AbstractVector) where {K} =
        vec(ChainComplexes.homology_coordinates(T.homol[s+1], Vector{K}(z)))

    """
        degree_range(E::ExtSpaceProjective) -> UnitRange{Int}
    """
    degree_range(E::ExtSpaceProjective) = E.tmin:E.tmax

    """
        degree_range(E::ExtSpaceInjective) -> UnitRange{Int}
    """
    degree_range(E::ExtSpaceInjective) = E.tmin:E.tmax

    """
        degree_range(E::ExtSpace) -> UnitRange{Int}
    """
    degree_range(E::ExtSpace) = E.tmin:E.tmax

    """
        degree_range(T::TorSpace) -> UnitRange{Int}
    """
    degree_range(T::TorSpace) = 0:(length(T.homol) - 1)

    """
        degree_range(T::TorSpaceSecond) -> UnitRange{Int}
    """
    degree_range(T::TorSpaceSecond) = 0:(length(T.homol) - 1)


        """
        degree_range(H::HomSpace) -> UnitRange{Int}

    HomSpace is ungraded, viewed as concentrated in degree 0.
    """
    degree_range(H::HomSpace) = 0:0

    """
        dim(H::HomSpace, t::Int) -> Int

    Only `t == 0` is valid.
    """
    function dim(H::HomSpace, t::Int)
        t == 0 || throw(DomainError(t, "HomSpace is concentrated in degree 0"))
        return dim(H)
    end

    """
        basis(H::HomSpace, t::Int)

    Only `t == 0` is valid.
    """
    function basis(H::HomSpace, t::Int)
        t == 0 || throw(DomainError(t, "HomSpace is concentrated in degree 0"))
        return basis(H)
    end

    function coordinates(H::HomSpace, t::Int, f::PMorphism)
        t == 0 || throw(DomainError(t, "HomSpace is concentrated in degree 0"))
        return coordinates(H, f)
    end

    function representative(H::HomSpace, t::Int, x::Union{Int,AbstractVector})
        t == 0 || throw(DomainError(t, "HomSpace is concentrated in degree 0"))
        return representative(H, x)
    end

    @inline source_module(H::HomSpace) = H.dom
    @inline target_module(H::HomSpace) = H.cod

    @inline source_module(E::ExtSpaceProjective) = E.M
    @inline target_module(E::ExtSpaceProjective) = E.N

    @inline source_module(E::ExtSpaceInjective) = E.M
    @inline target_module(E::ExtSpaceInjective) = E.N

    @inline source_module(E::ExtSpace) = E.M
    @inline target_module(E::ExtSpace) = E.N

    @inline source_module(T::TorSpace) = T.resRop.M
    @inline target_module(T::TorSpace) = T.L

    @inline source_module(T::TorSpaceSecond) = T.Rop
    @inline target_module(T::TorSpaceSecond) = T.resL.M

    @inline function _nonzero_degrees_impl(space)
        return [t for t in degree_range(space) if dim(space, t) != 0]
    end

    @inline function _degree_dimensions_impl(space)
        out = Dict{Int,Int}()
        for t in degree_range(space)
            d = dim(space, t)
            d == 0 || (out[t] = d)
        end
        return out
    end

    @inline nonzero_degrees(H::HomSpace) = dim(H) == 0 ? Int[] : [0]
    @inline degree_dimensions(H::HomSpace) = dim(H) == 0 ? Dict{Int,Int}() : Dict(0 => dim(H))

    @inline nonzero_degrees(E::ExtSpaceProjective) = _nonzero_degrees_impl(E)
    @inline degree_dimensions(E::ExtSpaceProjective) = _degree_dimensions_impl(E)

    @inline nonzero_degrees(E::ExtSpaceInjective) = _nonzero_degrees_impl(E)
    @inline degree_dimensions(E::ExtSpaceInjective) = _degree_dimensions_impl(E)

    @inline nonzero_degrees(E::ExtSpace) = _nonzero_degrees_impl(E)
    @inline degree_dimensions(E::ExtSpace) = _degree_dimensions_impl(E)

    @inline nonzero_degrees(T::TorSpace) = _nonzero_degrees_impl(T)
    @inline degree_dimensions(T::TorSpace) = _degree_dimensions_impl(T)

    @inline nonzero_degrees(T::TorSpaceSecond) = _nonzero_degrees_impl(T)
    @inline degree_dimensions(T::TorSpaceSecond) = _degree_dimensions_impl(T)

    @inline total_dimension(H::HomSpace) = dim(H)
    @inline total_dimension(E::ExtSpaceProjective) = sum(values(degree_dimensions(E)))
    @inline total_dimension(E::ExtSpaceInjective) = sum(values(degree_dimensions(E)))
    @inline total_dimension(E::ExtSpace) = sum(values(degree_dimensions(E)))
    @inline total_dimension(T::TorSpace) = sum(values(degree_dimensions(T)))
    @inline total_dimension(T::TorSpaceSecond) = sum(values(degree_dimensions(T)))

    """
        hom_summary(H) -> NamedTuple

    Report the dimension, algorithm and number of variables. The count of
    cached basis morphisms and the presence of the complete basis matrix
    are independent. This call constructs neither.
    """
    function hom_summary(H::HomSpace)
        count, matrix = lock(H.lock) do
            B = getfield(H, :basis)
            (B === nothing ? 0 : length(B.entries), getfield(H, :basis_matrix) !== nothing)
        end
        return (
            kind=:hom_space,
            algorithm=H.algorithm,
            variables=H.variables,
            provenance=provenance(H),
            field=H.dom.field,
            nvertices=nvertices(H.dom.Q),
            dimension=dim(H),
            degree_range=degree_range(H),
            basis_cached=count > 0,
            cached_morphisms=count,
            basis_matrix_cached=matrix,
            source_total_dim=sum(H.dom.dims),
            target_total_dim=sum(H.cod.dims),
        )
    end

    @inline function _ext_summary_impl(kind::Symbol, model::Symbol, E)
        return (
            kind=kind,
            model=model,
            provenance=provenance(E),
            field=source_module(E).field,
            nvertices=nvertices(source_module(E).Q),
            degree_range=degree_range(E),
            nonzero_degrees=Tuple(nonzero_degrees(E)),
            degree_dimensions=degree_dimensions(E),
            total_dimension=total_dimension(E),
        )
    end

    """
        ext_summary(E) -> NamedTuple

    Cheap-first summary of an Ext container.

    This reports the chosen model, graded support, and graded dimensions
    without forcing bases, representatives, or comparison isomorphisms.
    `provenance` identifies the actual category `Rep_k(P)`. Changing a
    resolution model does not change `P`; changing an encoding generally does.

    Start with this, `nonzero_degrees(E)`, and `degree_dimensions(E)` before
    asking for explicit classes or comparison data.
    """
    @inline ext_summary(E::ExtSpaceProjective) = _ext_summary_impl(:ext_space, :projective, E)
    @inline ext_summary(E::ExtSpaceInjective) = _ext_summary_impl(:ext_space, :injective, E)
    @inline ext_summary(E::ExtSpace) = _ext_summary_impl(:ext_space, :unified, E)

    @inline function _tor_summary_impl(kind::Symbol, model::Symbol, T)
        return (
            kind=kind,
            model=model,
            provenance=provenance(T),
            field=source_module(T).field,
            nvertices=nvertices(source_module(T).Q),
            degree_range=degree_range(T),
            nonzero_degrees=Tuple(nonzero_degrees(T)),
            degree_dimensions=degree_dimensions(T),
            total_dimension=total_dimension(T),
        )
    end

    """
        tor_summary(T) -> NamedTuple

    Cheap-first summary of a Tor container.

    This reports the chosen Tor model, graded support, and graded dimensions
    without forcing representatives or chain-level coordinates.
    `provenance.base_poset` is the left module's poset; the right module lives
    on its opposite. Both module arguments are covariant as arguments of Tor.

    Start with this, `nonzero_degrees(T)`, and `degree_dimensions(T)` before
    asking for explicit Tor classes or chain-level data.
    """
    @inline tor_summary(T::TorSpace) = _tor_summary_impl(:tor_space, :first, T)
    @inline tor_summary(T::TorSpaceSecond) = _tor_summary_impl(:tor_space, :second, T)

    """
        underlying_ext_space(E)

    Return the additive Ext-space object underlying `E`.

    For projective, injective, and unified Ext models this returns the object
    itself; the accessor exists so user code can treat thin wrapper objects and
    direct Ext containers uniformly.
    """
    @inline underlying_ext_space(E::ExtSpaceProjective) = E
    @inline underlying_ext_space(E::ExtSpaceInjective) = E
    @inline underlying_ext_space(E::ExtSpace) = E

    function Base.show(io::IO, H::HomSpace)
        d = hom_summary(H)
        print(io, "HomSpace(field=", d.field, ", dimension=", d.dimension, ")")
    end

    function Base.show(io::IO, ::MIME"text/plain", H::HomSpace)
        d = hom_summary(H)
        print(io, "HomSpace",
              "\n  field: ", d.field,
              "\n  nvertices: ", d.nvertices,
              "\n  degree_range: ", repr(d.degree_range),
              "\n  dimension: ", d.dimension,
              "\n  cached_morphisms: ", d.cached_morphisms,
              "\n  basis_matrix_cached: ", d.basis_matrix_cached,
              "\n  source_total_dim: ", d.source_total_dim,
              "\n  target_total_dim: ", d.target_total_dim)
    end

    function Base.show(io::IO, E::ExtSpaceProjective)
        d = ext_summary(E)
        print(io, "ExtSpaceProjective(field=", d.field,
              ", nonzero_degrees=", repr(d.nonzero_degrees), ")")
    end

    function Base.show(io::IO, ::MIME"text/plain", E::ExtSpaceProjective)
        d = ext_summary(E)
        print(io, "ExtSpaceProjective",
              "\n  field: ", d.field,
              "\n  nvertices: ", d.nvertices,
              "\n  degree_range: ", repr(d.degree_range),
              "\n  nonzero_degrees: ", repr(d.nonzero_degrees),
              "\n  degree_dimensions: ", repr(d.degree_dimensions),
              "\n  total_dimension: ", d.total_dimension)
    end

    function Base.show(io::IO, E::ExtSpaceInjective)
        d = ext_summary(E)
        print(io, "ExtSpaceInjective(field=", d.field,
              ", nonzero_degrees=", repr(d.nonzero_degrees), ")")
    end

    function Base.show(io::IO, ::MIME"text/plain", E::ExtSpaceInjective)
        d = ext_summary(E)
        print(io, "ExtSpaceInjective",
              "\n  field: ", d.field,
              "\n  nvertices: ", d.nvertices,
              "\n  degree_range: ", repr(d.degree_range),
              "\n  nonzero_degrees: ", repr(d.nonzero_degrees),
              "\n  degree_dimensions: ", repr(d.degree_dimensions),
              "\n  total_dimension: ", d.total_dimension)
    end

    function Base.show(io::IO, T::TorSpace)
        d = tor_summary(T)
        print(io, "TorSpace(model=:first, nonzero_degrees=", repr(d.nonzero_degrees), ")")
    end

    function Base.show(io::IO, ::MIME"text/plain", T::TorSpace)
        d = tor_summary(T)
        print(io, "TorSpace",
              "\n  model: ", d.model,
              "\n  field: ", d.field,
              "\n  nvertices: ", d.nvertices,
              "\n  degree_range: ", repr(d.degree_range),
              "\n  nonzero_degrees: ", repr(d.nonzero_degrees),
              "\n  degree_dimensions: ", repr(d.degree_dimensions),
              "\n  total_dimension: ", d.total_dimension)
    end

    """
        underlying_tor_space(T)

    Return the additive Tor-space object underlying `T`.

    For both first- and second-argument Tor models this returns the object
    itself; the accessor exists so user code can treat Tor containers and Tor
    algebras uniformly.
    """
    @inline underlying_tor_space(T::TorSpace) = T

    function Base.show(io::IO, T::TorSpaceSecond)
        d = tor_summary(T)
        print(io, "TorSpaceSecond(model=:second, nonzero_degrees=", repr(d.nonzero_degrees), ")")
    end

    function Base.show(io::IO, ::MIME"text/plain", T::TorSpaceSecond)
        d = tor_summary(T)
        print(io, "TorSpaceSecond",
              "\n  model: ", d.model,
              "\n  field: ", d.field,
              "\n  nvertices: ", d.nvertices,
              "\n  degree_range: ", repr(d.degree_range),
              "\n  nonzero_degrees: ", repr(d.nonzero_degrees),
              "\n  degree_dimensions: ", repr(d.degree_dimensions),
              "\n  total_dimension: ", d.total_dimension)
    end

    @inline underlying_tor_space(T::TorSpaceSecond) = T

end
