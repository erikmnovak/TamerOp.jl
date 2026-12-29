# hom_ext_engine.jl -- low-level Hom/Ext engine kernels

"""
    module HomExtEngine

Low-level routines for Hom/Ext computations from indicator resolutions.

Public API:
- build_hom_tot_complex
- build_hom_bicomplex_data
- ext_dims_via_resolutions
- pi0_count
"""
module HomExtEngine
    # -----------------------------------------------------------------------------
    # Hom/Ext via indicator resolutions
    # -----------------------------------------------------------------------------

    using SparseArrays
    using ...CoreModules: ResolutionCache, HomBicomplexPayload, _StructuralCacheKey, _foreach_workchunk
    using ...FieldLinAlg
    using ...FiniteFringe: AbstractPoset, Upset, Downset, nvertices, poset_equal,
                           _cover_undirected_adjacency, _component_labels
    using ...IndicatorTypes: UpsetPresentation, DownsetCopresentation
    using ...IndicatorResolutions: UpsetResolutionResult, DownsetResolutionResult,
                                   IndicatorResolutionsResult, resolution_modules,
                                   resolution_maps, augmentation, coaugmentation
    using ...ChainComplexes: DoubleComplex, _total_complex_with_blocks, _cohomology_dims

    # Keep the ordered masks and sparse coordinates independent of caller storage.
    # Snapshot the CSC arrays directly so a large sparse map stays sparse in the key.
    _sparse_snapshot(d) = (size(d), copy(d.colptr), copy(rowvals(d)), copy(nonzeros(d)))

    function _hom_bicomplex_cache_key(::Type{K}, F, dF, E, dE, through) where {K}
        snapshot = (K, first(F).P, through,
                    [[copy(u.mask) for u in f.U0] for f in F],
                    [[copy(d.mask) for d in e.D0] for e in E],
                    map(_sparse_snapshot, dF), map(_sparse_snapshot, dE))
        return _StructuralCacheKey(hash(snapshot), snapshot)
    end

    # A basis vector of Hom(k[U], k[D]) is the indicator of a component of
    # U intersect D. Each copy of a repeated summand has its own offset.
    struct _HomSummand
        offset::Int
        labels::Vector{Int}
        representatives::Vector{Int}
    end

    function _hom_basis(adj, components, upsets, downsets)
        basis = Matrix{_HomSummand}(undef, length(upsets), length(downsets))
        offset = 0
        for (j, D) in enumerate(downsets), (i, U) in enumerate(upsets)
            labels, reps = get!(components, (U.mask, D.mask)) do
                _component_labels(adj, U.mask .& D.mask)
            end
            basis[i,j] = _HomSummand(offset, labels, reps)
            offset += length(reps)
        end
        return basis, offset
    end

    # A target component lies in one source component. Read the source label
    # at its representative to get the unique column of the restriction.
    function _hom_differential(source, target, d::SparseMatrixCSC{K,Int},
                               rows, cols, sign=one(K)) where {K}
        I, J, V = Int[], Int[], K[]
        for j in axes(d, 2), p in nzrange(d, j)
            c = sign * nonzeros(d)[p]
            iszero(c) && continue
            i = rowvals(d)[p]
            for (s, t) in zip(source[j], target[i])
                for (k, v) in enumerate(t.representatives)
                    label = s.labels[v]
                    iszero(label) && throw(ArgumentError("Target component lies outside the source intersection."))
                    push!(I, t.offset + k)
                    push!(J, s.offset + label)
                    push!(V, c)
                end
            end
        end
        return sparse(I, J, V, rows, cols)
    end

    function _check_indicator_maps(terms, maps, summands, P)
        length(maps) == length(terms) - 1 ||
            throw(ArgumentError("Expected one differential between consecutive indicator terms."))
        all(t -> poset_equal(t.P, P), terms) ||
            throw(ArgumentError("Indicator terms must belong to the same poset."))
        for i in eachindex(maps)
            shape = (length(summands(terms[i+1])), length(summands(terms[i])))
            size(maps[i]) == shape ||
                throw(DimensionMismatch("Indicator differential $i has size $(size(maps[i])), expected $shape."))
        end
    end

    function _assemble_hom_bicomplex(::Type{K}, F, dF, E, dE, through, threads) where {K}
        adj = _cover_undirected_adjacency(first(F).P)
        # For dimensions we need only the triangle a+b <= through. The quotient
        # by higher degrees has zero spaces beyond that diagonal.
        m, n = min(length(F), through+1), min(length(E), through+1)
        dims = zeros(Int, m, n)
        bases = Matrix{Matrix{_HomSummand}}(undef, m, n)
        indices = CartesianIndices(dims)
        _foreach_workchunk(length(indices); threads) do chunk, _
            components = Dict{Tuple{BitVector,BitVector},Tuple{Vector{Int},Vector{Int}}}()
            for k in chunk
                i, j = Tuple(indices[k])
                i+j-2 <= through || continue
                bases[i,j], dims[i,j] = _hom_basis(adj, components, F[i].U0, E[j].D0)
            end
        end

        dv = Matrix{SparseMatrixCSC{K,Int}}(undef, m, n)
        dh = similar(dv)
        _foreach_workchunk(length(indices); threads) do chunk, _
            for k in chunk
                i, j = Tuple(indices[k])
                cols = dims[i,j]
                # Columns of the basis table fix D, rows fix U. Postcomposition
                # changes D. Precomposition changes U and carries (-1)^b.
                if j < n && i+j-2 < through
                    dv[i,j] = _hom_differential(eachcol(bases[i,j]), eachcol(bases[i,j+1]),
                                                dE[j], dims[i,j+1], cols)
                else
                    dv[i,j] = spzeros(K, 0, cols)
                end
                if i < m && i+j-2 < through
                    sign = isodd(j-1) ? -one(K) : one(K)
                    dh[i,j] = _hom_differential(eachrow(bases[i,j]), eachrow(bases[i+1,j]),
                                                dF[i], dims[i+1,j], cols, sign)
                else
                    dh[i,j] = spzeros(K, 0, cols)
                end
            end
        end
        return DoubleComplex{K}(0, m-1, 0, n-1, dims, dv, dh)
    end

    function _hom_bicomplex(F::AbstractVector{<:UpsetPresentation{K}}, dF::Vector{SparseMatrixCSC{K,Int}},
                            E::AbstractVector{<:DownsetCopresentation{K}}, dE::Vector{SparseMatrixCSC{K,Int}};
                            threads::Bool, cache::Union{Nothing,ResolutionCache}=nothing,
                            through::Int=length(F)+length(E)-2) where {K}
        (isempty(F) || isempty(E)) && throw(ArgumentError("Both resolutions need a degree zero term."))
        P = first(F).P
        _check_indicator_maps(F, dF, f -> f.U0, P)
        _check_indicator_maps(E, dE, e -> e.D0, P)
        cache === nothing && return _assemble_hom_bicomplex(K, F, dF, E, dE, through, threads)
        key = _hom_bicomplex_cache_key(K, F, dF, E, dE, through)
        hit = lock(cache.lock) do
            get(cache.hom_bicomplex, key, nothing)
        end
        hit === nothing || return hit.value
        dc = _assemble_hom_bicomplex(K, F, dF, E, dE, through, threads)
        return lock(cache.lock) do
            get!(cache.hom_bicomplex, key, HomBicomplexPayload(dc)).value
        end
    end

    """
        build_hom_bicomplex_data(F, dF, E, dE; threads=false, cache=nothing)

    Return the dimensions and the vertical and horizontal differentials of
    `Hom(F_a, E^b)`. Postcomposition with `dE` acts vertically. Precomposition
    with `dF` carries the sign `(-1)^b`, so the total differential is their sum.

    The cache distinguishes changes to either differential and to the ordered
    indicator supports. Treat cached results as read-only.
    """
    function build_hom_bicomplex_data(F, dF, E, dE; threads::Bool=false, cache=nothing)
        dc = _hom_bicomplex(F, dF, E, dE; threads, cache)
        return dc.dims, dc.dv, dc.dh
    end

    function _hom_total(F, dF, E, dE, through; threads)
        dc = _hom_bicomplex(F, dF, E, dE; threads, through)
        return first(_total_complex_with_blocks(dc; tmax=through))
    end

    """
        build_hom_tot_complex(F, dF, E, dE; threads=false) -> (dims, differentials)

    Totalize the entire supplied Hom bicomplex. Within each total degree the
    summands occur in increasing order of the upset resolution degree.
    """
    function build_hom_tot_complex(F, dF, E, dE; threads::Bool=false)
        total = _hom_total(F, dF, E, dE, length(F)+length(E)-2; threads)
        return total.dims, total.d
    end

    # Terminal exactness for genuine indicator resolutions. Raw one-term
    # arrays omit the augmentation, so their completion cannot be inferred.
    function _indicator_resolution_is_complete(F::AbstractVector{<:UpsetPresentation}, dF)
        isempty(last(F).U0) && return true
        isempty(dF) && return false
        for v in 1:nvertices(first(F).P)
            rows = findall(u -> u.mask[v], last(F).U0)
            isempty(rows) && continue
            cols = findall(u -> u.mask[v], F[end - 1].U0)
            FieldLinAlg.rank_restricted(last(dF), rows, cols) == length(rows) || return false
        end
        return true
    end

    function _indicator_resolution_is_complete(E::AbstractVector{<:DownsetCopresentation}, dE)
        isempty(last(E).D0) && return true
        isempty(dE) && return false
        for v in 1:nvertices(first(E).P)
            rows = findall(d -> d.mask[v], last(E).D0)
            isempty(rows) && continue
            cols = findall(d -> d.mask[v], E[end - 1].D0)
            FieldLinAlg.rank_restricted(last(dE), rows, cols) == length(rows) || return false
        end
        return true
    end

    function _indicator_resolution_is_complete(res::UpsetResolutionResult)
        if isempty(resolution_maps(res))
            d = augmentation(res)
            return all(v -> FieldLinAlg.rank(d.comps[v]) == d.dom.dims[v], eachindex(d.dom.dims))
        end
        return _indicator_resolution_is_complete(resolution_modules(res), resolution_maps(res))
    end

    function _indicator_resolution_is_complete(res::DownsetResolutionResult)
        if isempty(resolution_maps(res))
            d = coaugmentation(res)
            return all(v -> FieldLinAlg.rank(d.comps[v]) == d.cod.dims[v], eachindex(d.cod.dims))
        end
        return _indicator_resolution_is_complete(resolution_modules(res), resolution_maps(res))
    end

    function _certified_indicator_ext_maxdeg(A::Int, B::Int, completeF::Bool, completeE::Bool)
        return min(A + B, completeF ? A + B : A - 1, completeE ? A + B : B - 1)
    end

    """
        ext_dims_via_resolutions(res::IndicatorResolutionsResult; threads=false)
        ext_dims_via_resolutions(F, dF, E, dE; threads=false) -> Dict{Int,Int}

    Compute Ext dimensions from projective/injective indicator resolutions
    (in particular, the principal-indicator resolutions built by this package).
    Certification here concerns the truncation boundary; it assumes the inputs
    are resolutions by projective/injective modules. An unfinished
    resolution ending in degree `L` certifies only total degrees below `L`.
    Only stored, certified degrees are returned; an omitted dictionary key
    does not assert vanishing.

    Prefer the typed paired result: it retains (co)augmentations needed to
    certify a one-term resolution. Raw one-term arrays cannot establish
    completion. To study the entire explicitly truncated total complex, use
    `build_hom_tot_complex` and the ChainComplexes cohomology interface instead.
    """
    function ext_dims_via_resolutions(F::AbstractVector{<:UpsetPresentation{K}},
                                    dF::Vector{SparseMatrixCSC{K,Int}},
                                    E::AbstractVector{<:DownsetCopresentation{K}},
                                    dE::Vector{SparseMatrixCSC{K,Int}};
                                    threads::Bool=false) where {K}
        completeF = _indicator_resolution_is_complete(F, dF)
        completeE = _indicator_resolution_is_complete(E, dE)
        tmax = _certified_indicator_ext_maxdeg(length(F) - 1, length(E) - 1, completeF, completeE)
        return _ext_dims_on_certified_range(F, dF, E, dE, tmax; threads=threads)
    end

    function ext_dims_via_resolutions(res::IndicatorResolutionsResult; threads::Bool=false)
        F, dF, E, dE = res
        tmax = _certified_indicator_ext_maxdeg(length(F) - 1, length(E) - 1,
            _indicator_resolution_is_complete(res.upset), _indicator_resolution_is_complete(res.downset))
        return _ext_dims_on_certified_range(F, dF, E, dE, tmax; threads=threads)
    end

    function _ext_dims_on_certified_range(F, dF, E, dE, tmax::Int; threads::Bool=false)
        tmax < 0 && return Dict{Int,Int}()
        # The last reported group still needs its outgoing differential.
        through = min(tmax + 1, length(F) + length(E) - 2)
        total = _hom_total(F, dF, E, dE, through; threads)
        dims = _cohomology_dims(total, threads)
        return Dict(t => dims[t+1] for t in 0:tmax)
    end

    """
        pi0_count(P, U, D) -> Int

    Count connected components of the intersection in the undirected Hasse graph.
    """
    function pi0_count(P::AbstractPoset, U::Upset, D::Downset)
        _, reps = _component_labels(_cover_undirected_adjacency(P), U.mask .& D.mask)
        return length(reps)
    end

end # module HomExtEngine
