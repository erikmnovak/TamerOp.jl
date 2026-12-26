# A feature map acts on one barcode. Resolve common grids before processing
# any slice so that every component has the same meaning on every line.
struct _LandscapeMap
    kmax::Int
    tgrid::Vector{Float64}
end

(f::_LandscapeMap)(bar) =
    _landscape_feature_vector(persistence_landscape(bar; kmax=f.kmax, tgrid=f.tgrid))

function _slice_feature_map(bars, featurizer;
        kmax::Int=5, tgrid=nothing, tgrid_nsteps::Int=401,
        sil_weighting=:persistence, sil_p::Real=1, sil_normalize::Bool=true,
        img_xgrid=nothing, img_ygrid=nothing, img_birth_range=nothing, img_pers_range=nothing,
        img_nbirth::Int=20, img_npers::Int=20, img_sigma::Real=1.0,
        img_coords::Symbol=:birth_persistence, img_weighting=:persistence,
        img_p::Real=1, img_normalize::Symbol=:none,
        entropy_normalize::Bool=true, entropy_weighting=:persistence, entropy_p::Real=1,
        summary_fields=_DEFAULT_BARCODE_SUMMARY_FIELDS, summary_normalize_entropy::Bool=true)
    if featurizer === :landscape || featurizer === :silhouette
        times = tgrid === nothing ? _default_tgrid_from_barcodes(bars; nsteps=tgrid_nsteps) :
            _clean_tgrid(tgrid)
        featurizer === :landscape && return _LandscapeMap(kmax, times)
        return bar -> Float64[persistence_silhouette(bar; tgrid=times,
            weighting=sil_weighting, p=sil_p, normalize=sil_normalize)...]
    elseif featurizer === :image
        xgrid, ygrid = _default_image_grids_from_barcodes(bars;
            img_coords, img_xgrid, img_ygrid, img_birth_range, img_pers_range, img_nbirth, img_npers)
        return bar -> _image_feature_vector(persistence_image(bar; xgrid, ygrid,
            sigma=img_sigma, coords=img_coords, weighting=img_weighting, p=img_p,
            normalize=img_normalize))
    elseif featurizer === :entropy
        return bar -> Float64[barcode_entropy(bar; normalize=entropy_normalize,
            weighting=entropy_weighting, p=entropy_p)]
    elseif featurizer === :summary
        return bar -> _barcode_summary_vector(bar; fields=summary_fields,
            normalize_entropy=summary_normalize_entropy)
    elseif featurizer isa Function
        return bar -> _as_feature_vector(featurizer(bar))
    end
    throw(ArgumentError("slice_features: unknown featurizer $featurizer"))
end

function _map_slice_features(feature::F, bars; threads::Bool) where F
    vectors = Array{Vector{Float64}}(undef, size(bars))
    _foreach_workchunk(length(bars); threads) do indices, _
        for i in indices
            vectors[i] = feature(bars[i])
        end
    end
    return vectors
end

# The invariant API preserves the axes of the input slices. The feature
# table supplies its own stacking function to place values in named columns.
function _stack_slice_features(vectors)
    width = length(first(vectors))
    out = Array{Float64}(undef, size(vectors)..., width)
    for i in CartesianIndices(vectors), k in 1:width
        out[i, k] = vectors[i][k]
    end
    return out
end

function _aggregate_feature_vectors(vectors, weights; aggregate::Symbol=:mean,
        unwrap_scalar::Bool=true, width=nothing, stack=_stack_slice_features)
    isempty(vectors) && throw(ArgumentError("slice_features: empty feature list"))
    axes(vectors) == axes(weights) || throw(DimensionMismatch("slice weights must align with features"))
    width = something(width, length(first(vectors)))
    all(v -> length(v) == width, vectors) ||
        throw(DimensionMismatch("slice_features: feature length mismatch"))
    if aggregate === :stack
        return unwrap_scalar && width == 1 ? map(first, vectors) : stack(vectors)
    end
    aggregate in (:sum, :mean) ||
        throw(ArgumentError("slice_features: aggregate must be :mean, :sum, or :stack"))

    total = zeros(Float64, width)
    # Visit offsets within each direction in the same order as the table.
    # A vector of explicit slices has a singleton second axis.
    for i in axes(vectors, 1), j in axes(vectors, 2)
        w = weights[i, j]
        iszero(w) && continue
        v = vectors[i, j]
        for k in eachindex(v)
            total[k] += w * v[k]
        end
    end
    if aggregate === :mean
        mass = sum(weights)
        mass > 0 || throw(ArgumentError("slice_features: total weight is zero"))
        total ./= mass
    end
    return unwrap_scalar && width == 1 ? only(total) : total
end

function _slice_features(data::SliceBarcodesResult, threads, cache=nothing, plan=nothing;
        featurizer=:landscape, aggregate::Symbol=:mean, unwrap_scalar::Bool=true, kwargs...)
    bars = data.barcodes
    feature = _slice_feature_map(bars, featurizer; kwargs...)
    vectors = if feature isa _LandscapeMap && cache !== nothing &&
                 _SLICE_USE_LANDSCAPE_FEATURE_CACHE[] && bars isa PackedBarcodeGrid{PackedFloatBarcode}
        flat = _landscape_feature_cache(cache, plan, bars, feature.tgrid, feature.kmax; threads)
        reshape(flat, size(bars))
    else
        _map_slice_features(feature, bars; threads)
    end
    out = _aggregate_feature_vectors(vectors, data.weights; aggregate, unwrap_scalar)
    return _slice_features_result(out, data.weights; featurizer, aggregate)
end

"""
    slice_features(M, slices; featurizer=:landscape, aggregate=:mean, ...) -> SliceFeaturesResult
    slice_features(M, plan::CompiledSlicePlan; kwargs...) -> SliceFeaturesResult
    slice_features(M, pi; directions, offsets, kwargs...) -> SliceFeaturesResult

Apply a feature map to each slice barcode, then combine the vectors. A
landscape or image uses the same sampling grid on every slice. Supply the
slices explicitly, reuse a compiled plan, or choose lines in the parameter
space using directions and offsets.

Choose `:landscape`, `:silhouette`, `:image`, `:entropy` or `:summary` as the
`featurizer`. A custom function can return a real number or a vector of the
same length for every barcode.

Use `aggregate=:mean` for the weighted average or `:sum` for the weighted
sum. Weights are normalized by default. Set `normalize_weights=false` to
retain their scale.

With `aggregate=:stack`, explicit slices give an array indexed by slice and
feature. Geometric slices and compiled plans give an array indexed by
direction, offset and feature. If the feature has one component, the final
axis is dropped and a mean or sum returns a scalar. Set `unwrap_scalar=false`
to keep the feature axis.

Returns a [`SliceFeaturesResult`](@ref). Use [`slice_features`](@ref) on the
result for the feature payload and [`slice_weights`](@ref) for the aligned
slice weights.
"""
function slice_features(M::PModule, slices::AbstractVector; default_weight::Real=1.0,
        normalize_weights::Bool=true, threads::Bool=Threads.nthreads() > 1, kwargs...)
    data = slice_barcodes(M, slices; default_weight, normalize_weights, threads, packed=true)
    return _slice_features(data, threads; kwargs...)
end

slice_features(M::PModule, chain::AbstractVector{Int}; kwargs...) =
    slice_features(M, [chain]; kwargs...)

function slice_features(M::PModule, plan::CompiledSlicePlan; normalize_weights::Bool=true,
        threads::Bool=Threads.nthreads() > 1, kwargs...)
    data = slice_barcodes(M, plan; packed=true, threads)
    weights = _prepare_slice_weights!(data.weights, normalize_weights)
    weighted = SliceBarcodesResult(data.barcodes, weights, data.dirs, data.offs)
    return _slice_features(weighted, threads, module_cache(M), plan; kwargs...)
end

function slice_features(M::PModule, pi; opts::InvariantOptions=InvariantOptions(),
        directions=nothing, offsets=nothing, featurizer=:landscape, aggregate::Symbol=:mean,
        normalize_weights::Bool=true, unwrap_scalar::Bool=true, threads::Bool=Threads.nthreads() > 1,
        tmin::Union{Real,Nothing}=nothing, tmax::Union{Real,Nothing}=nothing, nsteps::Int=401,
        kmin=nothing, kmax_param=nothing, strict::Bool=true, drop_unknown::Bool=true,
        dedup::Bool=true, normalize_dirs::Symbol=:none, direction_weight::Symbol=:none,
        offset_weights=nothing, cache::Union{Nothing,SlicePlanCache}=nothing,
        kmax::Int=5, tgrid=nothing, tgrid_nsteps::Int=401,
        sil_weighting=:persistence, sil_p::Real=1, sil_normalize::Bool=true,
        img_xgrid=nothing, img_ygrid=nothing, img_birth_range=nothing, img_pers_range=nothing,
        img_nbirth::Int=20, img_npers::Int=20, img_sigma::Real=1.0,
        img_coords::Symbol=:birth_persistence, img_weighting=:persistence,
        img_p::Real=1, img_normalize::Symbol=:none,
        entropy_normalize::Bool=true, entropy_weighting=:persistence, entropy_p::Real=1,
        summary_fields=_DEFAULT_BARCODE_SUMMARY_FIELDS, summary_normalize_entropy::Bool=true,
        slice_kwargs...)
    resolved = InvariantOptions(; axes=opts.axes, axes_policy=opts.axes_policy,
        max_axis_len=opts.max_axis_len, box=opts.box, threads=opts.threads,
        strict=something(opts.strict, strict), pl_mode=opts.pl_mode)
    data = slice_barcodes(M, pi; opts=resolved, directions, offsets, tmin, tmax, nsteps,
        kmin, kmax_param, drop_unknown, dedup, normalize_dirs, direction_weight,
        offset_weights, normalize_weights, threads, cache, packed=true, slice_kwargs...)
    return _slice_features(data, threads; featurizer, aggregate, unwrap_scalar,
        kmax, tgrid, tgrid_nsteps, sil_weighting, sil_p, sil_normalize,
        img_xgrid, img_ygrid, img_birth_range, img_pers_range, img_nbirth, img_npers,
        img_sigma, img_coords, img_weighting, img_p, img_normalize,
        entropy_normalize, entropy_weighting, entropy_p, summary_fields, summary_normalize_entropy)
end
