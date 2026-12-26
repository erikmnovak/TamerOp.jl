# Resolve geometry and sampling once. The same request identifies work in
# a composite and the compiled plan that can be reused on later calls.
struct _SliceRequest{O,P}
    options::O
    parameters::P
    level::Symbol
    threads::Bool
end

function _slice_request(cache, spec::Union{_SliceSpec,MPLandscapeSpec}, opts, threaded)
    level = _effective_cache_level(cache.level, spec, cache.pi)
    # The multiparameter landscape acts on a sampled plan, even when
    # arrangement caches are available for the other features.
    sampled = spec isa MPLandscapeSpec || !(level in (:fibered, :all))
    sampled && level !== :none && (level = :slice)
    box = opts.box
    if sampled && box === nothing && spec.tmin === nothing && spec.tmax === nothing
        box = :auto
    end
    options = InvariantOptions(; box, strict=something(opts.strict, spec.strict),
        axes=opts.axes, axes_policy=opts.axes_policy, max_axis_len=opts.max_axis_len,
        pl_mode=opts.pl_mode)
    params = (directions=spec.directions, offsets=spec.offsets, normalize_dirs=spec.normalize_dirs,
              offset_weights=spec.offset_weights, normalize_weights=spec.normalize_weights,
              direction_weight=spec.direction_weight)
    if sampled
        params = (; params..., tmin=spec.tmin, tmax=spec.tmax, nsteps=spec.nsteps,
                  drop_unknown=spec.drop_unknown, dedup=spec.dedup)
    end
    threads = _resolve_spec_threads(spec.threads, opts, threaded)
    return _SliceRequest(options, params, level, threads)
end

function _slice_key(request::_SliceRequest)
    opts, params = request.options, request.parameters
    # Equal numerical coordinates can still request different arithmetic.
    # Thread scheduling never changes which slices the plan represents.
    return _structural_cache_key((request.level, opts.strict, opts.pl_mode,
                                  typeof(opts.box), opts.box, typeof(params), params))
end

function _sampled_plan(cache, request::_SliceRequest)
    if request.level === :none
        return Invariants.compile_slices(cache.pi, request.options;
            threads=request.threads, request.parameters...)
    end
    return get!(cache.slice_plans, _slice_key(request)) do
        Invariants.compile_slices(cache.pi, request.options; cache=cache.slice_plan_cache,
            threads=request.threads, request.parameters...)
    end
end

function _barcode_provider(cache, request::_SliceRequest)
    request.level in (:fibered, :all) || return _sampled_plan(cache, request)
    pi = _unwrap_cache_pi(cache.pi)
    _supports_fibered_cache(pi) ||
        throw(ArgumentError("fibered cache requested for non-2D/non-PL encoding"))
    opts = request.options
    normalize_dirs = request.parameters.normalize_dirs
    precompute = request.level === :all ? :cells_barcodes : :none
    key = _structural_cache_key((:slices, typeof(opts.box), opts.box, opts.strict,
                                 opts.pl_mode, normalize_dirs, precompute))
    return get!(cache.fibered, key) do
        Invariants.fibered_barcode_cache_2d(cache.M, pi, opts;
            include_axes=true, precompute, normalize_dirs, threads=request.threads)
    end
end

function _provide_barcodes(plan::CompiledSlicePlan, M, request)
    return Invariants.slice_barcodes(M, plan; packed=true, threads=request.threads)
end

function _provide_barcodes(provider::FiberedBarcodeCache2D, M, request)
    p = request.parameters
    return Invariants.slice_barcodes(provider; dirs=p.directions, offsets=p.offsets,
        values=:t, packed=true, direction_weight=p.direction_weight,
        offset_weights=p.offset_weights, normalize_weights=p.normalize_weights,
        threads=request.threads)
end

function _slice_data(cache, request::_SliceRequest)
    provider = _barcode_provider(cache, request)
    return _provide_barcodes(provider, cache.M, request)
end

function _prime_cache!(cache::EncodingInvariantCache, spec::Union{_SliceSpec,MPLandscapeSpec};
        opts::InvariantOptions=InvariantOptions(), threaded::Bool=true)
    request = _slice_request(cache, spec, _cache_opts(cache, opts), _cache_threaded(cache, threaded))
    request.level === :none || _barcode_provider(cache, request)
    return cache
end
