# A composite only schedules compatible requests together. Every part uses
# the same feature map and column layout as a standalone transform.
function _slice_row(spec::_SliceSpec, data, threads)
    layout = _slice_layout(spec)
    feature = _feature_map(spec, data.barcodes)
    vectors = SliceInvariants._map_slice_features(feature, data.barcodes; threads)
    return _feature_row(layout, vectors, data.weights)
end

function transform(spec::_SliceSpec, cache::EncodingInvariantCache;
        opts::InvariantOptions=InvariantOptions(), threaded::Bool=true)
    request = _slice_request(cache, spec, _cache_opts(cache, opts), _cache_threaded(cache, threaded))
    return _slice_row(spec, _slice_data(cache, request), request.threads)
end

function transform(spec::_SliceSpec, obj; opts::InvariantOptions=InvariantOptions(), threaded::Bool=true)
    cache = build_cache(obj, spec; opts, threaded)
    return transform(spec, cache; opts, threaded)
end

function _slice_groups(specs, family, cache, opts, threaded)
    groups = Dict{_StructuralCacheKey,Vector{Int}}()
    for (i, sub) in enumerate(specs)
        sub isa family || continue
        request = _slice_request(cache, sub, opts, threaded)
        push!(get!(Vector{Int}, groups, _slice_key(request)), i)
    end
    return values(groups)
end

function _fill_composite_slice_parts!(parts, filled, spec::CompositeSpec,
        cache::EncodingInvariantCache, opts, threaded)
    for indices in _slice_groups(spec.specs, _SliceSpec, cache, opts, threaded)
        first_spec = spec.specs[first(indices)]
        request = _slice_request(cache, first_spec, opts, threaded)
        data = _slice_data(cache, request)
        for i in indices
            sub = spec.specs[i]
            threads = _resolve_spec_threads(sub.threads, opts, threaded)
            parts[i] = _slice_row(sub, data, threads)
            filled[i] = true
        end
    end
    return nothing
end
