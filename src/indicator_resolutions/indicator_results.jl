# Both indicator formats use an empty next term at the requested cutoff.
# The individual presentation APIs also retain the input fringe object.
function _presentations(make, labels, P, plans, differentials::Vector{SparseMatrixCSC{K,Int}}) where {K}
    terms = [labels(P, plan) for plan in plans]
    return map(eachindex(terms)) do i
        current = terms[i]
        if i == lastindex(terms)
            make(P, current, similar(current, 0), spzeros(K, 0, length(current)), nothing)
        else
            make(P, current, terms[i+1], differentials[i], nothing)
        end
    end
end

function _indicator_result(M::PModule{K}, initial, plans::Vector{_ProjectiveGeneratorPlan}, maps) where {K}
    F = _presentations(UpsetPresentation{K}, _principal_upsets_from_plan, M.Q,
                       plans, maps)
    return UpsetResolutionResult(F, maps, plans, initial, M, false, false)
end

function _indicator_result(M::PModule{K}, initial, plans::Vector{_InjectiveGeneratorPlan}, maps) where {K}
    E = _presentations(DownsetCopresentation{K}, _principal_downsets_from_plan, M.Q,
                       plans, maps)
    return DownsetResolutionResult(E, maps, plans, initial, M, false, false)
end

# A cached plan contains only integer coordinates. Copy each buffer once
# so that callers can edit the labels without changing the saved prefix.
function _copy_generator_plan(plan::_ProjectiveGeneratorPlan)
    blocks = plan.active_sources
    return _GeneratorPlan(copy(plan.counts), copy(plan.gid_starts), copy(plan.active_vertices),
                          _PackedIntLists(copy(blocks.ptr), copy(blocks.data)),
                          copy(plan.dims), copy(plan.self_starts), copy.(plan.chosen_cols))
end

function _cached_upset_resolution(M::PModule{K}, maxlen, threads) where {K}
    family = _indicator_prefix_family(K)
    shard = _indicator_shard_index(M, length(family.upset_shards))
    stored_plans, stored_maps, stored_components = lock(family.upset_locks[shard]) do
        stored = family.upset_shards[shard]
        state = get(stored, M, nothing)
        if state === nothing || (!state.exhausted && length(state.differentials) < maxlen)
            work = _resolution_work(M, Val(:upset), maxlen, threads)
            if state === nothing
                state = _start_resolution(Val(:upset), M, work, SparseMatrixCSC{K,Int})
                stored[M] = state
            end
            _extend_resolution!(_indicator_differential, state, work, maxlen)
        end
        # Extending a prefix only appends terms. Snapshot the requested
        # range here and copy its contents outside the shard lock.
        n = min(maxlen, length(state.differentials))
        (state.plans[1:n+1], state.differentials[1:n], state.initial.comps)
    end
    plans = _copy_generator_plan.(stored_plans)
    maps = copy.(stored_maps)
    components = copy.(stored_components)
    source = _generator_module(M, first(plans), _get_cover_cache(M.Q))
    return _indicator_result(M, PMorphism(source, M, components), plans, maps)
end

function _indicator_resolution(side, M::PModule{K}, maxlen, threads;
                               cache, map_memo, map_memo_pool, workspace) where {K}
    _check_resolution_length(maxlen)
    if side isa Val{:upset} && maxlen !== nothing && cache === nothing && map_memo === nothing &&
       map_memo_pool === nothing && workspace === nothing &&
       _indicator_use_prefix_cache(M.field, nvertices(M.Q), sum(M.dims), maxlen, side)
        return _cached_upset_resolution(M, maxlen, threads)
    end
    work = _resolution_work(M, side, maxlen, threads; cache, map_memo, map_memo_pool, workspace)
    state = _start_resolution(side, M, work, SparseMatrixCSC{K,Int})
    _extend_resolution!(_indicator_differential, state, work, maxlen)
    return _indicator_result(M, state.initial, state.plans, state.differentials)
end
