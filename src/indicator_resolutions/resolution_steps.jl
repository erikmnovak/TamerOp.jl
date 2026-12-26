# A prefix keeps the first map for the result and the current cover or hull
# for the next degree. The maps in between are recorded in the caller's format.
mutable struct _ResolutionState{K,G,D}
    initial::PMorphism{K}
    current::PMorphism{K}
    plans::Vector{G}
    differentials::Vector{D}
    exhausted::Bool
end

# Scratch storage belongs to one run, including when a prefix is resumed.
# Only a caller requesting map reuse retains values between terms.
function _resolution_work(M::PModule{K}, side, maxlen, threads;
                          cache=nothing, workspace=nothing, map_memo=nothing,
                          map_memo_pool=nothing) where {K}
    n = nvertices(M.Q)
    build_cache!(M.Q; cover=true, updown=true)
    cc = cache === nothing ? _get_cover_cache(M.Q) : cache
    ws = workspace === nothing ? _new_resolution_workspace(K) : workspace
    _workspace_prepare!(ws)
    if map_memo_pool !== nothing && map_memo !== nothing
        map_memo_pool[M] = map_memo
    end
    total = sum(M.dims)
    track = _indicator_use_incremental_vertex_cache(M.field, n, total, side)
    reuse = side isa Val{:downset} && _indicator_use_downset_injective_reuse(n, total, maxlen)
    return (; cc, ws, threads, pool=map_memo_pool, source=M, map_memo,
            stalks=track ? ws.kernel_vertex_cache : nothing,
            socles=reuse ? _InjectiveHullReuseCache{K}(nothing, Matrix{K}[]) : nothing)
end

function _term_memo(work, M)
    work.pool === nothing || return _indicator_memo_for_module!(work.pool, M)
    return M === work.source ? work.map_memo : nothing
end

function _resolution_term(::Val{:upset}, M, work)
    _, cover, plan = projective_cover(M; cache=work.cc, map_memo=_term_memo(work, M),
        workspace=work.ws, materialize_gens=false, threads=work.threads)
    return cover, plan
end

function _resolution_term(::Val{:downset}, M, work)
    _, hull, plan = _injective_hull(M; cache=work.cc, map_memo=_term_memo(work, M),
        workspace=work.ws, reuse_cache=work.socles, materialize_gens=false, threads=work.threads)
    return hull, plan
end

function _start_resolution(side, M::PModule{K}, work, ::Type{D}) where {K,D}
    initial, plan = _resolution_term(side, M, work)
    return _ResolutionState{K,typeof(plan),D}(initial, initial, [plan], D[], false)
end

# Keep the differential factored. Explicit resolutions compose the maps,
# while indicator resolutions need only certain entries of their product.
function _resolution_step(cover, ::_ProjectiveGeneratorPlan, work)
    kernel, inclusion = kernel_with_inclusion(cover; cache=work.cc, incremental_cache=work.stalks)
    all(iszero, kernel.dims) && return nothing
    next, plan = _resolution_term(Val(:upset), kernel, work)
    return (; next, plan, left=inclusion, right=next)
end

function _resolution_step(hull, ::_InjectiveGeneratorPlan, work)
    cokernel, projection = cokernel_with_projection(hull; cache=work.cc, incremental_cache=work.stalks)
    all(iszero, cokernel.dims) && return nothing
    next, plan = _resolution_term(Val(:downset), cokernel, work)
    return (; next, plan, left=next, right=projection)
end

function _extend_resolution!(assemble, state::_ResolutionState, work, maxlen)
    # A cutoff leaves the next remainder unknown. Only a vanishing
    # remainder certifies that extending this state would add nothing.
    while !state.exhausted && (maxlen === nothing || length(state.differentials) < maxlen)
        previous = last(state.plans)
        step = _resolution_step(state.current, previous, work)
        if step === nothing
            state.exhausted = true
            break
        end
        d = assemble(previous, step, work)
        push!(state.differentials, d)
        push!(state.plans, step.plan)
        state.current = step.next
    end
    return state
end
