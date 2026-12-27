# Restriction only needs the images of the covers. The same batch serves
# both endpoints of a morphism, including a call without a session.

struct _RestrictionPlan
    edges::Vector{Tuple{Int,Int}}
    images::MapLeqQueryBatch
end

function _restriction_plan(pi, cache)
    return _cached_translation(cache, (:restriction_plan, pi)) do
        edges = cover_edges(pi.Q).edges
        labels = pi.pi_of_q
        pairs = [(labels[u], labels[v]) for (u,v) in edges]
        _RestrictionPlan(edges, _prepare_map_leq_batch_owned(pairs))
    end
end

function _restrict_module(pi, M::PModule{K}, plan::_RestrictionPlan) where {K}
    maps = map_leq_many(M, plan.images)
    edges = Dict{Tuple{Int,Int},eltype(maps)}(zip(plan.edges, maps))
    return PModule{K}(pi.Q, M.dims[pi.pi_of_q], edges)
end

# A product projection takes every cover to an identity or a cover.
function _restrict_module(pi, M::PModule{K,A}, layout::NamedTuple) where {K,A}
    labels = pi.pi_of_q
    ids = Dict{Int,A}()
    maps = _outgoing_cover_maps(A, layout.succs) do u, v, _
        a, b = labels[u], labels[v]
        a != b && return M.edge_maps[a,b]
        d = M.dims[a]
        get!(ids, d) do
            convert(A, Matrix{K}(I, d, d))
        end
    end
    return _module_on_covers(pi.Q, layout, M.dims[labels], maps)
end

function _restrict(pi, M::PModule, plan, cache)
    return _cached_translation(cache, (:restriction, pi, M)) do
        _restrict_module(pi, M, plan)
    end
end

function _restrict(pi, f::PMorphism, plan, cache)
    return _cached_translation(cache, (:restriction, pi, f)) do
        dom = _restrict(pi, f.dom, plan, cache)
        cod = f.dom === f.cod ? dom : _restrict(pi, f.cod, plan, cache)
        PMorphism(dom, cod, f.comps[pi.pi_of_q])
    end
end

"""
    pullback(pi::EncodingMap, M::PModule; check=true, session_cache=nothing) -> PModule
    pullback(pi::EncodingMap, f::PMorphism; check=true, session_cache=nothing) -> PMorphism

Categorical pullback of a module or morphism along a monotone map `pi : Q -> P`.

Source/target convention
- `pi.Q` is the source poset of the monotone map,
- `pi.P` is the target poset of the monotone map,
- `M` or `f` must live on `pi.P`,
- the returned module or morphism lives on `pi.Q`.

Restriction is exact, but it need not preserve projectives, injectives or
derived groups. A module reconstructed by restriction can have different
finite-category Ext/Tor groups from its encoding module. For an order
isomorphism, restriction is an exact equivalence; for general classifiers no
ambient or encoding-independent interpretation is asserted.

Notation policy
- For notebook-facing code, prefer [`restriction`](@ref) as the canonical name.
- `pullback` is the categorical alias and calls the same kernel.

Cache semantics
- with `session_cache=nothing`, this is a one-shot translation,
- with `session_cache=sc::SessionCache`, repeated pullbacks along the same `pi`
  reuse translation plans and cached translated objects.

Cheap-first workflow
- call `describe(restriction(pi, M))` for a compact summary of the pulled-back
  module,
- materialize larger algebraic constructions only after inspecting that module.
"""

function pullback(pi::EncodingMap, object::Union{PModule,PMorphism};
                  check::Bool=true, session_cache::Union{Nothing,SessionCache}=nothing)
    check && _check_translation(pi, object, pi.P)
    cache = _translation_cache(session_cache, pi)
    return _restrict(pi, object, _restriction_plan(pi, cache), cache)
end

"""
    restriction(pi::EncodingMap, N::PModule; check=true, session_cache=nothing) -> PModule
    restriction(pi::EncodingMap, f::PMorphism; check=true, session_cache=nothing) -> PMorphism

Canonical notebook-facing name for restriction along a monotone map.

This is the recommended user entrypoint for change-of-poset restriction. It is
mathematically the same operation as [`pullback`](@ref), and it forwards
directly to that implementation.

# Examples

```jldoctest
julia> using TamerOp

julia> const CO = TamerOp.ChangeOfPosets;

julia> const EN = TamerOp.Encoding;

julia> const FF = TamerOp.FiniteFringe;

julia> const IR = TamerOp.IndicatorResolutions;

julia> field = TamerOp.CoreModules.QQField();

julia> P = FF.FinitePoset(Bool[1;;]);

julia> Q = FF.FinitePoset(Bool[1 1; 0 1]);

julia> pi = EN.EncodingMap(Q, P, [1, 1]);

julia> M = IR.pmodule_from_fringe(FF.one_by_one_fringe(P,
                                                      FF.principal_upset(P, 1),
                                                      FF.principal_downset(P, 1),
                                                      1//1; field=field));

julia> R = CO.restriction(pi, M);

julia> TamerOp.describe(R).vertices
2
```
"""
@inline restriction(pi::EncodingMap, N::PModule;
                    check::Bool=true,
                    session_cache::Union{Nothing,SessionCache}=nothing) =
    pullback(pi, N; check=check, session_cache=session_cache)
function restriction(pi::EncodingMap, N::_ImplicitDiagram;
                     check::Bool=true, session_cache::Union{Nothing,SessionCache}=nothing)
    if check
        FiniteFringe._result_posets_equal(pi.P, _query_poset(N)) ||
            throw(ArgumentError("the map must take values in the diagram's poset"))
        check_monotone_map(pi; throw=true)
    end
    return _restricted_diagram(N, pi.Q, pi.pi_of_q)
end
@inline restriction(pi::EncodingMap, f::PMorphism;
                    check::Bool=true,
                    session_cache::Union{Nothing,SessionCache}=nothing) =
    pullback(pi, f; check=check, session_cache=session_cache)
