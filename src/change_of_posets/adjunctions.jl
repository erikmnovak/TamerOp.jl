# The four natural comparisons of the two Kan adjunctions.

# The source or target may be a structurally equal copy. Rebase the finite map
# so the resulting PMorphism has exactly the user's module as its endpoint.
function _kan_comparison_map(pi::EncodingMap, M::PModule, side::Symbol,
                             on_source::Bool, check::Bool)
    side in (:left, :right) || throw(ArgumentError("Kan comparison side must be :left or :right."))
    check && check_monotone_map(pi; throw=true)
    expected = on_source ? pi.Q : pi.P
    poset_equal(M.Q, expected) ||
        throw(ArgumentError("Kan comparison module must live on " * (on_source ? "pi.Q." : "pi.P.")))
    M.Q === expected && return pi
    return on_source ? EncodingMap(M.Q, pi.P, copy(pi.pi_of_q)) :
                       EncodingMap(pi.Q, M.Q, copy(pi.pi_of_q))
end

# At q use the q block of the colimit projection or limit inclusion.
function _source_comparison(pi, M::PModule{K}, side, threads, session_cache) where {K}
    cache = _translation_cache(session_cache, pi)
    plan = _kan_plan(pi, side, cache)
    pushed = _kan_image(plan, M, cache, threads)
    pulled = pullback(pi, pushed.value; check=false, session_cache)
    comps = Vector{Matrix{K}}(undef, nvertices(pi.Q))
    for (p, fiber) in enumerate(plan.fibers)
        c = pushed.coordinates[p]
        for (i,q) in enumerate(fiber.vertices)
            pi.pi_of_q[q] == p || continue
            block = view(c.basis, _block_range(c,i), :)
            comps[q] = side === :left ? copy(transpose(block)) : copy(block)
        end
    end
    return side === :left ? PMorphism(M, pulled, comps) : PMorphism(pulled, M, comps)
end

# The other endpoint has ordinary stalk coordinates. Apply the selector
# directly to the cone, or to the transpose of the cocone.
function _target_comparison(pi, M::PModule{K}, side, threads, session_cache) where {K}
    pulled = pullback(pi, M; check=false, session_cache)
    cache = _translation_cache(session_cache, pi)
    plan = _kan_plan(pi, side, cache)
    pushed = _kan_image(plan, pulled, cache, threads)
    comps = Vector{Matrix{K}}(undef, nvertices(pi.P))
    for (p, fiber) in enumerate(plan.fibers)
        comps[p] = _selected_map(side, pushed.coordinates[p], M.dims[p]) do out, i, row
            v = pi.pi_of_q[fiber.vertices[i]]
            A = side === :left ? transpose(map_leq(M,v,p)) : map_leq(M,p,v)
            @views out .= A[row,:]
        end
    end
    return side === :left ? PMorphism(pushed.value, M, comps) : PMorphism(M, pushed.value, comps)
end

"""
    kan_unit(pi::EncodingMap, M::PModule; side=:left, check=true,
             threads=Threads.nthreads()>1, session_cache=nothing) -> PMorphism

Construct the unit of one of the two finite-poset Kan adjunctions for
`pi : Q -> P`:

- `side=:left`: `M -> restriction(pi, pushforward_left(pi, M))`, with `M` on
  `Q`, the unit of `Lan_pi` left adjoint to restriction.
- `side=:right`: `M -> pushforward_right(pi, restriction(pi, M))`, with `M`
  on `P`, the unit of restriction left adjoint to `Ran_pi`.

These are explicit natural comparison morphisms, not assertions of
isomorphism. They satisfy the corresponding triangle identities with
[`kan_counit`](@ref). For an order isomorphism all four comparison maps are
isomorphisms, giving the usual equivalence of finite representation categories.
For a general classifier, invertibility on one module does not establish
Ext/Tor invariance or a derived equivalence. Exactness of restriction alone
does not supply such an equivalence.
"""
function kan_unit(pi::EncodingMap, M::PModule{K}; side::Symbol=:left,
                  check::Bool=true, threads::Bool=(Threads.nthreads() > 1),
                  session_cache::Union{Nothing,SessionCache}=nothing) where {K}
    pi = _kan_comparison_map(pi, M, side, side === :left, check)
    compare = side === :left ? _source_comparison : _target_comparison
    return compare(pi, M, side, threads, session_cache)
end

"""
    kan_counit(pi::EncodingMap, M::PModule; side=:left, check=true,
               threads=Threads.nthreads()>1, session_cache=nothing) -> PMorphism

Construct the counit of the selected finite-poset Kan adjunction:

- `side=:left`: `pushforward_left(pi, restriction(pi, M)) -> M`, with `M` on
  `P`.
- `side=:right`: `restriction(pi, pushforward_right(pi, M)) -> M`, with `M`
  on `Q`.

The comparison uses the actual quotient/kernel coordinates of the Kan
construction. It is a natural morphism and need not be invertible. See
[`kan_unit`](@ref) for the adjunctions and their categorical scope.
"""
function kan_counit(pi::EncodingMap, M::PModule{K}; side::Symbol=:left,
                    check::Bool=true, threads::Bool=(Threads.nthreads() > 1),
                    session_cache::Union{Nothing,SessionCache}=nothing) where {K}
    pi = _kan_comparison_map(pi, M, side, side === :right, check)
    compare = side === :right ? _source_comparison : _target_comparison
    return compare(pi, M, side, threads, session_cache)
end
