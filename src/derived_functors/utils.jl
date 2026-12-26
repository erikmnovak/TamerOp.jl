# utils.jl -- low-level utilities for DerivedFunctors

module Utils

    # Sibling modules under TamerOp (two levels up from this nested module).
    using ...FieldLinAlg
    using ...Modules: PMorphism
    using ...FiniteFringe: nvertices

    # ----------------------------
    # Basic utilities: morphism composition (local, explicit, reliable)
    # ----------------------------

    function compose(g::PMorphism{K}, f::PMorphism{K}) where {K}
        @assert f.cod === g.dom
        Q = f.dom.Q
        comps = Vector{Matrix{K}}(undef, nvertices(Q))
        for i in 1:nvertices(Q)
            comps[i] = FieldLinAlg._matmul(g.comps[i], f.comps[i])
        end
        return PMorphism{K}(f.dom, g.cod, comps)
    end
end
