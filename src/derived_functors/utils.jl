# utils.jl -- low-level utilities for DerivedFunctors

module Utils
    using LinearAlgebra
    using SparseArrays

    # Sibling modules under TamerOp (two levels up from this nested module).
    using ...CoreModules: AbstractCoeffField
    using ...FieldLinAlg
    using ...Modules: PModule, PMorphism, _get_cover_cache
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

    # Reduce [A I] once. The last block records the row operations for
    # every subsequent right hand side, with free variables set to zero.
    struct _ParticularSolvePlan{K}
        transform::Matrix{K}
        pivcols::Vector{Int}
        nvars::Int
    end

    function _particular_solve_plan(field::AbstractCoeffField, A::AbstractMatrix{K}) where {K}
        m, n = size(A)
        R, pivots = FieldLinAlg.rref(field, hcat(Matrix(A), Matrix{K}(I, m, m)))
        return _ParticularSolvePlan(Matrix(@view R[:, n+1:end]), Int[p for p in pivots if p <= n], n)
    end

    function _solve_particular(plan::_ParticularSolvePlan{K}, B::AbstractMatrix{K}) where {K}
        size(B, 1) == size(plan.transform, 2) || throw(DimensionMismatch("right hand side has the wrong row count"))
        Y = FieldLinAlg._matmul(plan.transform, Matrix(B))
        r = length(plan.pivcols)
        all(iszero, @view Y[r+1:end, :]) || error("solve_particular: inconsistent system")
        X = zeros(K, plan.nvars, size(Y, 2))
        @inbounds for (row, pcol) in enumerate(plan.pivcols)
            X[pcol, :] = Y[row, :]
        end
        return X
    end

    # Solve A*X = B (particular solution, free vars set to 0).
    function solve_particular(field::AbstractCoeffField, A::AbstractMatrix, B::AbstractMatrix)
        m, n = size(A)
        @assert size(B, 1) == m
        R, pivs = FieldLinAlg.rref(field, hcat(A, B))
        # Over an exact field, a pivot in the augmented columns is precisely
        # an inconsistent RHS. Free variables retain the same zero convention.
        any(p -> p > n, pivs) && error("solve_particular: inconsistent system")
        rhs = size(B, 2)
        X = zeros(eltype(A), n, rhs)
        for (row, pcol) in enumerate(pivs), j in 1:rhs
            X[pcol, j] = R[row, n + j]
        end
        return X
    end

end
