# Exact solves, reusable row transformations and one-sided inverses.
# A particular solution always sets the free coordinates to zero.

"""The right hand side has a column outside the image of the matrix."""
struct InconsistentSystem <: Exception
    message::String
end
InconsistentSystem() = InconsistentSystem("solve_particular: inconsistent system")
Base.showerror(io::IO, e::InconsistentSystem) = print(io, e.message)

struct ParticularSolvePlan{K} <: _CoefficientObject{K}
    transform::Matrix{K}
    pivots::Vector{Int}
    nvars::Int
end

"""
    particular_solve_plan(A; backend=:auto)

Reduce [A I] once for repeated solves with a fixed matrix. The right block
records row operations, including the equations testing membership in im(A).
"""
function particular_solve_plan(A::AbstractMatrix{K};
                               backend::Symbol=:auto) where {K}
    _check_field(K)
    m, n = size(A)
    R, pivots = rref(hcat(A, Matrix{K}(I, m, m)); backend)
    return ParticularSolvePlan(R[:, n+1:end], Int[p for p in pivots if p <= n], n)
end

_as_columns(b::AbstractVector) = reshape(b, :, 1)
_as_columns(B::AbstractMatrix) = B
_restore_shape(X, ::AbstractVector) = vec(X)
_restore_shape(X, ::AbstractMatrix) = X

# Each row of the reduced right block belongs to one pivot variable.
function _particular_solution(n, pivots, rhs::AbstractMatrix{K}) where {K}
    X = zeros(K, n, size(rhs, 2))
    @inbounds for (i, p) in enumerate(pivots), j in axes(rhs, 2)
        X[p, j] = rhs[i, j]
    end
    return X
end

"""
    solve_particular(A, B; backend=:auto)
    solve_particular(plan, B)

Solve A * X = B, preserving the vector or matrix shape of B. Free variables
are zero. Throw InconsistentSystem if any column is outside the image of A.
"""
solve_particular(A::Union{AbstractMatrix,ParticularSolvePlan}, B::AbstractVecOrMat; kwargs...) =
    _require_solution(try_solve_particular(A, B; kwargs...))

_require_solution(::Nothing) = throw(InconsistentSystem())
_require_solution(X::AbstractVecOrMat) = X

"""Return nothing only when the exact system is inconsistent."""
function try_solve_particular(A::AbstractMatrix, B::AbstractVecOrMat;
                              backend::Symbol=:auto)
    _check_system(A, B)
    be = _choose_linalg_backend(A; op=:particular, backend)
    X = if be in (:julia_sparse, :fp_sparse)
        _solve_sparse_rows!(_sparse_rows(A), size(A, 2), _as_columns(B))
    else
        _solve_augmented(A, _as_columns(B), be)
    end
    return X === nothing ? nothing : _restore_shape(X, B)
end

function try_solve_particular(plan::ParticularSolvePlan, B::AbstractVecOrMat)
    _check_system(plan.transform, B)
    Y = _matmul(plan.transform, _as_columns(B))
    # Rows beyond the last pivot test membership in the image.
    r = length(plan.pivots)
    all(iszero, view(Y, r+1:size(Y, 1), :)) || return nothing
    return _restore_shape(_particular_solution(plan.nvars, plan.pivots, Y), B)
end

function _solve_augmented(A, B, backend; fullcolumn=false)
    n = size(A, 2)
    R, pivots = _reduce_matrix(hcat(A, B), backend, true)
    if fullcolumn
        count(<=(n), pivots) == n || error("solve_fullcolumn: expected full column rank")
        # Every variable is a pivot. No free coordinates need to be filled.
        return length(pivots) == n ? R[1:n, n+1:end] : nothing
    end
    # A pivot in the augmented block certifies inconsistency.
    any(>(n), pivots) && return nothing
    return _particular_solution(n, pivots, view(R, :, n+1:size(R, 2)))
end

# Rows are consumed by elimination. Callers retaining their equations supply
# a fresh copy of each row. No dense coefficient matrix or identity is needed.
function _solve_sparse_rows!(rows, n, B::AbstractMatrix{K};
                             fullcolumn=false, check_rhs=true) where {K}
    R = _SparseRREFAugmented{K}(n, size(B, 2))
    rhs = Vector{K}(undef, size(B, 2))
    for (i, row) in enumerate(rows)
        copyto!(rhs, view(B, i, :))
        status = _sparse_rref_push_augmented!(R, row, rhs)
        # A dependent row never changes the stored pivot equations.
        if status === :inconsistent && check_rhs
            fullcolumn && error("solve_fullcolumn: RHS is not in column space of B")
            return nothing
        end
    end
    pivots = R.rref.pivot_cols
    fullcolumn && length(pivots) != n && error("solve_fullcolumn: expected full column rank")
    X = zeros(K, n, size(B, 2))
    for (i, p) in enumerate(pivots)
        X[p, :] .= R.pivot_rhs[i]
    end
    return X
end

# Direct elimination avoids building an inverse for a single solve.
function _solve_fullcolumn_elimination(B, Y; check_rhs=true)
    _check_system(B, Y)
    rhs = _as_columns(Y)
    if _is_sparse_like(B)
        eltype(B) === QQ && !_finite_QQ_entries(Y) &&
            throw(ArgumentError("solve: entries must be finite rational numbers"))
        X = _solve_sparse_rows!(_sparse_rows(B), size(B, 2), rhs; fullcolumn=true, check_rhs)
    else
        X = _solve_augmented(B, rhs, :julia_exact; fullcolumn=true)
        if X === nothing
            check_rhs && error("solve_fullcolumn: RHS is not in column space of B")
            # Reducing an inconsistent augmented block changes the pivot
            # equations. Recover the specified solution from the original rows.
            factor = native_factor(B)
            X = apply_inverse_minor(factor, rhs, factor.rows)
        end
    end
    return _restore_shape(X, Y)
end

"""Return L with L * A = I, using the row operations of [A I]."""
function left_inverse(A::AbstractMatrix{K}) where {K}
    _check_field(K)
    m, n = size(A)
    n == 0 && return zeros(K, 0, m)
    plan = particular_solve_plan(A)
    length(plan.pivots) == n || error("left_inverse: expected full column rank")
    return plan.transform[1:n, :]
end

"""Return R with A * R = I and zero rows at the free variables."""
function right_inverse(A::AbstractMatrix{K}) where {K}
    _check_field(K)
    m, n = size(A)
    m == 0 && return zeros(K, n, 0)
    plan = particular_solve_plan(A)
    length(plan.pivots) == m || error("right_inverse: expected full row rank")
    return _particular_solution(n, plan.pivots, plan.transform)
end

"""
    solve_fullcolumn(B, Y; check_rhs=true, backend=:auto, cache=true,
                     factor=nothing, analysis=nothing)

Solve `B * X = Y` for a matrix with independent columns, preserving vector or
matrix RHS shape. Both inputs must use the same field.
With `check_rhs=true`, reject any column of `Y` outside the image of `B`.
With `check_rhs=false`, return the solution on the first independent rows
of `B` in input order, even if the other equations disagree. Both modes
require full column rank, including when `Y` has no columns.

Cached or explicitly factored solves require an unchanged left matrix.
Use `factor_fullcolumn` or `analyze_matrix` to share an elimination summary
across solves and subspace queries. For a single rational solve, `cache=false`
allows the native solver to skip constructing an inverse.
"""
function solve_fullcolumn(B::AbstractMatrix{K}, Y::AbstractVecOrMat,
                          slot::FactorSlot{K}; check_rhs::Bool=true) where {K}
    _check_system(B, Y)
    factor = fullcolumn_factor!(B, slot)
    if K === QQ && factor !== nothing
        return _solve_fullcolumn_factorQQ(B, factor, Y; check_rhs, backend=:auto)
    end
    return solve_fullcolumn(B, Y; check_rhs, factor)
end

function solve_fullcolumn(B::AbstractMatrix, Y::AbstractVecOrMat;
                          check_rhs::Bool=true, backend::Symbol=:auto,
                          cache::Bool=true, factor=nothing, analysis=nothing)
    _check_system(B, Y)
    if analysis !== nothing
        factor === nothing || error("solve_fullcolumn: pass either factor=... or analysis=..., not both")
        fullcolumn_factor(analysis) === nothing &&
            error("solve_fullcolumn: analysis object does not carry a full-column factor; build it with fullcolumn_factor=true")
        factor = analysis
    end
    be = _choose_linalg_backend(B; op=:solve, backend, cache, factor)
    be === :structural && return _structural_solve(B, Y; check_rhs)
    return _solve_backend(B, Y, be, _unwrap_factor(factor); check_rhs, cache)
end

function _solve_backend(B::AbstractMatrix{QQ}, Y, be, factor; check_rhs, cache)
    if be == :nemo
        return _solve_fullcolumn_nemoQQ(B, Y; check_rhs, cache, factor)
    elseif be == :modular
        X = _solve_fullcolumn_modularQQ(B, Y)
        X === nothing || return X
    end
    return _solve_fullcolumnQQ(B, Y; check_rhs, cache, factor)
end

function _solve_backend(B::AbstractMatrix{K}, Y, be, factor; check_rhs, cache) where {K<:FpElem}
    if be === :nemo
        return _solve_fullcolumn_nemo_fp(B, Y; check_rhs, cache, factor)
    elseif factor === nothing && _generic_prime(K)
        return _solve_fullcolumn_elimination(B, Y; check_rhs)
    end
    fac = factor === nothing ? _small_prime_factor(B, cache) : factor
    return _solve_fullcolumn_factor_fp(B, fac, Y; check_rhs)
end
