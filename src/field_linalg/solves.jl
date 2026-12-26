# Exact solves, reusable row transformations and one-sided inverses.
# A particular solution always sets the free coordinates to zero.

"""The right hand side has a column outside the image of the matrix."""
struct InconsistentSystem <: Exception
    message::String
end
InconsistentSystem() = InconsistentSystem("solve_particular: inconsistent system")
Base.showerror(io::IO, e::InconsistentSystem) = print(io, e.message)

struct ParticularSolvePlan{K}
    transform::Matrix{K}
    pivots::Vector{Int}
    nvars::Int
end

"""
    particular_solve_plan(A; backend=:auto)

Reduce [A I] once for repeated solves with a fixed matrix. The right block
records row operations, including the equations testing membership in im(A).
"""
particular_solve_plan(A::AbstractMatrix; kwargs...) = particular_solve_plan(_field(A), A; kwargs...)

function particular_solve_plan(field::AbstractCoeffField, A::AbstractMatrix{K};
                               backend::Symbol=:auto) where {K}
    _check_input(field, A, backend)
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

solve_particular(field::AbstractCoeffField, A::AbstractMatrix, B::AbstractVecOrMat; kwargs...) =
    _require_solution(try_solve_particular(field, A, B; kwargs...))

_require_solution(::Nothing) = throw(InconsistentSystem())
_require_solution(X::AbstractVecOrMat) = X

"""Return nothing only when the exact system is inconsistent."""
try_solve_particular(A::AbstractMatrix, B::AbstractVecOrMat; kwargs...) =
    try_solve_particular(_field(A), A, B; kwargs...)

function try_solve_particular(field::AbstractCoeffField, A::AbstractMatrix, B::AbstractVecOrMat;
                              backend::Symbol=:auto)
    _check_system(field, A, B, backend)
    X = if A isa SparseMatrixCSC{<:Any,Int} && backend != :nemo
        _solve_sparse_rows!(_sparse_rows(A), size(A, 2), _as_columns(B))
    else
        _solve_augmented(A, _as_columns(B), backend)
    end
    return X === nothing ? nothing : _restore_shape(X, B)
end

function try_solve_particular(plan::ParticularSolvePlan, B::AbstractVecOrMat)
    _check_system(_field(plan.transform), plan.transform, B, :auto)
    Y = _matmul(plan.transform, _as_columns(B))
    # Rows beyond the last pivot test membership in the image.
    r = length(plan.pivots)
    all(iszero, view(Y, r+1:size(Y, 1), :)) || return nothing
    return _restore_shape(_particular_solution(plan.nvars, plan.pivots, Y), B)
end

function _solve_augmented(A, B, backend)
    n = size(A, 2)
    R, pivots = rref(hcat(A, B); backend)
    # A pivot in the augmented block certifies inconsistency.
    any(>(n), pivots) && return nothing
    return _particular_solution(n, pivots, view(R, :, n+1:size(R, 2)))
end

# Rows are consumed by elimination. Callers retaining their equations supply
# a fresh copy of each row. No dense coefficient matrix or identity is needed.
function _solve_sparse_rows!(rows, n, B::AbstractMatrix{K}; fullcolumn=false) where {K}
    R = _SparseRREFAugmented{K}(n, size(B, 2))
    rhs = Vector{K}(undef, size(B, 2))
    for (i, row) in enumerate(rows)
        copyto!(rhs, view(B, i, :))
        status = _sparse_rref_push_augmented!(R, row, rhs)
        if status === :inconsistent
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
Verify equality when `check_rhs=true`.

Cached or explicitly factored solves require an unchanged left matrix.
Use `factor_fullcolumn` or `analyze_matrix` to share an elimination summary
across solves and subspace queries. For a single rational solve, `cache=false`
allows the native solver to skip constructing an inverse.
"""
solve_fullcolumn(B::AbstractMatrix, Y::AbstractVecOrMat; kwargs...) =
    solve_fullcolumn(_field(B), B, Y; kwargs...)

function solve_fullcolumn(B::AbstractMatrix{K}, Y::AbstractVecOrMat,
                          slot::FactorSlot{K}; check_rhs::Bool=true) where {K}
    _check_system(_field(B), B, Y, :auto)
    factor = fullcolumn_factor!(B, slot)
    if K === QQ && factor !== nothing
        return _solve_fullcolumn_factorQQ(B, factor, Y; check_rhs, backend=:auto)
    end
    return solve_fullcolumn(B, Y; check_rhs, factor)
end

function solve_fullcolumn(field::AbstractCoeffField, B::AbstractMatrix, Y::AbstractVecOrMat;
                          check_rhs::Bool=true, backend::Symbol=:auto,
                          cache::Bool=true, factor=nothing, analysis=nothing)
    _check_system(field, B, Y, backend)
    if analysis !== nothing
        factor === nothing || error("solve_fullcolumn: pass either factor=... or analysis=..., not both")
        fullcolumn_factor(analysis) === nothing &&
            error("solve_fullcolumn: analysis object does not carry a full-column factor; build it with fullcolumn_factor=true")
        factor = analysis
    end
    factor === nothing || _check_factor(field, B, factor)
    return _solve_fullcolumn(field, B, Y; check_rhs, backend, cache, factor)
end

function _solve_fullcolumn(field, B, Y; check_rhs, backend, cache, factor)
    if factor === nothing && backend == :auto && _is_tiny_solve(B, Y)
        return _solve_fullcolumn_tiny(B, Y; check_rhs)
    end
    be = _resolve_factor_backend(field, B; backend, factor, cache)
    return _solve_backend(B, Y, be, _unwrap_factor(factor); check_rhs, cache)
end

function _solve_backend(B::AbstractMatrix{QQ}, Y, be, factor; check_rhs, cache)
    if be == :nemo
        return _solve_fullcolumn_nemoQQ(B, Y; check_rhs, cache, factor)
    elseif be == :modular && !(B isa SparseMatrixCSC)
        X = _solve_fullcolumn_modularQQ(B, Y; check_rhs)
        X === nothing || return X
    end
    return _solve_fullcolumnQQ(B, Y; check_rhs, cache, factor)
end

_solve_backend(B::AbstractMatrix{<:Union{FpElem{2},FpElem{3}}}, Y, be, factor; check_rhs, cache) =
    _solve_small_prime(B, Y; check_rhs, cache, factor)

function _solve_backend(B::AbstractMatrix{K}, Y, be, factor; check_rhs, cache) where {K<:FpElem}
    if factor isa FullColumnFactor{K}
        return _solve_fullcolumn_factor_fp(B, factor, Y; check_rhs)
    elseif be == :nemo
        return _solve_fullcolumn_nemo_fp(_field(B), B, Y; check_rhs, cache, factor)
    end
    return _solve_fullcolumn_fp(B, Y; check_rhs)
end
