# -----------------------------------------------------------------------------
# field_linalg/backend_routing.jl
#
# Scope:
#   Backend routing for individual operations together with Nemo conversion and
#   backend-wrapper helpers used across the FieldLinAlg kernels.
# Owns:
#   - `_choose_linalg_backend` and operation-specific routing policy,
#   - backend conversion/wrapper helpers,
#   - sparse/dense shape heuristics that decide which kernel family runs.
# Does not own:
#   - threshold state (`thresholds.jl`),
#   - actual elimination/solve kernels,
#   - public API wrappers.
# Depends on:
#   - `thresholds.jl` for routing thresholds,
#   - later engine files for the kernels selected here.
# -----------------------------------------------------------------------------

function _choose_linalg_backend(A; op::Symbol=:rank, backend::Symbol=:auto)
    backend == :auto || return backend
    if eltype(A) === QQ
        m, n = size(A)
        shape = _qq_shape_bucket(m, n)
        work = m * n
        if _is_sparse_like(A)
            nnzA = _sparse_nnz(A)
            dens = work == 0 ? 0.0 : (nnzA / work)
            dens_bucket = _qq_sparse_density_bucket(_qq_sparse_solve_fill(A))
            if op == :colspace
                if _qq_sparse_colspace_use_julia(shape, dens, nnzA, work)
                    return :julia_sparse
                end
                return _have_nemo() ? :nemo : :julia_sparse
            end
            if op == :nullspace
                if _qq_sparse_nullspace_use_julia(shape, dens, nnzA)
                    return :julia_sparse
                end
                if _have_nemo() && work >= _qq_nemo_threshold(:nullspace, shape)
                    return :nemo
                end
                return :julia_sparse
            end
            if op == :solve
                solve_thr = _qq_sparse_solve_threshold(shape, dens_bucket)
                use_ge = _qq_sparse_solve_use_ge(shape, dens_bucket)
                choose_nemo = use_ge ? (nnzA >= solve_thr) : (nnzA <= solve_thr)
                if !choose_nemo && _qq_sparse_solve_use_julia(shape, dens, nnzA)
                    return :julia_sparse
                end
                if _have_nemo() && choose_nemo
                    return :nemo
                end
                return :julia_sparse
            end
            if op == :rank && _qq_sparse_rank_use_julia(shape, dens, nnzA)
                return :julia_sparse
            end
            if dens < 0.10 && work <= 2_000
                return :julia_sparse
            end
            if _have_nemo() && work >= _qq_nemo_threshold(:rank, shape)
                return :nemo
            end
            return :julia_sparse
        end
        if op == :nullspace
            if _have_nemo() && work >= _qq_nemo_threshold(:nullspace, shape)
                return :nemo
            end
            if work >= _qq_modular_threshold(:nullspace, shape)
                return :modular
            end
        end
        if op == :solve
            if _have_nemo() && work >= _qq_nemo_threshold(:solve, shape)
                return :nemo
            end
            if work >= _qq_modular_threshold(:solve, shape)
                return :modular
            end
        end
        if _have_nemo() && work >= _qq_nemo_threshold(:rank, shape)
            return :nemo
        end
        return :julia_exact
    end
    if eltype(A) === FpElem{2}
        return :f2_bit
    end
    if eltype(A) === FpElem{3}
        return :f3_table
    end
    if eltype(A) <: FpElem
        if _is_sparse_like(A)
            return :fp_sparse
        end
        if _have_nemo() && _nemo_dense_compatible(A)
            work = size(A, 1) * size(A, 2)
            if op == :rank && work >= FP_NEMO_RANK_THRESHOLD[]
                return :nemo
            elseif op == :nullspace && work >= FP_NEMO_NULLSPACE_THRESHOLD[]
                return :nemo
            elseif op == :solve && work >= FP_NEMO_SOLVE_THRESHOLD[]
                return :nemo
            end
        end
        return :julia_exact
    end
    return :julia_exact
end

"""
    _explain_backend_choice(A; op=:rank, backend=:auto, cache=true)

Internal debugging helper for FieldLinAlg backend selection.

Returns a compact named tuple describing:
- the chosen backend,
- the shape bucket used for QQ routing (when applicable),
- sparse-density / nnz summary,
- thresholds consulted,
- a human-readable reason for the choice.
"""
function _explain_backend_choice(A; op::Symbol=:rank,
                                 backend::Symbol=:auto, cache::Bool=true)
    _check_input(A, backend)
    chosen = eltype(A) === QQ && op == :solve ?
        _choose_solve_backend(A; backend=backend, cache=cache) :
        _choose_linalg_backend(A; op=op, backend=backend)
    m, n = size(A)
    work = m * n
    sparse_like = _is_sparse_like(A)
    nnzA = sparse_like ? _sparse_nnz(A) : nothing
    density = sparse_like && work > 0 ? nnzA / work : nothing
    fill = sparse_like && eltype(A) === QQ ? _qq_sparse_solve_fill(A) : nothing
    shape_bucket = eltype(A) === QQ ? _qq_shape_bucket(m, n) : nothing
    density_bucket = sparse_like && eltype(A) === QQ ? _qq_sparse_density_bucket(fill) : nothing
    thresholds = NamedTuple[]
    reason = "default exact backend"

    if backend != :auto
        return (
            chosen_backend = chosen,
            shape_bucket = shape_bucket,
            density_summary = (sparse = sparse_like, nnz = nnzA, work = work, density = density, fill = fill, density_bucket = density_bucket),
            thresholds_consulted = thresholds,
            reason = "backend keyword forced to $(backend)",
        )
    end

    if eltype(A) === QQ
        if sparse_like
            if op == :colspace
                push!(thresholds, (name=:qq_sparse_colspace_rule, value=:heuristic))
                reason = chosen == :julia_sparse ?
                    "QQ sparse colspace heuristic stayed on Julia sparse path" :
                    "QQ sparse colspace heuristic chose Nemo"
            elseif op == :nullspace
                push!(thresholds, (name=:qq_nemo_nullspace_threshold, value=_qq_nemo_threshold(:nullspace, shape_bucket)))
                reason = chosen == :julia_sparse ?
                    "QQ sparse nullspace heuristic stayed on Julia sparse path" :
                    "QQ sparse nullspace crossed the Nemo threshold"
            elseif op == :solve
                solve_thr = _qq_sparse_solve_threshold(shape_bucket, density_bucket)
                push!(thresholds, (name=:qq_sparse_solve_threshold, value=solve_thr))
                push!(thresholds, (name=:qq_sparse_solve_policy_ge, value=_qq_sparse_solve_use_ge(shape_bucket, density_bucket)))
                reason = chosen == :julia_sparse ?
                    "QQ sparse solve heuristic stayed on Julia sparse path" :
                    "QQ sparse solve heuristic selected Nemo"
            else
                push!(thresholds, (name=:qq_sparse_rank_julia_rule, value=:heuristic))
                push!(thresholds, (name=:qq_nemo_rank_threshold, value=_qq_nemo_threshold(:rank, shape_bucket)))
                reason = chosen == :julia_sparse ?
                    "QQ sparse rank stayed on Julia sparse path" :
                    "QQ sparse rank crossed the Nemo threshold"
            end
        else
            if op == :nullspace
                push!(thresholds, (name=:qq_nemo_nullspace_threshold, value=_qq_nemo_threshold(:nullspace, shape_bucket)))
                push!(thresholds, (name=:qq_modular_nullspace_threshold, value=_qq_modular_threshold(:nullspace, shape_bucket)))
                reason = chosen == :nemo ? "QQ dense nullspace crossed the Nemo threshold" :
                         chosen == :modular ? "QQ dense nullspace crossed the modular threshold" :
                         "QQ dense nullspace stayed on Julia exact path"
            elseif op == :solve
                push!(thresholds, (name=:qq_nemo_solve_threshold, value=_qq_nemo_threshold(:solve, shape_bucket)))
                push!(thresholds, (name=:qq_modular_solve_threshold, value=_qq_modular_threshold(:solve, shape_bucket)))
                !cache && push!(thresholds, (name=:qq_nemo_direct_min_cols, value=_QQ_NEMO_DIRECT_MIN_COLS[]))
                reason = !cache && _use_nemo_QQ_direct(A) ? "QQ dense one-shot solve avoids a reusable inverse" :
                         chosen == :nemo ? "QQ dense solve crossed the Nemo threshold" :
                         chosen == :modular ? "QQ dense solve crossed the modular threshold" :
                         "QQ dense solve stayed on Julia exact path"
            else
                push!(thresholds, (name=:qq_nemo_rank_threshold, value=_qq_nemo_threshold(:rank, shape_bucket)))
                reason = chosen == :nemo ?
                    "QQ dense rank crossed the Nemo threshold" :
                    "QQ dense rank stayed on Julia exact path"
            end
        end
    elseif eltype(A) === FpElem{2}
        reason = "F2 uses the dedicated bit-packed engine"
    elseif eltype(A) === FpElem{3}
        reason = "F3 uses the dedicated table-based engine"
    elseif eltype(A) <: FpElem
        if sparse_like
            reason = "generic prime-field sparse input stays on the Julia sparse exact path"
        else
            push!(thresholds, (name=:fp_nemo_rank_threshold, value=FP_NEMO_RANK_THRESHOLD[]))
            push!(thresholds, (name=:fp_nemo_nullspace_threshold, value=FP_NEMO_NULLSPACE_THRESHOLD[]))
            push!(thresholds, (name=:fp_nemo_solve_threshold, value=FP_NEMO_SOLVE_THRESHOLD[]))
            reason = chosen == :nemo ?
                "generic prime-field dense input crossed the Nemo threshold" :
                "generic prime-field dense input stayed on the Julia exact path"
        end
    end

    return (
        chosen_backend = chosen,
        shape_bucket = shape_bucket,
        density_summary = (sparse = sparse_like, nnz = nnzA, work = work, density = density, fill = fill, density_bucket = density_bucket),
        thresholds_consulted = thresholds,
        reason = reason,
    )
end

# Conversions between Matrix{QQ} and Nemo matrices.
function _to_fmpq_mat(A::AbstractMatrix{QQ})
    _bump_counter!(_QQ_TO_NEMO_CONVERSIONS)
    return Nemo.matrix(Nemo.QQ, A)
end

function _to_fmpq_mat(A::BackendMatrix{QQ})
    if _backend_kind(A) != :nemo
        return _to_fmpq_mat(_unwrap_backend_matrix(A))
    end
    payload = _backend_payload(A)
    if payload !== nothing
        _bump_counter!(_QQ_TO_NEMO_CACHE_HITS)
        return payload
    end
    M = _to_fmpq_mat(_unwrap_backend_matrix(A))
    _set_backend_payload!(A, M)
    return M
end

function _to_fmpq_mat(A::Transpose{QQ,<:BackendMatrix{QQ}})
    return transpose(_to_fmpq_mat(parent(A)))
end

function _to_fmpq_mat(A::Adjoint{QQ,<:BackendMatrix{QQ}})
    return transpose(_to_fmpq_mat(parent(A)))
end

# Conversions between Matrix{FpElem{p}} and Nemo matrices over GF(p).
function _to_nemo_fp_mat(A::AbstractMatrix{FpElem{p}}) where {p}
    _bump_counter!(_FP_TO_NEMO_CONVERSIONS)
    Fp = Nemo.GF(p)
    m, n = size(A)
    M = Matrix{Int}(undef, m, n)
    @inbounds for i in 1:m, j in 1:n
        M[i, j] = A[i, j].val
    end
    return Nemo.matrix(Fp, M)
end

function _to_nemo_fp_mat(A::BackendMatrix{FpElem{p}}) where {p}
    if _backend_kind(A) != :nemo
        return _to_nemo_fp_mat(_unwrap_backend_matrix(A))
    end
    payload = _backend_payload(A)
    if payload isa Pair
        pp = first(payload)
        if pp == p
            _bump_counter!(_FP_TO_NEMO_CACHE_HITS)
            return last(payload)
        end
    end
    M = _to_nemo_fp_mat(_unwrap_backend_matrix(A))
    _set_backend_payload!(A, p => M)
    return M
end

function _to_nemo_fp_mat(A::Transpose{FpElem{p},<:BackendMatrix{FpElem{p}}}) where {p}
    return transpose(_to_nemo_fp_mat(parent(A)))
end

function _to_nemo_fp_mat(A::Adjoint{FpElem{p},<:BackendMatrix{FpElem{p}}}) where {p}
    return transpose(_to_nemo_fp_mat(parent(A)))
end

function _from_nemo_fp_mat(M, ::Val{p}) where {p}
    _bump_counter!(_FP_FROM_NEMO_CONVERSIONS)
    m, n = size(M)
    A = Matrix{FpElem{p}}(undef, m, n)
    @inbounds for i in 1:m, j in 1:n
        x = M[i, j]
        A[i, j] = FpElem{p}(Int(Nemo.lift(Nemo.ZZ, x)))
    end
    return A
end

function _from_fmpq_mat(M)
    _bump_counter!(_QQ_FROM_NEMO_CONVERSIONS)
    m, n = size(M)
    A = Matrix{QQ}(undef, m, n)
    @inbounds for i in 1:m, j in 1:n
        x = M[i, j]
        A[i, j] = QQ(BigInt(Nemo.numerator(x)), BigInt(Nemo.denominator(x)))
    end
    return A
end

# Only the conversion to and from Nemo depends on the coefficient type.
@inline _nemo_matrix(A::AbstractMatrix{QQ}) = _to_fmpq_mat(A)
@inline function _nemo_matrix(A::AbstractMatrix{FpElem{p}}) where {p}
    p > 3 || throw(ArgumentError("Nemo requires a prime greater than three"))
    return _to_nemo_fp_mat(A)
end

_from_nemo_matrix(::Type{QQ}, M) = _from_fmpq_mat(M)
_from_nemo_matrix(::Type{FpElem{p}}, M) where {p} = _from_nemo_fp_mat(M, Val(p))

function _rref_pivots(R)
    pivots = Int[]
    @inbounds for i in 1:size(R, 1)
        for j in 1:size(R, 2)
            if !iszero(R[i, j])
                push!(pivots, j)
                break
            end
        end
    end
    return Tuple(pivots)
end

function _nemo_pivots_mat(M)
    _, R = Nemo.rref(M)
    return _rref_pivots(R)
end

function _nemo_rref(A::AbstractMatrix{K}; pivots::Bool=true) where {K}
    _, R = Nemo.rref(_nemo_matrix(A))
    reduced = _from_nemo_matrix(K, R)
    return pivots ? (reduced, _rref_pivots(reduced)) : reduced
end

_nemo_rank(A::AbstractMatrix) = Nemo.rank(_nemo_matrix(A))

function _nemo_nullspace(A::AbstractMatrix{K}) where {K}
    _, N = Nemo.nullspace(_nemo_matrix(A))
    return _from_nemo_matrix(K, N)
end
