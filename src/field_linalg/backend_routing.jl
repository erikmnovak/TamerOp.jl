# The operation, coefficient type and storage determine which algorithms
# apply. Execution and inspection run the same selector. Only inspection
# collects threshold values and the reason for the final decision.

mutable struct _BackendTrace
    thresholds::Vector{NamedTuple}
    reason::String
end

@inline function _threshold(trace, name, value)
    trace === nothing || push!(trace.thresholds, (; name, value))
    return value
end

@inline function _select(trace, backend, reason)
    trace === nothing || (trace.reason = reason)
    return backend
end

@inline _generic_prime(::Type) = false
@inline _generic_prime(::Type{FpElem{p}}) where {p} = p > 3
@inline _supports_nemo(::Type{K}) where {K} = K === QQ || _generic_prime(K)

@inline _sparse_ternary(A, op) =
    eltype(A) === FpElem{3} && _is_sparse_like(A) && op in (:rank, :rref, :colspace, :nullspace)

# Restricted operations also validate empty selections before returning.
@inline function _check_backend(A, op, backend)
    K = eltype(A)
    _check_field(K)
    op in (:rank, :rref, :colspace, :nullspace, :solve, :factor, :summary, :particular) ||
        throw(ArgumentError("unknown exact linear algebra operation $op"))
    backend in (:auto, :julia_exact) && return
    backend === :nemo && _supports_nemo(K) && _have_nemo() && return
    backend === :exact && op === :rank && K === QQ && return
    backend === :modular && K === QQ && op in (:rank, :nullspace, :solve) && return
    backend === :julia_sparse && _is_sparse_like(A) &&
        (K === QQ || op in (:summary, :particular) || _sparse_ternary(A, op)) && return
    backend === :fp_sparse && _generic_prime(K) && _is_sparse_like(A) && return
    backend === :f2_bit && K === FpElem{2} && return
    backend === :f3_table && K === FpElem{3} && !_sparse_ternary(A, op) && return
    throw(ArgumentError("backend $backend does not support $op on $(typeof(A))"))
end

# A structured representation can implement the operation without building
# a matrix. Explicit backend requests still use the requested algorithm.
_use_structural_backend(A, op) = false
function _structural_rank end
function _structural_pivots end
function _structural_nullspace end
function _structural_solve end

function _choose_linalg_backend(A; op::Symbol=:rank, backend::Symbol=:auto,
                                cache::Bool=true, factor=nothing,
                                small_threshold::Int=RANKQQ_DIM_SMALL_THRESHOLD[],
                                trace=nothing)
    _check_backend(A, op, backend)
    if factor !== nothing
        op === :solve || throw(ArgumentError("a solve factor requires op=:solve"))
        _check_factor(A, factor)
        stored = _factor_backend(A, factor)
        backend === :auto || backend === stored ||
            error("solve_fullcolumn: explicit backend $backend does not match factor backend $stored")
        return _select(trace, stored, "The supplied factor determines the solver.")
    end
    if backend !== :auto && backend !== :exact
        return _select(trace, backend, "The caller selected this backend.")
    end
    if _use_structural_backend(A, op)
        return _select(trace, :structural, "The inclusion map gives the answer directly.")
    end
    if op === :rank && _is_tiny_matrix(A)
        return _select(trace, :tiny, "The matrix fits the small rank kernel.")
    end

    K = eltype(A)
    if (_is_sparse_like(A) && op in (:summary, :particular)) || _sparse_ternary(A, op)
        return _select(trace, :julia_sparse, "Eliminate sparse rows directly.")
    end
    if K === QQ
        shape = _qq_shape_bucket(size(A)...)
        _is_sparse_like(A) && return _sparse_qq_backend(A, op, shape, trace)
        return _dense_qq_backend(A, op, shape, cache, backend, small_threshold, trace)
    end
    K === FpElem{2} && return _select(trace, :f2_bit, "Use the binary field engine.")
    K === FpElem{3} && return _select(trace, :f3_table, "Use the ternary field engine.")
    _is_sparse_like(A) && return _select(trace, :fp_sparse, "Use sparse prime field elimination.")
    if _have_nemo() && _nemo_dense_compatible(A)
        limit = if op === :rank
            _threshold(trace, :fp_nemo_rank_threshold, FP_NEMO_RANK_THRESHOLD[])
        elseif op === :nullspace
            _threshold(trace, :fp_nemo_nullspace_threshold, FP_NEMO_NULLSPACE_THRESHOLD[])
        elseif op in (:solve, :factor)
            _threshold(trace, :fp_nemo_solve_threshold, FP_NEMO_SOLVE_THRESHOLD[])
        else
            nothing
        end
        limit !== nothing && length(A) >= limit &&
            return _select(trace, :nemo, "The dense prime field matrix reached the Nemo threshold.")
    end
    return _select(trace, :julia_exact, "Use native prime field elimination.")
end

function _dense_qq_backend(A, op, shape, cache, backend, small_threshold, trace)
    work = length(A)
    if op === :factor && _dense_QQ_solve_candidate(A,
            _threshold(trace, :qq_nemo_factor_min_cols, _QQ_NEMO_FACTOR_MIN_COLS[]))
        return _select(trace, :nemo, "The leading minor and matrix are dense enough for Nemo factors.")
    elseif op === :solve && !cache && _dense_QQ_solve_candidate(A,
            _threshold(trace, :qq_nemo_direct_min_cols, _QQ_NEMO_DIRECT_MIN_COLS[]))
        return _select(trace, :nemo, "Solve once with Nemo without building an inverse.")
    end
    if op in (:nullspace, :solve, :factor)
        kind = op === :factor ? :solve : op
        name = kind === :solve ? :qq_nemo_solve_threshold : :qq_nemo_nullspace_threshold
        if _have_nemo() && work >= _threshold(trace, name, _qq_nemo_threshold(kind, shape))
            return _select(trace, :nemo, "The operation reached its Nemo threshold.")
        end
        name = kind === :solve ? :qq_modular_solve_threshold : :qq_modular_nullspace_threshold
        if work >= _threshold(trace, name, _qq_modular_threshold(kind, shape))
            # A modular solution cannot serve as a reusable factor.
            if op === :factor
                return _select(trace, _have_nemo() ? :nemo : :julia_exact,
                               "Repeated solves require an exact factor.")
            end
            return _select(trace, :modular, "The operation reached its modular threshold.")
        end
    end
    if _have_nemo() && work >= _threshold(trace, :qq_nemo_rank_threshold, _qq_nemo_threshold(:rank, shape))
        return _select(trace, :nemo, "The matrix reached the Nemo elimination threshold.")
    end
    if op === :rank && work > _threshold(trace, :rankqq_dim_small_threshold, small_threshold)
        # Between the small and Nemo thresholds, try a certificate first.
        # Direct elimination in this range can create large rational temporaries.
        istriu(A) && return _select(trace, :julia_exact, "Use forward pivots on the triangular matrix.")
        backend === :auto && return _select(trace, :modular, "Try to certify full rational rank modulo a prime.")
        _have_nemo() && return _select(trace, :nemo, "Use Nemo for direct rank above the small matrix threshold.")
    end
    return _select(trace, :julia_exact, "Use native rational elimination.")
end

function _sparse_qq_backend(A, op, shape, trace)
    _have_nemo() || return _select(trace, :julia_sparse, "Nemo is disabled.")
    work, count = length(A), _sparse_nnz(A)
    density = iszero(work) ? 0.0 : count / work
    if op in (:solve, :factor)
        bucket = _qq_sparse_density_bucket(_qq_sparse_solve_fill(A))
        limit = _threshold(trace, :qq_sparse_solve_threshold, _qq_sparse_solve_threshold(shape, bucket))
        above = _threshold(trace, :qq_sparse_solve_use_ge, _qq_sparse_solve_use_ge(shape, bucket))
        use_nemo = above ? count >= limit : count <= limit
        return _select(trace, use_nemo ? :nemo : :julia_sparse,
                       "The sparse solve policy uses shape, fill and nonzero count.")
    elseif op === :colspace
        native = density < 0.10 && count <= _threshold(trace, :qq_sparse_colspace_nnz, 2_048)
        return _select(trace, native ? :julia_sparse : :nemo, "Use the sparse pivot selection policy.")
    end

    # Elimination growth makes sparse nullspace computations cross over
    # earlier than rank computations on the same matrix.
    if op === :nullspace
        limit = _threshold(trace, :qq_nemo_nullspace_threshold, _qq_nemo_threshold(:nullspace, shape))
        sparse_limit = min(limit, max(512, fld(RANKQQ_DIM_SMALL_THRESHOLD[], 4)))
    else
        limit = _threshold(trace, :qq_nemo_rank_threshold, _qq_nemo_threshold(:rank, shape))
        sparse_limit = op === :rank ? max(RANKQQ_DIM_SMALL_THRESHOLD[], limit) : 0
        if density < 0.10 && work <= 2_000
            return _select(trace, :julia_sparse, "Keep the small sparse matrix in Julia.")
        end
    end
    if work < limit || (density < 0.10 && count <= _threshold(trace, :qq_sparse_nnz, sparse_limit))
        return _select(trace, :julia_sparse, "Eliminate sparse rows in Julia.")
    end
    return _select(trace, :nemo, "The sparse elimination reached the Nemo threshold.")
end

# Masked rational rank can pack a selection directly into a Nemo matrix.
# Otherwise dispatch on the extracted submatrix with the usual rank policy.
function _word_rank_backend(A, nr, nc, row_words, col_words, backend)
    backend === :auto && eltype(A) === QQ && _have_nemo() || return backend
    work = nr * nc
    if _is_sparse_like(A)
        limit = RANKQQ_RESTRICTED_SPARSE_WORDS_NEMO_THRESHOLD[]
    else
        # Small dense masks cost less as ordinary indexed views.
        if length(row_words) <= 1 && length(col_words) <= 1 && work <= RANK_RESTRICTED_WORDS_SMALL_WORK_THRESHOLD[]
            return :auto
        end
        limit = min(_qq_nemo_threshold(:rank, _qq_shape_bucket(nr, nc)),
                    RANKQQ_RESTRICTED_WORDS_NEMO_THRESHOLD[])
    end
    return work >= limit ? :nemo : :auto
end

"""Inspect the execution decision without running a kernel."""
function _explain_backend_choice(A; kwargs...)
    trace = _BackendTrace(NamedTuple[], "")
    chosen = _choose_linalg_backend(A; kwargs..., trace)
    work = length(A)
    sparse_like = _is_sparse_like(A)
    rational = eltype(A) === QQ
    count = sparse_like ? _sparse_nnz(A) : nothing
    fill = sparse_like && rational ? _qq_sparse_solve_fill(A) : nothing
    return (chosen_backend=chosen,
            shape_bucket=rational ? _qq_shape_bucket(size(A)...) : nothing,
            density_summary=(sparse=sparse_like, nnz=count, work=work,
                             density=sparse_like && work > 0 ? count / work : nothing,
                             fill=fill, density_bucket=fill === nothing ? nothing : _qq_sparse_density_bucket(fill)),
            thresholds_consulted=trace.thresholds, reason=trace.reason)
end
