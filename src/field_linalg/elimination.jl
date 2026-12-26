# Reduction, rank and pivot selection share a column order. Sparse rows
# arrive in equation order, which need not be the order of their pivots.

"""Return the reduced row echelon form and, by default, its increasing pivot columns."""
rref(A::AbstractMatrix; kwargs...) = rref(_field(A), A; kwargs...)

function rref(field::AbstractCoeffField, A::AbstractMatrix; pivots::Bool=true, backend::Symbol=:auto)
    _check_input(field, A, backend)
    be = _choose_linalg_backend(field, A; op=:rref, backend)
    return be == :nemo ? _nemo_rref(field, A; pivots) : _native_rref(A, pivots)
end

_native_rref(A::AbstractMatrix{QQ}, pivots) = _rrefQQ(A; pivots)
_native_rref(A::AbstractMatrix{FpElem{2}}, pivots) = _rref_f2(A; pivots)
_native_rref(A::AbstractMatrix{FpElem{3}}, pivots) = _rref_f3(A; pivots)
_native_rref(A::AbstractMatrix{<:FpElem}, pivots) = _rref_fp(A; pivots)

"""Compute exact rank over the field determined by the coefficients of A."""
rank(A::AbstractMatrix; kwargs...) = rank(_field(A), A; kwargs...)

# Explicit rational rank accepts Float64 data. Convert before any arithmetic,
# including the small matrix shortcut, to preserve the exact binary values.
rank(field::QQField, A::AbstractMatrix{Float64}; kwargs...) =
    rank(field, Matrix{QQ}(A); kwargs...)

function rank(field::AbstractCoeffField, A::AbstractMatrix; backend::Symbol=:auto)
    _check_input(field, A, backend)
    return _rank(field, A; backend)
end

function _rank(field, A; backend)
    backend == :auto && _is_tiny_matrix(A) && return _rank_tiny_exact(A)
    be = _choose_linalg_backend(field, A; op=:rank, backend)
    return be == :nemo ? _nemo_rank(field, A) : _native_rank(A)
end

_native_rank(A::AbstractMatrix{QQ}) = _rankQQ(A)
_native_rank(A::AbstractMatrix{FpElem{2}}) = _rank_f2(A)
_native_rank(A::AbstractMatrix{FpElem{3}}) = _rank_f3(A)
_native_rank(A::AbstractMatrix{<:FpElem}) = _rank_fp(A)

"""
    rank_dim(A; backend=:auto, kwargs...) -> Int

Return the matrix rank for a dimension-only query. Over `QQField()`, the result
is exact: modular reductions can certify full rank, and otherwise exact
elimination determines the answer. The rational backends are `:auto`, `:exact`,
and `:modular`; the latter still falls back to exact elimination when needed.

Rational queries also accept `max_primes=4` (a nonnegative probe-attempt budget),
`primes=DEFAULT_MODULAR_PRIMES`, and
`small_threshold=RANKQQ_DIM_SMALL_THRESHOLD[]`. Primes dividing a denominator
or exceeding the modular kernels' safe integer range are skipped; attempted
composite moduli raise `ArgumentError`. An empty
prime list or `max_primes=0` selects exact fallback.
"""
rank_dim(A::AbstractMatrix; kwargs...) = rank_dim(_field(A), A; kwargs...)

function rank_dim(field::AbstractCoeffField, A::AbstractMatrix; backend::Symbol=:auto, kwargs...)
    _check_input(field, A, backend)
    return _rank_dim(field, A; backend, kwargs...)
end

function _rank_dim(field, A; backend, kwargs...)
    field isa QQField && return _rankQQ_dim(A; backend, kwargs...)
    return _rank(field, A; backend)
end

function _sparse_elimination(A::SparseMatrixCSC{K,Int}) where {K}
    R = _SparseRREF{K}(size(A, 2))
    isempty(A) && return R
    return _reduce_sparse_rows!(R, _sparse_rows(A))
end

function _reduce_sparse_rows!(R, rows)
    maxrank = min(length(rows), R.nvars)
    for row in rows
        _sparse_rref_push_homogeneous!(R, row)
        _rref_rank(R) == maxrank && break
    end
    return R
end

# A pivot query can stop before constructing the entire reduced matrix.
_native_pivots(A::AbstractMatrix{QQ}) = _pivot_columnsQQ(A)
_native_pivots(A::AbstractMatrix{FpElem{2}}) = _pivot_cols_f2(A)
_native_pivots(A::AbstractMatrix{FpElem{3}}) = _pivot_cols_f3(A)
_native_pivots(A::AbstractMatrix{<:FpElem}) = last(_rref_fp(A))
_native_pivots(A::SparseMatrixCSC{FpElem{2},Int}) = _pivot_cols_f2(A)
_native_pivots(A::SparseMatrixCSC{FpElem{3},Int}) = _pivot_cols_f3(A)
_native_pivots(A::SparseMatrixCSC{<:FpElem,Int}) = sort!(_sparse_elimination(A).pivot_cols)

"""
    pivot_columns(A; backend=:auto)

Indices of the first independent columns, in input order.
"""
pivot_columns(A::AbstractMatrix; kwargs...) = pivot_columns(_field(A), A; kwargs...)

function pivot_columns(field::AbstractCoeffField, A::AbstractMatrix; backend::Symbol=:auto)
    _check_input(field, A, backend)
    be = _choose_linalg_backend(field, A; op=:colspace, backend)
    pivots = be == :nemo ? _nemo_pivots_mat(_nemo_matrix(field, A)) : _native_pivots(A)
    return collect(Int, pivots)
end

@inline function _free_columns_from_pivots(n::Int, pivs)
    free = Int[]
    sizehint!(free, max(0, n - length(pivs)))
    piv_i = 1
    npiv = length(pivs)
    @inbounds for j in 1:n
        if piv_i <= npiv && pivs[piv_i] == j
            piv_i += 1
        else
            push!(free, j)
        end
    end
    return free
end

"""A reduction, its ordered pivots and the corresponding columns of the input."""
struct EliminationSummary{K,R}
    rref::R
    pivots::Vector{Int}
    image_basis::Matrix{K}
end

"""
    elimination_summary(A; backend=:auto)

Reduce once and retain the original pivot columns. Rank, kernel and image
queries on this object use the same reduction over any supported field.
"""
elimination_summary(A::AbstractMatrix; kwargs...) = elimination_summary(_field(A), A; kwargs...)

function elimination_summary(field::AbstractCoeffField, A::AbstractMatrix{K};
                             backend::Symbol=:auto) where {K}
    _check_input(field, A, backend)
    if A isa SparseMatrixCSC{K,Int} && backend != :nemo
        R = _sparse_elimination(A)
        pivots = sort(R.pivot_cols)
    else
        R, indices = rref(field, A; backend)
        pivots = collect(Int, indices)
    end
    return EliminationSummary(R, pivots, _img_from_pivots(K, A, pivots))
end

rank(S::EliminationSummary) = length(S.pivots)
