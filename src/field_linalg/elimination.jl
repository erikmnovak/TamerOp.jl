# Reduction, rank and pivot selection share a column order. Sparse rows
# arrive in equation order, which need not be the order of their pivots.

"""Return the reduced row echelon form and, by default, its increasing pivot columns."""
function rref(A::AbstractMatrix; pivots::Bool=true, backend::Symbol=:auto)
    _check_input(A, backend)
    be = _choose_linalg_backend(A; op=:rref, backend)
    return be == :nemo ? _nemo_rref(A; pivots) : _native_rref(A, pivots)
end

_native_rref(A::AbstractMatrix{QQ}, pivots) = _rrefQQ(A; pivots)
_native_rref(A::AbstractMatrix{FpElem{2}}, pivots) = _rref_f2(A; pivots)
_native_rref(A::AbstractMatrix{FpElem{3}}, pivots) = _rref_f3(A; pivots)
_native_rref(A::AbstractMatrix{<:FpElem}, pivots) = _rref_fp(A; pivots)

"""Compute exact rank over the field determined by the coefficients of A."""
function rank(A::AbstractMatrix; backend::Symbol=:auto)
    _check_input(A, backend)
    return _rank(A; backend)
end

function _rank(A; backend)
    backend == :auto && _is_tiny_matrix(A) && return _rank_tiny_exact(A)
    be = _choose_linalg_backend(A; op=:rank, backend)
    return be == :nemo ? _nemo_rank(A) : _native_rank(A)
end

_native_rank(A::AbstractMatrix{QQ}) = _rankQQ(A)
_native_rank(A::AbstractMatrix{FpElem{2}}) = _rank_f2(A)
_native_rank(A::AbstractMatrix{FpElem{3}}) = _rank_f3(A)
_native_rank(A::AbstractMatrix{<:FpElem}) = _rank_fp(A)

"""
    rank_dim(A; backend=:auto, max_primes=4, primes=DEFAULT_MODULAR_PRIMES,
             small_threshold=RANKQQ_DIM_SMALL_THRESHOLD[]) -> Int

Compute the exact rank for a dimension query. For rational matrices,
`backend=:modular` tries to certify full rank by reduction modulo primes.
Any inconclusive result falls back to exact elimination. The default
`:auto` skips these probes for matrices with at most `small_threshold`
entries. Other backends and prime fields use the ordinary rank algorithm.

At most `max_primes` entries of `primes` are tried. Primes that divide a
denominator or exceed the safe integer range are skipped and count toward
the budget. A composite modulus raises `ArgumentError` when tried.
"""
function rank_dim(A::AbstractMatrix; backend::Symbol=:auto,
                  max_primes::Int=4, primes::Vector{Int}=DEFAULT_MODULAR_PRIMES,
                  small_threshold::Int=RANKQQ_DIM_SMALL_THRESHOLD[])
    _check_input(A, backend)
    if eltype(A) === QQ && backend in (:auto, :exact, :modular)
        return _rankQQ_dim(A; backend, max_primes, primes, small_threshold)
    end
    return _rank(A; backend)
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
function pivot_columns(A::AbstractMatrix; backend::Symbol=:auto)
    _check_input(A, backend)
    be = _choose_linalg_backend(A; op=:colspace, backend)
    pivots = be == :nemo ? _nemo_pivots_mat(_nemo_matrix(A)) : _native_pivots(A)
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
struct EliminationSummary{K,R} <: _CoefficientObject{K}
    rref::R
    pivots::Vector{Int}
    image_basis::Matrix{K}
end

"""
    elimination_summary(A; backend=:auto)

Reduce once and retain the original pivot columns. Rank, kernel and image
queries on this object use the same reduction over any supported field.
"""
function elimination_summary(A::AbstractMatrix{K};
                             backend::Symbol=:auto) where {K}
    _check_input(A, backend)
    if A isa SparseMatrixCSC{K,Int} && backend != :nemo
        R = _sparse_elimination(A)
        pivots = sort(R.pivot_cols)
    else
        R, indices = rref(A; backend)
        pivots = collect(Int, indices)
    end
    return EliminationSummary(R, pivots, _img_from_pivots(K, A, pivots))
end

rank(S::EliminationSummary) = length(S.pivots)
