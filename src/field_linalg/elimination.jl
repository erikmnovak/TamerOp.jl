# Reduction, rank and pivot selection share a column order. Sparse rows
# arrive in equation order, which need not be the order of their pivots.

"""Return the reduced row echelon form and, by default, its increasing pivot columns."""
function rref(A::AbstractMatrix; pivots::Bool=true, backend::Symbol=:auto)
    be = _choose_linalg_backend(A; op=:rref, backend)
    return _reduce_matrix(A, be, pivots)
end

function _reduce_matrix(A, be, pivots)
    be === :nemo && return _nemo_rref(A; pivots)
    if be in (:julia_sparse, :fp_sparse)
        return _sparse_rref_matrix(_is_sparse_like(A) ? A : sparse(A), pivots)
    end
    return _native_rref(A, pivots)
end

_native_rref(A::AbstractMatrix{QQ}, pivots) = _rrefQQ(A; pivots)
_native_rref(A::AbstractMatrix{FpElem{2}}, pivots) = _rref_f2(A; pivots)
_native_rref(A::AbstractMatrix{FpElem{3}}, pivots) = _rref_f3(A; pivots)
_native_rref(A::AbstractMatrix{<:FpElem}, pivots) = _rref_fp(A; pivots)

"""
    rank(A; backend=:auto, max_primes=4, primes=DEFAULT_MODULAR_PRIMES,
         small_threshold=RANKQQ_DIM_SMALL_THRESHOLD[]) -> Int

Return the exact rank over the field determined by the entries of A.
Automatic selection uses the storage format and matrix size. Large dense
rational matrices can benefit from a modular certificate of full rank.

For rational matrices, `backend=:modular` requests that certificate and
`backend=:exact` skips it. A reduction of deficient rank is inconclusive,
so exact elimination decides the answer whenever certification fails.
Automatic selection considers modular reduction above `small_threshold`
entries. It keeps sparse rows, triangular matrices and matrices already
large enough for Nemo on their direct paths. For matrices eligible for
automatic probes, direct elimination uses Nemo when available. Select
`backend=:julia_exact` to require native elimination.

At most `max_primes` entries of `primes` are tried, including primes
that divide a denominator or exceed the safe integer range. A composite
modulus raises `ArgumentError` when tried.
"""
function rank(A::AbstractMatrix; backend::Symbol=:auto,
              max_primes::Int=4, primes::Vector{Int}=DEFAULT_MODULAR_PRIMES,
              small_threshold::Int=RANKQQ_DIM_SMALL_THRESHOLD[])
    max_primes >= 0 || throw(ArgumentError("rank: max_primes must be nonnegative"))
    small_threshold >= 0 || throw(ArgumentError("rank: small_threshold must be nonnegative"))
    be = _choose_linalg_backend(A; op=:rank, backend, small_threshold)
    if be === :modular
        _certify_full_rank(A, primes, max_primes) && return min(size(A)...)
        be = _choose_linalg_backend(A; op=:rank, backend=:exact, small_threshold)
    end
    be === :structural && return _structural_rank(A)
    be === :tiny && return length(_forward_pivots(A))
    be === :nemo && return _nemo_rank(A)
    return _native_rank(A)
end

# Transposition preserves rank. Sparse row reduction already knows the
# number of pivots. The binary engine instead packs columns into words.
function _native_rank(A)
    M = _is_sparse_like(A) ? _sparse_parent(A) : A
    if M isa SparseMatrixCSC && eltype(M) !== FpElem{2}
        return _rref_rank(_sparse_elimination(M))
    end
    return length(_native_pivots(M))
end

function _sparse_elimination(A::AbstractMatrix{K}) where {K}
    R = _SparseRREF{K}(size(A, 2))
    isempty(A) && return R
    return _reduce_sparse_rows!(R, _sparse_rows(A))
end

# Materialize ordered rows only when the caller asks for the reduced matrix.
function _sparse_rref_matrix(A, pivots)
    R = _sparse_elimination(A)
    reduced = zeros(eltype(A), size(A))
    cols = sort(R.pivot_cols)
    for (i, p) in enumerate(cols)
        row = R.pivot_rows[R.pivot_pos[p]]
        @inbounds for t in eachindex(row.idx)
            reduced[i, row.idx[t]] = row.val[t]
        end
    end
    return pivots ? (reduced, Tuple(cols)) : reduced
end

function _reduce_sparse_rows!(R, rows)
    maxrank = min(length(rows), R.nvars)
    for row in rows
        _sparse_rref_push_homogeneous!(R, row)
        _rref_rank(R) == maxrank && break
    end
    return R
end

# Pivot columns need forward elimination only. The left-to-right pivot scan
# selects the same columns as RREF, without reducing above each pivot or
# normalizing rows whose reduced entries will never be returned.
function _forward_pivots(A::AbstractMatrix{K}) where {K}
    M = Matrix{K}(A)
    K === QQ && !all(isfinite, M) && throw(ArgumentError("pivots require finite rational entries"))
    m, n = size(M)
    pivs = Int[]
    row = 1
    for col in 1:n
        pivrow = 0
        @inbounds for r in row:m
            if !iszero(M[r, col])
                pivrow = r
                break
            end
        end
        pivrow == 0 && continue
        push!(pivs, col)
        row == m && break
        if pivrow != row
            @inbounds for j in col:n
                M[row, j], M[pivrow, j] = M[pivrow, j], M[row, j]
            end
        end
        pivot = M[row, col]
        @inbounds for r in row+1:m
            value = M[r, col]
            iszero(value) && continue
            fac = isone(pivot) ? value : value / pivot
            M[r, col] = zero(K)
            unit_factor = isone(fac)
            for j in col+1:n
                value = M[row, j]
                iszero(value) && continue
                M[r, j] -= unit_factor ? value : fac * value
            end
        end
        row += 1
    end
    return pivs
end

function _native_pivots(A)
    if _is_sparse_like(A)
        return sort!(_sparse_elimination(A).pivot_cols)
    elseif eltype(A) === FpElem{3}
        return collect(Int, last(_rref_f3(A)))
    end
    return _forward_pivots(A)
end
_native_pivots(A::AbstractMatrix{FpElem{2}}) = _pivot_cols_f2(A)

"""
    pivot_columns(A; backend=:auto)

Indices of the first independent columns, in input order.
"""
function pivot_columns(A::AbstractMatrix; backend::Symbol=:auto)
    be = _choose_linalg_backend(A; op=:colspace, backend)
    be === :structural && return _structural_pivots(A)
    pivots = be == :nemo ? _nemo_pivots_mat(_nemo_matrix(A)) : _native_pivots(A)
    return pivots isa Vector{Int} ? pivots : collect(Int, pivots)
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
function elimination_summary(A::AbstractMatrix; backend::Symbol=:auto)
    be = _choose_linalg_backend(A; op=:summary, backend)
    return _elimination_summary(A, be)
end

function _elimination_summary(A::AbstractMatrix{K}, be) where {K}
    if be in (:julia_sparse, :fp_sparse)
        R = _sparse_elimination(A)
        pivots = sort(R.pivot_cols)
    else
        R, indices = _reduce_matrix(A, be, true)
        pivots = collect(Int, indices)
    end
    return EliminationSummary(R, pivots, _img_from_pivots(A, pivots))
end

rank(S::EliminationSummary) = length(S.pivots)
