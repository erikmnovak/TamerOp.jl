# Restricted operations share the ordinary field checks, including when
# row or column selections are empty. Keep sparse restrictions sparse.
function rank_restricted(A::AbstractMatrix,
                         rows::AbstractVector{Int}, cols::AbstractVector{Int};
                         backend::Symbol=:auto, check::Bool=false)
    _check_backend(A, :rank, backend)
    if _is_sparse_like(A) && !(A isa SparseMatrixCSC)
        A, rows, cols = parent(A), cols, rows
    end
    (isempty(rows) || isempty(cols)) && return 0
    if eltype(A) === QQ && backend === :nemo
        return _rank_restricted_nemo(A, rows, cols; check)
    end
    return _rank_restricted(A, rows, cols; backend, check)
end

function _rank_restricted(A::SparseMatrixCSC{K},
                          rows::AbstractVector{Int}, cols::AbstractVector{Int};
                          backend::Symbol=:auto, check::Bool=false) where {K}
    nr, nc = length(rows), length(cols)
    if backend in (:nemo, :modular)
        return rank(_sparse_extract_restricted(A, rows, cols; check); backend)
    end
    if backend === :auto && _is_tiny_matrix_dims(nr, nc) &&
            (K === QQ || K === FpElem{2} || K === FpElem{3})
        return rank(Matrix(_sparse_extract_restricted(A, rows, cols; check)); backend)
    end
    K === FpElem{2} && return _rank_restricted_f2(A, rows, cols; check)
    K === FpElem{3} && return _rank_restricted_f3(A, rows, cols; check)

    # Restrict in local coordinates so the workspace scales with the selection.
    equations = [SparseRow{K}() for _ in rows]
    _foreach_restricted_entry(A, rows, cols, check) do i, j, value
        push!(equations[i].idx, j)
        push!(equations[i].val, value)
    end
    return _rref_rank(_reduce_sparse_rows!(_SparseRREF{K}(nc), equations))
end

function _foreach_restricted_entry(f, A::SparseMatrixCSC, rows, cols, check)
    if check
        @assert all(i -> 1 <= i <= size(A, 1), rows)
        @assert all(j -> 1 <= j <= size(A, 2), cols)
    end
    loc = _build_row_locator(rows, size(A, 1))
    for (j, col) in enumerate(cols), ptr in nzrange(A, col)
        i = _row_lookup(loc, rowvals(A)[ptr])
        i == 0 && continue
        value = nonzeros(A)[ptr]
        iszero(value) || f(i, j, value)
    end
end

function _sparse_extract_restricted(A::SparseMatrixCSC{K}, rows, cols; check::Bool=false) where {K}
    nr, nc = length(rows), length(cols)
    (nr == 0 || nc == 0) && return spzeros(K, nr, nc)
    I, J, V = Int[], Int[], K[]
    _foreach_restricted_entry(A, rows, cols, check) do i, j, value
        push!(I, i)
        push!(J, j)
        push!(V, value)
    end
    return sparse(I, J, V, nr, nc)
end

function _rank_restricted(A::AbstractMatrix,
                          rows::AbstractVector{Int}, cols::AbstractVector{Int};
                          backend::Symbol=:auto, check::Bool=false)
    return rank(_restricted_matrix(A, rows, cols; check); backend)
end

function _foreach_restricted_entry(f, A::AbstractMatrix, rows, cols, check)
    for (j, col) in enumerate(cols), (i, row) in enumerate(rows)
        f(i, j, A[row, col])
    end
end

# Pack the selected entries directly, without allocating a Julia submatrix.
function _rank_restricted_nemo(A::AbstractMatrix{QQ}, rows, cols; check)
    M = Nemo.QQMatrix(length(rows), length(cols))
    _foreach_restricted_entry(A, rows, cols, check) do i, j, value
        isfinite(value) || throw(ArgumentError("Nemo requires finite rational entries"))
        M[i, j] = value
    end
    return Nemo.rank(M)
end

# Each word names 64 consecutive indices. Ignore padding beyond the
# logical dimension and validate counts before using the decoded indices.
function _decode_words_to_indices(words, limit, count)
    0 <= count <= limit || throw(DimensionMismatch("invalid selection count $count for dimension $limit"))
    indices = sizehint!(Int[], min(count, 64 * length(words)))
    for (k, word) in enumerate(words)
        offset = 64 * (k - 1)
        while !iszero(word)
            index = offset + trailing_zeros(word) + 1
            index > limit && break
            push!(indices, index)
            word &= word - UInt64(1)
        end
    end
    length(indices) == count || throw(DimensionMismatch(
        "mask selects $(length(indices)) indices, expected $count"))
    return indices
end

function _restricted_indices(A, row_words, col_words, nr, nc, nrows, ncols)
    0 <= nrows <= size(A, 1) && 0 <= ncols <= size(A, 2) ||
        throw(DimensionMismatch("mask dimensions exceed the matrix dimensions"))
    rows = _decode_words_to_indices(row_words, nrows, nr)
    cols = _decode_words_to_indices(col_words, ncols, nc)
    return rows, cols
end

function rank_restricted_words(A::AbstractMatrix,
                               row_words::AbstractVector{UInt64},
                               col_words::AbstractVector{UInt64},
                               nr::Int,
                               nc::Int;
                               nrows::Int=size(A, 1),
                               ncols::Int=size(A, 2),
                               backend::Symbol=:auto,
                               check::Bool=false)
    rows, cols = _restricted_indices(A, row_words, col_words, nr, nc, nrows, ncols)
    be = _word_rank_backend(A, nr, nc, row_words, col_words, backend)
    return rank_restricted(A, rows, cols; backend=be, check)
end

function colspace_restricted_words(A::AbstractMatrix,
                                   row_words::AbstractVector{UInt64},
                                   col_words::AbstractVector{UInt64},
                                   nr::Int,
                                   nc::Int;
                                   nrows::Int=size(A, 1),
                                   ncols::Int=size(A, 2),
                                   backend::Symbol=:auto,
                                   pivots::Bool=false,
                                   check::Bool=false)
    _check_backend(A, :colspace, backend)
    rows, cols = _restricted_indices(A, row_words, col_words, nr, nc, nrows, ncols)
    if isempty(rows) || isempty(cols)
        Z = zeros(eltype(A), nr, 0)
        return pivots ? (Z, Int[]) : Z
    end
    selected = _restricted_matrix(A, rows, cols; check)
    C, local_pivots = _colspace_with_pivots(selected; backend)
    return pivots ? (C, cols[local_pivots]) : C
end

@inline function _restricted_rhs_view(Y::AbstractVector, rows::AbstractVector{Int})
    return view(Y, rows)
end

@inline function _restricted_rhs_view(Y::AbstractMatrix, rows::AbstractVector{Int})
    return view(Y, rows, :)
end

function _restricted_matrix(A, rows, cols; check=false)
    if A isa SparseMatrixCSC
        return _sparse_extract_restricted(A, rows, cols; check)
    elseif _is_sparse_like(A)
        return transpose(_sparse_extract_restricted(parent(A), cols, rows; check))
    end
    return view(A, rows, cols)
end

function nullspace_restricted(A::AbstractMatrix,
                              rows::AbstractVector{Int}, cols::AbstractVector{Int};
                              backend::Symbol=:auto, check::Bool=false)
    _check_backend(A, :nullspace, backend)
    isempty(cols) && return zeros(eltype(A), 0, 0)
    isempty(rows) && return Matrix{eltype(A)}(I, length(cols), length(cols))
    return nullspace(_restricted_matrix(A, rows, cols; check); backend)
end

function solve_fullcolumn_restricted(B::AbstractMatrix,
                                     rows::AbstractVector{Int}, cols::AbstractVector{Int},
                                     Y::AbstractVecOrMat;
                                     check_rhs::Bool=true, backend::Symbol=:auto,
                                     check::Bool=false, kwargs...)
    _check_system(B, Y)
    Bsub = _restricted_matrix(B, rows, cols; check)
    Ysub = _restricted_rhs_view(Y, rows)
    return solve_fullcolumn(Bsub, Ysub; check_rhs, backend, kwargs...)
end

function solve_fullcolumn_restricted_words(B::AbstractMatrix,
                                           Y::AbstractMatrix,
                                           row_words::AbstractVector{UInt64},
                                           col_words::AbstractVector{UInt64},
                                           nr::Int,
                                           nc::Int;
                                           nrows::Int=size(Y, 1),
                                           ncols::Int=size(Y, 2),
                                           check_rhs::Bool=true,
                                           backend::Symbol=:auto,
                                           check::Bool=false, kwargs...)
    _check_coefficients(eltype(B), eltype(Y))
    rows, cols = _restricted_indices(Y, row_words, col_words, nr, nc, nrows, ncols)
    Ysub = _restricted_matrix(Y, rows, cols; check)
    return solve_fullcolumn(B, Ysub; check_rhs, backend, kwargs...)
end
