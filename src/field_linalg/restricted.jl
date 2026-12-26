# Restricted operations share the ordinary field checks, including when
# row or column selections are empty. Keep sparse restrictions sparse.
rank_restricted(A::AbstractMatrix, rows, cols; kwargs...) =
    rank_restricted(_field(A), A, rows, cols; kwargs...)
nullspace_restricted(A::AbstractMatrix, rows, cols; kwargs...) =
    nullspace_restricted(_field(A), A, rows, cols; kwargs...)
solve_fullcolumn_restricted(A::AbstractMatrix, rows, cols, Y; kwargs...) =
    solve_fullcolumn_restricted(_field(A), A, rows, cols, Y; kwargs...)

rank_restricted_words(A::AbstractMatrix, rows, cols, nr, nc; kwargs...) =
    rank_restricted_words(_field(A), A, rows, cols, nr, nc; kwargs...)
colspace_restricted_words(A::AbstractMatrix, rows, cols, nr, nc; kwargs...) =
    colspace_restricted_words(_field(A), A, rows, cols, nr, nc; kwargs...)
solve_fullcolumn_restricted_words(B::AbstractMatrix, Y, rows, cols, nr, nc; kwargs...) =
    solve_fullcolumn_restricted_words(_field(B), B, Y, rows, cols, nr, nc; kwargs...)

function rank_restricted(field::AbstractCoeffField, A::AbstractMatrix,
                         rows::AbstractVector{Int}, cols::AbstractVector{Int};
                         backend::Symbol=:auto, kwargs...)
    _check_input(field, A, backend)
    return _rank_restricted(field, A, rows, cols; backend, kwargs...)
end

function _rank_restricted(field::AbstractCoeffField, A::SparseMatrixCSC{K,Int},
                          rows::AbstractVector{Int}, cols::AbstractVector{Int};
                          backend::Symbol=:auto, check::Bool=false) where {K}
    nr, nc = length(rows), length(cols)
    (nr == 0 || nc == 0) && return 0
    if _is_tiny_matrix_dims(nr, nc) && !(field isa PrimeField && field.p > 3)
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

function _foreach_restricted_entry(f, A, rows, cols, check)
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

function _sparse_extract_restricted(A::SparseMatrixCSC{K,Int}, rows, cols; check::Bool=false) where {K}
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

function _rank_restricted(field::AbstractCoeffField, A::AbstractMatrix,
                          rows::AbstractVector{Int}, cols::AbstractVector{Int};
                          backend::Symbol=:auto, check::Bool=false)
    nr = length(rows)
    nc = length(cols)
    if nr == 0 || nc == 0
        return 0
    end
    return rank(field, view(A, rows, cols); backend)
end

@inline function _active_words_nonempty(words::AbstractVector{UInt64})::Bool
    @inbounds for w in words
        w == 0 || return true
    end
    return false
end

const RANKQQ_RESTRICTED_SPARSE_WORDS_NEMO_THRESHOLD = Ref(256)
const RANK_RESTRICTED_WORDS_SMALL_WORDS = Ref(1)
const RANK_RESTRICTED_WORDS_SMALL_WORK_THRESHOLD = Ref(256)

@inline function _small_words_mask_regime(row_words::AbstractVector{UInt64},
                                          col_words::AbstractVector{UInt64},
                                          nr::Int,
                                          nc::Int)
    return length(row_words) <= RANK_RESTRICTED_WORDS_SMALL_WORDS[] &&
           length(col_words) <= RANK_RESTRICTED_WORDS_SMALL_WORDS[] &&
           nr * nc <= RANK_RESTRICTED_WORDS_SMALL_WORK_THRESHOLD[]
end

function _decode_words_to_indices_small(words::AbstractVector{UInt64}, nmax::Int, nactive::Int)
    out = Vector{Int}(undef, nactive)
    k = 0
    @inbounds for wd in eachindex(words)
        w = words[wd]
        while w != 0
            tz = trailing_zeros(w)
            idx = ((wd - 1) << 6) + tz + 1
            if idx <= nmax
                k += 1
                out[k] = idx
            end
            w &= w - UInt64(1)
        end
    end
    return out
end

function _decode_selected_cols_from_words(col_words::AbstractVector{UInt64},
                                          ncols::Int,
                                          pivs::AbstractVector{Int})
    npiv = length(pivs)
    npiv == 0 && return Int[]
    active_cols = Int[]
    @inbounds for wd in eachindex(col_words)
        w = col_words[wd]
        while w != 0
            tz = trailing_zeros(w)
            col = ((wd - 1) << 6) + tz + 1
            col <= ncols && push!(active_cols, col)
            w &= w - UInt64(1)
        end
    end
    out = Vector{Int}(undef, npiv)
    @inbounds for (k, piv) in enumerate(pivs)
        1 <= piv <= length(active_cols) || throw(BoundsError(active_cols, piv))
        out[k] = active_cols[piv]
    end
    return out
end

function _rank_restricted_words_small_dense(field::AbstractCoeffField,
                                            A::AbstractMatrix,
                                            row_words::AbstractVector{UInt64},
                                            col_words::AbstractVector{UInt64},
                                            nr::Int,
                                            nc::Int,
                                            nrows::Int,
                                            ncols::Int;
                                            backend::Symbol=:auto,
                                            kwargs...)
    rows = _decode_words_to_indices_small(row_words, nrows, nr)
    cols = _decode_words_to_indices_small(col_words, ncols, nc)
    return rank_restricted(field, A, rows, cols; backend=backend, kwargs...)
end

function _materialize_restricted_dense_from_words(A::AbstractMatrix{T},
                                                  row_words::AbstractVector{UInt64},
                                                  col_words::AbstractVector{UInt64},
                                                  nr::Int,
                                                  nc::Int,
                                                  nrows::Int,
                                                  ncols::Int;
                                                  check::Bool=false) where {T}
    if nr == 0 || nc == 0
        return Matrix{T}(undef, nr, nc)
    end
    B = Matrix{T}(undef, nr, nc)
    jloc = 0
    @inbounds for wj in eachindex(col_words)
        w = col_words[wj]
        while w != 0
            tz = trailing_zeros(w)
            col = ((wj - 1) << 6) + tz + 1
            if col <= ncols
                check && @assert 1 <= col <= size(A, 2)
                jloc += 1
                iloc = 0
                for wi in eachindex(row_words)
                    rw = row_words[wi]
                    while rw != 0
                        rtz = trailing_zeros(rw)
                        row = ((wi - 1) << 6) + rtz + 1
                        if row <= nrows
                            check && @assert 1 <= row <= size(A, 1)
                            iloc += 1
                            B[iloc, jloc] = A[row, col]
                        end
                        rw &= rw - 1
                    end
                end
            end
            w &= w - 1
        end
    end
    return B
end

function _rank_restricted_words_nemo_qq(A::AbstractMatrix{QQ},
                                        row_words::AbstractVector{UInt64},
                                        col_words::AbstractVector{UInt64},
                                        nr::Int,
                                        nc::Int,
                                        nrows::Int,
                                        ncols::Int;
                                        check::Bool=false)
    if nr == 0 || nc == 0
        return 0
    end
    M = Nemo.QQMatrix(nr, nc)
    jloc = 0
    @inbounds for wj in eachindex(col_words)
        w = col_words[wj]
        while w != 0
            tz = trailing_zeros(w)
            col = ((wj - 1) << 6) + tz + 1
            if col <= ncols
                check && @assert 1 <= col <= size(A, 2)
                jloc += 1
                iloc = 0
                for wi in eachindex(row_words)
                    rw = row_words[wi]
                    while rw != 0
                        rtz = trailing_zeros(rw)
                        row = ((wi - 1) << 6) + rtz + 1
                        if row <= nrows
                            check && @assert 1 <= row <= size(A, 1)
                            iloc += 1
                            M[iloc, jloc] = A[row, col]
                        end
                        rw &= rw - 1
                    end
                end
            end
            w &= w - 1
        end
    end
    return _nemo_rank_qq_mat(M)
end

function _build_row_locator_from_words(row_words::AbstractVector{UInt64},
                                       nrows::Int,
                                       nr::Int)
    if _use_rowpos_stamp(nrows, nr)
        pos = zeros(Int, nrows)
        marks = zeros(UInt32, nrows)
        tag = UInt32(1)
        iloc = 0
        @inbounds for wi in eachindex(row_words)
            rw = row_words[wi]
            while rw != 0
                rtz = trailing_zeros(rw)
                row = ((wi - 1) << 6) + rtz + 1
                if row <= nrows
                    iloc += 1
                    pos[row] = iloc
                    marks[row] = tag
                end
                rw &= rw - UInt64(1)
            end
        end
        return _RowLocatorStamp(pos, marks, tag)
    end
    rowpos = Dict{Int,Int}()
    sizehint!(rowpos, nr)
    iloc = 0
    @inbounds for wi in eachindex(row_words)
        rw = row_words[wi]
        while rw != 0
            rtz = trailing_zeros(rw)
            row = ((wi - 1) << 6) + rtz + 1
            if row <= nrows
                iloc += 1
                rowpos[row] = iloc
            end
            rw &= rw - UInt64(1)
        end
    end
    return _RowLocatorDict(rowpos)
end

function _rank_restricted_sparse_words_nemo_qq(A::SparseMatrixCSC{QQ,Int},
                                               row_words::AbstractVector{UInt64},
                                               col_words::AbstractVector{UInt64},
                                               nr::Int,
                                               nc::Int,
                                               nrows::Int,
                                               ncols::Int;
                                               check::Bool=false)
    if nr == 0 || nc == 0
        return 0
    end
    loc = _build_row_locator_from_words(row_words, nrows, nr)
    M = Nemo.QQMatrix(nr, nc)
    jloc = 0
    @inbounds for wj in eachindex(col_words)
        w = col_words[wj]
        while w != 0
            tz = trailing_zeros(w)
            col = ((wj - 1) << 6) + tz + 1
            if col <= ncols
                check && @assert 1 <= col <= size(A, 2)
                jloc += 1
                for ptr in A.colptr[col]:(A.colptr[col + 1] - 1)
                    row = A.rowval[ptr]
                    iloc = _row_lookup(loc, row)
                    if iloc != 0
                        M[iloc, jloc] = A.nzval[ptr]
                    end
                end
            end
            w &= w - UInt64(1)
        end
    end
    return _nemo_rank_qq_mat(M)
end

function _decode_words_to_indices(words::AbstractVector{UInt64}, nmax::Int)
    out = Int[]
    sizehint!(out, nmax)
    @inbounds for wd in eachindex(words)
        w = words[wd]
        while w != 0
            tz = trailing_zeros(w)
            idx = ((wd - 1) << 6) + tz + 1
            idx <= nmax && push!(out, idx)
            w &= w - 1
        end
    end
    return out
end

function rank_restricted_words(field::AbstractCoeffField,
                               A::AbstractMatrix,
                               row_words::AbstractVector{UInt64},
                               col_words::AbstractVector{UInt64},
                               nr::Int,
                               nc::Int;
                               nrows::Int=size(A, 1),
                               ncols::Int=size(A, 2),
                               backend::Symbol=:auto,
                               kwargs...)
    _check_input(field, A, backend)
    if nr == 0 || nc == 0 || !_active_words_nonempty(row_words) || !_active_words_nonempty(col_words)
        return 0
    end
    if A isa SparseMatrixCSC
        rows = _decode_words_to_indices(row_words, nrows)
        cols = _decode_words_to_indices(col_words, ncols)
        return rank_restricted(field, A, rows, cols; backend=backend, kwargs...)
    end
    if _small_words_mask_regime(row_words, col_words, nr, nc)
        return _rank_restricted_words_small_dense(field, A, row_words, col_words,
                                                  nr, nc, nrows, ncols;
                                                  backend=backend, kwargs...)
    end
    check = haskey(kwargs, :check) ? kwargs[:check] : false
    B = _materialize_restricted_dense_from_words(A, row_words, col_words, nr, nc, nrows, ncols; check=check)
    dense_kwargs = _drop_check_kw(kwargs)
    return rank(field, B; backend=backend, dense_kwargs...)
end

function rank_restricted_words(field::QQField,
                               A::AbstractMatrix{QQ},
                               row_words::AbstractVector{UInt64},
                               col_words::AbstractVector{UInt64},
                               nr::Int,
                               nc::Int;
                               nrows::Int=size(A, 1),
                               ncols::Int=size(A, 2),
                               backend::Symbol=:auto,
                               kwargs...)
    _check_input(field, A, backend)
    if nr == 0 || nc == 0 || !_active_words_nonempty(row_words) || !_active_words_nonempty(col_words)
        return 0
    end
    check = haskey(kwargs, :check) ? kwargs[:check] : false
    shape = _qq_shape_bucket(nr, nc)
    work = nr * nc

    if !(A isa SparseMatrixCSC{QQ,Int}) && _small_words_mask_regime(row_words, col_words, nr, nc)
        return _rank_restricted_words_small_dense(field, A, row_words, col_words,
                                                  nr, nc, nrows, ncols;
                                                  backend=backend, kwargs...)
    end

    if A isa SparseMatrixCSC{QQ,Int}
        sparseA = A::SparseMatrixCSC{QQ,Int}
        if backend == :nemo ||
           (backend == :auto && _have_nemo() &&
            work >= RANKQQ_RESTRICTED_SPARSE_WORDS_NEMO_THRESHOLD[])
            return _rank_restricted_sparse_words_nemo_qq(sparseA, row_words, col_words, nr, nc, nrows, ncols; check=check)
        end
    end

    if backend == :nemo ||
       (backend == :auto && _have_nemo() &&
        work >= min(_qq_nemo_threshold(:rank, shape), RANKQQ_RESTRICTED_WORDS_NEMO_THRESHOLD[]))
        return _rank_restricted_words_nemo_qq(A, row_words, col_words, nr, nc, nrows, ncols; check=check)
    end

    B = _materialize_restricted_dense_from_words(A, row_words, col_words, nr, nc, nrows, ncols; check=check)
    dim_backend = backend == :julia_exact ? :exact : backend
    if dim_backend == :auto || dim_backend == :exact || dim_backend == :modular
        return _rankQQ_dim(B; backend=dim_backend)
    end
    dense_kwargs = _drop_check_kw(kwargs)
    return rank(field, B; backend=backend, dense_kwargs...)
end

function colspace_restricted_words(field::AbstractCoeffField,
                                   A::AbstractMatrix,
                                   row_words::AbstractVector{UInt64},
                                   col_words::AbstractVector{UInt64},
                                   nr::Int,
                                   nc::Int;
                                   nrows::Int=size(A, 1),
                                   ncols::Int=size(A, 2),
                                   backend::Symbol=:auto,
                                   pivots::Bool=false,
                                   kwargs...)
    _check_input(field, A, backend)
    K = eltype(A)
    if nr == 0 || nc == 0 || !_active_words_nonempty(row_words) || !_active_words_nonempty(col_words)
        Z = zeros(K, nr, 0)
        return pivots ? (Z, Int[]) : Z
    end
    check = haskey(kwargs, :check) ? kwargs[:check] : false
    localA = if A isa SparseMatrixCSC
        rows = _decode_words_to_indices_small(row_words, nrows, nr)
        cols = _decode_words_to_indices_small(col_words, ncols, nc)
        _sparse_extract_restricted(A, rows, cols; check=check)
    else
        _materialize_restricted_dense_from_words(A, row_words, col_words, nr, nc, nrows, ncols; check=check)
    end
    C, local_pivs = _colspace_with_pivots(field, localA; backend=backend)
    basis_cols = _decode_selected_cols_from_words(col_words, ncols, local_pivs)
    return pivots ? (C, basis_cols) : C
end

@inline function _restricted_rhs_view(Y::AbstractVector, rows::AbstractVector{Int})
    return view(Y, rows)
end

@inline function _restricted_rhs_view(Y::AbstractMatrix, rows::AbstractVector{Int})
    return view(Y, rows, :)
end

@inline function _drop_check_kw(kwargs::NamedTuple)
    return (; (k => v for (k, v) in pairs(kwargs) if k != :check)...)
end
@inline _drop_check_kw(kwargs::Base.Pairs) = _drop_check_kw(values(kwargs))

function _restricted_matrix(A::SparseMatrixCSC, rows, cols; check=false)
    return _sparse_extract_restricted(A, rows, cols; check)
end

_restricted_matrix(A::AbstractMatrix, rows, cols; check=false) = view(A, rows, cols)

function nullspace_restricted(field::AbstractCoeffField, A::AbstractMatrix,
                              rows::AbstractVector{Int}, cols::AbstractVector{Int};
                              backend::Symbol=:auto, check::Bool=false)
    _check_input(field, A, backend)
    isempty(cols) && return zeros(eltype(A), 0, 0)
    isempty(rows) && return eye(field, length(cols))
    return nullspace(_restricted_matrix(A, rows, cols; check); backend)
end

function solve_fullcolumn_restricted(field::AbstractCoeffField, B::AbstractMatrix,
                                     rows::AbstractVector{Int}, cols::AbstractVector{Int},
                                     Y::AbstractVecOrMat;
                                     check_rhs::Bool=true, backend::Symbol=:auto,
                                     check::Bool=false, kwargs...)
    _check_system(field, B, Y, backend)
    Bsub = _restricted_matrix(B, rows, cols; check)
    Ysub = _restricted_rhs_view(Y, rows)
    return solve_fullcolumn(Bsub, Ysub; check_rhs, backend, kwargs...)
end

function solve_fullcolumn_restricted_words(field::AbstractCoeffField,
                                           B::AbstractMatrix,
                                           Y::AbstractMatrix,
                                           row_words::AbstractVector{UInt64},
                                           col_words::AbstractVector{UInt64},
                                           nr::Int,
                                           nc::Int;
                                           nrows::Int=size(Y, 1),
                                           ncols::Int=size(Y, 2),
                                           check_rhs::Bool=true,
                                           backend::Symbol=:auto,
                                           kwargs...)
    _check_input(field, B, backend)
    _check_field(eltype(Y), field)
    K = eltype(B)
    size(B, 1) == nr || error("solve_fullcolumn_restricted_words: expected size(B,1) == nr")
    if nc == 0 || !_active_words_nonempty(col_words)
        return zeros(K, size(B, 2), 0)
    end
    nr == 0 && error("solve_fullcolumn_restricted_words: cannot solve with zero selected rows and nonzero columns")
    check = haskey(kwargs, :check) ? kwargs[:check] : false
    Ysub = if Y isa SparseMatrixCSC
        rows = _decode_words_to_indices_small(row_words, nrows, nr)
        cols = _decode_words_to_indices_small(col_words, ncols, nc)
        _sparse_extract_restricted(Y, rows, cols; check=check)
    else
        _materialize_restricted_dense_from_words(Y, row_words, col_words, nr, nc, nrows, ncols; check=check)
    end
    kws = _drop_check_kw(kwargs)
    return solve_fullcolumn(field, B, Ysub; check_rhs=check_rhs, backend=backend, kws...)
end
