# -----------------------------------------------------------------------------
# field_linalg/nonqq_engines.jl
#
# Scope:
#   Prime field linear algebra kernels, including specialized F2 and F3 routines.
# Owns:
#   - F2/F3/Fp kernel implementations,
#   - non-QQ full-column factorization/solve helpers,
#   - field-specific dense/sparse elimination support outside QQ.
# Does not own:
#   - backend routing policy,
#   - QQ kernels,
#   - public dispatch wrappers.
# Depends on:
#   - `thresholds.jl` and `backend_routing.jl` for backend decisions,
#   - `sparse_rref.jl` for shared sparse elimination primitives where needed.
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
# F2 full-column solve cache
# -----------------------------------------------------------------------------

struct F2FullColumnFactor
    rows::Vector{Int}
    invB::Vector{Vector{UInt64}}  # packed n x n inverse
    n::Int
end

const _F2_FULLCOLUMN_FACTOR_CACHE = WeakKeyDict{Any,Any}()

function _clear_f2_fullcolumn_cache!()
    empty!(_F2_FULLCOLUMN_FACTOR_CACHE)
    return nothing
end

# -----------------------------------------------------------------------------
# F2 bitpacked engine
# -----------------------------------------------------------------------------

@inline _f2_blocks(ncols::Int) = (ncols + 63) >>> 6

@inline function _f2_getbit(row::Vector{UInt64}, col::Int)
    blk = (col - 1) >>> 6
    bit = (col - 1) & 63
    return (row[blk + 1] >>> bit) & UInt64(1)
end

# -----------------------------------------------------------------------------
# F3 table-based engine
# -----------------------------------------------------------------------------

const _F3_ADD = UInt8[
    0 1 2;
    1 2 0;
    2 0 1
]
const _F3_SUB = UInt8[
    0 2 1;
    1 0 2;
    2 1 0
]
const _F3_MUL = UInt8[
    0 0 0;
    0 1 2;
    0 2 1
]
const _F3_INV = UInt8[0, 1, 2]  # inv(0) unused; inv(1)=1, inv(2)=2

@inline _f3_sub(a::UInt8, b::UInt8) = _F3_SUB[a + 1, b + 1]
@inline _f3_mul(a::UInt8, b::UInt8) = _F3_MUL[a + 1, b + 1]
@inline _f3_inv(a::UInt8) = _F3_INV[a + 1]
@inline _f3_neg(a::UInt8) = _F3_SUB[1, a + 1]

struct F3FullColumnFactor
    rows::Vector{Int}
    invB::Matrix{FpElem{3}}
end

const _F3_FULLCOLUMN_FACTOR_CACHE = WeakKeyDict{Any,Any}()

function _clear_f3_fullcolumn_cache!()
    empty!(_F3_FULLCOLUMN_FACTOR_CACHE)
    return nothing
end

function _f3_uint(A::AbstractMatrix{FpElem{3}})
    m, n = size(A)
    M = Matrix{UInt8}(undef, m, n)
    @inbounds for i in 1:m, j in 1:n
        M[i, j] = UInt8(A[i, j].val)
    end
    return M
end

function _f3_uint(A::SparseMatrixCSC{FpElem{3},Int})
    m, n = size(A)
    M = fill(UInt8(0), m, n)
    @inbounds for col in 1:n
        for ptr in A.colptr[col]:(A.colptr[col + 1] - 1)
            r = A.rowval[ptr]
            v = A.nzval[ptr].val
            if v != 0
                M[r, col] = UInt8(v)
            end
        end
    end
    return M
end

function _f3_from_uint(M::Matrix{UInt8})
    m, n = size(M)
    A = Matrix{FpElem{3}}(undef, m, n)
    @inbounds for i in 1:m, j in 1:n
        A[i, j] = FpElem{3}(M[i, j])
    end
    return A
end

function _rref_f3(A::AbstractMatrix{FpElem{3}}; pivots::Bool=true)
    M = _f3_uint(A)
    m, n = size(M)
    pivs = Int[]
    row = 1

    for col in 1:n
        row > m && break
        pivrow = 0
        @inbounds for r in row:m
            if M[r, col] != 0x00
                pivrow = r
                break
            end
        end
        pivrow == 0 && continue

        if pivrow != row
            M[row, :], M[pivrow, :] = M[pivrow, :], M[row, :]
        end

        piv = M[row, col]
        invp = _f3_inv(piv)
        @inbounds for j in 1:n
            M[row, j] = _f3_mul(M[row, j], invp)
        end

        @inbounds for r in 1:m
            r == row && continue
            fac = M[r, col]
            fac == 0x00 && continue
            for j in 1:n
                M[r, j] = _f3_sub(M[r, j], _f3_mul(fac, M[row, j]))
            end
        end

        push!(pivs, col)
        row += 1
    end

    R = _f3_from_uint(M)
    return pivots ? (R, Tuple(pivs)) : R
end

function _rref_f3(A::SparseMatrixCSC{FpElem{3},Int}; pivots::Bool=true)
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

function _rank_f3(A::AbstractMatrix{FpElem{3}})
    _, pivs = _rref_f3(A; pivots=true)
    return length(pivs)
end

function _rank_f3(A::SparseMatrixCSC{FpElem{3},Int})
    return _rref_rank(_sparse_elimination(A))
end

_rank_f3(A::Transpose{FpElem{3},<:SparseMatrixCSC{FpElem{3},Int}}) = _rank_f3(parent(A))
_rank_f3(A::Adjoint{FpElem{3},<:SparseMatrixCSC{FpElem{3},Int}})  = _rank_f3(parent(A))

function _nullspace_f3(A::AbstractMatrix{FpElem{3}})
    R, pivots = _rref_f3(A)
    return _kernel_from_rref(R, pivots)
end

_nullspace_f3(A::SparseMatrixCSC{FpElem{3},Int}) = _sparse_kernel(A)

_nullspace_f3(A::Transpose{FpElem{3},<:SparseMatrixCSC{FpElem{3},Int}}) = _nullspace_f3(sparse(A))
_nullspace_f3(A::Adjoint{FpElem{3},<:SparseMatrixCSC{FpElem{3},Int}})  = _nullspace_f3(sparse(A))

function _rank_restricted_f3(A::SparseMatrixCSC{FpElem{3},Int},
                             rows::AbstractVector{Int},
                             cols::AbstractVector{Int};
                             check::Bool=false)
    nr = length(rows)
    nc = length(cols)
    if nr == 0 || nc == 0
        return 0
    end

    if check
        m, n = size(A)
        for r in rows
            @assert 1 <= r <= m
        end
        for c in cols
            @assert 1 <= c <= n
        end
    end

    m, _ = size(A)
    M = zeros(UInt8, nr, nc)
    loc = _build_row_locator(rows, m)
    @inbounds for (jloc, col) in enumerate(cols)
        for ptr in A.colptr[col]:(A.colptr[col + 1] - 1)
            r = A.rowval[ptr]
            i = _row_lookup(loc, r)
            if i != 0
                v = A.nzval[ptr].val
                if v != 0
                    M[i, jloc] = UInt8(v)
                end
            end
        end
    end
    return _rank_f3(_f3_from_uint(M))
end

function _pivot_cols_f3(A::AbstractMatrix{FpElem{3}})
    _, pivs = _rref_f3(A; pivots=true)
    return collect(pivs)
end

function _pivot_cols_f3(A::SparseMatrixCSC{FpElem{3},Int})
    return sort!(_sparse_elimination(A).pivot_cols)
end

function _f3_inverse(B::Matrix{FpElem{3}})
    n = size(B, 1)
    size(B, 2) == n || error("_f3_inverse: square matrix required")

    M = _f3_uint(B)
    Aug = Matrix{UInt8}(undef, n, 2 * n)
    @inbounds for i in 1:n
        for j in 1:n
            Aug[i, j] = M[i, j]
        end
        for j in 1:n
            Aug[i, n + j] = (i == j) ? UInt8(1) : UInt8(0)
        end
    end

    row = 1
    for col in 1:n
        row > n && break
        pivrow = 0
        @inbounds for r in row:n
            if Aug[r, col] != 0x00
                pivrow = r
                break
            end
        end
        pivrow == 0 && continue
        if pivrow != row
            Aug[row, :], Aug[pivrow, :] = Aug[pivrow, :], Aug[row, :]
        end

        piv = Aug[row, col]
        invp = _f3_inv(piv)
        @inbounds for j in 1:2*n
            Aug[row, j] = _f3_mul(Aug[row, j], invp)
        end

        @inbounds for r in 1:n
            r == row && continue
            fac = Aug[r, col]
            fac == 0x00 && continue
            for j in 1:2*n
                Aug[r, j] = _f3_sub(Aug[r, j], _f3_mul(fac, Aug[row, j]))
            end
        end

        row += 1
    end

    if row <= n
        error("_f3_inverse: matrix not invertible")
    end

    invB = Matrix{FpElem{3}}(undef, n, n)
    @inbounds for i in 1:n, j in 1:n
        invB[i, j] = FpElem{3}(Aug[i, n + j])
    end
    return invB
end

# -----------------------------------------------------------------------------
# Generic Fp (p > 3) exact engine (fallback when Nemo is unavailable)
# -----------------------------------------------------------------------------

function _rref_fp(A::AbstractMatrix{FpElem{p}}; pivots::Bool=true) where {p}
    M = Matrix{FpElem{p}}(A)
    m, n = size(M)
    pivs = Int[]
    row = 1

    for col in 1:n
        row > m && break
        pivrow = 0
        @inbounds for r in row:m
            if M[r, col].val != 0
                pivrow = r
                break
            end
        end
        pivrow == 0 && continue

        if pivrow != row
            M[row, :], M[pivrow, :] = M[pivrow, :], M[row, :]
        end

        piv = M[row, col]
        invp = inv(piv)
        @inbounds for j in 1:n
            M[row, j] *= invp
        end

        @inbounds for r in 1:m
            r == row && continue
            fac = M[r, col]
            fac.val == 0 && continue
            for j in 1:n
                M[r, j] -= fac * M[row, j]
            end
        end

        push!(pivs, col)
        row += 1
    end

    return pivots ? (M, Tuple(pivs)) : M
end

function _rank_fp(A::AbstractMatrix{FpElem{p}}) where {p}
    _, pivs = _rref_fp(A; pivots=true)
    return length(pivs)
end

_rank_fp(A::SparseMatrixCSC{FpElem{p},Int}) where {p} = _rref_rank(_sparse_elimination(A))

_rank_fp(A::Transpose{FpElem{p},<:SparseMatrixCSC{FpElem{p},Int}}) where {p} = _rank_fp(parent(A))
_rank_fp(A::Adjoint{FpElem{p},<:SparseMatrixCSC{FpElem{p},Int}}) where {p} = _rank_fp(parent(A))

function _nullspace_fp(A::AbstractMatrix{FpElem{p}}) where {p}
    R, pivots = _rref_fp(A)
    return _kernel_from_rref(R, pivots)
end

_nullspace_fp(A::SparseMatrixCSC{FpElem{p},Int}) where {p} = _sparse_kernel(A)

function _nullspace_fp_from_transposed_parent(A::SparseMatrixCSC{FpElem{p},Int}) where {p}
    # For transpose(A), rows are exactly the original sparse columns of A.
    m, n = size(A)
    R = _SparseRREF{FpElem{p}}(m)
    maxrank = min(n, m)
    for col in 1:n
        rng = A.colptr[col]:(A.colptr[col + 1] - 1)
        idx = Int[]
        val = FpElem{p}[]
        sizehint!(idx, length(rng))
        sizehint!(val, length(rng))
        @inbounds for ptr in rng
            v = A.nzval[ptr]
            if !iszero(v)
                push!(idx, A.rowval[ptr])
                push!(val, v)
            end
        end
        _sparse_rref_push_homogeneous!(R, SparseRow{FpElem{p}}(idx, val))
        if _rref_rank(R) == maxrank
            break
        end
    end
    return _nullspace_from_pivots(R, m)
end

_nullspace_fp(A::Transpose{FpElem{p},<:SparseMatrixCSC{FpElem{p},Int}}) where {p} = _nullspace_fp_from_transposed_parent(parent(A))
_nullspace_fp(A::Adjoint{FpElem{p},<:SparseMatrixCSC{FpElem{p},Int}})  where {p} = _nullspace_fp_from_transposed_parent(parent(A))

# Reusable native prime-field factor for a fixed full-column-rank matrix.
# Kept by the owning homology/cohomology result, not a process-wide cache.
function _factor_fullcolumn_fp(B::AbstractMatrix{FpElem{p}}) where {p}
    m, n = size(B)
    n == 0 && return FullColumnFactor{FpElem{p}}(Int[], zeros(FpElem{p}, 0, 0))
    if m == n
        rows = collect(1:n)
    else
        _, pivots = _rref_fp(transpose(B); pivots=true)
        rows = collect(pivots)
        length(rows) == n || error("solve_fullcolumn_fp: expected full column rank")
    end
    inverse = _solve_fullcolumn_fp(B[rows, :], Matrix{FpElem{p}}(I, n, n); check_rhs=false)
    return FullColumnFactor{FpElem{p}}(rows, inverse)
end

function _solve_fullcolumn_factor_fp(B::AbstractMatrix{FpElem{p}}, factor,
                                      Y::AbstractVecOrMat{FpElem{p}};
                                      check_rhs::Bool=true) where {p}
    m, n = size(B)
    size(Y, 1) == m || throw(DimensionMismatch("B and Y must have same row count"))
    length(factor.rows) == n || error("stale full-column factor: wrong row set length")
    Ymat = Y isa AbstractVector ? reshape(Y, :, 1) : Y
    X = factor.invB * view(Ymat, factor.rows, :)
    if check_rhs
        B * X == Ymat || error("solve_fullcolumn_fp: RHS is not in column space of B")
    end
    return Y isa AbstractVector ? vec(X) : X
end

function _solve_fullcolumn_fp(B::AbstractMatrix{FpElem{p}},
                              Y::AbstractVecOrMat{FpElem{p}};
                              check_rhs::Bool=true) where {p}
    size(Y, 1) == size(B, 1) || throw(DimensionMismatch("B and Y must have same row count"))
    Ymat = _as_columns(Y)
    n = size(B, 2)
    R, pivots = _rref_fp(hcat(B, Ymat))
    rank_B = count(<=(n), pivots)
    rank_B == n || error("solve_fullcolumn_fp: expected full column rank, got rank $rank_B < $n")
    length(pivots) == n || error("solve_fullcolumn_fp: RHS is not in column space of B")
    # Full rank forces the pivot columns to be exactly 1:n.
    X = R[1:n, n+1:end]
    check_rhs && B * X != Ymat && error("solve_fullcolumn_fp: RHS check failed")
    return _restore_shape(X, Y)
end

function _solve_fullcolumn_fp(B::SparseMatrixCSC{FpElem{p},Int},
                              Y::AbstractVecOrMat{FpElem{p}};
                              check_rhs::Bool=true) where {p}
    size(Y, 1) == size(B, 1) || throw(DimensionMismatch("B and Y must have same row count"))
    Ymat = _as_columns(Y)
    X = _solve_sparse_rows!(_sparse_rows(B), size(B, 2), Ymat; fullcolumn=true)
    check_rhs && B * X != Ymat && error("solve_fullcolumn_fp: RHS check failed")
    return _restore_shape(X, Y)
end

@inline function _f2_setbit!(row::Vector{UInt64}, col::Int)
    blk = (col - 1) >>> 6
    bit = (col - 1) & 63
    row[blk + 1] |= (UInt64(1) << bit)
end

function _pack_f2(A::AbstractMatrix{FpElem{2}})
    m, n = size(A)
    nb = _f2_blocks(n)
    rows = [fill(UInt64(0), nb) for _ in 1:m]
    @inbounds for i in 1:m
        row = rows[i]
        for j in 1:n
            if A[i, j].val != 0
                _f2_setbit!(row, j)
            end
        end
    end
    return rows, n
end

function _pack_f2(A::SparseMatrixCSC{FpElem{2},Int})
    m, n = size(A)
    nb = _f2_blocks(n)
    rows = [fill(UInt64(0), nb) for _ in 1:m]
    @inbounds for col in 1:n
        for ptr in A.colptr[col]:(A.colptr[col + 1] - 1)
            r = A.rowval[ptr]
            if A.nzval[ptr].val != 0
                _f2_setbit!(rows[r], col)
            end
        end
    end
    return rows, n
end

function _unpack_f2(rows::Vector{Vector{UInt64}}, m::Int, n::Int)
    A = Matrix{FpElem{2}}(undef, m, n)
    z = FpElem{2}(0)
    o = FpElem{2}(1)
    @inbounds for i in 1:m
        row = rows[i]
        for j in 1:n
            A[i, j] = (_f2_getbit(row, j) == 1) ? o : z
        end
    end
    return A
end

function _f2_row_xor!(a::Vector{UInt64}, b::Vector{UInt64})
    @inbounds for k in eachindex(a)
        a[k] = xor(a[k], b[k])
    end
end

function _f2_inverse_packed(B::AbstractMatrix{FpElem{2}})
    n = size(B, 1)
    size(B, 2) == n || error("_f2_inverse_packed: square matrix required")

    nb = _f2_blocks(2 * n)
    rows = [fill(UInt64(0), nb) for _ in 1:n]
    @inbounds for i in 1:n
        row = rows[i]
        for j in 1:n
            if B[i, j].val != 0
                _f2_setbit!(row, j)
            end
        end
        _f2_setbit!(row, n + i)
    end

    pivs = _gauss_jordan_f2!(rows, 2 * n; pivot_cols=n)
    if length(pivs) != n
        error("_f2_inverse_packed: matrix not invertible")
    end

    inv_rows = [fill(UInt64(0), _f2_blocks(n)) for _ in 1:n]
    @inbounds for i in 1:n
        row = rows[i]
        for j in 1:n
            if _f2_getbit(row, n + j) == 1
                _f2_setbit!(inv_rows[i], j)
            end
        end
    end
    return inv_rows
end

function _gauss_jordan_f2!(rows::Vector{Vector{UInt64}}, ncols::Int; pivot_cols::Int=ncols)
    m = length(rows)
    pivs = Int[]
    r = 1
    nb = _f2_blocks(ncols)
    for col in 1:pivot_cols
        r > m && break
        blk = (col - 1) >>> 6
        bit = (col - 1) & 63
        mask = UInt64(1) << bit
        piv = 0
        @inbounds for i in r:m
            if (rows[i][blk + 1] & mask) != 0
                piv = i
                break
            end
        end
        piv == 0 && continue

        if piv != r
            rows[r], rows[piv] = rows[piv], rows[r]
        end

        # Eliminate from all other rows to get RREF.
        @inbounds for i in 1:m
            if i != r && (rows[i][blk + 1] & mask) != 0
                _f2_row_xor!(rows[i], rows[r])
            end
        end

        push!(pivs, col)
        r += 1
    end
    return pivs
end

function _rank_f2(A::AbstractMatrix{FpElem{2}})
    rows, n = _pack_f2(A)
    pivs = _gauss_jordan_f2!(rows, n)
    return length(pivs)
end

function _rank_f2(A::SparseMatrixCSC{FpElem{2},Int})
    rows, n = _pack_f2(A)
    pivs = _gauss_jordan_f2!(rows, n)
    return length(pivs)
end

_rank_f2(A::Transpose{FpElem{2},<:SparseMatrixCSC{FpElem{2},Int}}) = _rank_f2(sparse(A))
_rank_f2(A::Adjoint{FpElem{2},<:SparseMatrixCSC{FpElem{2},Int}})  = _rank_f2(sparse(A))

function _rref_f2(A::AbstractMatrix{FpElem{2}}; pivots::Bool=true)
    rows, n = _pack_f2(A)
    pivs = _gauss_jordan_f2!(rows, n)
    R = _unpack_f2(rows, size(A, 1), n)
    return pivots ? (R, Tuple(pivs)) : R
end

function _pivot_cols_f2(A::AbstractMatrix{FpElem{2}})
    rows, n = _pack_f2(A)
    return _gauss_jordan_f2!(rows, n)
end

function _nullspace_f2(A::AbstractMatrix{FpElem{2}})
    m, n = size(A)
    rows, _ = _pack_f2(A)
    pivs = _gauss_jordan_f2!(rows, n)

    free = _free_columns_from_pivots(n, pivs)
    Z = zeros(FpElem{2}, n, length(free))
    o = one(FpElem{2})

    # Free variable basis vectors.
    @inbounds for (k, jf) in enumerate(free)
        Z[jf, k] = o
    end

    # For each pivot row, set pivot coordinate from free coordinates.
    @inbounds for (row, pcol) in enumerate(pivs)
        prow = rows[row]
        for (k, jf) in enumerate(free)
            if _f2_getbit(prow, jf) == 1
                Z[pcol, k] = o
            end
        end
    end
    return Z
end

_nullspace_f2(A::Transpose{FpElem{2},<:SparseMatrixCSC{FpElem{2},Int}}) = _nullspace_f2(sparse(A))
_nullspace_f2(A::Adjoint{FpElem{2},<:SparseMatrixCSC{FpElem{2},Int}})  = _nullspace_f2(sparse(A))

function _rank_restricted_f2(A::SparseMatrixCSC{FpElem{2},Int},
                             rows::AbstractVector{Int},
                             cols::AbstractVector{Int};
                             check::Bool=false)
    nr = length(rows)
    nc = length(cols)
    if nr == 0 || nc == 0
        return 0
    end

    if check
        m, n = size(A)
        for r in rows
            @assert 1 <= r <= m
        end
        for c in cols
            @assert 1 <= c <= n
        end
    end

    m, _ = size(A)
    loc = _build_row_locator(rows, m)

    nb = _f2_blocks(nc)
    subrows = [fill(UInt64(0), nb) for _ in 1:nr]
    @inbounds for (jloc, col) in enumerate(cols)
        for ptr in A.colptr[col]:(A.colptr[col + 1] - 1)
            r = A.rowval[ptr]
            i = _row_lookup(loc, r)
            if i != 0 && A.nzval[ptr].val != 0
                _f2_setbit!(subrows[i], jloc)
            end
        end
    end

    pivs = _gauss_jordan_f2!(subrows, nc)
    return length(pivs)
end

# Apply the selected inverse minor to all RHS columns. One packed scratch
# vector suffices for the whole call; each output entry is assigned once.
function _apply_fullcolumn_factor_f2(fact::F2FullColumnFactor, Y::AbstractMatrix{FpElem{2}}, rows=fact.rows)
    n, rhs = fact.n, size(Y, 2)
    X = Matrix{FpElem{2}}(undef, n, rhs)
    v = zeros(UInt64, _f2_blocks(n))
    @inbounds for j in 1:rhs
        fill!(v, UInt64(0))
        for i in 1:n
            iszero(Y[rows[i], j]) || _f2_setbit!(v, i)
        end
        for i in 1:n
            acc = UInt64(0)
            for k in eachindex(fact.invB[i])
                acc = xor(acc, fact.invB[i][k] & v[k])
            end
            X[i, j] = FpElem{2}(isodd(count_ones(acc)))
        end
    end
    return X
end

# The F2 and F3 kernels use the same pivot minor and cache policy.
# Only inversion, multiplication and verification depend on the scalar.
function _small_prime_factor(B::AbstractMatrix{K}) where {K}
    rows = pivot_columns(B isa SparseMatrixCSC ? sparse(transpose(B)) : transpose(B))
    length(rows) == size(B, 2) || error("solve_fullcolumn: expected full column rank")
    return _minor_factor(rows, Matrix{K}(B[rows, :]))
end

_minor_factor(rows, M::Matrix{FpElem{2}}) = F2FullColumnFactor(rows, _f2_inverse_packed(M), length(rows))
_minor_factor(rows, M::Matrix{FpElem{3}}) = F3FullColumnFactor(rows, _f3_inverse(M))
_factor_cache(::Type{FpElem{2}}) = _F2_FULLCOLUMN_FACTOR_CACHE
_factor_cache(::Type{FpElem{3}}) = _F3_FULLCOLUMN_FACTOR_CACHE

function _small_prime_factor(B, cache::Bool)
    if cache && _can_weak_cache_key(B)
        return get!(_factor_cache(eltype(B)), B) do
            _small_prime_factor(B)
        end
    end
    return _small_prime_factor(B)
end

function _verify_small_prime(B::AbstractMatrix{FpElem{2}}, X, Y)
    @inbounds for j in axes(Y, 2), i in axes(B, 1)
        acc = 0
        for k in axes(B, 2)
            acc = xor(acc, B[i, k].val & X[k, j].val)
        end
        acc == Y[i, j].val || return false
    end
    return true
end
_verify_small_prime(B::AbstractMatrix{FpElem{3}}, X, Y) = B * X == Y

function _solve_small_prime(B, Y; check_rhs::Bool=true, cache::Bool=true, factor=nothing)
    size(Y, 1) == size(B, 1) || throw(DimensionMismatch("B and Y must have same row count"))
    fact = factor === nothing ? _small_prime_factor(B, cache) : factor
    rhs = _as_columns(Y)
    X = apply_inverse_minor(fact, rhs, fact.rows)
    check_rhs && !_verify_small_prime(B, X, rhs) && error("solve_fullcolumn: RHS check failed")
    return _restore_shape(X, Y)
end
