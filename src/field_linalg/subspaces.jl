# Subspace bases and coordinate complements reuse elimination data.
function _kernel_from_rref(R::AbstractMatrix{K}, pivots) where {K}
    n = size(R, 2)
    free = _free_columns_from_pivots(n, pivots)
    Z = zeros(K, n, length(free))
    @inbounds for (k, j) in enumerate(free)
        Z[j, k] = one(K)
        for (i, p) in enumerate(pivots)
            value = R[i, j]
            # Negating a rational zero allocates BigInts.
            iszero(value) || (Z[p, k] = -value)
        end
    end
    return Z
end

@inline function _img_from_pivots(A::AbstractMatrix{K}, pivs) where {K}
    isempty(pivs) && return zeros(K, size(A, 1), 0)
    return Matrix{K}(view(A, :, pivs))
end

function _img_from_pivots(A::SparseMatrixCSC{K}, pivs) where {K}
    npiv = length(pivs)
    npiv == 0 && return zeros(K, size(A, 1), 0)
    out = zeros(K, size(A, 1), npiv)
    @inbounds for (jout, jpiv) in enumerate(pivs)
        for ptr in nzrange(A, jpiv)
            out[rowvals(A)[ptr], jout] = nonzeros(A)[ptr]
        end
    end
    return out
end

nullspace(S::EliminationSummary) = _kernel_from_rref(S.rref, S.pivots)
nullspace(S::EliminationSummary{K,_SparseRREF{K}}) where {K} =
    _nullspace_from_pivots(S.rref, S.rref.nvars)
colspace(S::EliminationSummary) = S.image_basis
_kernel_image_summary(S::EliminationSummary) = (rank=rank(S), ker=nullspace(S), img=colspace(S))
_kernel_image_summary(A::AbstractMatrix; kwargs...) =
    _kernel_image_summary(elimination_summary(A; kwargs...))

"""Return a matrix whose columns form a basis for the kernel of A."""
function nullspace(A::AbstractMatrix; backend::Symbol=:auto)
    be = _choose_linalg_backend(A; op=:nullspace, backend)
    be === :structural && return _structural_nullspace(A)
    be == :nemo && return _nemo_nullspace(A)
    if be === :modular
        N = _nullspace_modularQQ(A)
        N === nothing || return N
    end
    return _native_nullspace(A)
end

function _native_nullspace(A)
    if _is_sparse_like(A)
        return _nullspace_from_pivots(_sparse_elimination(A), size(A, 2))
    end
    return _kernel_from_rref(_native_rref(A, true)...)
end

"""Return the first independent columns of A in input order."""
colspace(A::AbstractMatrix; backend::Symbol=:auto) = first(_colspace_with_pivots(A; backend))

function _colspace_with_pivots(A; backend=:auto)
    pivots = pivot_columns(A; backend)
    return _image_columns(A, pivots), pivots
end

_image_columns(A, pivots) = eltype(A) === QQ ? _img_from_pivots(A, pivots) : A[:, pivots]

# For a basis C in K^n, pivot rows of C span its dual. Standard vectors
# indexed by the other rows complete C to a basis of K^n. A quotient can
# also use the reduced relations to project coordinates without a solve.
struct BasisSelection{K} <: _CoefficientObject{K}
    columns::Vector{Int}
    pivots::Vector{Int}
    relations::Union{Nothing,Matrix{K}}
end

function basis_selection(C::AbstractMatrix{K}; relations::Bool=false) where {K}
    _check_field(K)
    n, r = size(C)
    r == 0 && return BasisSelection{K}(collect(1:n), Int[], nothing)
    r == n && return BasisSelection{K}(Int[], collect(1:n), nothing)
    rows = copy(transpose(C))
    if relations
        reduced, indices = rref(rows)
        pivots = collect(Int, indices)
    else
        pivots = pivot_columns(rows)
    end
    length(pivots) == r || error("basis columns are dependent")
    columns = _free_columns_from_pivots(n, pivots)
    return BasisSelection{K}(columns, pivots, relations ? reduced[:, columns] : nothing)
end

"""
    complement_indices(A)

Indices of the first standard vectors extending the image of A, in the order
obtained by reducing [A I]. Taking independent rows from the end leaves the
earliest possible standard vectors free, without constructing the identity.
"""
function complement_indices(A::AbstractMatrix)
    n = size(A, 1)
    rows = A isa SparseMatrixCSC ? copy(transpose(A[n:-1:1, :])) : transpose(view(A, n:-1:1, :))
    rev = pivot_columns(rows)
    pivots = [n + 1 - i for i in Iterators.reverse(rev)]
    return _free_columns_from_pivots(n, pivots)
end

"""Append the indicated standard vectors to an independent set of columns."""
function extend_by_coordinates(C::Matrix{K}, columns::Vector{Int}) where {K}
    _check_field(K)
    n, r = size(C)
    isempty(columns) && return C
    full = zeros(K, n, r + length(columns))
    full[:, 1:r] = C
    for (j, i) in enumerate(columns)
        full[i, r+j] = one(K)
    end
    return full
end

"""Complete an independent column basis with standard vectors at nonpivot rows."""
function extend_to_basis_from_basis(C::Matrix{K}) where {K}
    return extend_by_coordinates(C, basis_selection(C).columns)
end

"""Retain the independent columns of C and complete them to an ambient basis."""
function extend_to_basis(C::Matrix{K}) where {K}
    return extend_to_basis_from_basis(convert(Matrix{K}, colspace(C)))
end

struct BasisCompletion{K} <: _CoefficientObject{K}
    full::Matrix{K}
    complement::Matrix{K}
    columns::Vector{Int}
end

function basis_completion(C::Matrix, columns::Vector{Int})
    full = extend_by_coordinates(C, columns)
    r = size(C, 2)
    complement = r == 0 ? full : full[:, r+1:end]
    return BasisCompletion(full, complement, columns)
end

# The sparse kernel basis restricts to the identity on its free rows.
# Keep their order for callers that apply the retraction by indexing.
function _kernel_with_free_rows(A::SparseMatrixCSC)
    _check_field(eltype(A))
    return _kernel_with_free_rows(_sparse_elimination(A))
end

"""
    kernel_with_retraction(A)

Return an ordered kernel basis N and L with L * N = I. Free coordinates
already give the inverse on the image, so neither a second elimination
nor materializing an image basis is necessary.
"""
function kernel_with_retraction(A::SparseMatrixCSC{K,Int}) where {K}
    N, rows = _kernel_with_free_rows(A)
    L = zeros(K, length(rows), size(A, 2))
    for (i, j) in enumerate(rows)
        L[i, j] = one(K)
    end
    return N, L
end
