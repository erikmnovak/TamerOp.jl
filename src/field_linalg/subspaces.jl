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

@inline function _img_from_pivots(::Type{K}, A, pivs) where {K}
    isempty(pivs) && return zeros(K, size(A, 1), 0)
    return Matrix{K}(view(A, :, pivs))
end

function _img_from_pivots(::Type{K}, A::SparseMatrixCSC{K,Int}, pivs) where {K}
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

_sparse_kernel(A::SparseMatrixCSC) = _nullspace_from_pivots(_sparse_elimination(A), size(A, 2))

nullspace(S::EliminationSummary) = _kernel_from_rref(S.rref, S.pivots)
nullspace(S::EliminationSummary{K,_SparseRREF{K}}) where {K} =
    _nullspace_from_pivots(S.rref, S.rref.nvars)
colspace(S::EliminationSummary) = S.image_basis
_kernel_image_summary(S::EliminationSummary) = (rank=rank(S), ker=nullspace(S), img=colspace(S))
_kernel_image_summary(A::AbstractMatrix; kwargs...) = _kernel_image_summary(elimination_summary(A; kwargs...))
_kernel_image_summary(field::AbstractCoeffField, A; kwargs...) =
    _kernel_image_summary(elimination_summary(field, A; kwargs...))

"""Return a matrix whose columns form a basis for the kernel of A."""
nullspace(A::AbstractMatrix; kwargs...) = nullspace(_field(A), A; kwargs...)

function nullspace(field::AbstractCoeffField, A::AbstractMatrix; backend::Symbol=:auto)
    _check_input(field, A, backend)
    return _nullspace(field, A; backend)
end

function _nullspace(field, A; backend)
    be = _choose_linalg_backend(field, A; op=:nullspace, backend)
    be == :nemo && return _nemo_nullspace(field, A)
    if be == :modular && field isa QQField && !(A isa SparseMatrixCSC)
        N = _nullspace_modularQQ(A)
        N === nothing || return N
    end
    return _native_nullspace(A)
end

_native_nullspace(A::AbstractMatrix{QQ}) = _nullspaceQQ(A)
_native_nullspace(A::AbstractMatrix{FpElem{2}}) = _nullspace_f2(A)
_native_nullspace(A::AbstractMatrix{FpElem{3}}) = _nullspace_f3(A)
_native_nullspace(A::AbstractMatrix{<:FpElem}) = _nullspace_fp(A)

"""Return the first independent columns of A in input order."""
colspace(A::AbstractMatrix; kwargs...) = colspace(_field(A), A; kwargs...)

function colspace(field::AbstractCoeffField, A::AbstractMatrix; backend::Symbol=:auto)
    _check_input(field, A, backend)
    return _colspace(field, A; backend)
end

_colspace(field, A; backend) = first(_colspace_with_pivots(field, A; backend))

function _colspace_with_pivots(field, A; backend=:auto)
    pivots = pivot_columns(field, A; backend)
    basis = field isa QQField ? _img_from_pivots(QQ, A, pivots) : A[:, pivots]
    return basis, pivots
end

# For a basis C in K^n, pivot rows of C span its dual. Standard vectors
# indexed by the other rows complete C to a basis of K^n. A quotient can
# also use the reduced relations to project coordinates without a solve.
struct BasisSelection{K}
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
function extend_to_basis_from_basis(C::Matrix{K}; field=_field(C)) where {K}
    _check_field(K, field)
    return extend_by_coordinates(C, basis_selection(C).columns)
end

"""Retain the independent columns of C and complete them to an ambient basis."""
function extend_to_basis(C::Matrix{K}; field=_field(C)) where {K}
    return extend_to_basis_from_basis(convert(Matrix{K}, colspace(field, C)))
end

struct BasisCompletion{K}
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

"""
    kernel_with_retraction(A)

Return an ordered kernel basis N and L with L * N = I. Free coordinates
already give the inverse on the image, so neither a second elimination
nor materializing an image basis is necessary.
"""
function kernel_with_retraction(A::SparseMatrixCSC{K,Int}) where {K}
    _check_field(K)
    R = _sparse_elimination(A)
    N = _nullspace_from_pivots(R, R.nvars)
    L = zeros(K, size(N, 2), R.nvars)
    i = 0
    for j in 1:R.nvars
        iszero(R.pivot_pos[j]) || continue
        i += 1
        L[i, j] = one(K)
    end
    return N, L
end
