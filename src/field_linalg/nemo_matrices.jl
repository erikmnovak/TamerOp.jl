# Conversions between Matrix{QQ} and Nemo matrices.
function _to_fmpq_mat(A::AbstractMatrix{QQ})
    _finite_QQ_entries(A) || throw(ArgumentError("Nemo requires finite rational entries"))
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
