# Structured Fringe matrices. A constant rectangular matrix and an identity
# need only one field element. A diagonal may be rectangular.
struct _FringeMatrix{K} <: AbstractMatrix{K}
    shape::Tuple{Int,Int}
    form::Symbol
    values::Vector{K}
end
Base.size(A::_FringeMatrix) = A.shape
# Each axis fits in Int even when the number of entries does not.
Base.length(A::_FringeMatrix) = Base.checked_mul(size(A)...)
Base.isempty(A::_FringeMatrix) = any(iszero, size(A))

function Base.:(==)(A::_FringeMatrix, B::_FringeMatrix)
    size(A) == size(B) || return false
    isempty(A) && return true
    A.form === B.form && return A.values == B.values
    if A.form === :constant || B.form === :constant
        C,D = A.form === :constant ? (A,B) : (B,A)
        size(C) == (1,1) && return only(C.values) == D[1,1]
        # A larger rectangle has an off-diagonal entry.
        return iszero(only(C.values)) && all(iszero,D.values)
    end
    # One is the identity and the other is diagonal.
    return all(isone, A.form === :diagonal ? A.values : B.values)
end

function Base.getindex(A::_FringeMatrix{K}, i::Int, j::Int) where K
    @boundscheck checkbounds(A, i, j)
    A.form === :constant && return A.values[1]
    i == j || return zero(K)
    return A.values[A.form === :identity ? 1 : i]
end

_fringe_nnz(A::AbstractMatrix) = count(!iszero, A)
_fringe_nnz(A::SparseMatrixCSC) = count(!iszero, nonzeros(A))
function _fringe_nnz(A::_FringeMatrix)
    A.form === :diagonal && return count(!iszero, A.values)
    iszero(only(A.values)) && return 0
    return A.form === :identity ? size(A, 1) : widen(size(A, 1))*size(A, 2)
end

# Julia may retain explicit zeros after an edit. Omit them from both
# the overlap test and sparse output.
function _fringe_entries(f, A::AbstractMatrix)
    for j in axes(A, 2), i in axes(A, 1)
        v = A[i,j]
        iszero(v) || f(i, j, v)
    end
end

function _fringe_entries(f, A::SparseMatrixCSC)
    for j in axes(A, 2), k in nzrange(A, j)
        v = nonzeros(A)[k]
        iszero(v) || f(rowvals(A)[k], j, v)
    end
end
function _fringe_entries(f, A::_FringeMatrix)
    if A.form === :constant
        v = only(A.values)
        iszero(v) && return
        for j in axes(A, 2), i in axes(A, 1)
            f(i, j, v)
        end
    else
        for i in 1:min(size(A)...)
            v = A[i,i]
            iszero(v) || f(i, i, v)
        end
    end
end

function _fringe_overlaps(f, A, spec)
    if A isa _FringeMatrix && A.form === :constant
        iszero(only(A.values)) && return
        # Repeated assignments require only one witness per region pair.
        rows = unique(k -> spec.rows[k], eachindex(spec.rows))
        for j in unique(k -> spec.cols[k], eachindex(spec.cols)),
            i in rows
            f(i, j, spec.rows[i], spec.cols[j])
        end
    else
        # When each region occurs once per side, no pair can recur.
        repeated = !allunique(spec.cols) || !allunique(spec.rows)
        checked = Set{Tuple{Int,Int}}()
        _fringe_entries(A) do i, j, _
            pair = (spec.rows[i], spec.cols[j])
            repeated && pair in checked && return
            f(i, j, pair...)
            repeated && push!(checked, pair)
        end
    end
end

function _fringe_check_matrix(A::AbstractMatrix)
    Base.require_one_based_indexing(A)
    eltype(A) === QQ && !all(isfinite, A) && _fringe_error("nonfinite coefficient")
end

function _fringe_check_matrix(A::_FringeMatrix)
    n = A.form === :diagonal ? min(size(A)...) : 1
    length(A.values) == n || _fringe_error("wrong number of $(A.form) entries")
    A.form === :identity && !isone(only(A.values)) && _fringe_error("identity entry must be one")
    eltype(A) === QQ && !all(isfinite, A.values) && _fringe_error("nonfinite coefficient")
end

function _fringe_check_matrix(A::SparseMatrixCSC)
    ptr = A.colptr
    length(ptr) == size(A, 2)+1 && first(ptr) == 1 && issorted(ptr) &&
        last(ptr) == length(rowvals(A))+1 == length(nonzeros(A))+1 ||
        _fringe_error("invalid sparse column pointers")
    for j in axes(A, 2)
        prev = 0
        for k in nzrange(A, j)
            i = rowvals(A)[k]
            prev < i <= size(A, 1) || _fringe_error("invalid sparse row in column $j")
            prev = i
            eltype(A) === QQ && !isfinite(nonzeros(A)[k]) &&
                _fringe_error("nonfinite coefficient at ($i, $j)")
        end
    end
end

function _fringe_matrix(io, F, m, n)
    header = _fringe_words(_fringe_record(io), "matrix")
    A = _fringe_matrix_body(io, F, m, n, header)
    _fringe_record(io) === nothing || _fringe_error("extra record after the matrix")
    return A
end

function _fringe_matrix_body(io, F, m, n, header)
    K = coeff_type(F)
    if header == ["identity"]
        m == n || _fringe_error("an identity matrix must be square")
        return _FringeMatrix((m,n), :identity, K[one(K)])
    elseif length(header) == 2 && header[1] == "constant"
        return _FringeMatrix((m,n), :constant, K[_fringe_scalar(F, header[2])])
    elseif header == ["diagonal"]
        values = K[]
        while length(values) < min(m,n)
            line = _fringe_record(io)
            line === nothing && _fringe_error("missing diagonal entry")
            for v in split(line)
                length(values) < min(m,n) || _fringe_error("too many diagonal entries")
                push!(values, _fringe_scalar(F, v))
            end
        end
        return _FringeMatrix((m,n), :diagonal, values)
    end
    I, J, V = Int[], Int[], K[]
    if header == ["dense"]
        m > 0 && n == 0 && _fringe_error("use 'matrix sparse 0' for rows with no columns")
        for i in 1:m
            line = _fringe_record(io)
            line === nothing && _fringe_error("missing matrix row $i")
            cells = split(line)
            length(cells) == n || _fringe_error("expected $n entries in row $i")
            for (j, s) in enumerate(cells)
                v = _fringe_scalar(F, s)
                iszero(v) && continue
                push!(I, i); push!(J, j); push!(V, v)
            end
        end
    elseif length(header) == 2 && header[1] == "sparse"
        count = _fringe_nat(header[2])
        count <= widen(m)*n || _fringe_error("too many sparse entries for a $m by $n matrix")
        seen = Set{Tuple{Int,Int}}()
        for k in 1:count
            line = _fringe_record(io)
            line === nothing && _fringe_error("missing sparse entry $k")
            triple = split(line)
            length(triple) == 3 || _fringe_error("expected row, column and value for entry $k")
            i, j = _fringe_nat(triple[1]), _fringe_nat(triple[2])
            1 <= i <= m && 1 <= j <= n || _fringe_error("entry ($i, $j) out of range")
            (i,j) in seen && _fringe_error("duplicate entry ($i, $j)")
            push!(seen, (i,j))
            v = _fringe_scalar(F, triple[3])
            iszero(v) && _fringe_error("sparse entry ($i, $j) is zero in the declared field")
            push!(I, i); push!(J, j); push!(V, v)
        end
    else
        _fringe_error("expected dense, sparse, identity, diagonal or constant matrix")
    end
    return sparse(I, J, V, m, n)
end

# Check a requested change of form before opening an output file.
function _fringe_storage(A, storage)
    storage === :auto && return A isa _FringeMatrix ? A.form : :sparse
    if storage === :dense
        size(A,1) > 0 && size(A,2) == 0 && _fringe_error("dense rows require columns")
    elseif storage === :identity || storage === :diagonal
        storage === :identity && size(A,1) != size(A,2) &&
            _fringe_error("an identity matrix must be square")
        n = min(size(A)...)
        on_diagonal = count(i -> !iszero(A[i,i]), 1:n)
        _fringe_nnz(A) == on_diagonal || _fringe_error("matrix has off-diagonal entries")
        storage === :identity && !all(i -> isone(A[i,i]), 1:n) &&
            _fringe_error("matrix is not the identity")
    elseif storage === :constant
        if !(A isa _FringeMatrix && A.form === :constant) && _fringe_nnz(A) != 0
            _fringe_nnz(A) == widen(size(A,1))*size(A,2) && all(==(A[1,1]), A) ||
                _fringe_error("matrix is not constant")
        end
    elseif storage !== :sparse
        _fringe_error("unknown matrix storage '$storage'")
    end
    return storage
end

function _fringe_write_matrix(io, A, storage)
    if storage === :sparse
        println(io, "matrix sparse ", _fringe_nnz(A))
        _fringe_entries(A) do i, j, v
            println(io, i, ' ', j, ' ', _fringe_text(v))
        end
    elseif storage === :constant
        v = A isa _FringeMatrix && A.form === :constant ? only(A.values) :
            isempty(A) ? zero(eltype(A)) : A[1,1]
        println(io, "matrix constant ", _fringe_text(v))
    elseif storage === :identity
        println(io, "matrix identity")
    elseif storage === :diagonal
        println(io, "matrix diagonal")
        for i in 1:min(size(A)...)
            println(io, _fringe_text(A[i,i]))
        end
    else
        println(io, "matrix dense")
        for i in axes(A,1)
            println(io, join((_fringe_text(A[i,j]) for j in axes(A,2)), ' '))
        end
    end
end

_fringe_native_matrix(A::SparseMatrixCSC) = copy(A)
function _fringe_native_matrix(A::_FringeMatrix{K}) where K
    if A.form === :constant
        iszero(only(A.values)) && return spzeros(K, size(A)...)
        # An explicit nonzero constant block is dense. Avoid a second,
        # larger copy with a sparse index for every coefficient.
        return fill(only(A.values), size(A))
    end
    return spdiagm(size(A)..., 0 => (A.form === :identity ?
        fill(one(K), size(A,1)) : A.values))
end
