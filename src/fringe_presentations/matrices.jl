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

function _fringe_bits(spec, p)
    P = spec.order
    if P isa _FiniteGrades && isempty(P.sizes)
        # Two traversals suffice for all families on an arbitrary graph.
        below = _fringe_reachable(P.pred, (p,))
        above = _fringe_reachable(P.succ, (p,))
        return BitVector(e.kind === :all ||
                         any(in(e.kind === :up ? below : above), e.generators)
                         for e in spec.exprs)
    end
    return BitVector(_fringe_contains(P, e, p) for e in spec.exprs)
end
_fringe_contains(::Nothing, e::_FringeExpr, x) = _fringe_eval(e, x)

function _fringe_selected_rank(d, cols, rows)
    A = d.matrix
    any(cols) && any(rows) || return 0
    if A isa _FringeMatrix
        A.form === :constant && return Int(!iszero(only(A.values)))
        return count(i -> cols[i] && rows[i] && !iszero(A[i,i]), 1:min(size(A)...))
    end
    return FieldLinAlg.rank(d.field, A[findall(rows), findall(cols)])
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

# A direct Fringe query and a query on the corresponding diagram must
# select the same submatrix, including repeated rows and columns.
function _fringe_selection(spec, source, target)
    a = _fringe_bits(spec, source)
    b = source == target ? a : _fringe_bits(spec, target)
    return a[spec.cols], b[spec.rows]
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
