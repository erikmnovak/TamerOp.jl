# Represent an inclusion by its columns and a projection by its transposed
# rows. In either case a left inverse gives the coordinates of a vector
# known to lie in the span. It can often be read off without a solve.
struct _StalkBasis{K}
    basis::Matrix{K}
    rows::Union{Nothing,Vector{Int}}
    selector::Bool
end

# Find rows in column order that form an identity matrix. They need not
# be consecutive, and the other rows of the basis can be nonzero.
function _StalkBasis(B::Matrix{K}) where {K}
    m, n = size(B)
    row_columns = zeros(Int, m)
    entries = 0
    @inbounds for j in 1:n, i in 1:m
        value = B[i,j]
        iszero(value) && continue
        entries += 1
        row_columns[i] = row_columns[i] == 0 && isone(value) ? j : -1
    end
    rows = zeros(Int, n)
    @inbounds for i in 1:m
        j = row_columns[i]
        j > 0 && rows[j] == 0 && (rows[j] = i)
    end
    found = all(!iszero, rows)
    return _StalkBasis{K}(B, found ? rows : nothing, found && entries == n)
end

# Record the row of each unit column, with 0 for a zero column. Several
# columns may hit the same row. Ignore explicit zeros in sparse storage.
function _unit_columns(A::AbstractMatrix)
    hits = zeros(Int, size(A,2))
    @inbounds for j in axes(A,2), i in axes(A,1)
        x = A[i,j]
        iszero(x) && continue
        isone(x) && iszero(hits[j]) || return nothing
        hits[j] = i
    end
    return hits
end

function _unit_columns(A::SparseMatrixCSC)
    hits = zeros(Int, size(A,2))
    @inbounds for j in axes(A,2), p in nzrange(A,j)
        x = nonzeros(A)[p]
        iszero(x) && continue
        isone(x) && iszero(hits[j]) || return nothing
        hits[j] = rowvals(A)[p]
    end
    return hits
end

function _coordinate_basis(::Type{K}, m, rows) where {K}
    B = zeros(K, m, length(rows))
    for (j, i) in enumerate(rows)
        B[i,j] = one(K)
    end
    return _StalkBasis{K}(B, rows, true)
end

function _kernel_stalk(A::AbstractMatrix{K}) where {K}
    hits = _unit_columns(A)
    hits === nothing && return _StalkBasis(convert(Matrix{K}, FieldLinAlg.nullspace(A)))

    # Zero columns contribute e_j. Within each nonempty fiber choose one
    # anchor a. Every other column contributes the relation e_j - e_a.
    rows = findall(iszero, hits)
    groups = Dict{Int,Vector{Int}}()
    for (j, i) in enumerate(hits)
        iszero(i) || push!(get!(Vector{Int}, groups, i), j)
    end
    B = zeros(K, size(A,2), size(A,2) - length(groups))
    for (j, i) in enumerate(rows)
        B[i,j] = one(K)
    end
    selector = length(rows) == size(B,2)
    for group in values(groups)
        for i in Iterators.drop(group, 1)
            push!(rows, i)
            j = length(rows)
            B[i,j] = one(K)
            B[first(group),j] = -one(K)
        end
    end
    return _StalkBasis{K}(B, rows, selector)
end

_image_stalk(A::AbstractMatrix{K}) where {K} = _StalkBasis(convert(Matrix{K}, FieldLinAlg.colspace(A)))

function _cokernel_stalk(A::AbstractMatrix{K}) where {K}
    hits = _unit_columns(A)
    if hits === nothing
        At = A isa SparseMatrixCSC ? copy(transpose(A)) : transpose(A)
        return _StalkBasis(convert(Matrix{K}, FieldLinAlg.nullspace(At)))
    end
    free = trues(size(A,1))
    for i in hits
        iszero(i) || (free[i] = false)
    end
    return _coordinate_basis(K, size(A,1), findall(free))
end

# Incremental resolutions extend a component by zero rows or columns. A
# snapshot matters because components can be mutated between calls.
struct _StalkEntry{K,Op}
    map::Matrix{K}
    stalk::_StalkBasis{K}
end

const _VertexIncrementalCacheEntry{K} = Union{
    Nothing, _StalkEntry{K,typeof(_kernel_stalk)}, _StalkEntry{K,typeof(_cokernel_stalk)}
}

function _is_zero_extension(A, B)
    m, n = size(A)
    m <= size(B,1) && n <= size(B,2) || return false
    return A == view(B, 1:m, 1:n) &&
           iszero(view(B, m+1:size(B,1), :)) && iszero(view(B, 1:m, n+1:size(B,2)))
end

function _extend_stalk(op, S::_StalkBasis{K}, A) where {K}
    dim = op === _kernel_stalk ? size(A,2) : size(A,1)
    m, n = size(S.basis)
    dim == m && return S
    # For repeated unit columns, new zero columns precede the relations.
    # Rebuild this inexpensive basis to preserve the ordinary column order.
    if op === _kernel_stalk && !S.selector && _unit_columns(A) !== nothing
        return op(A)
    end
    B = zeros(K, dim, n + dim - m)
    B[1:m, 1:n] = S.basis
    for j in 1:dim-m
        B[m+j, n+j] = one(K)
    end
    rows = S.rows === nothing ? nothing : vcat(S.rows, m+1:dim)
    return _StalkBasis{K}(B, rows, S.selector)
end

_stalks(op, f::PMorphism, ::Nothing=nothing) = map(op, f.comps)

function _stalks(op, f::PMorphism{K}, cache::AbstractVector) where {K}
    if length(cache) != length(f.comps)
        resize!(cache, length(f.comps))
        fill!(cache, nothing)
    end
    Entry = _StalkEntry{K,typeof(op)}
    stalks = Vector{_StalkBasis{K}}(undef, length(f.comps))
    for (v, A) in enumerate(f.comps)
        old = isassigned(cache, v) ? cache[v] : nothing
        if old isa Entry && _is_zero_extension(old.map, A)
            if size(old.map) == size(A)
                stalks[v] = old.stalk
                continue
            end
            S = _extend_stalk(op, old.stalk, A)
        else
            S = op(A)
        end
        cache[v] = Entry(Matrix{K}(A), S)
        stalks[v] = S
    end
    return stalks
end
