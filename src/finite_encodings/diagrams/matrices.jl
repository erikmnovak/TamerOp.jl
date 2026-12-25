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

# Use topological order for the reduction and for checking path products.
function _topological_order(n,adj)
    incoming = zeros(Int,n)
    for bs in adj, b in bs
        incoming[b]+=1
    end
    topo = findall(iszero,incoming)
    for a in topo, b in adj[a]
        incoming[b]-=1
        incoming[b]==0 && push!(topo,b)
    end
    length(topo)==n || _encoding_error("cycle through distinct labels")
    return topo
end

function _order_covers(P)
    adj = [Int[] for _ in 1:P.n]
    _foreach_order_edge(P) do a,b
        push!(adj[a],b)
    end
    topo = _topological_order(P.n,adj)
    isempty(P.sizes) || return adj,topo
    pos = invperm(topo)
    mark = zeros(Int,P.n)
    for a in topo
        bs = adj[a]
        length(bs)<2 && continue
        sort!(unique!(bs);by=b->pos[b])
        keep = Int[]
        for b in bs
            mark[b]==a && continue
            push!(keep,b)
            b==last(bs) && break
            queue = [b]
            for v in queue, w in adj[v]
                mark[w]==a && continue
                mark[w]=a
                pos[w]<pos[last(bs)] && push!(queue,w)
            end
        end
        adj[a]=keep
    end
    return adj,topo
end
function _identity_map(F,n)
    return _FringeMatrix((n,n),:identity,[one(coeff_type(F))])
end
# Keep compact matrices compact on a path. In particular a chain of
# identities can have a much larger dimension than its record count.
function _multiply_maps(A,B)
    A isa _FringeMatrix && A.form === :identity && return B
    B isa _FringeMatrix && B.form === :identity && return A
    m,n = size(A,1),size(B,2)
    if size(A,2)==0 || (A isa _FringeMatrix && A.form===:constant && iszero(only(A.values))) ||
       (B isa _FringeMatrix && B.form===:constant && iszero(only(B.values)))
        return _FringeMatrix((m,n),:constant,[zero(eltype(A))])
    end
    if A isa _FringeMatrix && B isa _FringeMatrix && A.form === B.form === :diagonal
        # A narrow intermediate space can truncate the diagonal of the composite.
        entries = zeros(eltype(A), min(m,n))
        for i in 1:min(length(entries),size(A,2))
            entries[i] = A.values[i] * B.values[i]
        end
        return _FringeMatrix((m,n), :diagonal, entries)
    end
    if A isa _FringeMatrix && B isa _FringeMatrix && A.form===B.form===:constant
        return _FringeMatrix((m,n),:constant,[size(A,2)*only(A.values)*only(B.values)])
    end
    return A*B
end

function _same_map(A,B)
    size(A) == size(B) || return false
    any(iszero,size(A)) && return true
    A isa _FringeMatrix && B isa _FringeMatrix && return A == B
    # Never compare every zero of a structured identity with a sparse
    # matrix when verifying a presentation in a different representation.
    if A isa _FringeMatrix && A.form === :identity
        return _identity_arrow(B)
    elseif B isa _FringeMatrix && B.form === :identity
        return _identity_arrow(A)
    end
    return A == B
end

# Paths in a product of chains differ only by exchanging adjacent steps on
# distinct axes. Check each elementary square instead of traversing all
# descendants of each cell. An index step is the stride along that axis.
function _check_grid_paths(adj, maps)
    for (a, neighbors) in enumerate(adj)
        for j in eachindex(neighbors), i in 1:j-1
            b, c = neighbors[i], neighbors[j]
            d = b + (c - a)
            left = _multiply_maps(maps[(b,d)], maps[(a,b)])
            right = _multiply_maps(maps[(c,d)], maps[(a,c)])
            _same_map(left, right) || _encoding_error("unequal paths between $a and $d")
        end
    end
end

function _check_paths(F,adj,topo,maps)
    # Two paths first differ at a vertex with at least two outgoing arrows.
    all(bs->length(bs)<2,adj) && return
    K = coeff_type(F)
    for s in topo
        length(adj[s])<2 && continue
        products = Dict{Int,AbstractMatrix{K}}()
        for a in topo
            a==s || haskey(products,a) || continue
            for b in adj[a]
                M = maps[(a,b)]
                C = a==s ? M : _multiply_maps(M,products[a])
                if haskey(products,b)
                    _same_map(products[b],C) || _encoding_error("unequal paths between $s and $b")
                else
                    products[b]=C
                end
            end
        end
    end
end

# A cover diagram stores dimensions as runs and nontrivial maps by edge.
# The adjacency lists permit one path query without a dense order matrix.
struct _CoverDiagram{K}
    dims::_Assignment
    maps::Dict{_Cell,AbstractMatrix{K}}
    adj::Vector{Vector{Int}}
end
_diagram_kind(::_CoverDiagram) = :matrices

# In a Fringe diagram the resolved regions determine the active columns
# and rows. Only the coefficient field and matrix survive from the input.
struct _FringeDiagram{D,S}
    doc::D
    spec::S
end
_diagram_kind(::_FringeDiagram) = :fringe
_fringe_diagram(d, spec) = _FringeDiagram((; d.field, d.matrix), spec)

# Complete forced zero maps, check the covers and verify path independence.
function _matrix_diagram(F, P, dims, maps; strict=true)
    adj = Vector{Int}[]
    if strict && !all(iszero,dims.first)
        P.n <= 5_000_000 || _unsupported("too many explicit vertices to validate cover maps")
        adj, topo = _order_covers(P)
        n = 0
        for a in eachindex(adj), b in adj[a]
            n += 1
            if dims[a]==0 || dims[b]==0
                maps[(a,b)] = zeros(coeff_type(F),dims[b],dims[a])
            else
                haskey(maps,(a,b)) || _encoding_error("missing cover matrix $a to $b")
            end
        end
        length(maps)==n || _encoding_error("map is not on a cover")
        isempty(P.sizes) ? _check_paths(F,adj,topo,maps) : _check_grid_paths(adj,maps)
    end
    return _CoverDiagram(dims, maps, adj)
end
