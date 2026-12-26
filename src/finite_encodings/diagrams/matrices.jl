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

function _check_paths(adj, topo, maps::AbstractDict{_Cell,<:AbstractMatrix{K}}) where {K}
    # Two paths first differ at a vertex with at least two outgoing arrows.
    all(bs->length(bs)<2,adj) && return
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
struct _CoverDiagram{K} <: _CoefficientObject{K}
    dims::_Assignment
    maps::Dict{_Cell,AbstractMatrix{K}}
    adj::Vector{Vector{Int}}
end
_diagram_kind(::_CoverDiagram) = :matrices

# In a Fringe diagram the resolved regions determine the active columns
# and rows. The coefficients stay in their original matrix.
struct _FringeDiagram{K,M<:AbstractMatrix{K},S} <: _CoefficientObject{K}
    matrix::M
    spec::S
end
_diagram_kind(::_FringeDiagram) = :fringe
_fringe_diagram(d, spec) = _FringeDiagram(d.matrix, spec)

# Complete forced zero maps, check the covers and verify path independence.
function _matrix_diagram(P, dims, maps::Dict{_Cell,AbstractMatrix{K}}; strict=true) where {K}
    adj = Vector{Int}[]
    if strict && !all(iszero,dims.first)
        P.n <= 5_000_000 || _unsupported("too many explicit vertices to validate cover maps")
        adj, topo = _order_covers(P)
        n = 0
        for a in eachindex(adj), b in adj[a]
            n += 1
            if dims[a]==0 || dims[b]==0
                maps[(a,b)] = zeros(K,dims[b],dims[a])
            else
                haskey(maps,(a,b)) || _encoding_error("missing cover matrix $a to $b")
            end
        end
        length(maps)==n || _encoding_error("map is not on a cover")
        isempty(P.sizes) ? _check_paths(adj,topo,maps) : _check_grid_paths(adj,maps)
    end
    return _CoverDiagram(dims, maps, adj)
end
