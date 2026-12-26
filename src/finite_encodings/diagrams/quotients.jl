# A planar presentation keeps one sparse column per relation, even for zero
# columns. The classifier uses the grades of the zero columns as well.
struct _QuotientPresentation{K} <: _CoefficientObject{K}
    births::Vector{_Cell}
    relations::Vector{_Cell}
    columns::SparseMatrixCSC{K,Int}

    # Every producer, including SCC input and in-memory construction,
    # must give each relation a valid homogeneous column.
    function _QuotientPresentation(births::Vector{_Cell}, relations::Vector{_Cell},
                                   columns::SparseMatrixCSC{K,Int}) where K
        size(columns) == (length(births), length(relations)) ||
            throw(DimensionMismatch("one row per generator and one column per relation required"))
        for j in eachindex(relations), k in nzrange(columns, j)
            iszero(nonzeros(columns)[k]) && continue
            i = rowvals(columns)[k]
            _cell_leq(births[i], relations[j]) ||
                _encoding_error("generator $i is born after its relation")
        end
        return new{K}(births, relations, columns)
    end
end
_diagram_kind(::_QuotientPresentation) = :quotient
_cell_leq(a,b) = a[1]<=b[1] && a[2]<=b[2]

# Prefix counts on occupied coordinates, also used during the collapse sweep.
function _prefix_add!(tree,i,delta)
    while i<=length(tree)
        tree[i]+=delta
        i+=i & -i
    end
end
function _prefix_sum(tree,i)
    s=0
    while i>0
        s+=tree[i]
        i-=i & -i
    end
    return s
end

struct _JoinAxis
    coords::Vector{Int}
    minima::Vector{Int}
    tree::Vector{Int}
end
function _coordinate_minima(points,k)
    byaxis = Dict{Int,Int}(1=>1)
    for p in points
        byaxis[p[k]]=min(get(byaxis,p[k],typemax(Int)),p[3-k])
    end
    coords = sort!(collect(keys(byaxis)))
    minima = [byaxis[i] for i in coords]
    n = nextpow(2,length(coords))
    tree = fill(typemax(Int),2n)
    copyto!(tree,n,minima,1,length(coords))
    for i in n-1:-1:1
        tree[i]=min(tree[2i],tree[2i+1])
    end
    return _JoinAxis(coords,minima,tree)
end
function _last_active(axis,x,y)
    n=div(length(axis.tree),2)
    k=n+searchsortedlast(axis.coords,x)-1
    while axis.tree[k]>y
        while iseven(k)
            k>>=1
        end
        k-=1
    end
    while k<n
        k=2k+Int(axis.tree[2k+1]<=y)
    end
    return axis.coords[k-n+1]
end

struct _JoinIndex
    x::_JoinAxis
    y::_JoinAxis
    ends::Vector{Int}
    count::Int
end
function _join_index(q)
    points = Iterators.flatten((q.births,q.relations))
    x,y = _coordinate_minima(points,1),_coordinate_minima(points,2)
    starts = sortperm(y.minima)
    tree = zeros(Int,length(starts))
    ends = Int[]
    j,total = 1,0
    for (i,c) in enumerate(x.coords)
        while j<=length(starts) && y.minima[starts[j]]<=c
            _prefix_add!(tree,starts[j],1)
            j+=1
        end
        total += j-1-_prefix_sum(tree,searchsortedfirst(y.coords,x.minima[i])-1)
        push!(ends,total)
    end
    return _JoinIndex(x,y,ends,total)
end
_cell_representative(I::_JoinIndex,p) = (_last_active(I.x,p[1],p[2]),_last_active(I.y,p[2],p[1]))

# Sparse echelon reduction. New pivot rows are normalized once and never
# mutated. A pivot's tail contains only generators of lower priority.
function _relation_row(A::SparseMatrixCSC{K},j) where K
    row = Dict{Int,K}()
    for k in nzrange(A,j)
        row[rowvals(A)[k]]=nonzeros(A)[k]
    end
    return row
end
function _eliminate_entry!(v,u,b)
    t=v[u]
    for (i,c) in b
        z=get(v,i,zero(t))-t*c
        iszero(z) ? delete!(v,i) : (v[i]=z)
    end
end
function _normalize_pivot!(v,u)
    t = inv(v[u])
    isone(t) && return
    for (i,c) in v
        v[i]=c*t
    end
end

function _quotient_basis(q::_QuotientPresentation{K},p) where K
    pivots=Dict{Int,Dict{Int,K}}()
    for (i,b) in enumerate(q.relations)
        _cell_leq(b,p) || continue
        v=_relation_row(q.columns,i)
        while !isempty(v)
            u=maximum(keys(v))
            if !haskey(pivots,u)
                _normalize_pivot!(v,u)
                pivots[u]=v
                break
            end
            _eliminate_entry!(v,u,pivots[u])
        end
    end
    free = Int[i for (i,b) in enumerate(q.births) if _cell_leq(b,p) && !haskey(pivots,i)]
    return (;free,pivots)
end
# Rank is the number of generators present at a minus the dimension of
# their intersection with the relation space at b. Eliminate generators
# outside a first. The remaining pivots count that intersection.
function _quotient_rank(q::_QuotientPresentation{K},a,b) where K
    r = count(p -> _cell_leq(p,a), q.births)
    r == 0 && return 0
    pivots = Dict{Int,Dict{Int,K}}()
    priority(i) = (!_cell_leq(q.births[i],a),i)
    for (j,p) in enumerate(q.relations)
        _cell_leq(p,b) || continue
        v = _relation_row(q.columns,j)
        while !isempty(v)
            u = argmax(priority,keys(v))
            if !haskey(pivots,u)
                _normalize_pivot!(v,u)
                pivots[u] = v
                r -= Int(_cell_leq(q.births[u],a))
                r == 0 && return 0
                break
            end
            _eliminate_entry!(v,u,pivots[u])
        end
    end
    return r
end

# Substitute pivot generators in decreasing order. Each substitution
# introduces only smaller indices, so the result uses the free generators.
function _reduce_column!(v,pivots)
    while true
        u = maximum((t for t in keys(v) if haskey(pivots,t));init=0)
        u == 0 && return v
        _eliminate_entry!(v,u,pivots[u])
    end
end

function _quotient_map(q::_QuotientPresentation{K},a,b) where K
    src = _quotient_basis(q,a)
    dst = a==b ? src : _quotient_basis(q,b)
    m,n=length(dst.free),length(src.free)
    I,J,V = Int[],Int[],K[]
    for (j,g) in enumerate(src.free)
        v=_reduce_column!(Dict(g=>one(K)),dst.pivots)
        for (t,c) in v
            push!(I,searchsortedfirst(dst.free,t))
            push!(J,j)
            push!(V,c)
        end
    end
    return sparse(I,J,V,m,n)
end
function _inverse_map(M::AbstractMatrix{K}) where {K}
    n,m = size(M)
    n==m || _encoding_error("contracted map changes dimension")
    n==0 && return zeros(eltype(M),0,0)
    if issparse(M) && nnz(M)==n && all(i->M[i,i]==one(eltype(M)),1:n)
        return M
    end
    FieldLinAlg.rank(M)==n || _encoding_error("singular contracted map")
    return FieldLinAlg.solve_fullcolumn(Matrix(M), Matrix{K}(I,n,n);cache=false)
end

# At each threshold the vectors with weight at most that threshold form a
# basis of all relations available there. Process new generators first so old
# pivots count precisely the intersection with the old generator space.
function _check_steps(q::_QuotientPresentation{K},steps,k) where K
    isempty(steps.cuts) && return
    g=length(q.births)
    weights=fill(typemax(Int),g)
    pivots=Vector{Dict{Int,K}}(undef,g)
    # Within a column all relations must be inserted before testing births.
    gi=sortperm(q.births;by=p->p[k])
    ri=sortperm(q.relations;by=p->p[k])
    a=b=1
    changed=Dict{Int,Int}()
    while a<=length(gi) || b<=length(ri)
        i=min(a<=length(gi) ? q.births[gi[a]][k] : typemax(Int),
              b<=length(ri) ? q.relations[ri[b]][k] : typemax(Int))
        empty!(changed)
        while b<=length(ri) && q.relations[ri[b]][k]==i
            j=ri[b]
            b+=1
            t=q.relations[j][3-k]
            v=_relation_row(q.columns,j)
            while !isempty(v)
                u=argmax(z->(q.births[z][k],z),keys(v))
                if weights[u]>t
                    _normalize_pivot!(v,u)
                    get!(changed,u,weights[u])
                    if weights[u]==typemax(Int)
                        pivots[u]=v
                        weights[u]=t
                        break
                    end
                    v,pivots[u]=pivots[u],v
                    t,weights[u]=weights[u],t
                end
                _eliminate_entry!(v,u,pivots[u])
            end
        end
        for (u,w) in changed
            if i>1 && q.births[u][k]<i && _first_crossing(steps,i-1,weights[u],w-1)>0
                _encoding_error("contracted step into axis $k index $i has a kernel")
            end
        end
        while a<=length(gi) && q.births[gi[a]][k]==i
            u=gi[a]
            if i>1 && _first_crossing(steps,i-1,q.births[u][3-k],weights[u]-1)>0
                _encoding_error("contracted step into axis $k index $i is not surjective")
            end
            a+=1
        end
    end
end
