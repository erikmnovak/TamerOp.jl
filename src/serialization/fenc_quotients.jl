# A planar presentation keeps one sparse column per relation, even for zero
# columns. The classifier uses the grades of the zero columns as well.
struct _FencQuotient{K}
    births::Vector{_Cell}
    relations::Vector{_Cell}
    columns::SparseMatrixCSC{K,Int}
end
_fenc_below(a,b) = a[1]<=b[1] && a[2]<=b[2]

function _fenc_birth(x,y,sizes)
    a,b = _fringe_nat(x),_fringe_nat(y)
    1<=a<=sizes[1] && 1<=b<=sizes[2] || _fenc_error("birth outside the grid")
    return (a,b)
end
function _fenc_quotient(io,F,sizes)
    births, relations = _Cell[], _Cell[]
    for _ in 1:_fenc_count(io,"generators")
        x,y = _fenc_tokens(_fenc_record(io),2)
        push!(births,_fenc_birth(x,y,sizes))
    end
    K = coeff_type(F)
    ptr, rows, vals = [1], Int[], K[]
    terms = Tuple{Int,K}[]
    for _ in 1:_fenc_count(io,"relations")
        x,y,n = _fenc_tokens(_fenc_record(io),3)
        p = _fenc_birth(x,y,sizes)
        push!(relations,p)
        empty!(terms)
        for _ in 1:_fringe_nat(n)
            index,c = _fenc_tokens(_fenc_record(io),2)
            i = _fringe_nat(index)
            1<=i<=length(births) || _fenc_error("unknown generator $i")
            _fenc_below(births[i],p) || _fenc_error("generator $i is born after its relation")
            v = _fringe_scalar(F,c)
            iszero(v) && _fenc_error("a relation term vanishes in the field")
            push!(terms,(i,v))
        end
        sort!(terms;by=first)
        prior = 0
        for (i,v) in terms
            i==prior && _fenc_error("repeated generator in relation")
            push!(rows,i)
            push!(vals,v)
            prior=i
        end
        push!(ptr,length(rows)+1)
    end
    A = SparseMatrixCSC(length(births),length(relations),ptr,rows,vals)
    return _FencQuotient(births,relations,A)
end

# Prefix counts on occupied coordinates, also used during the collapse sweep.
function _fenc_add!(tree,i,delta)
    while i<=length(tree)
        tree[i]+=delta
        i+=i & -i
    end
end
function _fenc_sum(tree,i)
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
function _fenc_minima(points,k)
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
function _fenc_last(axis,x,y)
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
function _fenc_joins(q)
    points = Iterators.flatten((q.births,q.relations))
    x,y = _fenc_minima(points,1),_fenc_minima(points,2)
    starts = sortperm(y.minima)
    tree = zeros(Int,length(starts))
    ends = Int[]
    j,total = 1,0
    for (i,c) in enumerate(x.coords)
        while j<=length(starts) && y.minima[starts[j]]<=c
            _fenc_add!(tree,starts[j],1)
            j+=1
        end
        total += j-1-_fenc_sum(tree,searchsortedfirst(y.coords,x.minima[i])-1)
        push!(ends,total)
    end
    return _JoinIndex(x,y,ends,total)
end
_fenc_rep(I::_JoinIndex,p) = (_fenc_last(I.x,p[1],p[2]),_fenc_last(I.y,p[2],p[1]))

# Sparse echelon reduction. New pivot rows are normalized once and never
# mutated. A pivot's tail contains only generators of lower priority.
function _fenc_row(A::SparseMatrixCSC{K},j) where K
    row = Dict{Int,K}()
    for k in nzrange(A,j)
        row[rowvals(A)[k]]=nonzeros(A)[k]
    end
    return row
end
function _fenc_eliminate!(v,u,b)
    t=v[u]
    for (i,c) in b
        z=get(v,i,zero(t))-t*c
        iszero(z) ? delete!(v,i) : (v[i]=z)
    end
end
function _fenc_normalize!(v,u)
    t = inv(v[u])
    isone(t) && return
    for (i,c) in v
        v[i]=c*t
    end
end

function _fenc_basis(q::_FencQuotient{K},p) where K
    pivots=Dict{Int,Dict{Int,K}}()
    for (i,b) in enumerate(q.relations)
        _fenc_below(b,p) || continue
        v=_fenc_row(q.columns,i)
        while !isempty(v)
            u=maximum(keys(v))
            if !haskey(pivots,u)
                _fenc_normalize!(v,u)
                pivots[u]=v
                break
            end
            _fenc_eliminate!(v,u,pivots[u])
        end
    end
    free = Int[i for (i,b) in enumerate(q.births) if _fenc_below(b,p) && !haskey(pivots,i)]
    return (;free,pivots)
end
# Rank is the number of generators present at a minus the dimension of
# their intersection with the relation space at b. Eliminate generators
# outside a first. The remaining pivots count that intersection.
function _fenc_grid_rank(q::_FencQuotient{K},a,b) where K
    r = count(p -> _fenc_below(p,a), q.births)
    r == 0 && return 0
    pivots = Dict{Int,Dict{Int,K}}()
    priority(i) = (!_fenc_below(q.births[i],a),i)
    for (j,p) in enumerate(q.relations)
        _fenc_below(p,b) || continue
        v = _fenc_row(q.columns,j)
        while !isempty(v)
            u = argmax(priority,keys(v))
            if !haskey(pivots,u)
                _fenc_normalize!(v,u)
                pivots[u] = v
                r -= Int(_fenc_below(q.births[u],a))
                r == 0 && return 0
                break
            end
            _fenc_eliminate!(v,u,pivots[u])
        end
    end
    return r
end

# Substitute pivot generators in decreasing order. Each substitution
# introduces only smaller indices, so the result uses the free generators.
function _fenc_reduce!(v,pivots)
    while true
        u = maximum((t for t in keys(v) if haskey(pivots,t));init=0)
        u == 0 && return v
        _fenc_eliminate!(v,u,pivots[u])
    end
end

function _fenc_grid_map(q::_FencQuotient{K},a,b) where K
    src = _fenc_basis(q,a)
    dst = a==b ? src : _fenc_basis(q,b)
    m,n=length(dst.free),length(src.free)
    I,J,V = Int[],Int[],K[]
    for (j,g) in enumerate(src.free)
        v=_fenc_reduce!(Dict(g=>one(K)),dst.pivots)
        for (t,c) in v
            push!(I,searchsortedfirst(dst.free,t))
            push!(J,j)
            push!(V,c)
        end
    end
    return sparse(I,J,V,m,n)
end
function _fenc_inverse(F,M)
    n,m = size(M)
    n==m || _fenc_error("contracted map changes dimension")
    n==0 && return zeros(eltype(M),0,0)
    if issparse(M) && nnz(M)==n && all(i->M[i,i]==one(eltype(M)),1:n)
        return M
    end
    FieldLinAlg.rank(F,M)==n || _fenc_error("singular contracted map")
    return FieldLinAlg.solve_fullcolumn(F, Matrix(M), Matrix(_fenc_identity(F,n));cache=false)
end

# At each threshold the vectors with weight at most that threshold form a
# basis of all relations available there. Process new generators first so old
# pivots count precisely the intersection with the old generator space.
function _fenc_check_steps(q::_FencQuotient{K},steps,k) where K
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
            v=_fenc_row(q.columns,j)
            while !isempty(v)
                u=argmax(z->(q.births[z][k],z),keys(v))
                if weights[u]>t
                    _fenc_normalize!(v,u)
                    get!(changed,u,weights[u])
                    if weights[u]==typemax(Int)
                        pivots[u]=v
                        weights[u]=t
                        break
                    end
                    v,pivots[u]=pivots[u],v
                    t,weights[u]=weights[u],t
                end
                _fenc_eliminate!(v,u,pivots[u])
            end
        end
        for (u,w) in changed
            if i>1 && q.births[u][k]<i && _fenc_cross(steps,i-1,weights[u],w-1)>0
                _fenc_error("contracted step into axis $k index $i has a kernel")
            end
        end
        while a<=length(gi) && q.births[gi[a]][k]==i
            u=gi[a]
            if i>1 && _fenc_cross(steps,i-1,q.births[u][3-k],weights[u]-1)>0
                _fenc_error("contracted step into axis $k index $i is not surjective")
            end
            a+=1
        end
    end
end
