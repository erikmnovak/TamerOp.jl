# A cut at i joins cells i and i+1 over an interval of the other axis.
# Store one sorted union per cut, regardless of overlapping input records.
struct _ContractionSteps
    cuts::Vector{NTuple{3,Int}}
end
function _contraction_steps(boxes)
    cuts = NTuple{3,Int}[]
    sum(b->widen(b[2])-b[1],boxes;init=Int128(0)) <= 20_000_000 ||
        _unsupported("too many step intervals before merging")
    for (a,b,l,h) in boxes, i in a:b-1
        push!(cuts,(i,l,h))
    end
    return _merge_steps!(cuts)
end
function _merge_steps!(cuts)
    issorted(cuts) || sort!(cuts)
    k=0
    for (i,l,h) in cuts
        if k>0 && cuts[k][1]==i && l-1<=cuts[k][3]
            cuts[k]=(i,cuts[k][2],max(cuts[k][3],h))
        else
            k+=1
            cuts[k]=(i,l,h)
        end
    end
    return _ContractionSteps(resize!(cuts,k))
end

function _first_crossing(S,i,l,h)
    l>h && return 0
    v = S.cuts
    k = searchsortedlast(v,(i,l,typemax(Int)))
    k>0 && v[k][1]==i && v[k][3]>=l && return l
    k<length(v) && v[k+1][1]==i && v[k+1][2]<=h && return v[k+1][2]
    return 0
end
_marked_step(S,i,j) = _first_crossing(S,i,j,j)>0

# Select the kth missing vertical step using the Fenwick tree of present
# steps. Missing steps separate chains. The fictitious final level is absent.
function _missing_step(tree,k)
    k==0 && return 0
    i=0
    mask=prevpow(2,length(tree))
    while mask>0
        j=i+mask
        if j<=length(tree) && mask-tree[j]<k
            k-=mask-tree[j]
            i=j
        end
        mask>>=1
    end
    return i+1
end
function _step_events(v,m,offset)
    head=zeros(Int,m+1)
    links=Vector{Int}(undef,length(v))
    for k in eachindex(v)
        i=v[k][1+offset]+offset-1
        links[k],head[i]=head[i],k
    end
    return head,links
end

struct _MatchedGrid
    h::_ContractionSteps
    v::_ContractionSteps
    m::Int
    n::Int
    ends::Vector{Int}
    count::Int
end
function _active_steps(v,m,n)
    add,anext=_step_events(v.cuts,m,1)
    drop,dnext=_step_events(v.cuts,m,2)
    tree=zeros(Int,n)
    function toggle(i,delta)
        head,links = delta == 1 ? (add,anext) : (drop,dnext)
        k=head[i]
        while k!=0
            _prefix_add!(tree,v.cuts[k][1],delta)
            k=links[k]
        end
    end
    toggle(1,1)
    return tree,toggle
end

# Three contracted sides of a commuting square force the fourth. Extend
# each contact along the vertical steps present in both adjacent columns.
# The tree gives the two endpoints without tracing each side of a strip.
function _complete_steps(h,v,m,n)
    tree,toggle = _active_steps(v,m,n)
    cuts = copy(h.cuts)
    k = 1
    for i in 1:m-1
        toggle(i+1,-1)
        while k <= length(cuts) && cuts[k][1] == i
            _,l,t = cuts[k]
            a = _missing_step(tree,l-1-_prefix_sum(tree,l-1))+1
            b = _missing_step(tree,t-_prefix_sum(tree,t-1))
            cuts[k] = (i,a,b)
            k += 1
        end
        toggle(i+1,1)
    end
    return _merge_steps!(cuts)
end

# Compare contacts on both sides of each cut and on their intersection.
# See the column argument in the Fenc implementation guide.
function _sweep_steps(h,v,m,n)
    tree,toggle = _active_steps(v,m,n)
    ends=Vector{Int}(undef,m)
    ends[1]=n-_prefix_sum(tree,n)
    start=1
    rising=false
    bounds=_Cell[]
    for i in 1:m-1
        stop=start
        left=both=right=contacts=0
        empty!(bounds)
        prev=0
        while stop<=length(h.cuts) && h.cuts[stop][1]==i
            _,l,t=h.cuts[stop]
            low=_prefix_sum(tree,l-1)
            high=_prefix_sum(tree,t-1)
            prev>0 && low-_prefix_sum(tree,prev-1)==l-prev && return nothing
            left+=high-low
            contacts+=t-l+1
            push!(bounds,(_missing_step(tree,l-1-low)+1,_missing_step(tree,t-high)))
            prev=t
            stop+=1
        end
        toggle(i+1,-1)
        for j in start:stop-1
            _,l,t=h.cuts[j]
            both+=_prefix_sum(tree,t-1)-_prefix_sum(tree,l-1)
        end
        toggle(i+1,1)
        prev=0
        for j in start:stop-1
            _,l,t=h.cuts[j]
            low=_prefix_sum(tree,l-1)
            high=_prefix_sum(tree,t-1)
            prev>0 && low-_prefix_sum(tree,prev-1)==l-prev && return nothing
            right+=high-low
            a,b=bounds[j-start+1]
            rising |= _missing_step(tree,l-1-low)+1>a || _missing_step(tree,t-high)>b
            prev=t
        end
        left==both==right || return nothing
        ends[i+1]=ends[i]+(n-_prefix_sum(tree,n))-(contacts-both)
        start=stop
    end
    rising && _encoding_error("cycle in the projected order")
    return _MatchedGrid(h,v,m,n,ends,last(ends))
end
function _step_slab(S,x,y,n)
    l=r=x
    while l>1 && _marked_step(S,l-1,y)
        l-=1
    end
    while r<n && _marked_step(S,r,y)
        r+=1
    end
    return l,r
end
function _cell_representative(I::_MatchedGrid,p)
    x,y=p
    while true
        a,b=_step_slab(I.v,y,x,I.n)
        k=_first_crossing(I.h,x-1,a,b)
        k==0 && return (x,a)
        y=k
        x-=1
        while x>1 && _marked_step(I.h,x-1,y)
            x-=1
        end
    end
end

# The reachable cells in each column are a suffix. A backwards step is
# available exactly on a contraction. Save paths only for matrix queries.
function _collapse_route(I,p,q,save)
    _cell_leq(p,q) && return save ? _Cell[p,q] : true
    lows=fill(I.n+1,I.m)
    active=falses(I.m)
    queue=Int[]
    nodes=Tuple{_Cell,Int}[]
    heads=save ? zeros(Int,I.m) : Int[]
    function extend(x,y,base)
        save && push!(nodes,((x,y),base))
        return length(nodes)
    end
    function lower(x,y,link)
        y<lows[x] || return
        bot,_=_step_slab(I.v,y,x,I.n)
        lows[x]=bot
        if save
            heads[x]=extend(x,bot,extend(x,y,link))
        end
        active[x] || push!(queue,x)
        active[x]=true
    end
    lower(p[1],p[2],0)
    while !isempty(queue) && lows[q[1]]>q[2]
        x=pop!(queue)
        active[x]=false
        y=lows[x]
        link=save ? heads[x] : 0
        x<I.m && lower(x+1,y,link)
        if x>1
            k=_first_crossing(I.h,x-1,y,I.n)
            k>0 && k<lows[x-1] && lower(x-1,k,extend(x,k,link))
        end
    end
    yes=lows[q[1]]<=q[2]
    save || return yes
    yes || _encoding_error("labels are incomparable in this direction")
    route=_Cell[q]
    k=heads[q[1]]
    while k!=0
        cell,k=nodes[k]
        cell==last(route) || push!(route,cell)
    end
    return reverse!(route)
end

# General fallback. Tree transports give coordinates at the lexicographic
# minimum. Checking all projected steps then tests tree independence, loops,
# repeated witnesses and agreement with every alternative directed path.
struct _ComponentGrid{K}
    labels::Vector{_Cell}
    ids::Dict{_Cell,Int}
    cells::Matrix{Int}
    graph::_FiniteGrades
    maps::Dict{_Cell,Matrix{K}}
    count::Int
end
_cell_representative(I::_ComponentGrid,p) = I.labels[I.cells[p...]]
function _component_grid(q,h,v,m,n,F)
    K=coeff_type(F)
    labels=_Cell[]
    ids=zeros(Int,m,n)
    trans=Matrix{Matrix{K}}(undef,m,n)
    for x in 1:m, y in 1:n
        ids[x,y]==0 || continue
        root=(x,y)
        push!(labels,root)
        dim = _quotient_rank(q,root,root)
        ids[x,y]=length(labels)
        trans[x,y]=Matrix(_identity_map(F,dim))
        todo=_Cell[root]
        for p in todo
            i,j=p
            for (r,S,a,b) in (((i-1,j),h,i-1,j),((i+1,j),h,i,j),
                              ((i,j-1),v,j-1,i),((i,j+1),v,j,i))
                _marked_step(S,a,b) || continue
                ids[r...]==0 || continue
                ids[r...]=length(labels)
                step=p<r ? _inverse_map(F,_quotient_map(q,p,r)) : _quotient_map(q,r,p)
                trans[r...]=trans[p...]*step
                push!(todo,r)
            end
        end
    end
    P=_sparse_order(length(labels))
    maps=Dict{_Cell,Matrix{K}}()
    for i in 1:m, j in 1:n
        p=(i,j)
        a=ids[p...]
        for r in ((i+1,j),(i,j+1))
            r[1]<=m && r[2]<=n || continue
            b=ids[r...]
            lhs=trans[r...]*_quotient_map(q,p,r)
            if a==b
                lhs==trans[p...] || _encoding_error("nonidentity loop in a component")
            else
                C=lhs*_inverse_map(F,trans[p...])
                if haskey(maps,(a,b))
                    maps[(a,b)]==C || _encoding_error("inconsistent projected arrows")
                else
                    _fringe_edge!(P,a,b)
                    maps[(a,b)]=C
                end
            end
        end
    end
    adj=[get(P.succ,a,Int[]) for a in 1:P.n]
    _check_paths(F,adj,_topological_order(P.n,adj),maps)
    return _ComponentGrid(labels,Dict(v=>i for (i,v) in enumerate(labels)),ids,P,maps,P.n)
end

function _collapse_index(q,boxes,sizes,F,limit)
    m,n=sizes
    widen(m)+n<=20_000_000 || _unsupported("axis index is too large for the contraction sweep")
    h = _contraction_steps(b for (dir,b) in boxes if dir == 1)
    v = _contraction_steps((l,r,a,b) for (dir,(a,b,l,r)) in boxes if dir == 2)
    I=_sweep_steps(h,v,m,n)
    _check_steps(q,h,1)
    _check_steps(q,v,2)
    I!==nothing && return I
    # Completing squares cannot merge two components. Keep the original
    # records for export and for the general validator.
    hh = _complete_steps(h,v,m,n)
    vv = _complete_steps(v,hh,n,m)
    if hh.cuts != h.cuts || vv.cuts != v.cuts
        I = _sweep_steps(hh,vv,m,n)
        I !== nothing && return I
    end
    limit===nothing || m*n<=limit || _unsupported("general contraction exceeds max_cells=$limit")
    return _component_grid(q,h,v,m,n,F)
end
