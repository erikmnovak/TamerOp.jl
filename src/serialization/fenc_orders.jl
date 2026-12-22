# Fenc target graphs, compact assignments and explicit diagrams.
_fenc_order(n) = _FiniteGrades(n,nothing,Int[],_FringeEdges(),_FringeEdges())
function _fenc_grid(widths)
    n = foldl(Base.checked_mul, widths; init=1)
    return _FiniteGrades(n,nothing,widths,_FringeEdges(),_FringeEdges())
end

function _fenc_declared(io, validation)
    line = _fenc_record(io)
    tokens = _fringe_words(line,"vertices")
    vertices = length(tokens)==1 && occursin(r"^[0-9]+$",only(tokens)) ?
        _fringe_nat(only(tokens)) : _fringe_list(line,"vertices")
    rel = _fenc_record(io)
    words = _fringe_words(rel,"relations")
    generated = words == ["generated"]
    records = String[generated ? "relations 0" : rel]
    if !generated && length(words)==1 && first(words)!="chain"
        for _ in 1:_fringe_nat(only(words))
            push!(records,_fenc_record(io))
        end
    end
    decl = _FringeOrder(vertices,records)
    return decl, _fringe_order(decl,validation), generated
end

function _fenc_declaration(vertices, P)
    name(i) = vertices isa Int ? string(i) : vertices[i]
    edges = String[]
    for a in sort!(collect(keys(P.succ))), b in sort!(unique(P.succ[a]))
        push!(edges,"$(name(a)) $(name(b))")
    end
    pushfirst!(edges,"relations $(length(edges))")
    return _FringeOrder(vertices,edges)
end

function _fenc_edges(f,P)
    P.n == 0 && return
    if isempty(P.sizes)
        for (a,bs) in P.succ, b in bs
            f(a,b)
        end
    else
        stride = 1
        for width in Iterators.reverse(P.sizes)
            for base in 1:stride*width:P.n, a in base:base+stride*(width-1)-1
                f(a,a+stride)
            end
            stride *= width
        end
    end
end

function _fenc_project!(P, a, b, generated)
    a==b && return
    if generated
        _fringe_edge!(P,a,b)
    else
        _fringe_leq(P,a,b) || _fenc_error("classifier reverses or loses a comparison")
    end
end

# Intersect the runs with a copy shifted back by one stride. Two constant
# runs contribute one pair. If either label varies, visit each such step.
# The final slab in each block has no successor along this coordinate.
function _fenc_project_runs!(T,Q,labels,generated)
    stride = 1
    for width in Iterators.reverse(Q.sizes)
        width == 1 && continue
        block = stride*width
        i = left = right = 1
        while i <= Q.n-stride
            offset = (i-1) % block
            if offset >= block-stride
                i += block-offset
                continue
            end
            while labels.ends[left] < i
                left += 1
            end
            while labels.ends[right] < i+stride
                right += 1
            end
            a = _fenc_run_value(labels,left,i)
            b = _fenc_run_value(labels,right,i+stride)
            _fenc_project!(T,a,b,generated)
            if labels.ranges[left] || labels.ranges[right]
                i += 1
            else
                i = min(labels.ends[left],labels.ends[right]-stride)+1
            end
        end
        stride = block
    end
end

function _fenc_assignments!(io,Q,P,generated,lists,strict)
    while true
        line = _fenc_record(io)
        stage = first(split(line)) == "through"
        if stage
            n = _fringe_nat(_fenc_tokens(line,2)[2])
            n > 0 || _fenc_error("through requires a positive count")
            T = _fenc_order(n)
            line = _fenc_record(io)
        else
            T = P
        end
        labels = _fenc_assignment(line,"labels",Q.n,T)
        push!(lists,labels)
        if strict
            project(a,b) = _fenc_project!(T, labels[a],labels[b],stage || generated)
            # Within a repetition all projected steps are loops. A range
            # in one chain is already monotone in a second numbered chain.
            if length(Q.sizes)==1 && length(T.sizes)==1
                for k in 1:length(labels.ends)-1
                    project(labels.ends[k],labels.ends[k]+1)
                end
            elseif !isempty(Q.sizes)
                _fenc_project_runs!(T,Q,labels,stage || generated)
            elseif length(labels.ends) != 1 || any(labels.ranges)
                _fenc_edges(project,Q)
            end
            stage && _fringe_acyclic(T)
        end
        stage || return
        Q = T
    end
end

# Give an irrational endpoint its own variable. Its minimal polynomial and
# an isolating interval determine the selected root even at a closed face.
_fenc_smt_number(n) = n < 0 ? "(- $(-n).0)" : "$n.0"
_fenc_smt_bound(io, name, x::QQ) =
    "(/ $(_fenc_smt_number(numerator(x))) $(denominator(x)).0)"

function _fenc_smt_bound(io, name, x::AlgebraicReal)
    Nemo.is_rational(x.value) && return _fenc_smt_bound(io, name, QQ(x))
    p, roots, i = _coordinate_root_data(x)
    print(io, "(declare-const $name Real)(assert (= 0.0 (+")
    for k in 0:Nemo.degree(p)
        c = Nemo.coeff(p, k)
        iszero(c) || print(io, " (* $(_fenc_smt_number(c)) (^ $name $k))")
    end
    print(io, ")))")
    lo,hi = _fenc_isolate(x,roots,i)
    l, h = _fenc_smt_bound(io, name, lo), _fenc_smt_bound(io, name, hi)
    print(io, "(assert (< $l $name))(assert (< $name $h))")
    return name
end

function _fenc_isolate(x,roots,i)
    scale = big(2)
    while true
        k = floor(BigInt, x * scale)
        lo, hi = k // scale, (k+1) // scale
        if (i == 1 || AlgebraicReal(roots[i-1]) <= lo) &&
           (i == length(roots) || AlgebraicReal(roots[i+1]) >= hi)
            return lo,hi
        end
        scale *= scale
    end
end

function _fenc_interval_constraints(source)
    io = IOBuffer()
    for (i, a) in enumerate(source)
        for (side, bound, op) in (("l", a.lower, a.left_closed ? ">=" : ">"),
                                  ("u", a.upper, a.right_closed ? "<=" : "<"))
            bound === nothing && continue
            value = _fenc_smt_bound(io, "$side$i", bound)
            print(io, "(assert ($op x$i $value))(assert ($op y$i $value))")
        end
    end
    return String(take!(io))
end

function _fenc_cases!(io,P,generated,params,source,cases,strict)
    vars = _fringe_parameters(params)
    for i in 1:_fenc_count(io,"cases")
        m = match(r"^case[ \t]+([^ \t=]+)[ \t]*=[ \t]*(.+)$",_fenc_record(io))
        isnothing(m) && _fenc_error("invalid case record")
        push!(cases,_FencCase(_fringe_vertex(P,m[1]),m[2],_fringe_formula(m[2],"case $i",vars,false)))
    end
    strict || return
    isempty(cases) && _fenc_error("no case covers the source")
    _fringe_solver() do ctx
        _fringe_assert(ctx,_fringe_declarations(length(params),[c.predicate for c in cases]))
        _fringe_assert(ctx, _fenc_interval_constraints(source))
        _fringe_sat(ctx,"(and "*join(("(not xr$i)" for i in eachindex(cases))," ")*")") &&
            _fenc_error("the cases leave a gap")
        for i in eachindex(cases), j in 1:i-1
            _fringe_sat(ctx,"(and xr$i xr$j)") && _fenc_error("cases $i and $j overlap")
        end
        for (i, axis) in enumerate(source)
            op = axis.direction == 1 ? "<=" : ">="
            _fringe_assert(ctx, "(assert ($op x$i y$i))")
        end
        for (i,x) in enumerate(cases), (j,y) in enumerate(cases)
            a, b = x.label, y.label
            a==b && continue
            !generated && _fringe_leq(P,a,b) && continue
            _fringe_sat(ctx,"(and xr$i yr$j)") && _fenc_project!(P,a,b,generated)
        end
    end
end

# Use topological order for the reduction and for checking path products.
function _fenc_topo(n,adj)
    incoming = zeros(Int,n)
    for bs in adj, b in bs
        incoming[b]+=1
    end
    topo = findall(iszero,incoming)
    for a in topo, b in adj[a]
        incoming[b]-=1
        incoming[b]==0 && push!(topo,b)
    end
    length(topo)==n || _fenc_error("cycle through distinct labels")
    return topo
end

function _fenc_covers(P)
    adj = [Int[] for _ in 1:P.n]
    _fenc_edges(P) do a,b
        push!(adj[a],b)
    end
    topo = _fenc_topo(P.n,adj)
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
function _fenc_identity(F,n)
    return _FringeMatrix((n,n),:identity,[one(coeff_type(F))])
end
# Keep compact matrices compact on a path. In particular a chain of
# identities can have a much larger dimension than its record count.
function _fenc_product(A,B)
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

function _fenc_same_map(A,B)
    isempty(A) && return size(A) == size(B)
    if A isa _FringeMatrix && B isa _FringeMatrix && A.form === B.form
        return size(A)==size(B) && A.values==B.values
    end
    # Never compare every zero of a structured identity with a sparse
    # matrix when verifying a presentation in a different representation.
    if A isa _FringeMatrix && A.form === :identity
        return size(A)==size(B) && _identity_arrow(B)
    elseif B isa _FringeMatrix && B.form === :identity
        return size(A)==size(B) && _identity_arrow(A)
    end
    return A == B
end

# Paths in a product of chains differ only by exchanging adjacent steps on
# distinct axes. Check each elementary square instead of traversing all
# descendants of each cell. An index step is the stride along that axis.
function _fenc_grid_paths(adj, maps)
    for (a, neighbors) in enumerate(adj)
        for j in eachindex(neighbors), i in 1:j-1
            b, c = neighbors[i], neighbors[j]
            d = b + (c - a)
            left = _fenc_product(maps[(b,d)], maps[(a,b)])
            right = _fenc_product(maps[(c,d)], maps[(a,c)])
            _fenc_same_map(left, right) || _fenc_error("unequal paths between $a and $d")
        end
    end
end

function _fenc_paths(F,adj,topo,maps)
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
                C = a==s ? M : _fenc_product(M,products[a])
                if haskey(products,b)
                    _fenc_same_map(products[b],C) || _fenc_error("unequal paths between $s and $b")
                else
                    products[b]=C
                end
            end
        end
    end
end

function _fenc_matrices(io,F,P,strict)
    dims = _fenc_assignment(_fenc_record(io),"dimensions",P.n,nothing)
    maps = Dict{_Cell,AbstractMatrix{coeff_type(F)}}()
    for _ in 1:_fenc_count(io,"maps")
        tag,u,v = _fenc_tokens(_fenc_record(io),3)
        tag=="map" || _fenc_error("expected map")
        a,b = _fringe_vertex(P,u), _fringe_vertex(P,v)
        haskey(maps,(a,b)) && _fenc_error("repeated map")
        dims[a]>0 && dims[b]>0 || _fenc_error("omit maps incident to a zero space")
        words = _fringe_words(_fenc_record(io),"matrix")
        maps[(a,b)] = _fringe_matrix_body(io,F,dims[b],dims[a],words)
    end
    adj = Vector{Int}[]
    if strict && !all(iszero,dims.first)
        P.n <= 5_000_000 || _fenc_limit("too many explicit vertices to validate cover maps")
        adj, topo = _fenc_covers(P)
        n = 0
        for a in eachindex(adj), b in adj[a]
            n += 1
            if dims[a]==0 || dims[b]==0
                maps[(a,b)] = zeros(coeff_type(F),dims[b],dims[a])
            else
                haskey(maps,(a,b)) || _fenc_error("missing cover matrix $a to $b")
            end
        end
        length(maps)==n || _fenc_error("map is not on a cover")
        isempty(P.sizes) ? _fenc_paths(F,adj,topo,maps) : _fenc_grid_paths(adj,maps)
    end
    return (; dims,maps,adj)
end

_fenc_field(F) = F isa QQField ? "field Q" : "field Fp $(F.p)"
function _fenc_write_order(io,o)
    vertices = o.vertices isa Int ? o.vertices : isempty(o.vertices) ? "()" : join(o.vertices,' ')
    println(io,"vertices ",vertices)
    for rel in o.relations
        println(io,rel)
    end
end
function _fenc_fringe(io,F,decl,validation)
    body = IOBuffer()
    println(body,"fringe finite\n",_fenc_field(F))
    _fenc_write_order(body,decl)
    write(body,read(io))
    seekstart(body)
    doc = read_fringe(body; validation)
    return (; doc, spec=_fringe_prepare(doc,validation))
end
