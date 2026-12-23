# Source grades, file labels and numerical vertex IDs have separate domains.
function _fenc_ready(d)
    d.validated || _fenc_limit("read with validation=:strict before evaluating the diagram")
    return d
end
function _fenc_point(d,x)
    d.domain === :finite && return _fringe_grade(d.source,x)
    point = _fringe_coordinates(length(d.parameters), x, d.domain === :lattice)
    for (i, axis) in enumerate(d.source)
        _in_axis(axis, point[i]) || _fenc_error("coordinate $(d.parameters[i]) is outside the source")
    end
    return point
end
function _fenc_number(sizes,cell)
    n=0
    for (w,i) in zip(sizes,cell)
        n=n*w+(i-1)
    end
    return n+1
end
function _fenc_locate(d,x)
    if d.domain === :finite
        v=x
    elseif d.classifier === :regions
        for c in d.cases
            _fringe_eval(c.predicate,x) && return c.label
        end
        _fenc_error("no case contains this point")
    elseif d.target === :image
        p=(_fenc_index(d,1,x[1]),_fenc_index(d,2,x[2]))
        return _fenc_rep(d.index,p)
    else
        v=0
        for (i,axis) in enumerate(d.axes)
            v=v*axis.size+(_fenc_index(d,i,x[i])-1)
        end
        v+=1
    end
    for list in d.assignments
        v=list[v]
    end
    return v
end
function _fenc_label(d,a)
    if d.target!==:image
        return _fringe_grade(d.order,a)
    end
    (a isa Tuple || a isa AbstractVector) && length(a)==2 &&
        all(i->a[i] isa Integer && !(a[i] isa Bool) && 1<=a[i]<=d.axes[i].size,1:2) ||
        _fenc_error("expected a pair of cell indices")
    p=(Int(a[1]),Int(a[2]))
    _fenc_rep(d.index,p)==p || _fenc_error("$p is not a representative")
    return p
end

function _fenc_file_label(d,x)
    v=_fenc_call(() -> _fenc_locate(_fenc_ready(d),_fenc_point(d,x)))
    return isempty(d.names) ? v : d.names[v]
end

"""Return the file label of a source grade, including named vertices and planar pairs."""
EncodingCore.locate(d::FencDocument,x) = _fenc_file_label(d,x)
EncodingCore.locate(d::FencDocument,x::AbstractVector{<:Real}) = _fenc_file_label(d,x)
EncodingCore.locate(d::FencDocument,x::NTuple{N,<:Real}) where N = _fenc_file_label(d,x)
EncodingCore.locate(d::FencDocument,x::Tuple{Vararg{Real}}) = _fenc_file_label(d,x)

function _fenc_leq(d,a,b)
    I=d.index
    I===nothing && return _fringe_leq(d.order,a,b)
    I isa _JoinIndex && return _fenc_below(a,b)
    I isa _ComponentGrid && return _fringe_leq(I.graph,I.ids[a],I.ids[b])
    return _fenc_route(I,a,b,false)
end

function _fenc_cell(d,a::Int)
    i,j=divrem(a-1,d.axes[2].size)
    return (i+1,j+1)
end
_fenc_cell(d,a::_Cell)=a

function _fenc_fringe_rank(data,a,b)
    spec = data.spec
    source = _fringe_bits(spec,a)
    target = a == b ? source : _fringe_bits(spec,b)
    return _fringe_selected_rank(data.doc,source[spec.cols],target[spec.rows])
end

# Use the first independent columns in file order. In reduced echelon
# form the pivot columns are unit vectors, so the nonzero rows express
# every active column in this basis. The indices in free are global.
function _fenc_fringe_basis(F,data,a)
    spec,A = data.spec,data.doc.matrix
    flags = _fringe_bits(spec,a)
    active = flags[spec.cols]
    rows = flags[spec.rows]
    if A isa _FringeMatrix
        if A.form === :constant
            nonzero = !iszero(only(A.values)) && any(rows) && any(active)
            free = nonzero ? Int[findfirst(active)] : Int[]
            # Every active column has the same image.
            return (;active,free,projection=ones(coeff_type(F),length(free),count(active)))
        end
        free = Int[i for i in 1:min(size(A)...) if active[i] && rows[i] && !iszero(A[i,i])]
        return (;active,free,projection=nothing)
    end
    cols = findall(active)
    if !any(rows) || isempty(cols)
        return (;active,free=Int[],projection=zeros(coeff_type(F),0,length(cols)))
    end
    R,pivots = FieldLinAlg.rref(F,Matrix(A[findall(rows),cols]))
    free = cols[collect(Int,pivots)]
    return (;active,free,projection=view(R,1:length(free),:))
end

# Projection sends a basis column to that same column in the destination
# presentation. Its coordinates are already available from row reduction.
function _fenc_fringe_map(F,data,a,b)
    A = data.doc.matrix
    if A isa _FringeMatrix && A.form === :constant
        n = _fenc_fringe_rank(data,a,a)
        m = _fenc_fringe_rank(data,b,b)
        return _FringeMatrix((m,n),:constant,[one(coeff_type(F))])
    end
    src = _fenc_fringe_basis(F,data,a)
    dst = _fenc_fringe_basis(F,data,b)
    dst.projection === nothing && return _interval_arrow(coeff_type(F),src.free,dst.free)
    cols = findall(dst.active)
    return dst.projection[:,searchsortedfirst.(Ref(cols),src.free)]
end
function _fenc_dim(d,a)
    d.diagram===:constant && return d.data
    d.diagram===:matrices && return d.data.dims[a]
    d.diagram===:fringe && return _fenc_fringe_rank(d.data,a,a)
    cell = _fenc_cell(d,a)
    return _fenc_grid_rank(d.data,cell,cell)
end
"""Dimension at a Fenc target label in the notation of the file."""
Modules.dim_at(d::FencDocument,a) = _fenc_call(() -> _fenc_dim(_fenc_ready(d),_fenc_label(d,a)))

function _fenc_path_product(adj,maps,a,b)
    haskey(maps,(a,b)) && return maps[(a,b)]
    parent=Dict(a=>a)
    todo=[a]
    for i in todo
        for j in adj[i]
            haskey(parent,j) && continue
            parent[j]=i
            if j==b
                C=maps[(i,j)]
                while i!=a
                    C=_fenc_product(C,maps[(parent[i],i)])
                    i=parent[i]
                end
                return C
            end
            push!(todo,j)
        end
    end
    _fenc_error("no directed path between labels")
end
function _fenc_route_map(d,route)
    length(route) == 1 && return _fenc_identity(d.field,_fenc_grid_rank(d.data,first(route),first(route)))
    C = nothing
    for k in 2:length(route)
        p,q = route[k-1],route[k]
        M = _fenc_below(p,q) ? _fenc_grid_map(d.data,p,q) :
            _fenc_inverse(d.field,_fenc_grid_map(d.data,q,p))
        C = C === nothing ? M : M*C
    end
    return C
end

function _fenc_arrow(d,a,b)
    F=d.field
    a==b && return _fenc_identity(F,_fenc_dim(d,a))
    if d.diagram===:quotient && d.index isa _MatchedGrid
        return _fenc_route_map(d,_fenc_route(d.index,a,b,true))
    end
    _fenc_leq(d,a,b) || _fenc_error("expected ordered target labels")
    if d.diagram===:quotient
        I=d.index
        if I isa _ComponentGrid
            return _fenc_path_product(I.graph.succ,I.maps,I.ids[a],I.ids[b])
        end
        return _fenc_grid_map(d.data,_fenc_cell(d,a),_fenc_cell(d,b))
    elseif d.diagram===:constant
        return _fenc_identity(F,d.data)
    elseif d.diagram===:matrices
        m,n=d.data.dims[b],d.data.dims[a]
        min(m,n)==0 && return zeros(coeff_type(F),m,n)
        return _fenc_path_product(d.data.adj,d.data.maps,a,b)
    end
    return _fenc_fringe_map(F,d.data,a,b)
end

"""Map on target labels `source` and `target`, or on two ordered source grades `x, y`."""
function Modules.structure_map(d::FencDocument;source,target)
    return _fenc_call(() -> _fenc_arrow(_fenc_ready(d),_fenc_label(d,source),_fenc_label(d,target)))
end
function _fenc_precedes(d,u,v)
    d.domain === :finite && return _fringe_leq(d.source,u,v)
    return all(i -> _axis_precedes(d.source[i].direction,u[i],v[i]),eachindex(d.source))
end
function _fenc_ordered_grades(d,x,y)
    _fenc_ready(d)
    u,v=_fenc_point(d,x),_fenc_point(d,y)
    _fenc_precedes(d,u,v) || _fenc_error("expected ordered source grades")
    return u,v
end
function _fenc_pair(d,x,y)
    u,v = _fenc_ordered_grades(d,x,y)
    return _fenc_locate(d,u),_fenc_locate(d,v)
end
function _fenc_source_rank(d,x,y)
    u,v = _fenc_ordered_grades(d,x,y)
    if d.diagram === :quotient
        # Transport within either fiber is invertible and preserves rank.
        cell(p) = ntuple(i -> _fenc_index(d,i,p[i]),2)
        return _fenc_grid_rank(d.data,cell(u),cell(v))
    end
    return _fenc_target_rank(d,_fenc_locate(d,u),_fenc_locate(d,v))
end
function _fenc_target_rank(d,a,b)
    a == b && return _fenc_dim(d,a)
    if d.diagram === :fringe
        _fenc_leq(d,a,b) || _fenc_error("expected ordered target labels")
        return _fenc_fringe_rank(d.data,a,b)
    end
    if d.diagram === :quotient
        u,v = _fenc_cell(d,a),_fenc_cell(d,b)
        _fenc_below(u,v) && return _fenc_grid_rank(d.data,u,v)
    end
    return _fenc_rank(d.field,_fenc_arrow(d,a,b))
end
Modules.structure_map(d::FencDocument,x,y) = _fenc_call(() -> _fenc_arrow(d,_fenc_pair(d,x,y)...))

function _fenc_rank(F,M)
    M isa _FringeMatrix && return M.form===:constant ? Int(!iszero(only(M.values)) && all(>(0),size(M))) :
        M.form===:identity ? size(M,1) : count(!iszero,M.values)
    return isempty(M) ? 0 : FieldLinAlg.rank(F,M)
end

# Lexicographic numbering for Julia's integer vertex interface. Only the
# requested column needs to be decoded. Direct document queries use pairs.
function _fenc_column(I::_JoinIndex,k)
    lo=searchsortedfirst(I.y.coords,I.x.minima[k])
    return (I.y.coords[j] for j in lo:length(I.y.coords) if I.y.minima[j]<=I.x.coords[k])
end
function _fenc_column(I::_MatchedGrid,k)
    return (j for j in 1:I.n if !_fenc_marked(I.v,j-1,k) &&
        _fenc_cross(I.h,k-1,j,last(_fenc_slab(I.v,j,k,I.n)))==0)
end
_fenc_col(I::_JoinIndex,k)=I.x.coords[k]
_fenc_col(::_MatchedGrid,k)=k
function _fenc_vertex(d,i)
    1<=i<=_fenc_size(d) || _fenc_error("vertex $i out of bounds")
    I=d.index
    I===nothing && return i
    I isa _ComponentGrid && return I.labels[i]
    k=searchsortedfirst(I.ends,i)
    r=i-(k==1 ? 0 : I.ends[k-1])
    for (j,y) in enumerate(_fenc_column(I,k))
        j==r && return (_fenc_col(I,k),y)
    end
    _fenc_error("missing representative")
end
function _fenc_id(d,p)
    I=d.index
    I===nothing && return p
    I isa _ComponentGrid && return I.ids[p]
    k=I isa _JoinIndex ? searchsortedfirst(I.x.coords,p[1]) : p[1]
    for (i,y) in enumerate(_fenc_column(I,k))
        y==p[2] && return (k==1 ? 0 : I.ends[k-1])+i
    end
    _fenc_error("unknown representative")
end

struct _FencPoset{D} <: AbstractPoset
    doc::D
    cache::FiniteFringe.PosetCache
    limit::Union{Int,Nothing}
end
nvertices(P::_FencPoset)=_fenc_size(P.doc)

# Independent reads need not share objects. The following data determine
# both the representatives in numerical order and their comparisons.
# Different descriptions may still define the same order.
_fenc_order_key(I::_MatchedGrid) = (:collapse, I.m, I.n, I.h.cuts, I.v.cuts)
_fenc_order_key(I::_JoinIndex) = (:joins, I.x.coords, I.x.minima, I.y.coords, I.y.minima)
_fenc_order_key(I::_ComponentGrid) = (:components, I.labels, I.ids, I.graph.succ)
_fenc_order_key(P::_FiniteGrades) = (:finite, P.sizes, P.succ)
_fenc_order_key(P::_FencPoset) = _fenc_order_key(something(P.doc.index, P.doc.order))

function FiniteFringe._result_posets_equal(P::_FencPoset, Q::_FencPoset)
    P.doc === Q.doc && return true
    nvertices(P) == nvertices(Q) || return false
    _fenc_order_key(P) == _fenc_order_key(Q) && return true
    return invoke(FiniteFringe._result_posets_equal, Tuple{AbstractPoset,AbstractPoset}, P, Q)
end
function FiniteFringe.leq(P::_FencPoset,i::Int,j::Int)
    _fenc_leq(P.doc,_fenc_vertex(P.doc,i),_fenc_vertex(P.doc,j))
end
function _fenc_guard(n,limit)
    limit===nothing || n<=limit || _fenc_limit("expanding $n labels exceeds max_regions=$limit")
end

struct _FencOrderLimit <: FiniteFringe._OrderExpansionLimit
    max_regions::Int
end
FiniteFringe._check_order_expansion(limit::_FencOrderLimit,n) = _fenc_guard(n,limit.max_regions)
FiniteFringe._check_order_expansion(P::_FencPoset) = _fenc_guard(nvertices(P),P.limit)
FiniteFringe._updown_cache_skip_auto(P::_FencPoset) = P.limit !== nothing && nvertices(P) > P.limit

function _fenc_product(P::ProductOfChainsPoset,limit)
    (limit === nothing || nvertices(P) <= limit) && return P
    return FiniteFringe._with_order_limit(P,_FencOrderLimit(limit))
end

# Strict reading proves the order laws before building the read-only index.
# Check the count used for numerical IDs without enumerating any column.
_fenc_index_size(I::_ComponentGrid) = length(I.labels)
_fenc_index_size(I::Union{_MatchedGrid,_JoinIndex}) = isempty(I.ends) ? 0 : last(I.ends)
function FiniteFringe.check_poset(P::_FencPoset;throw::Bool=false)
    d = P.doc
    issues = String[]
    d.validated || push!(issues,"the target order requires strict Fenc validation")
    n = d.order === nothing && d.index === nothing ? nothing : nvertices(P)
    if n === nothing || n < 0
        push!(issues,"missing or invalid target size")
    elseif d.index !== nothing && _fenc_index_size(d.index) != n
        push!(issues,"the representative index disagrees with the target size")
    end
    throw && !isempty(issues) && Base.throw(ArgumentError(join(issues," ")))
    return (;kind=:finite_poset,valid=isempty(issues),nvertices=n,issues)
end

function FiniteFringe.leq_matrix(P::_FencPoset)
    n=FiniteFringe._dense_order_size(P)
    labels=[_fenc_vertex(P.doc,i) for i in 1:n]
    order = falses(n,n)
    for j in 1:n, i in 1:n
        order[i,j] = _fenc_leq(P.doc,labels[i],labels[j])
    end
    return order
end

struct _FencMap{D,P} <: EncodingCore.AbstractPLikeEncodingMap
    doc::D
    limit::Union{Int,Nothing}
    target::P
end
EncodingCore.encoding_poset(pi::_FencMap) = pi.target
EncodingCore.dimension(pi::_FencMap) = _fenc_dimension(pi.doc)
_fenc_vertex_id(d,x) = _fenc_id(d,_fenc_locate(d,_fenc_point(d,x)))
EncodingCore.locate(pi::_FencMap,x) = _fenc_vertex_id(pi.doc,x)
EncodingCore.locate(pi::_FencMap,x::AbstractVector{<:Real}) = _fenc_vertex_id(pi.doc,x)
EncodingCore.locate(pi::_FencMap,x::NTuple{N,<:Real}) where N = _fenc_vertex_id(pi.doc,x)
EncodingCore.locate(pi::_FencMap,x::Tuple{Vararg{Real}}) = _fenc_vertex_id(pi.doc,x)
function EncodingCore.check_encoding_map(pi::_FencMap;throw::Bool=false)
    return (;kind=:encoding_map,valid=pi.doc.validated,issues=String[],
        parameter_dim=_fenc_dimension(pi.doc),map_type=typeof(pi),vertices=_fenc_size(pi.doc))
end
function EncodingCore.check_query_point(pi::_FencMap,x;throw::Bool=false)
    issues=String[]
    try
        _fenc_point(pi.doc,x)
    catch e
        (throw || !(e isa Union{DimensionMismatch,ArgumentError})) && rethrow()
        push!(issues,sprint(showerror,e))
    end
    return (;kind=:encoding_query_point,valid=isempty(issues),issues,
            parameter_dim=_fenc_dimension(pi.doc),map_type=typeof(pi))
end

mutable struct _FencModule{D,P,C} <: Modules._ImplicitDiagram
    doc::D
    classifier::C
    P::P
    limit::Union{Int,Nothing}
    cached::Union{Nothing,PModule}
    lock::ReentrantLock
end
field(M::_FencModule)=M.doc.field
_result_payload_poset(M::_FencModule)=M.P
_module_materialized(M::_FencModule)=M.cached!==nothing
Results._try_module_dims(M::_FencModule) = M.cached === nothing ? nothing : M.cached.dims
Results._coefficient_field(M::_FencModule)=M.doc.field

# A diagram can be reused with a different classifier. Only the original
# pairing can answer grade queries or be written directly from the file.
function _original_fenc(enc::EncodingResult)
    M, pi = enc.M, enc.pi
    M isa _FencModule && enc.P === M.P || return nothing
    pi isa CompiledEncoding && pi.pi === M.classifier || return nothing
    return M.doc
end

# A grade already determines a file label. For an implicit image, converting
# it to an integer and back could scan an entire column of representatives.
_fenc_grade_dimension(d,x) = _fenc_call(() -> _fenc_dim(d,_fenc_locate(d,_fenc_point(d,x))))

function Modules.dim_at(M::_FencModule, v::Integer)
    i = Modules._diagram_vertex(M.P,v)
    return _fenc_dim(M.doc,_fenc_vertex(M,i))
end

function _fenc_endpoints(M::_FencModule, source, target)
    a = _fenc_vertex(M,source)
    return a, source == target ? a : _fenc_vertex(M,target)
end

function Modules.structure_map(M::_FencModule; source::Integer, target::Integer)
    a = Modules._diagram_vertex(M.P,source)
    b = Modules._diagram_vertex(M.P,target)
    return _fenc_call(() -> _fenc_arrow(M.doc,_fenc_endpoints(M,a,b)...))
end

function Results.module_dims(M::_FencModule)
    _fenc_guard(nvertices(M.P),M.limit)
    M.cached === nothing || return M.cached.dims
    return [_fenc_dim(M.doc,_fenc_vertex(M,i)) for i in 1:nvertices(M.P)]
end
function Modules._restricted_diagram(M::_FencModule, P, vertices)
    P === M.P && _fenc_guard(nvertices(P),M.limit)
    d = M.doc
    labels = [_fenc_vertex(M,i) for i in vertices]
    dims = Int[_fenc_dim(d,i) for i in labels]
    K = coeff_type(d.field)
    maps = Dict{_Cell,Matrix{K}}()
    entries = Int128(0)
    for (i,j) in FiniteFringe.cover_edges(P)
        entries += widen(dims[i])*dims[j]
        M.limit === nothing || entries <= 20_000_000 ||
            _fenc_limit("dense cover maps exceed 20 million entries. Use individual queries or explicitly allow expansion with max_regions=nothing")
        maps[i,j] = Matrix(_fenc_arrow(d,labels[i],labels[j]))
    end
    return PModule{K}(P,dims,maps;field=d.field)
end

function materialize_module(M::_FencModule)
    lock(M.lock) do
        M.cached === nothing || return M.cached
        M.cached = Modules._restricted_diagram(M,M.P,1:nvertices(M.P))
        return M.cached
    end
end

function _fenc_target_and_map(d,max_regions)
    grid = _fenc_window_grid(d,max_regions)
    P = if grid !== nothing
        grid.P
    elseif d.order!==nothing && !isempty(d.order.sizes) && d.order.n>0
        _fenc_product(_fringe_poset(d.order),max_regions)
    elseif d.order!==nothing && d.order.n<=1024 && (max_regions===nothing || d.order.n<=max_regions)
        _fringe_poset(d.order)
    else
        _FencPoset(d,FiniteFringe.PosetCache(),max_regions)
    end
    classifier = grid === nothing ? _FencMap(d,max_regions,P) : grid
    return P,classifier
end

function _fenc_result(d;max_regions=10_000, compile=EncodingCore.compile_encoding)
    _fenc_ready(d)
    max_regions===nothing || (max_regions isa Int && max_regions>0) ||
        _fenc_error("max_regions must be a positive integer or nothing")
    P,classifier = _fenc_target_and_map(d,max_regions)
    pi=compile(P,classifier)
    M=_FencModule(d,classifier,P,max_regions,nothing,ReentrantLock())
    opts=EncodingOptions(;backend=:data,field=d.field,max_regions)
    return EncodingResult(P,M,pi; presentation=d,opts)
end
