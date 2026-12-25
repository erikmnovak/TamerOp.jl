# Numerical vertices for explicit orders, products and implicit images.
# Lexicographic numbering for Julia's integer vertex interface. Only the
# requested column needs to be decoded. Direct document queries use pairs.
function _column_labels(I::_JoinIndex,k)
    lo=searchsortedfirst(I.y.coords,I.x.minima[k])
    return (I.y.coords[j] for j in lo:length(I.y.coords) if I.y.minima[j]<=I.x.coords[k])
end
function _column_labels(I::_MatchedGrid,k)
    return (j for j in 1:I.n if !_marked_step(I.v,j-1,k) &&
        _first_crossing(I.h,k-1,j,last(_step_slab(I.v,j,k,I.n)))==0)
end
_column_coordinate(I::_JoinIndex,k)=I.x.coords[k]
_column_coordinate(::_MatchedGrid,k)=k
function _vertex_label(d,i)
    1<=i<=_target_size(d) || _encoding_error("vertex $i out of bounds")
    I=d.index
    I===nothing && return i
    I isa _ComponentGrid && return I.labels[i]
    k=searchsortedfirst(I.ends,i)
    r=i-(k==1 ? 0 : I.ends[k-1])
    for (j,y) in enumerate(_column_labels(I,k))
        j==r && return (_column_coordinate(I,k),y)
    end
    _encoding_error("missing representative")
end
function _label_id(d,p)
    I=d.index
    I===nothing && return p
    I isa _ComponentGrid && return I.ids[p]
    k=I isa _JoinIndex ? searchsortedfirst(I.x.coords,p[1]) : p[1]
    for (i,y) in enumerate(_column_labels(I,k))
        y==p[2] && return (k==1 ? 0 : I.ends[k-1])+i
    end
    _encoding_error("unknown representative")
end

struct _IndexedPoset{D} <: AbstractPoset
    partition::D
    cache::FiniteFringe.PosetCache
    limit::Union{Int,Nothing}
end
nvertices(P::_IndexedPoset)=_target_size(P.partition)

# Independent reads need not share objects. The following data determine
# both the representatives in numerical order and their comparisons.
# Different descriptions may still define the same order.
_order_key(I::_MatchedGrid) = (:collapse, I.m, I.n, I.h.cuts, I.v.cuts)
_order_key(I::_JoinIndex) = (:joins, I.x.coords, I.x.minima, I.y.coords, I.y.minima)
_order_key(I::_ComponentGrid) = (:components, I.labels, I.ids, I.graph.succ)
_order_key(P::_FiniteGrades) = (:finite, P.sizes, P.succ)
_order_key(P::_IndexedPoset) = _order_key(something(P.partition.index, P.partition.order))

function FiniteFringe._result_posets_equal(P::_IndexedPoset, Q::_IndexedPoset)
    P.partition === Q.partition && return true
    nvertices(P) == nvertices(Q) || return false
    _order_key(P) == _order_key(Q) && return true
    return invoke(FiniteFringe._result_posets_equal, Tuple{AbstractPoset,AbstractPoset}, P, Q)
end
function FiniteFringe.leq(P::_IndexedPoset,i::Int,j::Int)
    _label_leq(P.partition,_vertex_label(P.partition,i),_vertex_label(P.partition,j))
end
function _check_expansion(n,limit)
    limit===nothing || n<=limit || _unsupported("expanding $n labels exceeds max_regions=$limit")
end

struct _OrderLimit <: FiniteFringe._OrderExpansionLimit
    max_regions::Int
end
FiniteFringe._check_order_expansion(limit::_OrderLimit,n) = _check_expansion(n,limit.max_regions)
FiniteFringe._check_order_expansion(P::_IndexedPoset) = _check_expansion(nvertices(P),P.limit)
FiniteFringe._updown_cache_skip_auto(P::_IndexedPoset) = P.limit !== nothing && nvertices(P) > P.limit

function _limited_product(P::ProductOfChainsPoset,limit)
    (limit === nothing || nvertices(P) <= limit) && return P
    return FiniteFringe._with_order_limit(P,_OrderLimit(limit))
end

# Strict reading proves the order laws before building the read-only index.
# Check the count used for numerical IDs without enumerating any column.
_index_size(I::_ComponentGrid) = length(I.labels)
_index_size(I::Union{_MatchedGrid,_JoinIndex}) = isempty(I.ends) ? 0 : last(I.ends)
function FiniteFringe.check_poset(P::_IndexedPoset;throw::Bool=false)
    d = P.partition
    issues = String[]
    d.validated || push!(issues,"the target order requires strict Fenc validation")
    n = d.order === nothing && d.index === nothing ? nothing : nvertices(P)
    if n === nothing || n < 0
        push!(issues,"missing or invalid target size")
    elseif d.index !== nothing && _index_size(d.index) != n
        push!(issues,"the representative index disagrees with the target size")
    end
    throw && !isempty(issues) && Base.throw(ArgumentError(join(issues," ")))
    return (;kind=:finite_poset,valid=isempty(issues),nvertices=n,issues)
end

function FiniteFringe.leq_matrix(P::_IndexedPoset)
    n=FiniteFringe._dense_order_size(P)
    labels=[_vertex_label(P.partition,i) for i in 1:n]
    order = falses(n,n)
    for j in 1:n, i in 1:n
        order[i,j] = _label_leq(P.partition,labels[i],labels[j])
    end
    return order
end

struct _PartitionMap{D,P} <: EncodingCore.AbstractPLikeEncodingMap
    partition::D
    limit::Union{Int,Nothing}
    target::P
end
EncodingCore.encoding_poset(pi::_PartitionMap) = pi.target
EncodingCore.dimension(pi::_PartitionMap) = _source_dimension(pi.partition)
_grade_vertex(d,x) = _label_id(d,_locate_label(d,_checked_grade(d,x)))
EncodingCore.locate(pi::_PartitionMap,x) = _grade_vertex(pi.partition,x)
EncodingCore.locate(pi::_PartitionMap,x::AbstractVector{<:Real}) = _grade_vertex(pi.partition,x)
EncodingCore.locate(pi::_PartitionMap,x::NTuple{N,<:Real}) where N = _grade_vertex(pi.partition,x)
EncodingCore.locate(pi::_PartitionMap,x::Tuple{Vararg{Real}}) = _grade_vertex(pi.partition,x)
function EncodingCore.check_encoding_map(pi::_PartitionMap;throw::Bool=false)
    return (;kind=:encoding_map,valid=pi.partition.validated,issues=String[],
        parameter_dim=_source_dimension(pi.partition),map_type=typeof(pi),vertices=_target_size(pi.partition))
end
function EncodingCore.check_query_point(pi::_PartitionMap,x;throw::Bool=false)
    issues=String[]
    try
        _checked_grade(pi.partition,x)
    catch e
        (throw || !(e isa Union{DimensionMismatch,ArgumentError})) && rethrow()
        push!(issues,sprint(showerror,e))
    end
    return (;kind=:encoding_query_point,valid=isempty(issues),issues,
            parameter_dim=_source_dimension(pi.partition),map_type=typeof(pi))
end

function _target_and_map(d::_Partition, max_regions)
    grid = _window_grid(d,max_regions)
    P = if grid !== nothing
        grid.P
    elseif d.order!==nothing && !isempty(d.order.sizes) && d.order.n>0
        _limited_product(_fringe_poset(d.order),max_regions)
    elseif d.order!==nothing && d.order.n<=1024 && (max_regions===nothing || d.order.n<=max_regions)
        _fringe_poset(d.order)
    else
        _IndexedPoset(d,FiniteFringe.PosetCache(),max_regions)
    end
    classifier = grid === nothing ? _PartitionMap(d,max_regions,P) : grid
    return P,classifier
end
