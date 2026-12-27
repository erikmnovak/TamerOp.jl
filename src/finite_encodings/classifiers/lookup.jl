# Location, order and indexing of grades and compact labels.
# Source grades, file labels and numerical vertex IDs have separate domains.
function _require_validated(d)
    d.validated || _unsupported("read with validation=:strict before evaluating the diagram")
    return d
end
function _checked_grade(d,x)
    d.domain === :finite && return _fringe_grade(d.source,x)
    point = _fringe_coordinates(length(d.parameters), x, d.domain === :lattice)
    for (i, axis) in enumerate(d.source)
        _in_axis(axis, point[i]) || _encoding_error("coordinate $(d.parameters[i]) is outside the source")
    end
    return point
end
function _cell_number(sizes,cell)
    n=0
    for (w,i) in zip(sizes,cell)
        n=n*w+(i-1)
    end
    return n+1
end
function _locate_label(d,x)
    if d.domain === :finite
        v=x
    elseif d.classifier === :regions
        for c in d.cases
            _fringe_eval(c.predicate,x) && return c.label
        end
        _encoding_error("no case contains this point")
    elseif d.target === :image
        p=(_cell_index(d,1,x[1]),_cell_index(d,2,x[2]))
        return _cell_representative(d.index,p)
    else
        v=0
        for (i,axis) in enumerate(d.axes)
            v=v*axis.size+(_cell_index(d,i,x[i])-1)
        end
        v+=1
    end
    for list in d.assignments
        v=list[v]
    end
    return v
end
function _checked_label(d,a)
    if d.target!==:image
        return _fringe_grade(d.order,a)
    end
    (a isa Tuple || a isa AbstractVector) && length(a)==2 &&
        all(i->a[i] isa Integer && !(a[i] isa Bool) && 1<=a[i]<=d.axes[i].size,1:2) ||
        _encoding_error("expected a pair of cell indices")
    p=(Int(a[1]),Int(a[2]))
    _cell_representative(d.index,p)==p || _encoding_error("$p is not a representative")
    return p
end

function _source_label(d,x)
    v=_encoding_call(() -> _locate_label(_require_validated(d),_checked_grade(d,x)))
    return isempty(d.names) ? v : d.names[v]
end

"""Return the file label of a source grade, including named vertices and planar pairs."""
EncodingCore.locate(d::_Presentation,x) = _source_label(d,x)
EncodingCore.locate(d::_Presentation,x::AbstractVector{<:Real}) = _source_label(d,x)
EncodingCore.locate(d::_Presentation,x::NTuple{N,<:Real}) where N = _source_label(d,x)
EncodingCore.locate(d::_Presentation,x::Tuple{Vararg{Real}}) = _source_label(d,x)

function _label_leq(d,a,b)
    I=d.index
    I===nothing && return _fringe_leq(d.order,a,b)
    I isa _JoinIndex && return _cell_leq(a,b)
    I isa _ComponentGrid && return _fringe_leq(I.graph,I.ids[a],I.ids[b])
    return _collapse_route(I,a,b,false)
end

function _label_cell(d,a::Int)
    i,j=divrem(a-1,d.axes[2].size)
    return (i+1,j+1)
end
_label_cell(d,a::_Cell)=a

function _grade_precedes(d,u,v)
    d.domain === :finite && return _fringe_leq(d.source,u,v)
    return all(i -> _axis_precedes(d.source[i].direction,u[i],v[i]),eachindex(d.source))
end
function _ordered_grades(d,x,y)
    _require_validated(d)
    u,v=_checked_grade(d,x),_checked_grade(d,y)
    _grade_precedes(d,u,v) || _encoding_error("expected ordered source grades")
    return u,v
end
function _label_pair(d,x,y)
    u,v = _ordered_grades(d,x,y)
    return _locate_label(d,u),_locate_label(d,v)
end
function _cut_index(a, x)
    if !iszero(a.step)
        q = (x - first(a.values)) / a.step
        return 1 + Int(clamp(floor(BigInt, q)+1, 0, a.size-1))
    end
    # A strict test follows the inclusive test at the same threshold.
    lo, hi = 1, a.size
    while lo < hi
        k = lo + ((hi-lo) >> 1)
        passes = a.strict[k] ? x > a.values[k] : x >= a.values[k]
        passes ? (lo=k+1) : (hi=k)
    end
    return lo
end

_cell_index(d, i, x) = _cut_index(d.axes[i], _orient(d.source[i].direction, x))

# A monotone map that agrees at opposite corners is constant on the box.
# Bisect the first varying coordinate so each emitted box is one contiguous
# run in file order. The stack is bounded by the bit length of the cell count.
function _visit_label_runs(emit, label, lo, hi)
    a = label(lo)
    if lo == hi || a == label(hi)
        emit(a,prod(hi .- lo .+ 1))
        return
    end
    k = findfirst(i -> lo[i] != hi[i],eachindex(lo))
    mid = lo[k] + ((hi[k]-lo[k]) >> 1)
    _visit_label_runs(emit,label,lo,Base.setindex(hi,mid,k))
    _visit_label_runs(emit,label,Base.setindex(lo,mid+1,k),hi)
end
