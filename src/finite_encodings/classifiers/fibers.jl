# Source fibers of classifiers. An intersection keeps its two predicates.
# No operation here constructs the order on the joint image.

"""
    EncodingFiber

The set of source grades with a given label, constructed by `encoding_fiber`.
Use `x in f` for membership, `isempty(f)` for emptiness and
`encoding_representative(f)` to obtain one grade. Use `intersect(f,g)`
for two fibers on a common source.
"""
struct EncodingFiber{E,V}
    input::E
    vertex::V
    max_cells::Union{Nothing,Int}

    function EncodingFiber(e,v,max_cells)
        _check_cell_budget(max_cells)
        label = if e isa LazyJointEncoding
            v isa Tuple && length(v) == 2 || _encoding_error("expected a pair of vertices")
            (Modules._diagram_vertex(e.left.P,v[1]),Modules._diagram_vertex(e.right.P,v[2]))
        else
            e.pi === nothing && _encoding_error("missing source classifier")
            Modules._diagram_vertex(e.P,v)
        end
        return new{typeof(e),typeof(label)}(e,label,max_cells)
    end
end
Base.show(io::IO,f::EncodingFiber) = print(io,"EncodingFiber(",f.vertex,")")

"""
    encoding_fiber(enc, vertex; max_cells=250_000)
    encoding_fiber(doc, label; max_cells=250_000)
    encoding_fiber(view, (i,j); max_cells=view.max_cells)

Keep the exact preimage of a numerical vertex, file label or joint pair.
`describe` gives compact ranges in source order, polynomial cases or an
implicit predicate. A limit on the search for a witness never proves
emptiness. Use `is_realized` for a single decision.
"""
function encoding_fiber(e::Union{EncodingResult,_JointClassifier},v;max_cells=_DEFAULT_MAX_CELLS)
    return EncodingFiber(_refinement_input(e),v,max_cells)
end
encoding_fiber(v::LazyJointEncoding,pair;max_cells=v.max_cells) = EncodingFiber(v,pair,max_cells)
function encoding_fiber(d::_Presentation,label;max_cells=_DEFAULT_MAX_CELLS)
    e = _encoding_result(d)
    v = _label_id(d,_checked_label(d,label))
    grid = EncodingCore._grid_classifier(e.pi)
    grid === nothing || (v = _last_axis_order(grid.sizes)[v])
    return EncodingFiber(e,v,max_cells)
end

function Base.intersect(a::EncodingFiber,b::EncodingFiber)
    (a.input isa LazyJointEncoding || b.input isa LazyJointEncoding) &&
        _unsupported("expected two individual classifier fibers")
    limit = a.max_cells === nothing ? b.max_cells : b.max_cells === nothing ?
        a.max_cells : min(a.max_cells,b.max_cells)
    # Intersections concern the classifiers, even over different fields.
    classifier(e) = (;e.pi,e.P,e.presentation)
    v = _lazy_joint(classifier(a.input),classifier(b.input),limit)
    return EncodingFiber(v,(a.vertex,b.vertex),limit)
end

function Base.in(x,f::EncodingFiber)
    e = f.input
    pi = e isa LazyJointEncoding ? e : e.pi
    return EncodingCore._rank_label(pi,x,true) == f.vertex
end

# Invert postcompositions before descending through the compact file
# assignments. The ranges are positions in the original table or cut grid.
function _label_preimage(labels,ranges)
    out = UnitRange{Int}[]
    for (i,v) in enumerate(labels)
        j = searchsortedfirst(ranges,v:v;by=last)
        j <= length(ranges) && v in ranges[j] || continue
        if !isempty(out) && last(out[end]) == i-1
            out[end] = first(out[end]):i
        else
            push!(out,i:i)
        end
    end
    return out
end

function _base_fiber(pi,v)
    ranges = [v:v]
    while pi isa Union{CompiledEncoding,Encoding.PostcomposedEncodingMap}
        if pi isa CompiledEncoding
            pi = pi.pi
        else
            ranges = _label_preimage(pi.pi_of_q,ranges)
            pi = pi.pi0
        end
    end
    return pi,ranges
end

function _fiber_runs(pi,v)
    base,ranges = _base_fiber(pi,v)
    _finite_identity_order(base) === nothing || return ranges
    base isa Encoding.EncodingMap && return _label_preimage(base.pi_of_q,ranges)
    base isa _PartitionMap || return nothing
    d = base.partition
    (d.classifier === :regions || d.target === :image) && return nothing
    return _fiber_runs(d.assignments,ranges)
end

function _fiber_runs(assignments::Vector{_Assignment},ranges)
    for stage in Iterators.reverse(assignments)
        ranges = _assignment_preimage(stage,ranges)
        isempty(ranges) && break
    end
    return ranges
end

function _fiber_sides(f)
    v = f.input
    return (EncodingFiber(v.left,f.vertex[1],f.max_cells),
            EncodingFiber(v.right,f.vertex[2],f.max_cells))
end

function describe(f::EncodingFiber)
    h = (;kind=:encoding_fiber,vertex=f.vertex,max_cells=f.max_cells)
    if f.input isa LazyJointEncoding
        return (;h...,representation=:intersection,conditions=map(describe,_fiber_sides(f)))
    end
    runs = _fiber_runs(f.input.pi,f.vertex)
    if runs !== nothing
        pi = _refinement_base(f.input.pi)
        order = pi isa _PartitionMap && pi.partition.domain !== :finite ? :cells : :grades
        return (;h...,representation=:runs,order,ranges=runs)
    end
    d = _refinement_partition(f.input)
    if d.domain !== :finite && d.classifier === :regions
        cases = _joint_cases(f.input,d,d.parameters)
        return (;h...,representation=:regions,parameters=copy(d.parameters),
                formulas=[c.formula for c in cases if c.label==f.vertex])
    end
    return (;h...,representation=:predicate)
end

"""Return whether any grade has the specified label or pair of labels."""
is_realized(e,v;kw...) = !isempty(encoding_fiber(e,v;kw...))
Base.isempty(f::EncodingFiber) = encoding_representative(f) === nothing

# A singleton preimage in the cut table describes one whole source cell.
# Only its adjacent thresholds matter, even for a very long range record.
function _fiber_cell(f,d)
    d.classifier === :cuts || return nothing
    pi = f.input.pi
    pi isa CompiledEncoding && (pi = pi.pi)
    if pi isa GridEncodingMap
        x = _single_representative(pi,f.vertex)
        return ntuple(i -> _cell_index(d,i,x[i]),length(d.axes))
    end
    runs = _fiber_runs(pi,f.vertex)
    runs !== nothing && length(runs)==1 && length(only(runs))==1 || return nothing
    indices = CartesianIndices(reverse(Tuple(a.size for a in d.axes)))
    return reverse(Tuple(indices[only(only(runs))]))
end

function _polynomial_fiber_point(fibers,docs,limit)
    source = first(docs).source
    params = ["x$i" for i in eachindex(source)]
    exprs = _FringeExpr[]
    terms = String[]
    for (f,d) in zip(fibers,docs)
        cases = _region_cases(f.input,d,params,limit;cell=_fiber_cell(f,d))
        ids = String[]
        for c in cases
            c.label == f.vertex || continue
            push!(exprs,c.predicate)
            _refinement_limit(length(exprs),limit,"max_cells")
            push!(ids,"xr$(length(exprs))")
        end
        isempty(ids) && return nothing
        push!(terms,"(or "*join(ids," ")*")")
    end
    point = _polynomial_point(source,exprs,"(and "*join(terms," ")*")")
    point === nothing || all(f -> point in f,fibers) ||
        _unsupported("could not verify the exact point returned for a polynomial fiber")
    return point
end

# A pair of sorted lists of disjoint runs needs only a merge, including
# when a single run spans billions of grades.
function _first_common_position(a,b)
    i = j = 1
    while i <= length(a) && j <= length(b)
        lo,hi = max(first(a[i]),first(b[j])), min(last(a[i]),last(b[j]))
        lo <= hi && return lo
        last(a[i]) < last(b[j]) ? (i+=1) : (j+=1)
    end
    return nothing
end

function _finite_fiber_point(f,g,a,b,limit)
    if a.source.labels == b.source.labels
        i = _first_common_position(_fiber_runs(f.input.pi,f.vertex),_fiber_runs(g.input.pi,g.vertex))
        return i === nothing ? nothing : _finite_representative(a.source,i)
    end
    # Names agree but their positions differ. The shared order has
    # already been checked by the joint classifier.
    _refinement_limit(a.source.n,limit,"max_cells")
    for x in _finite_grades(a.source,1:a.source.n)
        x in f && x in g && return x
    end
    return nothing
end

function _cell_overlap(a,b,p,q)
    # Merge at most four boundary tests per axis, preserving the order
    # between an inclusive and a strict test at a common threshold.
    function boundaries(axis,j)
        ids = max(1,j-1):min(j,axis.size-1)
        values = _GradeValue[_cut_value(axis,k) for k in ids]
        strict = isempty(axis.strict) ? falses(length(ids)) : axis.strict[ids]
        return _CutAxis(values,strict,zero(QQ),length(ids)+1)
    end
    point = Real[]
    for i in eachindex(p)
        cuts = _common_axis(boundaries(a.axes[i],p[i]),boundaries(b.axes[i],q[i]),nothing)
        for k in 1:cuts.size
            x = _sample_axis(a.source[i],cuts,k)
            _cell_index(a,i,x)==p[i] && _cell_index(b,i,x)==q[i] || continue
            push!(point,x)
            break
        end
        length(point) == i || return nothing
    end
    return Tuple(point)
end

function _cut_fiber_point(f,g,a,b,limit)
    # Prefer a witness from either operand before building a subdivision.
    for (left,right) in ((f,g),(g,f))
        x = encoding_representative(left)
        x === nothing && return nothing
        x in right && return x
    end
    p,q = _fiber_cell(f,a),_fiber_cell(g,b)
    p !== nothing && q !== nothing && return _cell_overlap(a,b,p,q)
    same = all(_same_tests(x,y) for (x,y) in zip(a.axes,b.axes))
    if same
        # The candidate grade from a single cell already tested its whole fiber.
        (p !== nothing || q !== nothing) && return nothing
        u,v = _fiber_runs(f.input.pi,f.vertex),_fiber_runs(g.input.pi,g.vertex)
        if u !== nothing && v !== nothing
            i = _first_common_position(u,v)
            return i === nothing ? nothing : _sample_cell(a,i)
        end
    end
    axes = same ? a.axes : map((x,y) -> _common_axis(x,y,limit),_partition_axes(a),_partition_axes(b))
    sizes = Tuple(axis.size for axis in axes)
    grade(p) = ntuple(i -> _sample_axis(a.source[i],axes[i],p[i]),length(sizes))
    visits = Ref(0)
    # If the labels of a monotone classifier agree at opposite corners,
    # that entire box has one label. Prune it without listing its cells.
    function visit(lo,hi)
        visits[] += 1
        _refinement_limit(visits[],limit,"max_cells")
        x,y = grade(lo),grade(hi)
        good = true
        for h in (f,g)
            u = EncodingCore.locate(h.input.pi,x)
            u == h.vertex && continue
            good = false
            u == EncodingCore.locate(h.input.pi,y) && return nothing
        end
        good && return x
        k = argmax(hi .- lo)
        m = lo[k] + ((hi[k]-lo[k]) >> 1)
        point = visit(lo,Base.setindex(hi,m,k))
        return point === nothing ? visit(Base.setindex(lo,m+1,k),hi) : point
    end
    return visit(one.(sizes),sizes)
end

function _fiber_point(f::EncodingFiber)
    if f.input isa LazyJointEncoding
        left,right = _fiber_sides(f)
        a,b = _refinement_partition(left.input),_refinement_partition(right.input)
        a.domain === :finite && return _finite_fiber_point(left,right,a,b,f.max_cells)
        if a.classifier === :regions || b.classifier === :regions
            return _polynomial_fiber_point((left,right),(a,b),f.max_cells)
        end
        return _cut_fiber_point(left,right,a,b,f.max_cells)
    end
    pi = _refinement_base(f.input.pi)
    if pi isa Union{GridEncodingMap,Encoding.EncodingMap} || _finite_identity_order(pi) !== nothing ||
       pi isa _PartitionMap && pi.partition.classifier !== :regions
        return _single_representative(f.input.pi,f.vertex)
    end
    d = _refinement_partition(f.input)
    d.classifier === :regions && return _polynomial_fiber_point((f,),(d,),f.max_cells)
    _,labels = _base_fiber(f.input.pi,f.vertex)
    runs = _fiber_runs(d.assignments,labels)
    return isempty(runs) ? nothing : _sample_cell(d,first(first(runs)))
end

"""
    encoding_representative(f::EncodingFiber)

Find one grade in this fiber, or return `nothing` when the fiber is empty.
Algebraic coordinates are recovered exactly. An unsupported decision or
budget overrun raises `UnsupportedFenc`.
"""
encoding_representative(f::EncodingFiber) = _encoding_call(() -> _fiber_point(f))
encoding_representative(v::LazyJointEncoding,pair;kw...) =
    encoding_representative(encoding_fiber(v,pair;kw...))
