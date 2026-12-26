# Write the original records when no conversion was requested.
"""
    write_fenc(path_or_io, doc)
    write_fenc(path_or_io, enc; max_cells=250_000)
    write_fenc(path_or_io, S; classifier=:joins, contractions=nothing, max_cells=250_000)

Write a validated encoding. A document retains its original choices.
After `coarsen` the writer saves the new diagram and composes the original
classifier with the finite assignment. It keeps successive assignments for
tables and cuts and changes the labels of polynomial cases. A native
grid keeps its source intervals, coordinate directions and exact thresholds.
The last coordinate advances fastest in the file. Compare grades when vertex
numbers differ. Writing a planar SCC2020 presentation directly uses the
whole plane with `:joins`, `:cuts` or supplied `:collapse` rectangles.
Writing `encode(S)` keeps its window.
An implicit native grid without a quotient is queried one vertex and cover
at a time. Its explicit export needs at most `max_cells` vertices unless
the limit is set to `nothing`. The file is buffered for validation.
"""
function write_fenc(io::IO,d::FencDocument)
    d.validated || check_fenc(d;throw=true)
    write(io,d.bytes)
    return nothing
end
write_fenc(io::IO, m::_Model) = _write_model(io,m)

function write_fenc(path::AbstractString,obj;kw...)
    buf = IOBuffer()
    write_fenc(buf,obj;kw...)
    write(path,take!(buf))
    return nothing
end

# A visual source can store the field separately. In both formats the
# classifier must have one canonical spelling before and after reopening.
function _write_source(io, d, F)
    println(io, d.domain === :real ? "fenc" : "fenc $(d.domain)")
    if F !== nothing
        _fringe_export_field(F)
        println(io, _fenc_field(F))
    end
    if d.domain === :finite
        _fenc_write_finite_source(io,d.source)
    elseif d.domain === :product
        for (name,axis) in zip(d.parameters,d.source)
            _fenc_write_parameter(io,name,axis)
        end
    else
        println(io,"parameters ",join(d.parameters,' '))
    end
end

function _write_target(io, target, order=nothing)
    if target === :declared
        println(io,"\ntarget")
        order isa _FringeOrder ? _fenc_write_order(io, order) : _fenc_write_finite_source(io, order)
    else
        println(io,"\ntarget ",target)
    end
end

function _write_partition_axis(io,name,source,axis)
    direction = source.direction
    if source.integer && any(axis.written_strict)
        values = [v - Int(strict) for (v,strict) in zip(axis.values,axis.written_strict)]
        _fenc_write_axis(io,name,values,axis.written_strict;direction)
    elseif iszero(axis.step) && !any(axis.strict)
        _fenc_write_axis(io,name,axis.values;direction)
    else
        _fenc_write_axis(io,name,axis;direction)
    end
end

function _write_partition_axes(io,d)
    for (name,source,axis) in zip(d.parameters,d.source,d.axes)
        _write_partition_axis(io,name,source,axis)
    end
end

# In-memory constructions carry no file bytes. Encode their source,
# partition and diagram independently without expanding assignments.
function _write_partition(io, d, F=nothing; order=nothing)
    _write_source(io, d, F)
    _write_target(io, d.target, order === nothing && d.target === :declared ? d.order : order)
    println(io, "classifier ", d.classifier)
    if d.classifier === :regions
        println(io, "cases ", length(d.cases))
        for c in d.cases
            label = isempty(d.names) ? c.label : d.names[c.label]
            println(io, "case ", label, " = ", c.formula)
        end
        return
    end
    d.domain === :finite || _write_partition_axes(io, d)
    # Each intermediate target has one vertex per entry in the next
    # assignment. Keep empty fibers and repeated labels in their own order.
    previous = nothing
    for table in d.assignments
        if previous !== nothing
            println(io, "through ", length(table))
            _fenc_list(io, "labels", previous)
        end
        previous = table
    end
    previous === nothing || _fenc_list(io, "labels", previous; names=d.names)
    if d.classifier === :collapse
        println(io, "contracts ", length(d.contractions))
        for (dir, (a,b,l,r)) in d.contractions
            println(io, d.parameters[dir], " ", a, "..", b, " ", l, "..", r)
        end
    end
end

function _fenc_write_classifier(io, F, pi, order)
    d = _classifier_view(pi, _fringe_nvertices(order))
    _write_partition(io, d, F; order)
end

function _write_model(io, d::_Model)
    _write_partition(io, d.partition, d.field)
    if d.diagram === :quotient
        _fenc_write_columns(io,d.data)
    elseif d.diagram === :matrices
        data = d.data
        edges = sort!(collect(keys(data.maps)))
        name(i) = isempty(d.names) ? i : d.names[i]
        _write_cover_maps(io, data.dims, edges, (a,b) -> data.maps[(a,b)], name)
    elseif d.diagram === :constant
        println(io,"diagram constant ",d.data)
    else
        _write_projected_fringe(io, d.data, d.names)
    end
    return nothing
end

function _fenc_write_columns(io, q)
    A = q.columns
    println(io,"\ndiagram quotient\ngenerators ",size(A,1))
    for (x,y) in q.births
        println(io,x," ",y)
    end
    println(io,"relations ",size(A,2))
    for (i,(x,y)) in enumerate(q.relations)
        println(io,x," ",y," ",length(nzrange(A,i)))
        for j in nzrange(A,i)
            println(io,rowvals(A)[j]," ",_fringe_text(nonzeros(A)[j]))
        end
    end
    return nothing
end
function write_fenc(io::IO,S::SCC2020;classifier::Symbol=:joins,contractions=nothing,max_cells=_DEFAULT_MAX_CELLS)
    check_scc(S;throw=true)
    d = _encoding_call(() -> _from_scc(S,classifier;contractions,max_cells))
    return write_fenc(io,d)
end

_fenc_coordinate_text(x::QQ) = _fringe_text(x)
function _fenc_coordinate_text(x::AlgebraicReal)
    Nemo.is_rational(x.value) && return _fringe_text(QQ(x))
    root = _algebraic_coordinate_obj(x)
    return "root[$(root.real_root_index)]($(join(root.polynomial, ',')))"
end

function _fenc_write_axis(io,name,values,flags=nothing; direction=1)
    print(io,"axis ",name)
    # Subtract exact values. Equal floating differences alone do not imply
    # that the reconstructed progression passes through every stored cut.
    value(i) = _grade_value(values[i])
    text(i) = _fenc_coordinate_text(_orient(direction, value(i)))
    if flags === nothing && length(values) >= 3
        step = value(2) - value(1)
        if all(i -> value(i)-value(i-1) == step, 3:length(values))
            println(io," range ",text(1)," ",_fenc_coordinate_text(step)," ",length(values))
            return
        end
    end
    for i in eachindex(values)
        strict = flags !== nothing && (flags[i] === true || flags[i] == 0x02)
        print(io, direction == 1 ? " >" : " <", strict ? " " : "= ", text(i))
    end
    println(io)
end

function _fenc_write_axis(io,name,a::_CutAxis; direction=1)
    iszero(a.step) && return _fenc_write_axis(io,name,a.values,a.strict; direction)
    start = _orient(direction,only(a.values))
    println(io,"axis ",name," range ",_fenc_coordinate_text(start)," ",
            _fenc_coordinate_text(a.step)," ",a.size-1)
end

# Compress runs, including ranges of increasing vertex numbers.
function _fenc_list(io, key, items::AbstractVector; names=())
    print(io,key)
    isempty(items) && print(io," ()")
    i=1
    while i<=length(items)
        a=items[i]
        j=i
        while j<length(items) && items[j+1]==a
            j+=1
        end
        print(io, " ", isempty(names) ? a : names[a])
        if j>i
            print(io,"*",j-i+1)
        elseif key == "labels" && isempty(names)
            while j<length(items) && items[j+1]==items[j]+1
                j+=1
            end
            j>i && print(io,"..",items[j])
        end
        i=j+1
    end
    println(io)
end

function _fenc_list(io, key, table; names=())
    print(io, key)
    empty = true
    _foreach_label_run(table) do label, count, increasing
        empty = false
        print(io, " ", isempty(names) ? label : names[label])
        if count > 1
            increasing ? print(io, "..", label + (count-1)) : print(io, "*", count)
        end
    end
    empty && print(io, " ()")
    println(io)
end

function _fenc_write_maps(io, M, edges; ids=eachindex(M.dims))
    data = _cover_data(M, edges, ids)
    if data.constant
        println(io, "diagram constant ", first(data.dims))
    else
        _write_cover_maps(io, data.dims, edges, data.arrow, identity)
    end
end

function _write_cover_maps(io, dims, edges, arrow, name)
    println(io,"diagram matrices")
    _fenc_list(io,"dimensions",dims)
    used(e) = dims[e[1]] > 0 && dims[e[2]] > 0
    println(io,"maps ",count(used,edges))
    for (a,b) in edges
        used((a,b)) || continue
        println(io,"map ",name(a)," ",name(b))
        B,form = _fringe_export_matrix(arrow(a,b),:auto)
        _fringe_write_matrix(io,B,_fringe_storage(B,form))
    end
end
function _fenc_write_diagram(io,H::FringeModule,edges)
    doc, form = _finite_fringe_document(H, :auto)
    println(io,"diagram fringe")
    _write_fringe_body(io, doc, _fringe_storage(doc.matrix, form))
end
_fenc_write_diagram(io,M::PModule,edges)=_fenc_write_maps(io,M,edges)
function _fenc_explicit(io,M,pi)
    P = Modules._query_poset(M)
    _fringe_export_field(M.field)
    order,edges,_=_fringe_export_order(P)
    buf=IOBuffer()
    if pi===nothing
        println(buf,"fenc finite\n",_fenc_field(M.field))
        _fenc_write_order(buf,order)
        println(buf,"\ntarget source\nclassifier identity\n")
    else
        _fenc_write_classifier(buf,M.field,pi,order)
        println(buf)
    end
    _fenc_write_diagram(buf,M,edges)
    # Validate the reconstructed source and diagram before touching the destination.
    seekstart(buf)
    write_fenc(io,read_fenc(buf))
end
function write_fenc(io::IO,M::Union{PModule,FringeModule})
    return _encoding_call(() -> _fenc_explicit(io,M,nothing))
end
function write_fenc(io::IO,enc::EncodingResult;max_cells=_DEFAULT_MAX_CELLS)
    _check_cell_budget(max_cells)
    original = _original_model(enc)
    if original !== nothing
        # Only an unchanged pairing can reuse the original file bytes.
        d = enc.presentation
        return write_fenc(io, d isa FencDocument && _model(d) === original ? d : original)
    end
    return _encoding_call() do
        M, grid = _native_diagram(enc, max_cells)
        grid === nothing ? _fenc_explicit(io, M, enc.pi) : _fenc_window_matrices(io, grid, M)
    end
end

function _fenc_write_parameter(io,name,axis)
    print(io,"parameter ",name,axis.integer ? " integer" : " real")
    if axis.lower !== nothing || axis.upper !== nothing
        lo = axis.lower === nothing ? "-inf" : _fenc_coordinate_text(axis.lower)
        hi = axis.upper === nothing ? "inf" : _fenc_coordinate_text(axis.upper)
        print(io,axis.left_closed ? " [" : " (",lo,",",hi,axis.right_closed ? "]" : ")")
    end
    println(io,axis.direction == -1 ? " descending" : "")
end

function _fenc_window_matrices(io, grid, M)
    buf = IOBuffer()
    _write_partition(buf, grid.partition, Results._coefficient_field(M))
    edges = _fringe_grid_edges(collect(reverse(grid.sizes)), length(grid.ids))
    _fenc_write_maps(buf, M, edges; ids=grid.ids)
    write_fenc(io, read_fenc(seekstart(buf)))
end

function _fenc_write_finite_source(io,Q)
    if Q.labels !== nothing
        _fenc_write_order(io,_fenc_declaration(_finite_grades(Q,1:Q.n),Q))
    elseif isempty(Q.sizes)
        edges = ((a,b) for (a,bs) in Q.succ for b in bs)
        _fenc_write_order(io,_FringeOrder(Q.n,_fringe_relation_records(edges)))
    else
        println(io,"vertices ",Q.n)
        println(io,length(Q.sizes) == 1 ? "relations chain" : "relations grid "*join(Q.sizes,' '))
    end
end

function _write_projected_fringe(io, data, names)
    doc, spec = data.doc, data.spec
    vertex(i) = isempty(names) ? i : names[i]
    println(io,"diagram fringe")
    for (name,r) in zip(spec.names,spec.exprs)
        formula = r.kind === :all ? "true" : r.kind === :empty ? "false" :
                  string(r.kind,"(",join((vertex(i) for i in r.generators), ','),")")
        println(io,"region ",name," = ",formula)
    end
    _fenc_list(io,"columns",view(spec.names,spec.cols))
    _fenc_list(io,"rows",view(spec.names,spec.rows))
    _fringe_write_matrix(io,doc.matrix,_fringe_storage(doc.matrix,:auto))
end
