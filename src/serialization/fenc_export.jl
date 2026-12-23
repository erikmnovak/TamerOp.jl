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
    if d.bytes === nothing
        _fenc_write_quotient(io,d)
    else
        write(io,d.bytes)
    end
    return nothing
end
function write_fenc(path::AbstractString,obj;kw...)
    buf = IOBuffer()
    write_fenc(buf,obj;kw...)
    write(path,take!(buf))
    return nothing
end

# The two construction paths share the exact grades and sparse columns.
# Constructing an encoding in memory never requires a detour through text.
function _fenc_scc_data(S,cl)
    DataTypes.parameter_dim(S) == 2 || _fenc_error("a quotient presentation requires two parameters")
    cl in (:joins,:cuts,:collapse) || _fenc_error("expected classifier=:joins, :cuts or :collapse")
    k = length(S.ranks)==2 ? 1 : length(S.ranks)==3 && first(S.ranks)==0 ? 2 :
        _fenc_error("expected an SCC2020 presentation with ranks r g or r g 0")
    length(S.grades[k]) == S.ranks[k] || _fenc_error("generator grades are required")
    axes = _FencAxis[]
    for i in 1:2
        values = sort!(unique!(QQ[p[i] for j in (k,k+1) for p in S.grades[j]]))
        push!(axes, _FencAxis(values,falses(length(values)),zero(QQ),length(values)+1))
    end
    grade(p) = ntuple(i -> 1+searchsortedfirst(axes[i].values,p[i]),2)
    q = _FencQuotient(_Cell[grade(p) for p in S.grades[k]],
                      _Cell[grade(p) for p in S.grades[k+1]], dropzeros!(copy(S.boundaries[k])))
    return axes,q
end

function _fenc_contractions(steps,sizes)
    applicable(iterate,steps) || _fenc_error("expected a collection of contraction rectangles")
    boxes = _FencStepBox[]
    for record in steps
        record isa Tuple && length(record) == 3 ||
            _fenc_error("expected (direction, xspan, yspan) for each contraction")
        axis,x,y = record
        dir = axis === :x ? 1 : axis === :y ? 2 : _fenc_error("expected :x or :y")
        for (span,n) in zip((x,y),sizes)
            span isa AbstractUnitRange{<:Integer} && !(eltype(span) <: Bool) &&
                1 <= first(span) <= last(span) <= n ||
                _fenc_error("expected a nonempty range of cell indices in 1:$n")
        end
        push!(boxes,(dir,(first(x),last(x),first(y),last(y))))
    end
    return boxes
end

function _fenc_from_scc(S,cl; contractions=nothing, max_cells=_FENC_MAX_CELLS)
    _fenc_cell_budget(max_cells)
    (cl === :collapse) == (contractions !== nothing) ||
        _fenc_error("supply contractions exactly when classifier=:collapse")
    axes,q = _fenc_scc_data(S,cl)
    sizes = [axis.size for axis in axes]
    grid = _fenc_grid(sizes)
    boxes = cl === :collapse ? _fenc_contractions(contractions,sizes) : _FencStepBox[]
    index = cl === :collapse ? _fenc_collapse(q,boxes,sizes,S.field,max_cells) :
            cl === :joins ? _fenc_joins(q) : nothing
    return FencDocument(S.field, :real, ["x","y"], fill(_GradeAxis(),2), cl === :cuts ? :cells : :image,
                        cl === :cuts ? grid : nothing, String[], cl, axes, _Assignment[],
                        _FencCase[], boxes, :quotient, q, index,
                        nothing, true)
end

function _fenc_write_quotient(io,d)
    println(io,d.domain === :real ? "fenc" : "fenc $(d.domain)")
    println(io,_fenc_field(d.field))
    if d.domain === :product
        for (name,axis) in zip(d.parameters,d.source)
            _fenc_write_parameter(io,name,axis)
        end
    else
        println(io,"parameters ",join(d.parameters,' '))
    end
    println(io,"\ntarget ",d.target,"\nclassifier ",d.classifier)
    for i in 1:2
        a = d.axes[i]
        direction = d.source[i].direction
        if d.source[i].integer && any(a.written_strict)
            values = [a.values[j] - Int(a.written_strict[j]) for j in eachindex(a.values)]
            _fenc_write_axis(io,d.parameters[i],values,a.written_strict; direction)
        elseif iszero(a.step) && !any(a.strict) && eltype(a.values) === QQ
            _fenc_write_axis(io,d.parameters[i],a.values; direction)
        else
            _fenc_write_axis(io,d.parameters[i],a; direction)
        end
    end
    if d.classifier === :collapse
        println(io,"contracts ",length(d.contractions))
        for (dir,(a,b,l,r)) in d.contractions
            println(io,d.parameters[dir]," ",a,"..",b," ",l,"..",r)
        end
    end
    return _fenc_write_columns(io, d.data)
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
function write_fenc(io::IO,S::SCC2020;classifier::Symbol=:joins,contractions=nothing,max_cells=_FENC_MAX_CELLS)
    check_scc(S;throw=true)
    d = _fenc_call(() -> _fenc_from_scc(S,classifier;contractions,max_cells))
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

function _fenc_write_axis(io,name,a::_FencAxis; direction=1)
    iszero(a.step) && return _fenc_write_axis(io,name,a.values,a.strict; direction)
    start = _orient(direction,only(a.values))
    println(io,"axis ",name," range ",_fenc_coordinate_text(start)," ",
            _fenc_coordinate_text(a.step)," ",a.size-1)
end

# Compress runs, including ranges of increasing vertex numbers.
function _fenc_list(io,key,items)
    print(io,key)
    isempty(items) && print(io," ()")
    i=1
    while i<=length(items)
        a=items[i]
        j=i
        while j<length(items) && items[j+1]==a
            j+=1
        end
        print(io," ",a)
        if j>i
            print(io,"*",j-i+1)
        elseif key=="labels"
            while j<length(items) && items[j+1]==items[j]+1
                j+=1
            end
            j>i && print(io,"..",items[j])
        end
        i=j+1
    end
    println(io)
end

function _fenc_list(io,key,a::_Assignment)
    print(io,key)
    isempty(a.ends) && print(io," ()")
    offset = 0
    for k in eachindex(a.ends)
        count = a.ends[k] - offset
        print(io," ",a.first[k])
        if count > 1
            a.ranges[k] ? print(io,"..",a.first[k]+(count-1)) : print(io,"*",count)
        end
        offset = a.ends[k]
    end
    println(io)
end

# Edges and dimensions use file order. Translate both endpoints only when
# retrieving a native matrix, so a permutation never changes its bases.
function _fenc_write_maps(io,M,edges; ids=eachindex(M.dims))
    dims = M isa PModule ? view(M.dims, ids) : [Modules.dim_at(M,i) for i in ids]
    F = Results._coefficient_field(M)
    arrow(a,b) = Modules.structure_map(M; source=ids[a],target=ids[b])
    if !isempty(dims) && all(==(first(dims)),dims) &&
            all(e -> _fenc_same_map(arrow(e...),_fenc_identity(F,first(dims))), edges)
        println(io,"diagram constant ",first(dims))
        return
    end
    println(io,"diagram matrices")
    _fenc_list(io,"dimensions",dims)
    used(e) = dims[e[1]] > 0 && dims[e[2]] > 0
    println(io,"maps ",count(used,edges))
    for (a,b) in edges
        used((a,b)) || continue
        println(io,"map ",a," ",b)
        B,form = _fringe_export_matrix(arrow(a,b),:auto)
        _fringe_write_matrix(io,B,_fringe_storage(B,form))
    end
end
function _fenc_write_diagram(io,H::FringeModule,edges)
    buf=IOBuffer()
    write_fringe(buf,H)
    seekstart(buf)
    _fringe_record(buf)
    _fringe_record(buf)
    _fringe_read_order(buf)
    println(io,"diagram fringe")
    write(io,read(buf))
end
_fenc_write_diagram(io,M::PModule,edges)=_fenc_write_maps(io,M,edges)
_fenc_base(M::PModule)=M.Q
_fenc_base(H::FringeModule)=H.P
function _fenc_explicit(io,M,pi,presentation)
    P=_fenc_base(M)
    _fringe_export_field(M.field)
    order,edges,_=_fringe_export_order(P)
    buf=IOBuffer()
    if pi===nothing
        println(buf,"fenc finite\n",_fenc_field(M.field))
        _fenc_write_order(buf,order)
        println(buf,"\ntarget source\nclassifier identity\n")
    else
        _fenc_write_classifier(buf,M.field,pi,presentation,order)
        println(buf)
    end
    _fenc_write_diagram(buf,M,edges)
    # Validate the reconstructed source and diagram before touching the destination.
    seekstart(buf)
    write_fenc(io,read_fenc(buf))
end
function write_fenc(io::IO,M::Union{PModule,FringeModule})
    return _fenc_call(() -> _fenc_explicit(io,M,nothing,nothing))
end
function write_fenc(io::IO,enc::EncodingResult;max_cells=_FENC_MAX_CELLS)
    _fenc_cell_budget(max_cells)
    original = _original_fenc(enc)
    original === nothing || return write_fenc(io,original)
    pi=enc.pi
    pi===nothing && _fenc_limit("missing classifier. Write the finite module separately for the identity encoding")
    pi isa CompiledEncoding && pi.P!==enc.P && _fenc_error("classifier and diagram have different targets")
    raw = pi isa CompiledEncoding ? pi.pi : pi
    if raw isa Union{Encoding.EncodingMap, Encoding.PostcomposedEncodingMap, _FencMap}
        EncodingCore.check_encoding_map(raw; throw=true)
        FiniteFringe._result_posets_equal(EncodingCore.encoding_poset(raw), enc.P) ||
            _fenc_error("classifier and diagram have different targets")
    end
    grid = EncodingCore._grid_classifier(pi)
    if grid isa GridEncodingMap
        _fenc_check_grid(grid, enc.P)
        _result_payload_poset(enc.M) === enc.P || _fenc_error("module and encoding have different targets")
        if !_module_materialized(enc.M)
            max_cells === nothing || nvertices(enc.P) <= max_cells ||
                _fenc_limit("explicit grid export exceeds max_cells=$max_cells")
            if enc.M isa Modules._ImplicitDiagram && _fenc_cell_target(grid)
                return _fenc_call(() -> _fenc_window_matrices(io,grid,enc.M))
            end
        end
    end
    M = materialize_module(enc.M)
    base = _fenc_base(M)
    base===enc.P || _fenc_error("module and encoding have different targets")
    if grid isa GridEncodingMap && M isa PModule && _fenc_cell_target(grid)
        return _fenc_call(() -> _fenc_window_matrices(io, grid, M))
    end
    return _fenc_call(() -> _fenc_explicit(io,M,pi,enc.presentation))
end

# Native grids advance the first index first. This view visits native IDs
# in the order of the file without allocating a permutation of the cells.
function _fenc_native_ids(pi)
    directions = EncodingCore._grid_directions(pi)
    directions == pi.orientation && return _fenc_file_order(pi.sizes)
    indices = map(pi.sizes, directions, pi.orientation) do n, direction, sign
        direction == sign ? (1:n) : (n:-1:1)
    end
    ids = view(LinearIndices(pi.sizes), indices...)
    return vec(PermutedDimsArray(ids, reverse(ntuple(identity,length(pi.sizes)))))
end
function _fenc_file_order(sizes)
    permutation = reverse(ntuple(identity, length(sizes)))
    return vec(PermutedDimsArray(LinearIndices(sizes), permutation))
end

function _fenc_check_grid(pi, P)
    pi.P === P || _fenc_error("grid and encoding have different targets")
    EncodingCore.check_encoding_map(pi; throw=true)
end

function _fenc_cell_target(pi)
    if pi.P isa FinitePoset
        return FiniteFringe.poset_equal(pi.P,ProductOfChainsPoset(pi.sizes))
    end
    return pi.P isa Union{GridPoset,ProductOfChainsPoset} &&
        pi.P.sizes == pi.sizes && pi.P.strides == pi.strides &&
        (pi.P isa GridPoset || all(==(1), pi.P.orientation))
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

function _fenc_write_window(io, F, pi, target)
    println(io,"fenc product")
    if F !== nothing
        _fringe_export_field(F)
        println(io,_fenc_field(F))
    end
    axes = EncodingCore._grade_axes(pi)
    for (i, axis) in enumerate(axes)
        _fenc_write_parameter(io,"x$i",axis)
    end
    target()
    println(io, "classifier cuts")
    for (i, axis) in enumerate(axes)
        coords = pi.coords[i]
        cuts = view(coords, 2:length(coords))
        direction = axis.direction
        if direction == pi.orientation[i]
            _fenc_write_axis(io, "x$i", cuts; direction)
        else
            # Traversing a slab backwards exchanges the sides of the cut.
            # Its boundary point still belongs to the same native vertex.
            reversed = [-_grade_value(c) for c in Iterators.reverse(cuts)]
            _fenc_write_axis(io, "x$i", reversed, trues(length(cuts)); direction)
        end
    end
end

function _fenc_window_matrices(io, pi, M)
    buf = IOBuffer()
    _fenc_write_window(buf, Results._coefficient_field(M), pi, () -> println(buf,"\ntarget cells"))
    edges = _fringe_grid_edges(collect(reverse(pi.sizes)), nvertices(pi.P))
    _fenc_write_maps(buf, M, edges; ids=_fenc_native_ids(pi))
    write_fenc(io, read_fenc(seekstart(buf)))
end

# The least coordinate is the closed lower bound of the window. Each
# subsequent coordinate starts a new cell. The cached native classifier
# retains its original vertex numbering and poset.
function _fenc_window_quotient(pi::GridEncodingMap{2},F,q,limit)
    source = collect(EncodingCore._grade_axes(pi))
    axes = [_FencAxis(c[2:end],falses(length(c)-1),zero(QQ),length(c)) for c in pi.coords]
    d = FencDocument(F,:product,["x1","x2"],source,:cells,_fenc_grid(collect(pi.sizes)),
                     String[],:cuts,axes,_Assignment[],_FencCase[],_FencStepBox[],
                     :quotient,q,nothing,nothing,true)
    return _FencModule(d,pi,pi.P,limit,nothing,ReentrantLock())
end

# Dense tables already hold every label. Read them through a view in file
# order. For a lattice with only signatures, generate runs on demand.
function _fenc_cell_labels(pi)
    sizes = Tuple(length(a)+1 for a in pi.coords)
    foldl(Base.checked_mul,sizes;init=1)
    pi.cell_to_region === nothing && return pi
    return view(pi.cell_to_region,_fenc_file_order(sizes))
end

# A monotone map that agrees at opposite corners is constant on the box.
# Bisect the first varying coordinate so each emitted box is one contiguous
# run in file order. The stack is bounded by the bit length of the cell count.
function _fenc_visit_runs(emit, label, lo, hi)
    a = label(lo)
    if lo == hi || a == label(hi)
        emit(a,prod(hi .- lo .+ 1))
        return
    end
    k = findfirst(i -> lo[i] != hi[i],eachindex(lo))
    mid = lo[k] + ((hi[k]-lo[k]) >> 1)
    _fenc_visit_runs(emit,label,lo,Base.setindex(hi,mid,k))
    _fenc_visit_runs(emit,label,Base.setindex(lo,mid+1,k),hi)
end

function _fenc_list(io,key,pi::ZnEncoding.ZnEncodingMap{N}) where N
    label(cell) = EncodingCore.locate(pi,ntuple(i -> ZnEncoding._slab_rep(pi.coords[i],cell[i]-1),N))
    _fenc_write_runs(io,key,label,ntuple(i -> length(pi.coords[i])+1,N))
end

# A join changes only where a generator or relation can enter. Keep those
# thresholds on each axis. Otherwise a single change along y could force the
# writer to repeat the same row for billions of unused cuts along x.
function _fenc_image_cells(d)
    I = d.index
    I isa _JoinIndex && return (I.x.coords,I.y.coords)
    return (1:d.axes[1].size,1:d.axes[2].size)
end

function _fenc_write_cuts(io,d)
    cells = d.target === :image ? _fenc_image_cells(d) : nothing
    for (i,name) in enumerate(d.parameters)
        axis = d.axes[i]
        direction = d.source[i].direction
        if cells === nothing || length(cells[i]) == axis.size
            _fenc_write_axis(io,name,axis; direction)
        else
            indices = [j-1 for j in Iterators.drop(cells[i],1)]
            values = [_fenc_cut(axis,j) for j in indices]
            flags = isempty(axis.strict) ? nothing : view(axis.strict,indices)
            _fenc_write_axis(io,name,values,flags; direction)
        end
    end
end

# The original quotient determines the image. The new diagram uses the
# numbers of its vertices, in the same order as the original classifier.
function _fenc_list(io,key,pi::_FencMap)
    d = pi.doc
    xs,ys = _fenc_image_cells(d)
    label(cell) = _fenc_id(d,_fenc_rep(d.index,(xs[cell[1]],ys[cell[2]])))
    _fenc_write_runs(io,key,label,(length(xs),length(ys)))
end

function _fenc_write_runs(io,key,label,sizes)
    print(io,key)
    previous = 0
    count = 0
    function finish()
        count == 0 && return
        print(io," ",previous)
        count > 1 && print(io,"*",count)
    end
    _fenc_visit_runs(label,one.(sizes),sizes) do v,n
        if previous != v
            finish()
            previous = v
            count = 0
        end
        count += n
    end
    finish()
    println(io)
end

function _fenc_write_classifier(io,F,pi,pres,order)
    stages=Vector{Int}[]
    n = _fringe_nvertices(order)
    while pi isa Union{CompiledEncoding,Encoding.PostcomposedEncodingMap}
        EncodingCore._classifier_size(pi) == n || _fenc_error("classifier and target have different sizes")
        if pi isa CompiledEncoding
            pi=pi.pi
        else
            length(pi.pi_of_q) == nvertices(pi.Q) || _fenc_error("wrong number of intermediate labels")
            all(v -> 1 <= v <= n,pi.pi_of_q) || _fenc_error("assignment outside the target")
            pushfirst!(stages,pi.pi_of_q)
            n=nvertices(pi.Q)
            pi=pi.pi0
        end
    end
    count = EncodingCore._classifier_size(pi)
    count === nothing || count == n || _fenc_error("assignment and classifier have different sizes")
    function header(domain)
        println(io,domain === :real ? "fenc" : "fenc $domain")
        F === nothing || println(io,_fenc_field(F))
    end
    function target()
        println(io,"\ntarget")
        _fenc_write_order(io,order)
    end
    function finish(labels)
        for stage in stages
            isempty(stage) && continue
            println(io,"through ",length(stage))
            _fenc_list(io,"labels",labels)
            labels=stage
        end
        _fenc_list(io,"labels",labels)
    end
    if pi isa Encoding.EncodingMap
        header(:finite)
        source,_,_=_fringe_export_order(pi.Q)
        _fenc_write_order(io,source)
        target()
        println(io,"classifier table")
        finish(pi.pi_of_q)
    elseif pi isa GridEncodingMap
        _fenc_check_grid(pi, pi.P)
        _fenc_write_window(io, F, pi, target)
        finish(_fenc_native_ids(pi))
    elseif pi isa Union{ZnEncoding.ZnEncodingMap,PLBackend.PLEncodingMapBoxes}
        lattice=pi isa ZnEncoding.ZnEncodingMap
        header(lattice ? :lattice : :real)
        params=["x$i" for i in 1:pi.n]
        println(io,"parameters ",join(params,' '))
        target()
        println(io,"classifier cuts")
        for i in 1:pi.n
            _fenc_write_axis(io,params[i],pi.coords[i],lattice ? nothing : pi.coord_flags[i])
        end
        finish(_fenc_cell_labels(pi))
    elseif pi isa PLPolyhedra.PLEncodingMap
        header(:real)
        params=["x$i" for i in 1:pi.n]
        println(io,"parameters ",join(params,' '))
        target()
        formulas=[_fringe_poly_formula((;parts=(h,)),params) for h in pi.regions]
        _fenc_write_cases(io,enumerate(formulas),stages)
    else
        _fenc_other_classifier(io,F,pi,pres,order,stages,header,target,finish)
    end
end
function _fenc_write_cases(io,cases,stages)
    println(io,"classifier regions\ncases ",length(cases))
    for (i,formula) in cases
        v=foldl((a,stage)->stage[a],stages;init=i)
        println(io,"case ",v," = ",formula)
    end
end
_fenc_other_classifier(io,F,pi,args...)=_fenc_limit("unsupported classifier $(typeof(pi))")

function _fenc_write_finite_source(io,Q)
    if Q.labels !== nothing
        _fenc_write_order(io,_fenc_declaration(_fenc_finite_grades(Q,1:Q.n),Q))
    elseif isempty(Q.sizes)
        edges = ((a,b) for (a,bs) in Q.succ for b in bs)
        _fenc_write_order(io,_FringeOrder(Q.n,_fringe_relation_records(edges)))
    else
        println(io,"vertices ",Q.n)
        println(io,length(Q.sizes) == 1 ? "relations chain" : "relations grid "*join(Q.sizes,' '))
    end
end

function _fenc_other_classifier(io,F,pi::_FencMap,pres,order,stages,header,target,finish)
    d = pi.doc
    header(d.domain)
    if d.domain === :finite
        _fenc_write_finite_source(io,d.source)
    elseif d.domain === :product
        for (name,axis) in zip(d.parameters,d.source)
            _fenc_write_parameter(io,name,axis)
        end
    else
        println(io,"parameters ",join(d.parameters,' '))
    end
    target()
    if d.classifier === :regions
        return _fenc_write_cases(io,((c.label,c.formula) for c in d.cases),stages)
    end
    if d.domain === :finite
        println(io,"classifier table")
    else
        println(io,"classifier cuts")
        _fenc_write_cuts(io,d)
    end
    d.target === :image && return finish(pi)
    isempty(d.assignments) && return finish(1:_fenc_size(d))
    # An existing through count is the length of the next assignment,
    # including labels with empty fibers. Never expand a repeated run.
    for i in 1:length(d.assignments)-1
        println(io,"through ",last(d.assignments[i+1].ends))
        _fenc_list(io,"labels",d.assignments[i])
    end
    finish(last(d.assignments))
end
