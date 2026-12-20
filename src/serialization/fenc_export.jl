# Write the original records when no conversion was requested.
"""
    write_fenc(path_or_io, doc)
    write_fenc(path_or_io, enc)
    write_fenc(path_or_io, S; classifier=:joins)

Write a validated encoding. A document retains its original choices. A native
grid keeps its source intervals, coordinate directions and exact thresholds.
The last coordinate advances fastest in the file. Compare grades when vertex
numbers differ. Writing a planar SCC2020 presentation directly uses the
whole plane with `:joins` or `:cuts`. Writing `encode(S)` keeps its window.
"""
function write_fenc(io::IO,d::FencDocument)
    d.validated || check_fenc(d;throw=true)
    if d.bytes === nothing
        _fenc_write_quotient(io,d.field,d.classifier,d.axes,d.data)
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
    cl in (:joins,:cuts) || _fenc_error("expected classifier=:joins or :cuts")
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

function _fenc_from_scc(S,cl)
    axes,q = _fenc_scc_data(S,cl)
    grid = _fenc_grid([axis.size for axis in axes])
    joined = cl === :joins
    return FencDocument(S.field, :real, ["x","y"], fill(_GradeAxis(),2), joined ? :image : :cells,
                        joined ? nothing : grid, String[], cl, axes, _Assignment[],
                        Tuple{Int,_FringeExpr}[], :quotient, q, joined ? _fenc_joins(q) : nothing,
                        nothing, true)
end

function _fenc_write_quotient(io,F,cl,axes,q)
    println(io,"fenc\n",_fenc_field(F),"\nparameters x y\n")
    println(io,cl===:joins ? "target image\nclassifier joins" : "target cells\nclassifier cuts")
    for i in 1:2
        _fenc_write_axis(io,("x","y")[i],axes[i].values)
    end
    return _fenc_write_columns(io, q)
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
function write_fenc(io::IO,S::SCC2020;classifier::Symbol=:joins)
    check_scc(S;throw=true)
    axes,q = _fenc_scc_data(S,classifier)
    return _fenc_write_quotient(io,S.field,classifier,axes,q)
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
        strict = flags !== nothing && flags[i] == 0x02
        print(io, direction == 1 ? " >" : " <", strict ? " " : "= ", text(i))
    end
    println(io)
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

# Edges and dimensions use file order. Translate both endpoints only when
# retrieving a native matrix, so a permutation never changes its bases.
function _fenc_write_maps(io,M,edges; ids=eachindex(M.dims))
    dims = view(M.dims, ids)
    arrow(a,b) = Modules.structure_map(M; source=ids[a],target=ids[b])
    if !isempty(dims) && all(==(first(dims)),dims) &&
            all(e -> arrow(e...) == _fenc_identity(M.field,first(dims)), edges)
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
function write_fenc(io::IO,enc::EncodingResult)
    enc.M isa _FencModule && enc.pi isa CompiledEncoding && enc.pi.pi===enc.M.classifier && enc.P===enc.M.P && return write_fenc(io,enc.M.doc)
    pi=enc.pi
    pi===nothing && _fenc_limit("missing classifier. Write the finite module separately for the identity encoding")
    pi isa CompiledEncoding && pi.P!==enc.P && _fenc_error("classifier and diagram have different targets")
    grid = EncodingCore._grid_classifier(pi)
    if grid isa GridEncodingMap
        _fenc_check_grid(grid, enc.P)
        if _fenc_cell_target(grid)
            q = _fenc_grid_quotient(enc.M, grid, enc.presentation)
            q === nothing || return _fenc_call(() -> _fenc_window_quotient(io, grid, q))
        end
        if !_module_materialized(enc.M) && nvertices(enc.P) > _FENC_MAX_CELLS
            _fenc_limit("materialize the grid explicitly before exporting more than $_FENC_MAX_CELLS vertices")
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
_fenc_native_ids(pi) = _fenc_file_order(pi.sizes)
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

function _fenc_write_window(io, F, pi, target)
    println(io,"fenc product")
    if F !== nothing
        _fringe_export_field(F)
        println(io,_fenc_field(F))
    end
    for (i, axis) in enumerate(EncodingCore._grade_axes(pi))
        print(io, "parameter x$i ", axis.integer ? "integer " : "real ")
        if axis.direction == 1
            println(io, "[",_fenc_coordinate_text(axis.lower),",inf)")
        else
            println(io, "(-inf,",_fenc_coordinate_text(axis.upper),"] descending")
        end
    end
    target()
    println(io, "classifier cuts")
    for (i, axis) in enumerate(pi.coords)
        _fenc_write_axis(io, "x$i", view(axis,2:length(axis)); direction=pi.orientation[i])
    end
end

function _fenc_window_matrices(io, pi, M)
    buf = IOBuffer()
    _fenc_write_window(buf, M.field, pi, () -> println(buf,"\ntarget cells"))
    edges = _fringe_grid_edges(collect(reverse(pi.sizes)), length(M.dims))
    _fenc_write_maps(buf, M, edges; ids=_fenc_native_ids(pi))
    write_fenc(io, read_fenc(seekstart(buf)))
end

_fenc_grid_quotient(M, pi, presentation) = nothing
function _fenc_window_quotient(io, pi, data)
    buf = IOBuffer()
    _fenc_write_window(buf, data.field, pi, () -> println(buf,"\ntarget cells"))
    _fenc_write_columns(buf, data.quotient)
    write_fenc(io, read_fenc(seekstart(buf)))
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
    print(io,key)
    previous = 0
    count = 0
    function finish()
        count == 0 && return
        print(io," ",previous)
        count > 1 && print(io,"*",count)
    end
    label(cell) = EncodingCore.locate(pi,ntuple(i -> ZnEncoding._slab_rep(pi.coords[i],cell[i]-1),N))
    _fenc_visit_runs(label,ntuple(_ -> 1,N),ntuple(i -> length(pi.coords[i])+1,N)) do v,n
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
    while pi isa Union{CompiledEncoding,Encoding.PostcomposedEncodingMap}
        if pi isa CompiledEncoding
            pi=pi.pi
        else
            pushfirst!(stages,pi.pi_of_q)
            pi=pi.pi0
        end
    end
    function header(domain)
        println(io,domain===:finite ? "fenc finite" : domain===:lattice ? "fenc lattice" : "fenc")
        F === nothing || println(io,_fenc_field(F))
    end
    function target()
        println(io,"\ntarget")
        _fenc_write_order(io,order)
    end
    function finish(labels)
        for stage in stages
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
        _fenc_write_cases(io,formulas,stages)
    else
        _fenc_other_classifier(io,F,pi,pres,order,stages,header,target,finish)
    end
end
function _fenc_write_cases(io,formulas,stages)
    println(io,"classifier regions\ncases ",length(formulas))
    for (i,formula) in enumerate(formulas)
        v=foldl((a,stage)->stage[a],stages;init=i)
        println(io,"case ",v," = ",formula)
    end
end
_fenc_other_classifier(io,F,pi,args...)=_fenc_limit("unsupported classifier $(typeof(pi))")
