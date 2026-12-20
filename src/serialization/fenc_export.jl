# Write the original records when no conversion was requested.
"""
    write_fenc(path_or_io, doc)
    write_fenc(path_or_io, enc)
    write_fenc(path_or_io, S; classifier=:joins)

Write a validated encoding. A document retains its original choices. For a
planar SCC2020 presentation choose `:joins` or `:cuts` for the full cell grid.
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
    return FencDocument(S.field, :real, ["x","y"], nothing, joined ? :image : :cells,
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

function _fenc_write_axis(io,name,values,flags=nothing)
    print(io,"axis ",name)
    if flags===nothing && length(values)>=3 &&
       all(i->values[i]-values[i-1]==values[2]-values[1],3:length(values))
        println(io," range ",_fringe_text(QQ(first(values)))," ",
                _fringe_text(QQ(values[2])-QQ(values[1]))," ",length(values))
        return
    end
    for (i,v) in enumerate(values)
        print(io,flags!==nothing && flags[i]==0x02 ? " > " : " >= ",_fringe_text(QQ(v)))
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

function _fenc_write_maps(io,M,edges;names=nothing)
    if !isempty(M.dims) && all(==(first(M.dims)),M.dims) &&
            all(e->Modules.structure_map(M;source=e[1],target=e[2])==_fenc_identity(M.field,first(M.dims)),edges)
        println(io,"diagram constant ",first(M.dims))
        return
    end
    println(io,"diagram matrices")
    _fenc_list(io,"dimensions",M.dims)
    used(e) = M.dims[e[1]]>0 && M.dims[e[2]]>0
    println(io,"maps ",count(used,edges))
    name(i)=names===nothing ? i : names[i]
    for (a,b) in edges
        used((a,b)) || continue
        println(io,"map ",name(a)," ",name(b))
        A=Modules.structure_map(M;source=a,target=b)
        B,form=_fringe_export_matrix(A,:auto)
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
    enc.M isa _FencModule && enc.pi isa CompiledEncoding && enc.pi.pi isa _FencMap &&
        enc.pi.pi.doc===enc.M.doc && enc.P===enc.M.P && return write_fenc(io,enc.M.doc)
    pi=enc.pi
    pi===nothing && _fenc_limit("missing classifier. Write the finite module separately for the identity encoding")
    pi isa CompiledEncoding && pi.P!==enc.P && _fenc_error("classifier and diagram have different targets")
    raw = pi
    while raw isa Union{CompiledEncoding,Encoding.PostcomposedEncodingMap}
        raw = raw isa CompiledEncoding ? raw.pi : raw.pi0
    end
    raw isa GridEncodingMap && _fenc_limit("a windowed grid has no label below its first coordinate. For a planar presentation use write_fenc(io, S)")
    M = materialize_module(enc.M)
    base = _fenc_base(M)
    base===enc.P || _fenc_error("module and encoding have different targets")
    return _fenc_call(() -> _fenc_explicit(io,M,pi,enc.presentation))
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
        println(io,_fenc_field(F))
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
        widths=length.(pi.coords).+1
        prod(big.(widths))<=10_000_000 || _fenc_limit("too many cells for explicit assignments")
        # The file advances the last coordinate first. Native tables use
        # strides in the opposite order.
        labels=Int[]
        for I in CartesianIndices(reverse(Tuple(widths)))
            indices=reverse(Tuple(I))
            if pi.cell_to_region===nothing
                p=ntuple(i->ZnEncoding._slab_rep(pi.coords[i],indices[i]-1),pi.n)
                push!(labels,EncodingCore.locate(pi,p))
            else
                j=1+sum((indices[i]-1)*pi.cell_strides[i] for i in 1:pi.n)
                push!(labels,pi.cell_to_region[j])
            end
        end
        finish(labels)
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
