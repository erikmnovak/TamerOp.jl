# Source objects remain mathematical artifacts. The visual scene keeps only a
# content identity and, optionally, one of these bounded owned source records.

function _visual_source_vertex_budget(n,max_vertices)
    max_vertices isa Integer && !(max_vertices isa Bool) && max_vertices>0 ||
        throw(ArgumentError("max_vertices must be a positive integer"))
    n isa Integer && !(n isa Bool) && 0<=n<=max_vertices ||
        throw(ArgumentError("source poset exceeds max_vertices=$max_vertices"))
    return Int(n)
end

function _visual_source_check_poset_budget(obj,max_vertices,depth=0)
    depth<=64 || throw(ArgumentError("source poset nesting exceeds 64"))
    obj isa AbstractDict && haskey(obj,"kind") && haskey(obj,"n") ||
        throw(ArgumentError("source poset requires a kind and vertex count"))
    _visual_source_vertex_budget(obj["n"],max_vertices)
    if obj["kind"]=="ProductPoset"
        _visual_source_check_poset_budget(obj["left"],max_vertices,depth+1)
        _visual_source_check_poset_budget(obj["right"],max_vertices,depth+1)
        big(obj["left"]["n"])*obj["right"]["n"]==obj["n"] || throw(ArgumentError("product poset counts disagree"))
    elseif obj["kind"]=="ProductOfChainsPoset"
        sizes=obj["sizes"]
        sizes isa AbstractVector && all(v->v isa Integer && !(v isa Bool) && v>=0,sizes) &&
            prod(big.(sizes);init=big(1))==obj["n"] || throw(ArgumentError("chain product counts disagree"))
    elseif obj["kind"]=="GridPoset"
        # Exact coordinate rows use offsets; ordinary rows store the axes.
        coords=_coordinate_rows_from_obj(obj["coords"],get(obj,"exact_coords",nothing))
        prod(big.(length.(coords));init=big(1))==obj["n"] || throw(ArgumentError("grid counts disagree"))
    end
end

function _visual_module_source_obj(M;max_vertices)
    Base.@nospecialize M
    MD=getfield(parentmodule(@__MODULE__),:Modules)
    M isa MD.PModule || throw(ArgumentError("visual module sources require a finite PModule"))
    _visual_source_vertex_budget(nvertices(M.Q),max_vertices)
    MD.check_module_functoriality(M;throw=true)
    edges=sort!(collect(M.edge_maps);by=first)
    return Dict("kind"=>"CoordinatePModule","schema_version"=>1,
        "basis_convention"=>"stored_coordinates","poset"=>_poset_obj(M.Q),
        "field"=>visual_data_to_json(M.field),"dimensions"=>copy(M.dims),
        "edges"=>[Dict("source"=>u,"target"=>v,"matrix"=>visual_data_to_json(A)) for ((u,v),A) in edges])
end

function _visual_module_source_from_obj(obj;max_vertices)
    _visual_data_keys(obj,("kind","schema_version","basis_convention","poset","field","dimensions","edges"),"module source")
    obj["kind"]=="CoordinatePModule" && obj["schema_version"]===1 && obj["basis_convention"]=="stored_coordinates" ||
        throw(ArgumentError("unsupported coordinate module source schema"))
    _visual_source_check_poset_budget(obj["poset"],max_vertices)
    P=_parse_poset_from_obj(obj["poset"])
    _visual_data_canonical_json(_poset_obj(P))==_visual_data_canonical_json(obj["poset"]) ||
        throw(ArgumentError("source poset differs from its canonical owned representation"))
    field=visual_data_from_json(obj["field"])
    field isa AbstractCoeffField || throw(ArgumentError("source field is not a coefficient field"))
    dims=obj["dimensions"]
    dims isa AbstractVector && length(dims)==nvertices(P) &&
        all(v->v isa Integer && !(v isa Bool) && 0<=v<=typemax(Int),dims) || throw(ArgumentError("invalid source dimensions"))
    K=coeff_type(field); edges=Dict{Tuple{Int,Int},AbstractMatrix{K}}()
    obj["edges"] isa AbstractVector || throw(ArgumentError("module source edges must be an array"))
    previous=(0,0)
    for edge in obj["edges"]
        _visual_data_keys(edge,("source","target","matrix"),"module source edge")
        u,v=edge["source"],edge["target"]
        all(i->i isa Integer && !(i isa Bool) && 1<=i<=nvertices(P),(u,v)) || throw(ArgumentError("invalid module edge labels"))
        key=(Int(u),Int(v)); key>previous || throw(ArgumentError("module edges must be sorted and unique"));previous=key
        A=visual_data_from_json(edge["matrix"])
        A isa AbstractMatrix{K} || throw(ArgumentError("source matrix coefficient type disagrees with its field"))
        edges[key]=A
    end
    MD=getfield(parentmodule(@__MODULE__),:Modules)
    MD.check_module_data(P,Int.(dims),edges;throw=true)
    typed_edges=if isempty(edges)
        Dict{Tuple{Int,Int},Matrix{K}}()
    else
        T=typeof(first(values(edges)))
        all(A->typeof(A)===T,values(edges)) || throw(ArgumentError("module source matrices must use one declared storage representation"))
        Dict{Tuple{Int,Int},T}(edges)
    end
    M=MD.PModule{K}(P,Int.(dims),typed_edges;field)
    MD.check_module_functoriality(M;throw=true)
    return M
end

function _visual_owned_source_payload(savefn,object)
    return mktemp() do path,io
        close(io);savefn(path,object)
        JSON3.read(read(path,String))
    end
end

function _visual_owned_source_restore(loadfn,payload)
    return mktemp() do path,io
        write(io,_visual_data_canonical_json(payload));close(io)
        loadfn(path)
    end
end

# The numerical view owns its matrices and field. Reuse the classifier
# grammar alone, without inventing a field or diagram for those records.
function _visual_classifier_text(enc)
    pi = enc.pi
    grid = EncodingCore._grid_classifier(pi)
    buf = IOBuffer()
    if grid !== nothing && _fenc_cell_target(grid)
        _fenc_check_grid(grid,enc.P)
        _fenc_write_window(buf,nothing,grid,() -> println(buf,"\ntarget cells"))
    elseif pi isa CompiledEncoding && pi.pi isa _FencMap
        source = pi.pi.doc
        source isa FencDocument || return source.text
        source.target === :image && _fenc_limit("a classifier on the image requires its quotient diagram")
        # A change of field may have retained a classifier from an exact file.
        input = IOBuffer()
        write_fenc(input,source)
        seekstart(input)
        println(buf,_fenc_record(input))
        _fenc_record(input) # coefficient field
        while true
            record = _fenc_record(input)
            first(split(record)) == "diagram" && break
            println(buf,record)
        end
    else
        order,_,_ = _fringe_export_order(enc.P)
        _fenc_write_classifier(buf,nothing,pi,enc.presentation,order)
    end
    return String(take!(buf))
end

function _visual_encoding_source(enc,max_vertices)
    _visual_source_vertex_budget(nvertices(enc.P),max_vertices)
    if enc.M isa _FencModule
        buf = IOBuffer()
        write_fenc(buf,enc)
    else
        M = materialize_module(enc.M)
        M.Q === enc.P || throw(ArgumentError("encoding and module have different targets"))
        if M.field isa RealField
            return Dict("source_kind"=>"numerical_encoding","classifier"=>_visual_classifier_text(enc),
                        "module"=>_visual_module_source_obj(M;max_vertices))
        end
        # Store the actual coordinates of every map, even when the original
        # lazy construction could also be written as a quotient presentation.
        buf = IOBuffer()
        write_fenc(buf,EncodingResult(enc.P,M,enc.pi;presentation=enc.presentation,opts=enc.opts))
    end
    payload = Dict("source_kind"=>"encoding","fenc"=>String(take!(buf)))
    # Fenc records the diagram in its chosen bases. Support IDs belong to
    # the retained presentation, which cannot be inferred from those maps.
    H = encoding_presentation(enc)
    if H !== nothing
        fringe = IOBuffer()
        write_fringe(fringe,H)
        payload["fringe"] = String(take!(fringe))
    end
    return payload
end

function _visual_exact_encoding(p,max_vertices)
    has_fringe = haskey(p,"fringe")
    keys = has_fringe ? ("source_kind","fenc","fringe") : ("source_kind","fenc")
    _visual_data_keys(p,keys,"encoding source payload")
    d = read_fenc(IOBuffer(p["fenc"]))
    _visual_source_vertex_budget(_fenc_size(d),max_vertices)
    enc = _fenc_result(d;max_regions=max_vertices)
    has_fringe || return enc
    f = read_fringe(IOBuffer(p["fringe"]);validation=:syntax)
    f.domain === :finite && f.field == d.field ||
        throw(ArgumentError("a retained presentation requires the diagram's field and finite order"))
    _visual_source_vertex_budget(_fringe_nvertices(f.order),max_vertices)
    spec = _fringe_checked(f)
    FiniteFringe._result_posets_equal(enc.P,_fringe_poset(spec.order)) ||
        throw(ArgumentError("the retained presentation and diagram have different labelled orders"))
    # Different bases can describe the same spaces. Check necessary
    # invariants without populating the diagram's module cache.
    data = (; doc=f, spec)
    for v in 1:nvertices(enc.P)
        _fenc_fringe_rank(data,v,v) == Modules.dim_at(enc.M,v) ||
            throw(ArgumentError("retained presentation disagrees with the dimension at vertex $v"))
    end
    for (u,v) in FiniteFringe.cover_edges(enc.P)
        a,b = _fenc_endpoints(enc.M,u,v)
        _fenc_fringe_rank(data,u,v) == _fenc_target_rank(d,a,b) ||
            throw(ArgumentError("retained presentation disagrees with the rank on cover $u to $v"))
    end
    H = _fringe_native(f,spec,enc.P)
    return EncodingResult(enc.P,enc.M,enc.pi;H,presentation=d,opts=enc.opts)
end

function _visual_numeric_encoding(p,max_vertices)
    _visual_data_keys(p,("source_kind","classifier","module"),"numerical source")
    M = _visual_module_source_from_obj(p["module"];max_vertices)
    M.field isa RealField || throw(ArgumentError("expected numerical coefficient field"))
    text = p["classifier"]
    io = IOBuffer(text)
    source = _fenc_read_classifier(io,_fenc_domain(io),true)
    source.target === :image && _fenc_error("a numerical view requires an independent classifier")
    _fringe_record(io) === nothing || _fenc_error("unexpected record after classifier")
    _visual_source_vertex_budget(_fenc_size(source),max_vertices)
    P,pi = _fenc_target_and_map(merge(source,(;text)),max_vertices)
    FiniteFringe.poset_equal(P,M.Q) || throw(ArgumentError("classifier and module have different targets"))
    if pi isa GridEncodingMap
        pi = GridEncodingMap(M.Q,pi.coords;orientation=pi.orientation,integer_axes=pi.integer_axes)
    end
    return EncodingResult(M.Q,M,EncodingCore.compile_encoding(M.Q,pi);
                          opts=EncodingOptions(;field=M.field))
end

"""
    Serialization.visual_source_to_json(object; max_vertices=10_000)

Save a supported source as canonical owned JSON text, independently of a view.
Finite modules retain their labelled poset, coefficient field and every cover
matrix in the original stalk bases. Exact encodings store a Fenc document
and, when present, a separate finite Fringe presentation for support selection.
Numerical encodings store the classifier and the coordinate module.
Ordinary diagrams reuse their full owned result format. Runtime
caches, callbacks and construction workspaces are excluded.
"""
function visual_source_to_json(object;max_vertices=10_000)
    Base.@nospecialize object
    _visual_source_vertex_budget(0,max_vertices)
    MD=getfield(parentmodule(@__MODULE__),:Modules)
    OP=_persistence_owner()
    payload=if object isa MD.PModule
        Dict("source_kind"=>"pmodule","module"=>_visual_module_source_obj(object;max_vertices))
    elseif object isa EncodingResult
        _visual_encoding_source(object,max_vertices)
    elseif object isa OP.PersistenceDiagram
        Dict("source_kind"=>"persistence_diagram","diagram"=>_visual_owned_source_payload(save_persistence_diagram_json,object))
    elseif object isa OP.ExtendedPersistenceDiagram
        Dict("source_kind"=>"extended_persistence","diagram"=>_visual_owned_source_payload(save_extended_persistence_json,object))
    else
        throw(ArgumentError("no owned visual source format for $(typeof(object)); supported sources are PModule, EncodingResult, PersistenceDiagram and ExtendedPersistenceDiagram"))
    end
    return _visual_data_canonical_json(Dict("kind"=>"VisualSource","schema_version"=>1,"payload"=>payload))
end

"""
    Serialization.visual_source_from_json(text; max_vertices=10_000)

Restore a supported mathematical source, checking its owned schema, field,
labelled poset, matrix shapes and cover-path independence. Encoding sources preserve
the classifier and the saved coordinate bases.
"""
function visual_source_from_json(text::AbstractString;max_vertices=10_000)
    try
        _visual_source_vertex_budget(0,max_vertices)
        obj=JSON3.read(text)
        _visual_data_keys(obj,("kind","schema_version","payload"),"visual source")
        obj["kind"]=="VisualSource" && obj["schema_version"]===1 || throw(ArgumentError("unsupported visual source schema"))
        p=obj["payload"]
        p isa AbstractDict && haskey(p,"source_kind") || throw(ArgumentError("source payload lacks its kind"))
        if p["source_kind"]=="pmodule"
            _visual_data_keys(p,("source_kind","module"),"module source payload")
            return _visual_module_source_from_obj(p["module"];max_vertices)
        elseif p["source_kind"]=="encoding"
            return _visual_exact_encoding(p,max_vertices)
        elseif p["source_kind"]=="numerical_encoding"
            return _visual_numeric_encoding(p,max_vertices)
        elseif p["source_kind"]=="persistence_diagram"
            _visual_data_keys(p,("source_kind","diagram"),"persistence source payload")
            return _visual_owned_source_restore(load_persistence_diagram_json,p["diagram"])
        elseif p["source_kind"]=="extended_persistence"
            _visual_data_keys(p,("source_kind","diagram"),"extended persistence source payload")
            return _visual_owned_source_restore(load_extended_persistence_json,p["diagram"])
        end
        throw(ArgumentError("unsupported source kind $(p["source_kind"])"))
    catch err
        err isa InterruptException && rethrow()
        err isa ArgumentError && rethrow()
        throw(ArgumentError("invalid visual source: $(sprint(showerror,err))"))
    end
end

"""SHA-256 content identity of the canonical owned source, independent of runtime caches."""
visual_source_identity(object;kwargs...)=bytes2hex(SHA.sha256(codeunits(visual_source_to_json(object;kwargs...))))
