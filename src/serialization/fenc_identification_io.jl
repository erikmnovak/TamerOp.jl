# The optional companion is self-contained. Endpoint records are Fenc,
# including the bases against which each matrix was checked.
function _endpoint_text(enc,max_cells)
    io = IOBuffer()
    write_fenc(io,enc;max_cells)
    return String(take!(io))
end
function _endpoint_text(d::FencDocument,max_cells)
    io = IOBuffer()
    write_fenc(io,d)
    return String(take!(io))
end

# An auxiliary classifier carries no diagram data. A zero diagram makes
# it independently readable, retaining the original vertex order.
function _endpoint_text(pi::_JointClassifier,max_cells)
    P = EncodingCore.encoding_poset(pi)
    _refinement_limit(nvertices(P),max_cells,"max_cells")
    order = first(_fringe_export_order(P))
    io = IOBuffer()
    _fenc_write_classifier(io,QQField(),pi,nothing,order)
    println(io,"diagram constant 0")
    return String(take!(io))
end

function _write_witness(w,max_cells)
    matrices = get(w,:grades,get(w,:bases,nothing))
    entries = matrices === nothing ? nothing :
        [(size=size(M,1),values=[_fringe_text(x) for x in vec(M)]) for M in matrices]
    refinement = haskey(w,:refinement) ? _endpoint_text(w.refinement,max_cells) : nothing
    return (;labels=get(w,:labels,nothing),grades=haskey(w,:grades),matrices=entries,refinement)
end

# Reclassification usually changes only the rule for assigning labels.
# Keep one copy of the sparse presentation in this case.
function _next_record(prev,e,max_cells)
    if e.link.mode === :quotient
        a,b = _original_fenc(prev),_original_fenc(e)
        if a.parameters == b.parameters && a.domain === b.domain &&
           all(_same_tests(x,y) for (x,y) in zip(a.axes,b.axes))
            return (classifier=String(b.classifier),
                    contractions=[[k,box...] for (k,box) in b.contractions])
        end
    end
    return _endpoint_text(e,max_cells)
end

"""
    write_identification(path_or_io, t; max_regions=10_000, max_cells=250_000)

Write a checked, self-contained companion with the source, transformations
and final encoding. Pass an identification or its resulting encoding.
Ordinary `write_fenc` files remain independent of this companion.
"""
function write_identification(io::IO,t::EncodingIdentification;
                              max_regions=10_000,max_cells=_FENC_MAX_CELLS)
    check_identification(t;throw=true,max_regions,max_cells)
    source = _endpoint_text(t.source,max_cells)
    steps = [(mode=String(e.link.mode),reversed=e.link.reversed,
              witness=_write_witness(e.link.witness,max_cells),
              target=_next_record(e.link.previous,e,max_cells)) for e in t.path]
    JSON3.write(io,(format="TamerOp.identification",version=1,source=source,steps=steps))
    return nothing
end
write_identification(io::IO,e::EncodingResult;kw...) = write_identification(io,identification(e);kw...)
function write_identification(path::AbstractString,t;kw...)
    io = IOBuffer()
    write_identification(io,t;kw...)
    write(path,take!(io))
    return nothing
end

function _identification_keys(x,names)
    x isa JSON3.Object && length(keys(x)) == length(names) && all(k -> haskey(x,k),names) ||
        _fenc_error("invalid identification record, expected $(join(names,", "))")
end
_identification_int(v) = v isa Int && !(v isa Bool) && v>=0
function _read_endpoint(s,max_regions,max_cells)
    s isa AbstractString || _fenc_error("expected an embedded Fenc document")
    return _fenc_result(read_fenc(IOBuffer(s);max_cells);max_regions)
end

function _read_record(x,prev,mode,max_regions,max_cells)
    x isa AbstractString && return _read_endpoint(x,max_regions,max_cells)
    _identification_keys(x,(:classifier,:contractions))
    d = _original_fenc(prev)
    mode === :quotient && d !== nothing && d.diagram === :quotient &&
        x.classifier in ("cuts","joins","collapse") && x.contractions isa AbstractVector ||
        _fenc_error("expected a quotient reclassification")
    steps = Tuple{Symbol,UnitRange{Int},UnitRange{Int}}[]
    for box in x.contractions
        box isa AbstractVector && length(box)==5 && all(_identification_int,box) &&
            box[1] in (1,2) || _fenc_error("invalid contraction record")
        k,l,r,u,v = box
        push!(steps,(k==1 ? :x : :y,l:r,u:v))
    end
    cl = Symbol(x.classifier)
    cl === :collapse || isempty(steps) || _fenc_error("unexpected contractions")
    return _quotient_encoding(d,cl,max_regions,cl === :collapse ? steps : nothing,max_cells)
end

function _read_witness(x,F,max_regions,max_cells)
    _identification_keys(x,(:labels,:grades,:matrices,:refinement))
    x.grades isa Bool || _fenc_error("expected a Boolean for grades")
    w = (;)
    if x.labels !== nothing
        x.labels isa AbstractVector && all(_identification_int,x.labels) ||
            _fenc_error("expected a list of vertex numbers")
        w = (labels=collect(Int,x.labels),)
    end
    if x.refinement !== nothing
        R = _read_endpoint(x.refinement,max_regions,max_cells)
        w = (;w...,refinement=R)
    end
    if x.matrices !== nothing
        x.matrices isa AbstractVector || _fenc_error("expected a list of matrices")
        _refinement_limit(length(x.matrices),max_regions,"max_regions")
        K = coeff_type(F)
        bases = Matrix{K}[]
        for m in x.matrices
            _identification_keys(m,(:size,:values))
            n = m.size
            _identification_int(n) && m.values isa AbstractVector &&
                widen(n)*n == length(m.values) && all(x -> x isa AbstractString,m.values) ||
                _fenc_error("invalid matrix record")
            push!(bases,reshape(K[_fringe_scalar(F,v) for v in m.values],n,n))
        end
        w = x.grades ? (;w...,grades=bases) : (;w...,bases=bases)
    elseif x.grades
        _fenc_error("missing matrices at source grades")
    end
    return w
end

"""
    read_identification(path_or_io; max_regions=10_000, max_cells=250_000)

Reopen an identification and verify its steps in their original direction.
Obtain the restored encodings with `identification_source` and
`identification_target`. All documents are embedded. No paths are followed.
"""
function read_identification(io::IO;max_regions=10_000,max_cells=_FENC_MAX_CELLS)
    return _fenc_call() do
        data = JSON3.read(read(io,String))
        _identification_keys(data,(:format,:version,:source,:steps))
        data.format == "TamerOp.identification" && data.version === 1 &&
            data.steps isa AbstractVector || _fenc_error("invalid identification header")
        source = _read_endpoint(data.source,max_regions,max_cells)
        prev = source
        path = EncodingResult[]
        for s in data.steps
            _identification_keys(s,(:mode,:reversed,:witness,:target))
            s.mode in ("coarsening","pullback","encoding","quotient") && s.reversed isa Bool ||
                _fenc_error("invalid identification step")
            mode = Symbol(s.mode)
            e = _read_record(s.target,prev,mode,max_regions,max_cells)
            w = _read_witness(s.witness,Results._coefficient_field(prev),max_regions,max_cells)
            prev = _checked_step(prev,e,mode,w,s.reversed,max_regions,max_cells)
            push!(path,prev)
        end
        return EncodingIdentification(source,path)
    end
end
read_identification(path::AbstractString;kw...) = open(io -> read_identification(io;kw...),path,"r")
