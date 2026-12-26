# The optional companion is self-contained. Endpoint records are Fenc,
# including the bases against which each matrix was checked.
function _endpoint_text(enc::EncodingResult,max_cells)
    io = IOBuffer()
    write_fenc(io,enc;max_cells)
    return String(take!(io))
end
function _endpoint_text(d::_Presentation,max_cells)
    io = IOBuffer()
    write_fenc(io,d)
    return String(take!(io))
end

# An auxiliary classifier carries no diagram data. A zero diagram makes
# it independently readable, retaining the original vertex order.
function _endpoint_text(pi,max_cells)
    P = EncodingCore.encoding_poset(pi)
    _refinement_limit(nvertices(P),max_cells,"max_cells")
    order = first(_fringe_export_order(P))
    io = IOBuffer()
    _fenc_write_classifier(io,QQField(),pi,order)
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

function _next_record(target, max_cells)
    target isa EncodingResult && return _endpoint_text(target, max_cells)
    return (classifier=String(target.classifier),
            contractions=[[k, box...] for (k, box) in target.contractions])
end

"""
    write_identification(path_or_io, t; max_regions=10_000, max_cells=250_000)

Write a checked, self-contained companion with the source, transformations
and final encoding. Pass an identification or its resulting encoding.
Ordinary `write_fenc` files remain independent of this companion.
"""
function write_identification(io::IO,t::EncodingIdentification;
                              max_regions=10_000,max_cells=_DEFAULT_MAX_CELLS)
    check_identification(t;throw=true,max_regions,max_cells)
    source = _endpoint_text(identification_source(t), max_cells)
    steps = [(mode=String(s.mode), reversed=s.reversed,
              witness=_write_witness(s.witness, max_cells),
              target=_next_record(s.target, max_cells)) for s in _identification_steps(t)]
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
        _encoding_error("invalid identification record, expected $(join(names,", "))")
end
_identification_int(v) = v isa Int && !(v isa Bool) && v>=0
function _read_endpoint(s,max_regions,max_cells)
    s isa AbstractString || _encoding_error("expected an embedded Fenc document")
    return _encoding_result(read_fenc(IOBuffer(s);max_cells);max_regions)
end

function _read_record(x, max_regions, max_cells)
    x isa AbstractString && return _read_endpoint(x,max_regions,max_cells)
    _identification_keys(x,(:classifier,:contractions))
    x.classifier in ("cuts","joins","collapse") && x.contractions isa AbstractVector ||
        _encoding_error("expected a quotient reclassification")
    steps = Tuple{Symbol,UnitRange{Int},UnitRange{Int}}[]
    for box in x.contractions
        box isa AbstractVector && length(box)==5 && all(_identification_int,box) &&
            box[1] in (1,2) || _encoding_error("invalid contraction record")
        k,l,r,u,v = box
        push!(steps,(k==1 ? :x : :y,l:r,u:v))
    end
    cl = Symbol(x.classifier)
    cl === :collapse || isempty(steps) || _encoding_error("unexpected contractions")
    return (; classifier=cl, contractions=cl === :collapse ? steps : nothing)
end

function _read_witness(x,F,max_regions,max_cells)
    _identification_keys(x,(:labels,:grades,:matrices,:refinement))
    x.grades isa Bool || _encoding_error("expected a Boolean for grades")
    w = (;)
    if x.labels !== nothing
        x.labels isa AbstractVector && all(_identification_int,x.labels) ||
            _encoding_error("expected a list of vertex numbers")
        w = (labels=collect(Int,x.labels),)
    end
    if x.refinement !== nothing
        R = _read_endpoint(x.refinement,max_regions,max_cells)
        w = (;w...,refinement=R)
    end
    if x.matrices !== nothing
        x.matrices isa AbstractVector || _encoding_error("expected a list of matrices")
        _refinement_limit(length(x.matrices),max_regions,"max_regions")
        K = coeff_type(F)
        bases = Matrix{K}[]
        for m in x.matrices
            _identification_keys(m,(:size,:values))
            n = m.size
            _identification_int(n) && m.values isa AbstractVector &&
                widen(n)*n == length(m.values) && all(x -> x isa AbstractString,m.values) ||
                _encoding_error("invalid matrix record")
            push!(bases,reshape(K[_fringe_scalar(F,v) for v in m.values],n,n))
        end
        w = x.grades ? (;w...,grades=bases) : (;w...,bases=bases)
    elseif x.grades
        _encoding_error("missing matrices at source grades")
    end
    return w
end

function _read_step(s, F, max_regions, max_cells)
    _identification_keys(s, (:mode, :reversed, :witness, :target))
    s.mode in ("coarsening", "pullback", "encoding", "quotient") && s.reversed isa Bool ||
        _encoding_error("invalid identification step")
    target = _read_record(s.target, max_regions, max_cells)
    witness = _read_witness(s.witness, F, max_regions, max_cells)
    return (; mode=Symbol(s.mode), s.reversed, target, witness)
end

"""
    read_identification(path_or_io; max_regions=10_000, max_cells=250_000)

Reopen an identification and verify its steps in their original direction.
Obtain the restored encodings with `identification_source` and
`identification_target`. All documents are embedded. No paths are followed.
"""
function read_identification(io::IO;max_regions=10_000,max_cells=_DEFAULT_MAX_CELLS)
    return _encoding_call() do
        data = JSON3.read(read(io,String))
        _identification_keys(data,(:format,:version,:source,:steps))
        data.format == "TamerOp.identification" && data.version === 1 &&
            data.steps isa AbstractVector || _encoding_error("invalid identification header")
        source = _read_endpoint(data.source, max_regions, max_cells)
        F = Results._coefficient_field(source)
        steps = (_read_step(s, F, max_regions, max_cells) for s in data.steps)
        return _restore_identification(source, steps, max_regions, max_cells)
    end
end
read_identification(path::AbstractString;kw...) = open(io -> read_identification(io;kw...),path,"r")
