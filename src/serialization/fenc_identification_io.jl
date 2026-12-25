# The optional companion is self-contained. Endpoint records are Fenc,
# including the bases against which each matrix was checked.
"""
    encoding_requirements(enc; method=:auto, max_cells=250_000)

Inspect the size and available computation paths before expanding an encoding.
`source_cells` counts cells before assignment, when known. `max_regions`
is the active Fenc diagram limit. `within_limit` checks the vertex count.
The coarsening path is `:constant_grid`, `:constant`, `:chain`, `:grid`,
`:joins`, `:fringe` or `:module`. For constant, chain and grid reductions, `coarsened_vertices`
gives the resulting size. For grids, `coarsened_axes` lists the new widths.
`table_runs` counts the runs required for a finite identity classifier.
Cell classifiers need zero runs. When the number of runs in a composed
grid assignment is unknown, `table_runs` and, under a finite `max_cells`,
`coarsening_within_limit` are `nothing`. For a product of chains,
`local_betti` indicates that the local formula applies, subject to
the size of each predecessor cube.

Inspect `serialization.fenc` and `serialization.companion` for the original
generator coordinates and steps retained on reopening. These describe the
contents of successful writes. Field, classifier and size limits still apply.
"""
function encoding_requirements(enc::EncodingResult; method::Symbol=:auto, max_cells=_DEFAULT_MAX_CELLS)
    computation = FiniteEncodings._computation_requirements(enc, method, max_cells)
    retained = FiniteEncodings._generator_retention(enc)
    fenc = (; generator_coordinates=retained.original, quotient=retained.quotient,
            cell_transport=retained.implicit_step, retains_steps=false)
    companion = (; generator_coordinates=retained.generators,
                 retains_steps=retained.steps || retained.implicit_step)
    serialization = (; generator_coordinates=retained.generators, fenc, companion,
                     companion_for_coordinates=retained.generators && !retained.original,
                     companion_for_steps=retained.steps)
    return (; computation..., serialization, original_fenc=retained.has_model)
end

function _endpoint_text(enc,max_cells)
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
function _endpoint_text(pi::_JointClassifier,max_cells)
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

# Reclassification usually changes only the rule for assigning labels.
# Keep one copy of the sparse presentation in this case.
function _next_record(prev,e,max_cells)
    if e.link.mode === :quotient
        a,b = _original_model(prev),_original_model(e)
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
                              max_regions=10_000,max_cells=_DEFAULT_MAX_CELLS)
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
        _encoding_error("invalid identification record, expected $(join(names,", "))")
end
_identification_int(v) = v isa Int && !(v isa Bool) && v>=0
function _read_endpoint(s,max_regions,max_cells)
    s isa AbstractString || _encoding_error("expected an embedded Fenc document")
    return _encoding_result(read_fenc(IOBuffer(s);max_cells);max_regions)
end

function _read_record(x,prev,mode,max_regions,max_cells)
    x isa AbstractString && return _read_endpoint(x,max_regions,max_cells)
    _identification_keys(x,(:classifier,:contractions))
    d = _original_model(prev)
    mode === :quotient && d !== nothing && d.diagram === :quotient &&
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
    return _quotient_encoding(d,cl,max_regions,cl === :collapse ? steps : nothing,max_cells)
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
        source = _read_endpoint(data.source,max_regions,max_cells)
        prev = source
        path = EncodingResult[]
        for s in data.steps
            _identification_keys(s,(:mode,:reversed,:witness,:target))
            s.mode in ("coarsening","pullback","encoding","quotient") && s.reversed isa Bool ||
                _encoding_error("invalid identification step")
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
