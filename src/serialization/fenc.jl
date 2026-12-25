"""
    FencDocument

A finite encoding read by `read_fenc`. Use `describe` to inspect the forms
and target size, `rank_map(doc, x, y)` for ordered grades and
`TamerOp.Advanced.locate(doc, x)` for a file label. Treat the parsed data as
read-only. Use `encode(doc)` to work with the encoding in TamerOp.
"""
struct FencDocument{M<:_Model} <: _Presentation
    model::M
    bytes::Vector{UInt8}
end

FiniteEncodings._model(d::FencDocument) = getfield(d, :model)
@inline function Base.getproperty(d::FencDocument, name::Symbol)
    name === :bytes && return getfield(d, :bytes)
    return getproperty(_model(d), name)
end
Base.propertynames(d::FencDocument, private::Bool=false) =
    (:bytes, propertynames(_model(d), private)...)

function Base.show(io::IO, d::FencDocument)
    print(io, "FencDocument(", d.domain, ", ", d.classifier, ", ", d.diagram,
          ", vertices=", describe(d).vertices, ", validated=", d.validated, ")")
end

function _fenc_record(io)
    line = _fringe_record(io, true)
    isnothing(line) && _encoding_error("unexpected end of file")
    return line
end
function _fenc_tokens(line, n)
    a = split(line)
    length(a) == n || _encoding_error("expected $n fields in '$line'")
    return a
end
function _fenc_count(io, key)
    a = _fringe_words(_fenc_record(io), key)
    length(a) == 1 || _encoding_error("expected one count after $key")
    return _fringe_nat(only(a))
end
function _fenc_select(io, key, forms; default=nothing)
    args = _fringe_words(_fenc_record(io), key)
    isempty(args) && default !== nothing && return default, String[]
    !isempty(args) && occursin(r"^[a-z][a-z0-9-]*(\.[a-z][a-z0-9-]*)*$", args[1]) ||
        _encoding_error("invalid $key selector")
    i = findfirst(s -> String(s) == args[1], forms)
    i === nothing && _unsupported("unknown $key selector $(args[1])")
    length(args) == (forms[i] === :constant ? 2 : 1) || _encoding_error("wrong number of arguments for $key")
    return forms[i], args[2:end]
end
_fenc_domain(io) = first(_fenc_select(io, "fenc", (:lattice, :product, :finite); default=:real))
function _fenc_preamble(io)
    domain = _fenc_domain(io)
    fs = _fringe_words(_fenc_record(io), "field")
    F = fs == ["Q"] ? QQField() :
        length(fs) == 2 && fs[1] == "Fp" ? PrimeField(_fringe_nat(fs[2])) :
        _encoding_error("expected field Q or field Fp p")
    return domain, F
end
function _fenc_assignment(line, key, n, target)
    tokens = _fringe_list(line,key)
    isempty(tokens) && !occursin('(',line) && _encoding_error("expected a list after $key")
    a = _Assignment(Int[],Int[],BitVector())
    pos = 0
    for s in tokens
        range = occursin("..",s)
        if range
            target !== nothing && target.labels === nothing || _encoding_error("expected numbered labels")
            span = _fringe_span(s,target.n)
            v, copies = first(span), length(span)
        else
            item = split(s,'*')
            length(item) in (1,2) || _encoding_error("malformed repetition")
            copies = length(item)==1 ? 1 : _fringe_nat(item[2])
            v = target === nothing ? _fringe_nat(item[1]) : _fringe_vertex(target,item[1])
        end
        0 < copies <= n-pos || _encoding_error("invalid $key length or repetition")
        pos += copies
        push!(a.ends,pos)
        push!(a.first,v)
        push!(a.ranges,range)
    end
    pos == n || _encoding_error("expected $n entries in $key")
    return a
end

# The domain, target and classifier are independent of the coefficient
# field. Image classifiers additionally require the quotient below.
function _fenc_read_classifier(io,domain,strict)
    validation = strict ? :strict : :syntax
    finite = domain === :finite
    src = finite ? _fringe_read_order(io) : nothing
    params, Q = finite ? (String[], _fringe_order(src,validation)) : _fenc_parameters(io,domain)
    target, _ = _fenc_select(io,"target",(:source,:cells,:image); default=:declared)
    decl, P, generated = target === :declared ? _fenc_declared(io,validation) :
        target === :source ? (src,Q,false) : (nothing,nothing,false)
    cl, _ = _fenc_select(io,"classifier",(:identity,:table,:cuts,:regions,:joins,:collapse))
    planar = cl in (:joins,:collapse)
    allowed = finite ? (target === :source ? cl === :identity : target === :declared && cl === :table) :
        target === :declared ? cl === :cuts || (cl === :regions && all(a -> !a.integer, Q)) :
        target === :cells ? cl === :cuts : target === :image && planar && length(params)==2
    allowed || _encoding_error("incompatible source, target and classifier")
    axes = _CutAxis[]
    lists = _Assignment[]
    cases = _RegionCase[]
    contractions = _Contraction[]
    if cl === :cuts || planar
        axes = [_fenc_axis(io, name, axis) for (name,axis) in zip(params,Q)]
        sizes = [a.size for a in axes]
        grid = _product_order(sizes)
        if target === :cells
            P = grid
            decl = _FringeOrder(grid.n,["relations grid "*join(sizes,' ')])
        end
    end
    if target === :declared
        if cl === :regions
            _fenc_cases!(io, P, generated, params, Q, cases, strict)
        else
            _fenc_assignments!(io, finite ? Q : grid, P, generated, lists, strict)
        end
        if generated
            strict && _fringe_acyclic(P)
            decl = _fenc_declaration(decl.vertices, P)
        end
    elseif cl === :collapse
        for _ in 1:_fenc_count(io,"contracts")
            axis, a, b = _fenc_tokens(_fenc_record(io),3)
            dir = findfirst(==(axis),params)
            dir === nothing && _encoding_error("unknown contraction direction")
            x, y = _fringe_span(a,sizes[1]), _fringe_span(b,sizes[2])
            push!(contractions, (dir,(first(x),last(x),first(y),last(y))))
        end
    end
    names = decl !== nothing && decl.vertices isa Vector{String} ? decl.vertices : String[]
    return (;domain,parameters=params,source=Q,target,order=P,names,classifier=cl,axes,
            assignments=lists,cases,contractions,validated=strict), decl
end

function _fenc_parse(bytes, strict, limit)
    io = IOBuffer(bytes; read=true, write=false)
    domain, F = _fenc_preamble(io)
    c, decl = _fenc_read_classifier(io,domain,strict)
    dg, args = _fenc_select(io,"diagram",(:matrices,:constant,:fringe,:quotient))
    index = nothing
    if dg === :quotient
        c.target in (:cells,:image) && length(c.axes)==2 || _encoding_error("quotient requires a planar grid or its image")
        sizes = [a.size for a in c.axes]
        data = _fenc_quotient(io,F,sizes)
        strict && (index = _quotient_index(data,c.classifier,c.contractions,sizes,F,limit))
    else
        c.target === :image && _encoding_error("target image requires a quotient diagram")
        data = dg === :constant ? _fringe_nat(only(args)) :
               dg === :matrices ? _fenc_matrices(io,F,c.order,strict) :
               _fenc_fringe(io,F,decl,strict ? :strict : :syntax)
    end
    _fringe_record(io) === nothing || _encoding_error("unexpected record after diagram")
    model = _presentation(F, data; c..., index)
    return FencDocument(model, bytes)
end

"""
    read_fenc(path_or_io; validation=:strict, max_cells=250_000)

Read a Fenc encoding. Strict validation checks the classifier, order and diagram.
On a product of real or integer intervals, source queries use the declared
bounds and directions. Algebraic endpoints and thresholds are exact.
`max_cells` limits the fallback that visits every cell of a contraction. It does
not limit the number of labels in an implicit encoding. Use `nothing` to remove
that limit or `validation=:syntax` for inspection without global checks.
"""
function read_fenc(io::IO; validation::Symbol=:strict, max_cells=_DEFAULT_MAX_CELLS)
    validation in (:strict,:syntax) || _encoding_error("expected :strict or :syntax")
    _check_cell_budget(max_cells)
    return _encoding_call(() -> _fenc_parse(read(io), validation === :strict, max_cells))
end
read_fenc(path::AbstractString; kw...) = open(io->read_fenc(io;kw...),path,"r")

"""
    check_fenc(doc; throw=false, max_cells=250_000)

Recheck the stored records, including all mathematical conditions. A resource
limit or an unavailable decision procedure raises `UnsupportedFenc`.
"""
function check_fenc(d::_Presentation; throw::Bool=false, max_cells=_DEFAULT_MAX_CELLS)
    try
        if d isa _Model
            io = IOBuffer()
            _write_model(io,d)
            read_fenc(IOBuffer(take!(io));max_cells)
        else
            read_fenc(IOBuffer(d.bytes);max_cells)
        end
        return _serialization_report(:check_fenc,true)
    catch e
        (throw || !(e isa ArgumentError)) && rethrow()
        return _serialization_report(:check_fenc,false; issues=[sprint(showerror,e)])
    end
end
