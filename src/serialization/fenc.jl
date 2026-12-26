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

_fenc_header(io) = _encoding_call(() -> _fenc_preamble(io))

function _fenc_assignment(line, key, n, target)
    tokens = _fringe_list(line,key)
    isempty(tokens) && !occursin('(',line) && _encoding_error("expected a list after $key")
    function run(token)
        if occursin("..", token)
            target !== nothing && target.labels === nothing ||
                _encoding_error("expected numbered labels")
            span = _fringe_span(token, target.n)
            return first(span), length(span), true
        end
        item = split(token, '*')
        length(item) in (1,2) || _encoding_error("malformed repetition")
        copies = length(item) == 1 ? 1 : _fringe_nat(item[2])
        v = target === nothing ? _fringe_nat(item[1]) : _fringe_vertex(target, item[1])
        return v, copies, false
    end
    a = _Assignment(run(token) for token in tokens)
    n === nothing || length(a) == n || _encoding_error("expected $n entries in $key")
    return a
end

# Parse only the records belonging to the classifier. Both numerical
# views and full documents use the same checked construction.
function _fenc_read_classifier(io, domain, strict)
    validation = strict ? :strict : :syntax
    finite = domain === :finite
    params, source = finite ? (String[], _fringe_order(_fringe_read_order(io), validation)) :
                              _fenc_parameters(io, domain)
    target, _ = _fenc_select(io, "target", (:source, :cells, :image); default=:declared)
    order, generated = target === :declared ? _fenc_declared(io, validation) : (nothing, false)
    cl, _ = _fenc_select(io, "classifier", (:identity, :table, :cuts, :regions, :joins, :collapse))
    axes = _CutAxis[]
    lists = _Assignment[]
    cases = _RegionCase[]
    contractions = _Contraction[]
    if !finite && cl in (:cuts, :joins, :collapse)
        for (name, axis) in zip(params, source)
            push!(axes, _fenc_axis(io, name, axis))
        end
    end
    if target === :declared
        if cl === :regions
            _fenc_cases!(io, order, params, cases)
        else
            _fenc_assignments!(io, order, lists)
        end
    elseif cl === :collapse
        length(axes) == 2 || _encoding_error("expected two axes for contractions")
        for _ in 1:_fenc_count(io, "contracts")
            axis, a, b = _fenc_tokens(_fenc_record(io), 3)
            dir = findfirst(==(axis), params)
            dir === nothing && _encoding_error("unknown contraction direction")
            x, y = _fringe_span(a, axes[1].size), _fringe_span(b, axes[2].size)
            push!(contractions, (dir, (first(x), last(x), first(y), last(y))))
        end
    end
    return _build_classifier(domain, params, source, target, order, cl;
                             axes, assignments=lists, cases, contractions, generated, strict)
end

function _fenc_parse(bytes, strict, limit)
    io = IOBuffer(bytes; read=true, write=false)
    domain, F = _fenc_preamble(io)
    c = _fenc_read_classifier(io, domain, strict)
    dg, args = _fenc_select(io, "diagram", (:matrices, :constant, :fringe, :quotient))
    data = if dg === :quotient
        _fenc_quotient(io, F)
    elseif dg === :constant
        _ConstantDiagram{coeff_type(F)}(_fringe_nat(only(args)))
    else
        c.order === nothing && _encoding_error("expected a target order for $dg")
        dg === :matrices ? _fenc_matrices(io, F, c.order, strict) :
                           _fenc_fringe(io, F, c.order, strict)
    end
    _fringe_record(io) === nothing || _encoding_error("unexpected record after diagram")
    return FencDocument(_assemble_model(c, data, limit), bytes)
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
