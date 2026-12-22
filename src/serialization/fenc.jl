# Fenc documents and exact classifier records. The original bytes retain choices
# such as the ordering of generators, intermediate lists and redundant steps.
"""An unsupported Fenc selector, operation or resource requirement."""
struct UnsupportedFenc <: Exception
    reason::String
end
Base.showerror(io::IO, e::UnsupportedFenc) = print(io, "Fenc: ", e.reason)
_fenc_error(msg) = throw(ArgumentError("Fenc: $msg"))
_fenc_limit(msg) = throw(UnsupportedFenc(msg))
const _Cell = NTuple{2,Int}
const _Contract = NTuple{4,Int}
const _FencStepBox = Tuple{Int,_Contract}
const _FENC_MAX_CELLS = 250_000

function _fenc_cell_budget(limit)
    limit === nothing || (limit isa Int && limit > 0) ||
        _fenc_error("expected a positive max_cells or nothing")
    return limit
end

struct _FencAxis
    values::Union{Vector{QQ},Vector{_GradeValue}}
    strict::BitVector
    step::_GradeValue
    size::Int
    # Lattice predicates are normalized for lookup. Stored equality also
    # distinguishes an open cut at k from a closed cut at k+1.
    written_strict::BitVector
end
_FencAxis(values,strict,step,size) = _FencAxis(values,strict,step,size,strict)

# Several cases may name the same vertex. Keep the predicate text to write
# a new label without having to reconstruct the formula from its syntax tree.
struct _FencCase
    label::Int
    formula::String
    predicate::_FringeExpr
end

struct _Assignment
    ends::Vector{Int}
    first::Vector{Int}
    ranges::BitVector
end
function _fenc_run_value(a, k, i)
    a.first[k] + (a.ranges[k] ? i - (k == 1 ? 0 : a.ends[k-1]) - 1 : 0)
end
Base.getindex(a::_Assignment, i::Int) = _fenc_run_value(a,searchsortedfirst(a.ends,i),i)

"""
    FencDocument

A finite encoding read by `read_fenc`. Use `describe` to inspect the forms
and target size, `rank_map(doc, x, y)` for ordered grades and
`TamerOp.Advanced.locate(doc, x)` for a file label. Treat the parsed data as
read-only. Use `encode(doc)` to work with the encoding in TamerOp.
"""
struct FencDocument{F,D,I}
    field::F
    domain::Symbol
    parameters::Vector{String}
    source::Union{Vector{_GradeAxis},_FiniteGrades}
    target::Symbol
    order::Union{Nothing,_FiniteGrades}
    names::Vector{String}
    classifier::Symbol
    axes::Vector{_FencAxis}
    assignments::Vector{_Assignment}
    cases::Vector{_FencCase}
    contractions::Vector{_FencStepBox}
    diagram::Symbol
    data::D
    index::I
    bytes::Union{Nothing,Vector{UInt8}}
    validated::Bool
end
field(d::FencDocument) = d.field
_fenc_dimension(d) = d.domain === :finite ? nothing : length(d.parameters)
DataTypes.parameter_dim(d::FencDocument) = _fenc_dimension(d)
_fenc_size(d) = d.order === nothing ? d.index.count : d.order.n
"""
    fenc_summary(doc)

Inspect the source, target, classifier, diagram and validation status.
The `parameters` entry lists the type, direction and endpoints of each
coordinate in its original units. For a finite source it is `nothing`.
The size of an unchecked image target is unknown. This is also `describe(doc)`.
"""
function fenc_summary(d::FencDocument)
    parameters = d.domain === :finite ? nothing :
        [merge((; name=d.parameters[i]), _axis_description(a)) for (i,a) in enumerate(d.source)]
    return (; kind=:fenc, field=d.field, domain=d.domain, parameters,
        parameter_dim=DataTypes.parameter_dim(d), target=d.target, classifier=d.classifier,
        diagram=d.diagram, vertices=(!d.validated && d.order === nothing ? nothing : _fenc_size(d)),
        validated=d.validated)
end
describe(d::FencDocument) = fenc_summary(d)
function Base.show(io::IO, d::FencDocument)
    print(io, "FencDocument(", d.domain, ", ", d.classifier, ", ", d.diagram,
          ", vertices=", describe(d).vertices, ", validated=", d.validated, ")")
end

function _fenc_record(io)
    line = _fringe_record(io, true)
    isnothing(line) && _fenc_error("unexpected end of file")
    return line
end
function _fenc_tokens(line, n)
    a = split(line)
    length(a) == n || _fenc_error("expected $n fields in '$line'")
    return a
end
function _fenc_count(io, key)
    a = _fringe_words(_fenc_record(io), key)
    length(a) == 1 || _fenc_error("expected one count after $key")
    return _fringe_nat(only(a))
end
function _fenc_select(io, key, forms; default=nothing)
    args = _fringe_words(_fenc_record(io), key)
    isempty(args) && default !== nothing && return default, String[]
    !isempty(args) && occursin(r"^[a-z][a-z0-9-]*(\.[a-z][a-z0-9-]*)*$", args[1]) ||
        _fenc_error("invalid $key selector")
    i = findfirst(s -> String(s) == args[1], forms)
    i === nothing && _fenc_limit("unknown $key selector $(args[1])")
    length(args) == (forms[i] === :constant ? 2 : 1) || _fenc_error("wrong number of arguments for $key")
    return forms[i], args[2:end]
end
_fenc_domain(io) = first(_fenc_select(io, "fenc", (:lattice, :product, :finite); default=:real))
function _fenc_preamble(io)
    domain = _fenc_domain(io)
    fs = _fringe_words(_fenc_record(io), "field")
    F = fs == ["Q"] ? QQField() :
        length(fs) == 2 && fs[1] == "Fp" ? PrimeField(_fringe_nat(fs[2])) :
        _fenc_error("expected field Q or field Fp p")
    return domain, F
end
function _fenc_assignment(line, key, n, target)
    tokens = _fringe_list(line,key)
    isempty(tokens) && !occursin('(',line) && _fenc_error("expected a list after $key")
    a = _Assignment(Int[],Int[],BitVector())
    pos = 0
    for s in tokens
        range = occursin("..",s)
        if range
            target !== nothing && target.labels === nothing || _fenc_error("expected numbered labels")
            span = _fringe_span(s,target.n)
            v, copies = first(span), length(span)
        else
            item = split(s,'*')
            length(item) in (1,2) || _fenc_error("malformed repetition")
            copies = length(item)==1 ? 1 : _fringe_nat(item[2])
            v = target === nothing ? _fringe_nat(item[1]) : _fringe_vertex(target,item[1])
        end
        0 < copies <= n-pos || _fenc_error("invalid $key length or repetition")
        pos += copies
        push!(a.ends,pos)
        push!(a.first,v)
        push!(a.ranges,range)
    end
    pos == n || _fenc_error("expected $n entries in $key")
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
    allowed || _fenc_error("incompatible source, target and classifier")
    axes = _FencAxis[]
    lists = _Assignment[]
    cases = _FencCase[]
    contractions = _FencStepBox[]
    if cl === :cuts || planar
        axes = [_fenc_axis(io, name, axis) for (name,axis) in zip(params,Q)]
        sizes = [a.size for a in axes]
        grid = _fenc_grid(sizes)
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
            dir === nothing && _fenc_error("unknown contraction direction")
            x, y = _fringe_span(a,sizes[1]), _fringe_span(b,sizes[2])
            push!(contractions, (dir,(first(x),last(x),first(y),last(y))))
        end
    end
    names = decl !== nothing && decl.vertices isa Vector{String} ? decl.vertices : String[]
    return (;domain,parameters=params,source=Q,target,order=P,names,classifier=cl,axes,
            assignments=lists,cases,decl,contractions,index=nothing,validated=strict)
end

function _fenc_parse(bytes, strict, limit)
    io = IOBuffer(bytes; read=true, write=false)
    domain, F = _fenc_preamble(io)
    c = _fenc_read_classifier(io,domain,strict)
    dg, args = _fenc_select(io,"diagram",(:matrices,:constant,:fringe,:quotient))
    index = nothing
    if dg === :quotient
        c.target in (:cells,:image) && length(c.axes)==2 || _fenc_error("quotient requires a planar grid or its image")
        sizes = [a.size for a in c.axes]
        data = _fenc_quotient(io,F,sizes)
        if c.classifier === :joins && strict
            index = _fenc_joins(data)
        elseif c.classifier === :collapse && strict
            index = _fenc_collapse(data, c.contractions, sizes, F, limit)
        end
    else
        c.target === :image && _fenc_error("target image requires a quotient diagram")
        data = dg === :constant ? _fringe_nat(only(args)) :
               dg === :matrices ? _fenc_matrices(io,F,c.order,strict) :
               _fenc_fringe(io,F,c.decl,strict ? :strict : :syntax)
    end
    _fringe_record(io) === nothing || _fenc_error("unexpected record after diagram")
    return FencDocument(F,domain,c.parameters,c.source,c.target,c.order,c.names,c.classifier,
                        c.axes,c.assignments,c.cases,c.contractions,dg,data,index,bytes,strict)
end

function _fenc_call(f)
    try
        return f()
    catch e
        e isa UnsupportedFringe && _fenc_limit(e.reason)
        e isa OverflowError && _fenc_limit("count or product exceeds the supported index range")
        if e isa ArgumentError && startswith(e.msg,"Fringe: ")
            _fenc_error(chop(e.msg; head=8,tail=0))
        end
        rethrow()
    end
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
function read_fenc(io::IO; validation::Symbol=:strict, max_cells=_FENC_MAX_CELLS)
    validation in (:strict,:syntax) || _fenc_error("expected :strict or :syntax")
    _fenc_cell_budget(max_cells)
    return _fenc_call(() -> _fenc_parse(read(io), validation === :strict, max_cells))
end
read_fenc(path::AbstractString; kw...) = open(io->read_fenc(io;kw...),path,"r")

"""
    check_fenc(doc; throw=false, max_cells=250_000)

Recheck the stored records, including all mathematical conditions. A resource
limit or an unavailable decision procedure raises `UnsupportedFenc`.
"""
function check_fenc(d::FencDocument; throw::Bool=false, max_cells=_FENC_MAX_CELLS)
    try
        if d.bytes === nothing
            io = IOBuffer()
            _fenc_write_quotient(io,d)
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
