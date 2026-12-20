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
const _FENC_MAX_CELLS = 250_000

struct _FencAxis
    values::Vector{QQ}
    strict::BitVector
    step::QQ
    size::Int
end

struct _Assignment
    ends::Vector{Int}
    first::Vector{Int}
    ranges::BitVector
end
function Base.getindex(a::_Assignment, i::Int)
    k = searchsortedfirst(a.ends, i)
    a.first[k] + (a.ranges[k] ? i - (k == 1 ? 0 : a.ends[k-1]) - 1 : 0)
end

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
    source::Union{Nothing,_FiniteGrades}
    target::Symbol
    order::Union{Nothing,_FiniteGrades}
    names::Vector{String}
    classifier::Symbol
    axes::Vector{_FencAxis}
    assignments::Vector{_Assignment}
    cases::Vector{Tuple{Int,_FringeExpr}}
    diagram::Symbol
    data::D
    index::I
    bytes::Union{Nothing,Vector{UInt8}}
    validated::Bool
end
field(d::FencDocument) = d.field
DataTypes.parameter_dim(d::FencDocument) = d.domain === :finite ? nothing : length(d.parameters)
_fenc_size(d) = d.order === nothing ? d.index.count : d.order.n
"""
    fenc_summary(doc)

Inspect the source, target, classifier, diagram and validation status.
The size of an unchecked image target is unknown. This is also `describe(doc)`.
"""
function fenc_summary(d::FencDocument)
    return (; kind=:fenc, field=d.field, domain=d.domain,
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
function _fenc_preamble(io)
    domain, _ = _fenc_select(io, "fenc", (:lattice, :finite); default=:real)
    fs = _fringe_words(_fenc_record(io), "field")
    F = fs == ["Q"] ? QQField() :
        length(fs) == 2 && fs[1] == "Fp" ? PrimeField(_fringe_nat(fs[2])) :
        _fenc_error("expected field Q or field Fp p")
    return domain, F
end
function _fenc_axis(io, name, lattice)
    a = _fringe_words(_fenc_record(io), "axis")
    !isempty(a) && a[1] == name || _fenc_error("expected axis $name")
    function scalar(s)
        lattice && occursin('/',s) && _fenc_error("expected an integer threshold")
        return _fringe_scalar(QQField(), s)
    end
    if length(a) == 5 && a[2] == "range"
        v, h, k = scalar(a[3]), scalar(a[4]), _fringe_nat(a[5])
        h > 0 && k > 0 || _fenc_error("range requires a positive step and count")
        return _FencAxis([v], falses(0), h, Base.checked_add(k,1))
    end
    words = _fringe_list(join(a,' '), name)
    iseven(length(words)) && (length(a) == 1 || !isempty(words)) ||
        _fenc_error("expected threshold tests")
    vals = QQ[]
    strict = BitVector()
    for k in 1:2:length(words)
        words[k] in (">",">=") || _fenc_error("invalid test on $name")
        open = words[k] == ">"
        t = scalar(words[k+1])
        if lattice && open
            t += 1
            open = false
        end
        isempty(vals) || (last(vals),last(strict)) < (t,open) ||
            _fenc_error("axis $name has an empty cell")
        push!(vals,t)
        push!(strict,open)
    end
    return _FencAxis(vals,strict,zero(QQ),length(vals)+1)
end
function _fenc_axis_index(a, x)
    if !iszero(a.step) && x isa Rational
        q = (x-first(a.values))/a.step
        return 1 + Int(clamp(fld(numerator(q),denominator(q))+1,0,a.size-1))
    end
    lo, hi = 1, a.size
    while lo < hi
        k = lo + ((hi-lo) >> 1)
        passes = iszero(a.step) ? (a.strict[k] ? x > a.values[k] : x >= a.values[k]) :
            x >= first(a.values)+(k-1)*a.step
        passes ? (lo=k+1) : (hi=k)
    end
    return lo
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

function _fenc_parse(bytes, strict, limit)
    io = IOBuffer(bytes; read=true, write=false)
    domain, F = _fenc_preamble(io)
    validation = strict ? :strict : :syntax
    finite = domain === :finite
    src = finite ? _fringe_read_order(io) : nothing
    Q = finite ? _fringe_order(src,validation) : nothing
    params = finite ? String[] : _fringe_list(_fenc_record(io),"parameters")
    finite || _fringe_parameters(params)
    target, _ = _fenc_select(io,"target",(:source,:cells,:image); default=:declared)
    decl, P, generated = target === :declared ? _fenc_declared(io,validation) :
        target === :source ? (src,Q,false) : (nothing,nothing,false)
    cl, _ = _fenc_select(io,"classifier",(:identity,:table,:cuts,:regions,:joins,:collapse))
    planar = cl in (:joins,:collapse)
    allowed = finite ? (target === :source ? cl === :identity : target === :declared && cl === :table) :
        target === :declared ? cl === :cuts || (domain === :real && cl === :regions) :
        target === :cells ? cl === :cuts : target === :image && planar && length(params)==2
    allowed || _fenc_error("incompatible source, target and classifier")
    axes = _FencAxis[]
    lists = _Assignment[]
    cases = Tuple{Int,_FringeExpr}[]
    horizontal, vertical = _Contract[], _Contract[]
    if cl === :cuts || planar
        axes = [_fenc_axis(io, name, domain === :lattice) for name in params]
        sizes = [a.size for a in axes]
        grid = _fenc_grid(sizes)
        if target === :cells
            P = grid
            decl = _FringeOrder(grid.n,["relations grid "*join(sizes,' ')])
        end
    end
    if target === :declared
        if cl === :regions
            _fenc_cases!(io, P, generated, params, cases, strict)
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
            if dir == 1
                push!(horizontal, (first(x),last(x),first(y),last(y)))
            else
                push!(vertical, (first(y),last(y),first(x),last(x)))
            end
        end
    end
    dg, args = _fenc_select(io,"diagram",(:matrices,:constant,:fringe,:quotient))
    index = nothing
    if dg === :quotient
        target in (:cells,:image) && length(axes)==2 || _fenc_error("quotient requires a planar grid or its image")
        data = _fenc_quotient(io,F,sizes)
        if cl === :joins && strict
            index = _fenc_joins(data)
        elseif cl === :collapse && strict
            index = _fenc_collapse(data, horizontal, vertical, sizes, F, limit)
        end
    else
        planar && _fenc_error("target image requires a quotient diagram")
        data = dg === :constant ? _fringe_nat(only(args)) :
               dg === :matrices ? _fenc_matrices(io,F,P,strict) :
               _fenc_fringe(io,F,decl,validation)
    end
    _fringe_record(io) === nothing || _fenc_error("unexpected record after diagram")
    names = decl !== nothing && decl.vertices isa Vector{String} ? decl.vertices : String[]
    return FencDocument(F,domain,params,Q,target,P,names,cl,axes,lists,cases,dg,data,index,bytes,strict)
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
`max_cells` limits the fallback that visits every cell of a contraction. It does
not limit the number of labels in an implicit encoding. Use `nothing` to remove
that limit or `validation=:syntax` for inspection without global checks.
"""
function read_fenc(io::IO; validation::Symbol=:strict, max_cells=_FENC_MAX_CELLS)
    validation in (:strict,:syntax) || _fenc_error("expected :strict or :syntax")
    max_cells === nothing || (max_cells isa Int && max_cells > 0) || _fenc_error("expected a positive max_cells or nothing")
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
            _fenc_write_quotient(io,d.field,d.classifier,d.axes,d.data)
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
