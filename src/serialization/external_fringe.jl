# Shared Fringe records and public file operations.
struct _FringeOrder
    vertices::Union{Int,Vector{String}}
    relations::Vector{String}
end
_fringe_nvertices(o::_FringeOrder) = o.vertices isa Int ? o.vertices : length(o.vertices)
_fringe_nvertices(::Nothing) = 0

struct _FringeFamily
    name::String
    index::String
    formula::String
end

"""
    FringeDocument

A presentation read by `read_fringe`. The header selects real coordinates,
integer coordinates or the vertices of a finite poset. `regions` holds
ordinary definitions and `families` holds indexed definitions. Index
`columns` and `rows` in matrix order to obtain the expanded region names.
Use `rank_map(doc, p, q)` for a single map or `encode(doc)` for the module.
"""
struct FringeDocument{F<:Union{QQField,PrimeField},K,M<:AbstractMatrix{K},
                      C<:AbstractVector{String},R<:AbstractVector{String}}
    field::F
    domain::Symbol
    parameters::Vector{String}
    order::Union{Nothing,_FringeOrder}
    language::Symbol
    regions::Vector{Pair{String,String}}
    families::Vector{_FringeFamily}
    columns::C
    rows::R
    matrix::M
end

field(d::FringeDocument) = d.field
DataTypes.parameter_dim(d::FringeDocument) = isnothing(d.order) ? length(d.parameters) : nothing
function fringe_summary(d::FringeDocument)
    n = _fringe_nvertices(d.order)
    return (kind=:fringe, field=d.field, domain=d.domain,
            parameter_dim=DataTypes.parameter_dim(d), language=d.language,
            vertices=isnothing(d.order) ? nothing : n,
            regions=length(d.regions) + n*length(d.families),
            matrix_size=size(d.matrix), nonzeros=_fringe_nnz(d.matrix))
end
describe(d::FringeDocument) = fringe_summary(d)
function Base.show(io::IO, d::FringeDocument)
    print(io, "FringeDocument(", d.language, ", ", d.field, ", ")
    isnothing(d.order) ? print(io, "parameters=", d.parameters) :
        print(io, "vertices=", _fringe_nvertices(d.order))
    print(io, ", matrix=", size(d.matrix), ", nonzeros=", _fringe_nnz(d.matrix), ")")
end

const _FRINGE_ANALYTIC = "fringe.restricted-analytic"

# A physical line ends in LF, CRLF or EOF. Strip comments before counting
# parentheses. Only expressions and lists can continue.
function _fringe_record(io, fenc::Bool=false)
    buf = IOBuffer()
    depth = 0
    while !eof(io)
        s = readline(io; keep=true)
        isvalid(s) || _fringe_error("invalid UTF-8")
        s = chomp(s)
        (occursin('\r', s) || occursin('\0', s)) && _fringe_error("unexpected CR or NUL")
        body = first(split(s, '#'; limit=2))
        occursin(r"[^\t -~]", body) && _fringe_error("invalid character outside a comment")
        line = strip(body)
        isempty(line) && continue
        if depth == 0 && !(fenc && occursin(r"^(?:case[ \t]|(?:labels|dimensions)[ \t]+\(|axis[ \t]+\w+[ \t]+\()", line)) && !occursin(r"^(?:region[ \t]|(?:vertices|parameters|columns|rows)[ \t]+\()", line)
            return String(line)
        end
        depth > 0 && write(buf, " ")
        write(buf, line)
        for c in line
            depth += (c == '(') - (c == ')')
            depth < 0 && _fringe_error("unexpected ')' in record")
        end
        depth == 0 && return String(take!(buf))
    end
    depth == 0 || _fringe_error("unclosed '(' in record")
    return nothing
end

function _fringe_words(line, key)
    line === nothing && _fringe_error("expected $key at end of file")
    words = split(line)
    first(words) == key || _fringe_error("expected $key, found $(first(words))")
    return String.(words[2:end])
end

function _fringe_nat(s)
    occursin(r"\A[0-9]+\z", s) || _fringe_error("expected an unsigned integer, found '$s'")
    n = tryparse(Int, s)
    n === nothing && _fringe_unsupported("integer '$s' exceeds the supported index range")
    return n
end

function _fringe_parameters(names)
    !isempty(names) && all(_fringe_name, names) && allunique(names) ||
        _fringe_error("expected distinct parameter names")
    return Dict(s => i for (i,s) in enumerate(names))
end

function _fringe_preamble(io)
    header = _fringe_words(_fringe_record(io), "fringe")
    domain = isempty(header) ? :real : header == ["lattice"] ? :lattice :
        header == ["finite"] ? :finite : _fringe_unsupported("unknown grading domain $(join(header, ' '))")
    f = _fringe_words(_fringe_record(io), "field")
    F = if f == ["Q"]
        QQField()
    elseif length(f) == 2 && f[1] == "Fp"
        PrimeField(_fringe_nat(f[2]))
    else
        _fringe_error("expected 'field Q' or 'field Fp p' with prime p")
    end
    if domain === :finite
        order = _fringe_read_order(io)
        return (; field=F, domain, parameters=String[], parameter_dim=nothing,
                 vertices=_fringe_nvertices(order), order, language=:Finite), _fringe_record(io)
    end
    names = _fringe_list(_fringe_record(io), "parameters")
    _fringe_parameters(names)
    line = _fringe_record(io)
    language = domain === :real ? :PolynomialQQ : :Flange
    if line !== nothing && first(split(line)) == "requires"
        domain === :real || _fringe_error("only real grades admit requires")
        req = _fringe_words(line, "requires")
        length(req) == 1 && occursin(r"\A[a-z][a-z0-9-]*(\.[a-z][a-z0-9-]*)+\z", req[1]) ||
            _fringe_error("malformed region language identifier")
        line = _fringe_record(io)
        line !== nothing && first(split(line)) == "requires" &&
            _fringe_error("only one 'requires' record is allowed")
        req[1] == _FRINGE_ANALYTIC || _fringe_unsupported("unknown language $(req[1])")
        language = :RestrictedAnalytic
    end
    return (; field=F, domain, order=nothing, parameters=names, parameter_dim=length(names), language), line
end

fringe_header(path::AbstractString) = open(io -> first(_fringe_preamble(io)), path)

function _fringe_scalar(::QQField, s)
    occursin(r"\A[+-]?[0-9]+(/[0-9]+)?\z", s) || _fringe_error("invalid rational '$s'")
    parts = split(s, '/')
    d = length(parts) == 2 ? parse(BigInt, parts[2]) : big(1)
    d > 0 || _fringe_error("zero denominator")
    return parse(BigInt, parts[1]) // d
end

function _fringe_scalar(F::PrimeField, s)
    occursin(r"\A[+-]?[0-9]+\z", s) || _fringe_error("expected an integer, found '$s'")
    return coerce(F, parse(BigInt, s))
end

# Resolve the assigned names once. Keep unused definitions in the document.
function _fringe_prepare(d, validation)
    validation in (:strict, :syntax) || _fringe_error("validation must be :strict or :syntax")
    size(d.matrix) == (length(d.rows), length(d.columns)) ||
        _fringe_error("matrix size disagrees with the row and column lists")
    eltype(d.matrix) === coeff_type(d.field) || _fringe_error("wrong coefficient field")
    _fringe_check_matrix(d.matrix)
    if d.domain === :finite
        d.order !== nothing && isempty(d.parameters) && d.language === :Finite ||
            _fringe_error("invalid finite preamble")
        return _fringe_finite_spec(d, _fringe_order(d.order, validation))
    end
    d.order === nothing && isempty(d.families) || _fringe_error("unexpected finite records")
    params = _fringe_parameters(d.parameters)
    if d.domain === :lattice
        d.language === :Flange || _fringe_error("lattice grades require Flange")
        return _fringe_lattice_spec(d)
    end
    d.domain === :real && d.language in (:PolynomialQQ, :RestrictedAnalytic) ||
        _fringe_unsupported("unknown domain or language")
    defs = Dict{String,_FringeExpr}()
    for (name, text) in d.regions
        _fringe_definition(defs, name, text)
        defs[name] = _fringe_formula(text, name, params, d.language === :RestrictedAnalytic)
    end
    spec = _fringe_resolve(d, defs)
    validation === :strict && d.language === :RestrictedAnalytic &&
        _fringe_unsupported("RestrictedAnalytic supports syntax checks only, use validation=:syntax")
    return (; spec..., order=nothing)
end

function _fringe_definition(defs, name, text)
    _fringe_name(name) && !haskey(defs, name) || _fringe_error("invalid or repeated region '$name'")
    occursin(r"[^\t -~]|#", text) && _fringe_error("invalid character in region '$name'")
end

function _fringe_resolve(d, defs::Dict{String,T}) where T
    names = String[]
    indices = Dict{String,Int}()
    function resolve(s)
        get!(indices, s) do
            haskey(defs, s) || _fringe_error("undefined region '$s'")
            push!(names, s)
            length(names)
        end
    end
    cols = map(resolve, d.columns)
    rows = map(resolve, d.rows)
    exprs = T[defs[s] for s in names]
    return (; names, exprs, cols, rows)
end

function _fringe_checked(d, validation=:strict)
    spec = _fringe_prepare(d, validation)
    if validation === :strict
        d.domain === :real ? _fringe_geometry(d, spec) : _fringe_discrete_checks(d, spec)
    end
    return spec
end

"""
    read_fringe(path_or_io; validation=:strict) -> FringeDocument

Read a `.fringe` file. Strict validation verifies the upset, downset and
nonzero overlap conditions over the declared grades. Use `validation=:syntax`
to check records, formulas, references and matrix entries without deciding
geometric conditions. RestrictedAnalytic supports this mode only. Unknown
languages and unsupported operations raise `UnsupportedFringe`. Invalid
presentations raise `ArgumentError`. Call `encode(document)` for a module.
"""
function read_fringe(io::IO; validation::Symbol=:strict)
    header, line = _fringe_preamble(io)
    d = _read_fringe_body(io, header, line)
    _fringe_checked(d, validation)
    return d
end

function _read_fringe_body(io, header, line)
    numbered = header.order !== nothing && header.order.vertices isa Int
    d = _fringe_body(io, header.field, _fringe_nvertices(header.order), numbered, line)
    return FringeDocument(header.field, header.domain, header.parameters, header.order,
                          header.language, d.regions, d.families, d.columns, d.rows, d.matrix)
end

function _fringe_body(io, field, n, numbered, line)
    regions = Pair{String,String}[]
    families = _FringeFamily[]
    sizes = Dict{String,Int}()
    while line !== nothing && first(split(line)) == "region"
        m = match(r"\Aregion[ \t]+([A-Za-z_][A-Za-z_0-9]*)(?:\[([A-Za-z_][A-Za-z_0-9]*)[ \t]+in[ \t]+vertices\])?[ \t]*=[ \t]*(.*)\z", line)
        m === nothing && _fringe_error("expected a region definition")
        name, index, formula = m.captures
        if index === nothing
            push!(regions, name => formula)
        else
            numbered ||
                _fringe_error("region families require numbered vertices")
            push!(families, _FringeFamily(name, index, formula))
            sizes[name] = n
        end
        line = _fringe_record(io)
    end
    columns = _fringe_assignments(line, "columns", sizes, n)
    rows = _fringe_assignments(_fringe_record(io), "rows", sizes, n)
    matrix = _fringe_matrix(io, field, length(rows), length(columns))
    return (; field, regions, families, columns, rows, matrix)
end
read_fringe(path::AbstractString; kwargs...) = open(io -> read_fringe(io; kwargs...), path)

"""
    check_fringe(document; throw=false)

Verify a Fringe document, including its geometric conditions. Inspect
`valid` and `issues` in the report or pass `throw=true` to raise the first
error. An unsupported check always raises `UnsupportedFringe`.
"""
function check_fringe(d::FringeDocument; throw::Bool=false)
    try
        _fringe_checked(d)
        return _serialization_report(:check_fringe, true)
    catch err
        (throw || !(err isa ArgumentError)) && rethrow()
        return _serialization_report(:check_fringe, false; issues=[sprint(showerror, err)])
    end
end

_fringe_text(v::QQ) = denominator(v) == 1 ? string(numerator(v)) : rational_to_string(v)
_fringe_text(v::FpElem) = string(v.val)

function _write_fringe(io, d, storage)
    println(io, d.domain === :real ? "fringe" : "fringe $(d.domain)")
    println(io, "field ", d.field isa QQField ? "Q" : "Fp $(d.field.p)")
    if isnothing(d.order)
        println(io, "parameters ", join(d.parameters, ' '))
        d.language === :RestrictedAnalytic && println(io, "requires ", _FRINGE_ANALYTIC)
    else
        vertices = d.order.vertices
        println(io, vertices isa Int ? "vertices $vertices" : join(["vertices"; vertices], ' '))
        for record in d.order.relations
            println(io, record)
        end
    end
    println(io)
    return _write_fringe_body(io, d, storage)
end

function _write_fringe_body(io, d, storage)
    for (name, formula) in d.regions
        println(io, "region ", name, " = ", formula)
    end
    for f in d.families
        println(io, "region ", f.name, '[', f.index, " in vertices] = ", f.formula)
    end
    println(io)
    n = _fringe_nvertices(d.order)
    _fringe_write_list(io, "columns", d.columns, n)
    _fringe_write_list(io, "rows", d.rows, n)
    println(io)
    _fringe_write_matrix(io, d.matrix, storage)
    return nothing
end

"""
    write_fringe(path_or_io, document::FringeDocument; storage=:auto, validation=:strict)
    write_fringe(path_or_io, presentation::FringeModule; storage=:auto)
    write_fringe(path_or_io, presentation::Flange; storage=:auto)
    write_fringe(path_or_io, presentation::PLFringe; storage=:sparse)

Write a presentation over the rationals or a prime field to a file or stream.
For a `FringeModule` the grades are the vertices numbered in their original
order. For a `Flange` they are integer tuples, with `*` in each free position
of a flat or injective. A rational `PLFringe` uses real grades. To keep names
and unused definitions from an input file, pass its `FringeDocument`.

With `storage=:auto` the finite and lattice writers recognize identity,
diagonal and constant matrices. A diagonal with few nonzeros can take less
space as sparse triples. For other matrices the writer chooses between
triples and full rows. A document keeps its structured matrix form and uses
sparse triples otherwise. Set `storage` to `:identity`, `:diagonal`,
`:constant`, `:dense` or `:sparse` to choose a form explicitly.

The writer checks the presentation and the chosen form before opening the
path. For a document, `validation=:syntax` skips the geometric checks and
allows RestrictedAnalytic formulas. To save an encoding with its classifier,
use [`write_fenc`](@ref).
"""
function write_fringe(dest::Union{IO,AbstractString}, d::FringeDocument;
                      storage::Symbol=:auto, validation::Symbol=:strict)
    _fringe_checked(d, validation)
    storage = _fringe_storage(d.matrix, storage)
    dest isa IO && return _write_fringe(dest, d, storage)
    return open(io -> _write_fringe(io, d, storage), dest, "w")
end

# HPoly stores a strict facet with a shifted right hand side. Restore the
# exact bound before writing the open halfspace as a polynomial inequality.
function _fringe_poly_formula(poly, params)
    isempty(poly.parts) && return "false"
    parts = String[]
    for h in poly.parts
        isempty(h.b) && return "true"
        tests = String[]
        for i in eachindex(h.b)
            terms = ["$(_fringe_text(h.A[i,j]))*$(params[j])" for j in eachindex(params)
                     if !iszero(h.A[i,j])]
            lhs = isempty(terms) ? "0" : join(terms, " + ")
            op, b = h.strict_mask[i] ? ("<", h.b[i] + h.strict_eps) : ("<=", h.b[i])
            push!(tests, "$lhs $op $(_fringe_text(b))")
        end
        push!(parts, "(" * join(tests, " and ") * ")")
    end
    return join(parts, " or ")
end

function write_fringe(dest::Union{IO,AbstractString}, f::PLPolyhedra.PLFringe;
                      storage::Symbol=:sparse)
    params = String["x$j" for j in 1:f.n]
    columns = String["U$j" for j in eachindex(f.Ups)]
    rows = String["D$i" for i in eachindex(f.Downs)]
    defs = Pair{String,String}[]
    for (name, u) in zip(columns, f.Ups)
        push!(defs, name => _fringe_poly_formula(u.U, params))
    end
    for (name, d) in zip(rows, f.Downs)
        push!(defs, name => _fringe_poly_formula(d.D, params))
    end
    doc = FringeDocument(QQField(), :real, params, nothing, :PolynomialQQ, defs,
                         _FringeFamily[], columns, rows, sparse(f.Phi))
    return write_fringe(dest, doc; storage)
end
