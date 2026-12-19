"""
    FringeDocument

A presentation read by `read_fringe`. The ordered `parameters` name real
coordinates. Each pair in `regions` gives a name and its formula. The lists
`columns` and `rows` refer to those names in matrix order, with repetitions
allowed. `matrix` stores the coefficients over `field`. Use `encode` to
compute the spaces and structure maps of a PolynomialQQ presentation.
"""
struct FringeDocument{F<:Union{QQField,PrimeField},K}
    field::F
    parameters::Vector{String}
    language::Symbol
    regions::Vector{Pair{String,String}}
    columns::Vector{String}
    rows::Vector{String}
    matrix::SparseMatrixCSC{K,Int}
end

field(d::FringeDocument) = d.field
DataTypes.parameter_dim(d::FringeDocument) = length(d.parameters)
fringe_coefficients(d::FringeDocument) = d.matrix
fringe_summary(d::FringeDocument) =
    (kind=:fringe, field=d.field, parameter_dim=length(d.parameters), language=d.language,
     regions=length(d.regions), matrix_size=size(d.matrix), nonzeros=count(!iszero, nonzeros(d.matrix)))
describe(d::FringeDocument) = fringe_summary(d)
function Base.show(io::IO, d::FringeDocument)
    print(io, "FringeDocument(", d.language, ", ", d.field, ", parameters=",
          d.parameters, ", matrix=", size(d.matrix), ", nonzeros=", nnz(d.matrix), ")")
end

const _FRINGE_ANALYTIC = "fringe.restricted-analytic"

# A physical line ends in LF, CRLF or EOF. Strip comments before counting
# parentheses. Only a region definition can span several physical lines.
function _fringe_record(io)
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
        if depth == 0 && !occursin(r"^region[ \t]", line)
            return String(line)
        end
        depth > 0 && write(buf, " ")
        write(buf, line)
        for c in line
            depth += (c == '(') - (c == ')')
            depth < 0 && _fringe_error("unexpected ')' in region definition")
        end
        depth == 0 && return String(take!(buf))
    end
    depth == 0 || _fringe_error("unclosed '(' in region definition")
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
    _fringe_record(io) == "fringe" || _fringe_error("expected 'fringe' on the first record")
    f = _fringe_words(_fringe_record(io), "field")
    F = if f == ["Q"]
        QQField()
    elseif length(f) == 2 && f[1] == "Fp"
        PrimeField(_fringe_nat(f[2]))
    else
        _fringe_error("expected 'field Q' or 'field Fp p' with prime p")
    end
    names = _fringe_words(_fringe_record(io), "parameters")
    _fringe_parameters(names)
    line = _fringe_record(io)
    language = :PolynomialQQ
    if line !== nothing && first(split(line)) == "requires"
        req = _fringe_words(line, "requires")
        length(req) == 1 && occursin(r"\A[a-z][a-z0-9-]*(\.[a-z][a-z0-9-]*)+\z", req[1]) ||
            _fringe_error("malformed region language identifier")
        line = _fringe_record(io)
        line !== nothing && first(split(line)) == "requires" &&
            _fringe_error("only one 'requires' record is allowed")
        req[1] == _FRINGE_ANALYTIC || _fringe_unsupported("unknown language $(req[1])")
        language = :RestrictedAnalytic
    end
    return (; field=F, parameters=names, parameter_dim=length(names), language), line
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

function _fringe_matrix(io, F, m, n)
    header = _fringe_words(_fringe_record(io), "matrix")
    I, J, V = Int[], Int[], coeff_type(F)[]
    if header == ["dense"]
        m > 0 && n == 0 && _fringe_error("use 'matrix sparse 0' for rows with no columns")
        for i in 1:m
            line = _fringe_record(io)
            line === nothing && _fringe_error("missing matrix row $i")
            cells = split(line)
            length(cells) == n || _fringe_error("expected $n entries in row $i")
            for (j, s) in enumerate(cells)
                v = _fringe_scalar(F, s)
                iszero(v) && continue
                push!(I, i); push!(J, j); push!(V, v)
            end
        end
    elseif length(header) == 2 && header[1] == "sparse"
        count = _fringe_nat(header[2])
        count <= widen(m)*n || _fringe_error("too many sparse entries for a $m by $n matrix")
        seen = Set{Tuple{Int,Int}}()
        for k in 1:count
            line = _fringe_record(io)
            line === nothing && _fringe_error("missing sparse entry $k")
            triple = split(line)
            length(triple) == 3 || _fringe_error("expected row, column and value for entry $k")
            i, j = _fringe_nat(triple[1]), _fringe_nat(triple[2])
            1 <= i <= m && 1 <= j <= n || _fringe_error("entry ($i, $j) out of range")
            (i,j) in seen && _fringe_error("duplicate entry ($i, $j)")
            push!(seen, (i,j))
            v = _fringe_scalar(F, triple[3])
            iszero(v) && _fringe_error("sparse entry ($i, $j) is zero in the declared field")
            push!(I, i); push!(J, j); push!(V, v)
        end
    else
        _fringe_error("expected 'matrix dense' or 'matrix sparse N'")
    end
    _fringe_record(io) === nothing || _fringe_error("extra record after the matrix")
    return sparse(I, J, V, m, n)
end

# Parse every definition, even an unused one. Give each region in use one
# membership bit, then keep separate indices for the positions in both lists.
function _fringe_prepare(d, validation)
    validation in (:strict, :syntax) || _fringe_error("validation must be :strict or :syntax")
    params = _fringe_parameters(d.parameters)
    d.language in (:PolynomialQQ, :RestrictedAnalytic) ||
        _fringe_unsupported("unknown language $(d.language)")
    size(d.matrix) == (length(d.rows), length(d.columns)) ||
        _fringe_error("matrix size disagrees with the row and column lists")
    eltype(d.matrix) === coeff_type(d.field) || _fringe_error("wrong coefficient field")
    # Editing a sparse matrix in Julia may leave stored zeros. Ignore them
    # for overlap tests and omit them from the sparse output.
    A = d.matrix
    ptr = A.colptr
    length(ptr) == size(A, 2)+1 && first(ptr) == 1 && issorted(ptr) &&
        last(ptr) == length(rowvals(A))+1 == length(nonzeros(A))+1 ||
        _fringe_error("invalid sparse column pointers")
    for j in axes(A, 2)
        prev = 0
        for k in nzrange(A, j)
            i = rowvals(A)[k]
            prev < i <= size(A, 1) || _fringe_error("invalid sparse row in column $j")
            prev = i
            d.field isa QQField && !isfinite(nonzeros(A)[k]) &&
                _fringe_error("nonfinite coefficient at ($i, $j)")
        end
    end
    defs = Dict{String,_FringeExpr}()
    for (name, text) in d.regions
        _fringe_name(name) && !haskey(defs, name) || _fringe_error("invalid or repeated region '$name'")
        occursin(r"[^\t -~]|#", text) && _fringe_error("invalid character in region '$name'")
        defs[name] = _fringe_formula(text, name, params, d.language === :RestrictedAnalytic)
    end
    names = unique(vcat(d.columns, d.rows))
    indices = Dict(s => i for (i,s) in enumerate(names))
    for s in names
        haskey(defs, s) || _fringe_error("undefined region '$s'")
    end
    exprs = _FringeExpr[defs[s] for s in names]
    cols, rows = Int[indices[s] for s in d.columns], Int[indices[s] for s in d.rows]
    validation === :strict && d.language === :RestrictedAnalytic &&
        _fringe_unsupported("RestrictedAnalytic supports syntax checks only, use validation=:syntax")
    return (; names, exprs, cols, rows)
end

function _fringe_validate(d, validation)
    spec = _fringe_prepare(d, validation)
    validation === :strict && _fringe_geometry(d, spec)
    return d
end

"""
    read_fringe(path_or_io; validation=:strict) -> FringeDocument

Read a `.fringe` file. Strict validation verifies the upset, downset and
nonzero overlap conditions over all real grades. Use `validation=:syntax`
to check records, formulas, references and matrix entries without deciding
geometric conditions. RestrictedAnalytic supports this mode only. Unknown
languages and unsupported operations raise `UnsupportedFringe`. Invalid
presentations raise `ArgumentError`. Call `encode(document)` for a module.
"""
function read_fringe(io::IO; validation::Symbol=:strict)
    header, line = _fringe_preamble(io)
    regions = Pair{String,String}[]
    while line !== nothing && first(split(line)) == "region"
        m = match(r"\Aregion[ \t]+([A-Za-z_][A-Za-z_0-9]*)[ \t]*=[ \t]*(.*)\z", line)
        m === nothing && _fringe_error("expected 'region name = formula'")
        push!(regions, m[1] => m[2])
        line = _fringe_record(io)
    end
    columns = _fringe_words(line, "columns")
    rows = _fringe_words(_fringe_record(io), "rows")
    A = _fringe_matrix(io, header.field, length(rows), length(columns))
    d = FringeDocument(header.field, header.parameters, header.language, regions, columns, rows, A)
    return _fringe_validate(d, validation)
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
        _fringe_validate(d, :strict)
        return _serialization_report(:check_fringe, true)
    catch err
        (throw || !(err isa ArgumentError)) && rethrow()
        return _serialization_report(:check_fringe, false; issues=[sprint(showerror, err)])
    end
end

_fringe_text(v::QQ) = denominator(v) == 1 ? string(numerator(v)) : rational_to_string(v)
_fringe_text(v::FpElem) = string(v.val)

function _write_fringe(io, d, storage)
    println(io, "fringe")
    println(io, "field ", d.field isa QQField ? "Q" : "Fp $(d.field.p)")
    println(io, "parameters ", join(d.parameters, ' '))
    d.language === :RestrictedAnalytic && println(io, "requires ", _FRINGE_ANALYTIC)
    if !isempty(d.regions)
        println(io)
        for (name, formula) in d.regions
            println(io, "region ", name, " = ", formula)
        end
    end
    println(io)
    println(io, join(["columns"; d.columns], ' '))
    println(io, join(["rows"; d.rows], ' '))
    println(io)
    A = d.matrix
    if storage === :sparse
        println(io, "matrix sparse ", count(!iszero, nonzeros(A)))
        for j in axes(A, 2), k in nzrange(A, j)
            iszero(nonzeros(A)[k]) && continue
            println(io, rowvals(A)[k], ' ', j, ' ', _fringe_text(nonzeros(A)[k]))
        end
    else
        println(io, "matrix dense")
        for i in axes(A, 1)
            println(io, join((_fringe_text(A[i,j]) for j in axes(A, 2)), ' '))
        end
    end
    return nothing
end

"""
    write_fringe(path_or_io, document; storage=:sparse, validation=:strict)
    write_fringe(path_or_io, presentation::PLFringe; storage=:sparse)

Write the presentation in matrix order. Sparse triples count rows and
columns from one. Use `storage=:dense` to list every entry by row. The
writer checks the document before opening a path. With `validation=:syntax`
it checks only the file rules, including RestrictedAnalytic syntax.
"""
function write_fringe(dest::Union{IO,AbstractString}, d::FringeDocument;
                      storage::Symbol=:sparse, validation::Symbol=:strict)
    storage in (:dense, :sparse) || _fringe_error("storage must be :dense or :sparse")
    storage === :dense && !isempty(d.rows) && isempty(d.columns) &&
        _fringe_error("use sparse storage for rows with no columns")
    _fringe_validate(d, validation)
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
    doc = FringeDocument(QQField(), params, :PolynomialQQ, defs, columns, rows, sparse(f.Phi))
    return write_fringe(dest, doc; storage)
end
