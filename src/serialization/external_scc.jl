# SCC2020 exchange for finite free graded complexes. Files run from highest
# degree to lowest. The in-memory convention agrees with GradedComplex.

"""
    SCC2020(G::GradedComplex; field=F2())

A sparse complex of free graded modules as returned by `read_scc`. Grades are
exact rationals. The last block in the file has degree zero. Its grades can
be absent even when the corresponding free module has positive rank.

Use `scc_summary` to inspect the file order. In `TamerOp.Advanced`,
`cell_counts` lists ranks in increasing degree, `scc_grades(S; degree=k)`
gives the grades in degree `k` and `boundary_map(S; dim=k)` gives the matrix
from degree `k` to `k-1`. Julia rows and columns start at one.
"""
struct SCC2020{N,K,F<:Union{QQField,PrimeField}}
    field::F
    ranks::Vector{Int}
    grades::Vector{Vector{NTuple{N,QQ}}}
    boundaries::Vector{SparseMatrixCSC{K,Int}}
end

field(S::SCC2020) = S.field
DataTypes.parameter_dim(::SCC2020{N}) where {N} = N
DataTypes.max_dim(S::SCC2020) = length(S.ranks) - 1
DataTypes.cell_counts(S::SCC2020) = copy(S.ranks)
DataTypes.boundary_maps(S::SCC2020) = S.boundaries
DataTypes.boundary_map(S::SCC2020; dim::Integer) = S.boundaries[dim]

"""
    scc_grades(S; degree)

Return the grade of each basis vector in file order within a degree. Return
`nothing` for a nonempty final block whose grades were omitted. An empty
block has an empty grade vector.
"""
function scc_grades(S::SCC2020; degree::Integer)
    0 <= degree < length(S.ranks) || throw(ArgumentError("SCC2020 degree $degree is out of range"))
    block = S.grades[degree + 1]
    return degree == 0 && S.ranks[1] > 0 && isempty(block) ? nothing : block
end

"""
    scc_summary(S)

Report the field, number of parameters, ranks in file order, stored nonzeros
and availability of the final grades without constructing the encoding.
"""
function scc_summary(S::SCC2020)
    return (kind=:scc2020, field=field(S), parameter_dim=DataTypes.parameter_dim(S),
            ranks=reverse(S.ranks), nonzeros=sum(nnz, S.boundaries; init=0),
            final_grades=scc_grades(S; degree=0) !== nothing)
end

describe(S::SCC2020) = scc_summary(S)
_scc_field_name(::QQField) = "QQ"
_scc_field_name(F::PrimeField) = "GF($(F.p))"
function Base.show(io::IO, S::SCC2020)
    d = scc_summary(S)
    print(io, "SCC2020(", _scc_field_name(d.field), ", parameters=", d.parameter_dim,
          ", ranks=", d.ranks, ", nonzeros=", d.nonzeros,
          d.final_grades ? ")" : ", final grades omitted)")
end

_scc_error(msg) = throw(ArgumentError("SCC2020: $msg"))
_scc_line(line, msg) = _scc_error("line $line: $msg")

# Multiply one sparse column at a time. In particular a large ungraded
# terminal module does not require a work vector of length rank(C_0).
function _scc_check_product(A, B, d)
    (nnz(A) == 0 || nnz(B) == 0) && return nothing
    sums = Dict{Int,eltype(A)}()
    for j in axes(B, 2)
        empty!(sums)
        for b in nzrange(B, j), a in nzrange(A, rowvals(B)[b])
            i = rowvals(A)[a]
            sums[i] = get(sums, i, zero(eltype(A))) + nonzeros(A)[a] * nonzeros(B)[b]
        end
        all(iszero, values(sums)) ||
            _scc_error("consecutive boundaries do not compose to zero in degree $d, column $(j-1)")
    end
end

function _scc_validate(S::SCC2020{N,K}) where {N,K}
    1 <= N <= 1024 || _scc_error("expected between 1 and 1024 parameters")
    K === coeff_type(S.field) || _scc_error("coefficient type disagrees with the field")
    n = length(S.ranks)
    n >= 2 && length(S.grades) == n && length(S.boundaries) == n-1 ||
        _scc_error("expected at least two ranks and one matrix per adjacent pair")
    for (i, count) in enumerate(S.ranks)
        count >= 0 || _scc_error("negative rank in degree $(i-1)")
        gs = S.grades[i]
        (length(gs) == count || (i == 1 && isempty(gs))) ||
            _scc_error("wrong number of grades in degree $(i-1)")
        all(g -> all(isfinite, g), gs) || _scc_error("nonfinite grade in degree $(i-1)")
    end
    for (d, B) in enumerate(S.boundaries)
        size(B) == (S.ranks[d], S.ranks[d+1]) ||
            _scc_error("wrong matrix size in degree $d")
        ptr = B.colptr
        length(ptr) == size(B, 2)+1 && first(ptr) == 1 && issorted(ptr) &&
            last(ptr) == length(rowvals(B))+1 == length(nonzeros(B))+1 ||
            _scc_error("invalid sparse column pointers in degree $d")
        targets = S.grades[d]
        for j in axes(B, 2)
            prev = 0
            for p in nzrange(B, j)
                i = rowvals(B)[p]
                prev < i <= size(B, 1) || _scc_error("invalid sparse row in degree $d, column $(j-1)")
                prev = i
                v = nonzeros(B)[p]
                K === QQ && !isfinite(v) && _scc_error("nonfinite coefficient in degree $d")
                (iszero(v) || isempty(targets)) && continue
                g, h = targets[i], S.grades[d+1][j]
                all(k -> g[k] <= h[k], 1:N) ||
                    _scc_error("degree $d, column $(j-1), row $(i-1): target grade $g is not below source grade $h")
            end
        end
        d > 1 && _scc_check_product(S.boundaries[d-1], B, d)
    end
    return S
end

"""
    check_scc(S; throw=false)

Check block sizes, sparse storage, grading wherever grades are supplied, and
the chain condition in the declared field. Return a report with `valid` and
`issues`. Use `serialization_validation_summary` for compact display.
"""
function check_scc(S::SCC2020; throw::Bool=false)
    try
        _scc_validate(S)
        return _serialization_report(:check_scc, true)
    catch err
        (throw || !(err isa ArgumentError)) && rethrow()
        return _serialization_report(:check_scc, false; issues=[sprint(showerror, err)])
    end
end

function _scc_integer(token, line, name; big=false)
    occursin(r"^[+-]?[0-9]+$", token) || _scc_line(line, "invalid $name '$token'")
    x = tryparse(big ? BigInt : Int, token)
    x === nothing && _scc_line(line, "$name is out of range")
    return x
end

# Parse the printed grade, without a binary floating point intermediate.
function _scc_number(token, line)
    if occursin('/', token)
        a, b = split(token, '/'; limit=2)
        den = _scc_integer(b, line, "denominator"; big=true)
        iszero(den) && _scc_line(line, "zero denominator")
        return _scc_integer(a, line, "numerator"; big=true) // den
    end
    m = match(r"^([+-]?)([0-9]*)(?:\.([0-9]*))?(?:[eE]([+-]?[0-9]+))?$", token)
    m === nothing && _scc_line(line, "invalid number '$token'")
    sign, whole, fraction, exponent = m.captures
    fraction = something(fraction, "")
    isempty(whole) && isempty(fraction) && _scc_line(line, "invalid number '$token'")
    e = exponent === nothing ? 0 : _scc_integer(exponent, line, "decimal exponent")
    -100_000 <= e <= 100_000 || _scc_line(line, "decimal exponent exceeds 100000 in magnitude")
    scale = length(fraction) - e
    a = parse(BigInt, string(whole, fraction))
    sign == "-" && (a = -a)
    return scale > 0 ? a // big(10)^scale : QQ(a * big(10)^(-scale))
end

function _scc_field(token, line)
    token == "QQ" && return QQField()
    m = match(r"^GF\(([0-9]+)\)$", token)
    m === nothing && _scc_line(line, "unsupported field '$token'. Use QQ or GF(p) for prime p")
    return PrimeField(_scc_integer(only(m.captures), line, "modulus"))
end

function _scc_next(io, line)
    while !eof(io)
        line[] += 1
        s = strip(first(split(readline(io), '#'; limit=2)))
        isempty(s) || return s
    end
    return nothing
end

function _scc_header(io, line, name)
    s = _scc_next(io, line)
    s === nothing && _scc_line(line[]+1, "missing $name")
    return s
end

function _scc_column!(rows, vals, s, line, nrows, F, ::Val{N}) where {N}
    parts = split(s, ';')
    length(parts) <= 2 || _scc_line(line, "too many semicolons")
    words = split(first(parts))
    (length(parts) == 1 ? length(words) >= N : length(words) == N) ||
        _scc_line(line, "expected $N grade coordinates")
    grade = ntuple(i -> _scc_number(words[i], line), Val(N))
    entries = length(parts) == 1 ? view(words, N+1:length(words)) : split(last(parts))
    for token in entries
        entry = split(token, ':'; limit=2)
        i = _scc_integer(first(entry), line, "row index")
        0 <= i < nrows || _scc_line(line, "row $i is outside a block of rank $nrows (rows start at zero)")
        v = if length(entry) == 1
            one(eltype(vals))
        elseif F isa PrimeField
            coerce(F, _scc_integer(entry[2], line, "coefficient"; big=true))
        else
            _scc_number(entry[2], line)
        end
        push!(rows, i+1)
        push!(vals, v)
    end
    return grade
end

function _scc_read_blocks(io, line, s, ranks, F, ::Val{N}) where {N}
    K = coeff_type(F)
    grades = [NTuple{N,QQ}[] for _ in ranks]
    matrices = Vector{SparseMatrixCSC{K,Int}}(undef, length(ranks)-1)
    # Grow from the actual columns. A corrupt rank header must not allocate
    # the declared number of columns before the file is read.
    rows, vals = Int[], K[]
    for i in reverse(eachindex(ranks))
        nrows = i == 1 ? 0 : ranks[i-1]
        ptr, indices, values = [1], Int[], K[]
        for j in 1:ranks[i]
            if s === nothing
                i == 1 && j == 1 && break
                _scc_line(line[]+1, "missing column $(j-1) in degree $(i-1)")
            end
            empty!(rows)
            empty!(vals)
            g = _scc_column!(rows, vals, s, line[], nrows, F, Val(N))
            push!(grades[i], g)
            prev = 0
            for k in (issorted(rows) ? eachindex(rows) : sortperm(rows))
                rows[k] == prev && _scc_line(line[], "duplicate row $(prev-1)")
                prev = rows[k]
                iszero(vals[k]) && continue
                push!(indices, rows[k])
                push!(values, vals[k])
            end
            push!(ptr, length(indices)+1)
            s = _scc_next(io, line)
        end
        if i > 1
            matrices[i-1] = SparseMatrixCSC(nrows, ranks[i], ptr, indices, values)
        end
    end
    s === nothing || _scc_line(line[], "unexpected data after the last block")
    return _scc_validate(SCC2020(F, ranks, grades, matrices))
end

function _scc_read_header(io)
    line = Ref(0)
    _scc_header(io, line, "magic word") == "scc2020" ||
        _scc_line(line[], "expected 'scc2020'")
    n = _scc_integer(_scc_header(io, line, "parameter count"), line[], "parameter count")
    # Bound tuple specialization before constructing a type from an untrusted header.
    1 <= n <= 1024 || _scc_line(line[], "expected between 1 and 1024 parameters")
    ranks = [_scc_integer(w, line[], "rank") for w in split(_scc_header(io, line, "ranks"))]
    length(ranks) >= 2 && all(>=(0), ranks) || _scc_line(line[], "expected at least two nonnegative ranks")
    s = _scc_next(io, line)
    declared = nothing
    if s !== nothing && startswith(s, "--")
        directive = split(s)
        first(directive) == "--field" && length(directive) == 2 ||
            _scc_line(line[], "unsupported or malformed directive '$s'")
        declared = _scc_field(directive[2], line[])
        s = _scc_next(io, line)
    end
    return (; parameter_dim=n, ranks, declared), line, s
end

"""Read only the SCC2020 header for file inspection, with ranks in file order."""
scc_header(path::AbstractString) = open(io -> first(_scc_read_header(io)), path, "r")

"""
    read_scc(path_or_io; field=nothing) -> SCC2020

Read a text SCC2020 presentation or graded chain complex. The header gives the
number of parameters and the free ranks in decreasing degree. Sparse rows
start at zero. Integers, decimals, scientific notation and fractions in the
grades are read exactly. The optional `--field` declaration can specify `QQ`
or `GF(p)` for prime `p`. If absent, `field` defaults to `F2()`. A supplied
field must agree with a declaration. The reader supports 1 to 1024
increasing coordinates.

Call `encode(S)` for a presentation with ranks `r g 0` or `r g`, or
`encode(S; degree=k)` to compute a homology module. Use `write_scc` to
exchange the original complex, including any omitted final grades.
"""
function read_scc(io::IO; field=nothing)
    field isa Union{Nothing,QQField,PrimeField} || _scc_error("expected a rational or prime field")
    header, line, s = _scc_read_header(io)
    declared = header.declared
    if field !== nothing && declared !== nothing && field != declared
        _scc_error("declared field conflicts with the requested field")
    end
    F = something(declared, field, PrimeField(2))
    return _scc_read_blocks(io, line, s, reverse(header.ranks), F, Val(header.parameter_dim))
end

read_scc(path::AbstractString; kwargs...) = open(io -> read_scc(io; kwargs...), path, "r")

function SCC2020(G::GradedComplex{N}; field=PrimeField(2)) where {N}
    field isa Union{QQField,PrimeField} || _scc_error("expected a rational or prime field")
    DataTypes.check_graded_complex(G; throw=true)
    ranks = DataTypes.cell_counts(G)
    grades = Vector{NTuple{N,QQ}}[]
    cursor = 1
    for count in ranks
        block = NTuple{N,QQ}[]
        for j in cursor:cursor+count-1
            g = G.grades[j]
            all(x -> x isa Union{Integer,Rational,AbstractFloat} && isfinite(x), g) ||
                _scc_error("expected finite integer, rational or floating point coordinates")
            push!(block, ntuple(i -> QQ(g[i]), N))
        end
        push!(grades, block)
        cursor += count
    end
    K = coeff_type(field)
    matrices = SparseMatrixCSC{K,Int}[]
    for B in G.boundaries
        values = K[coerce(field, v) for v in nonzeros(B)]
        push!(matrices, dropzeros!(SparseMatrixCSC(size(B)..., copy(B.colptr), copy(rowvals(B)), values)))
    end
    # A complex consisting of vertices alone is a presentation with no relations.
    if length(ranks) == 1
        push!(ranks, 0)
        push!(grades, NTuple{N,QQ}[])
        push!(matrices, spzeros(K, ranks[1], 0))
    end
    return _scc_validate(SCC2020(field, ranks, grades, matrices))
end

# Use decimals when they terminate, so decimal-only readers such as mpfree
# can read ordinary input again. Never round a fraction for export.
function _scc_grade_text(x::QQ)
    d = denominator(x)
    d == 1 && return string(numerator(x))
    twos = trailing_zeros(d)
    d >>= twos
    fives = 0
    while iszero(rem(d, 5))
        d = div(d, 5)
        fives += 1
    end
    d == 1 || return rational_to_string(x)
    places = max(twos, fives)
    digits = lpad(string(abs(numerator(x)) * big(2)^(places-twos) * big(5)^(places-fives)), places+1, '0')
    return string(x < 0 ? "-" : "", digits[1:end-places], ".", digits[end-places+1:end])
end

_scc_coefficient_text(v::QQ) = rational_to_string(v)
_scc_coefficient_text(v::FpElem) = string(v.val)

function _write_scc(io, S)
    println(io, "scc2020")
    println(io, DataTypes.parameter_dim(S))
    println(io, join(reverse(S.ranks), ' '))
    S.field == PrimeField(2) || println(io, "--field ", _scc_field_name(S.field))
    for i in reverse(eachindex(S.grades))
        for (j, g) in enumerate(S.grades[i])
            print(io, join(_scc_grade_text.(g), ' '))
            if i > 1
                B = S.boundaries[i-1]
                print(io, " ;")
                for p in nzrange(B, j)
                    v = nonzeros(B)[p]
                    iszero(v) && continue
                    print(io, ' ', rowvals(B)[p]-1)
                    isone(v) || print(io, ':', _scc_coefficient_text(v))
                end
            end
            println(io)
        end
    end
    return nothing
end

"""
    write_scc(path_or_io, S::SCC2020)
    write_scc(path_or_io, G::GradedComplex; field=F2())

Write an SCC2020 file after checking the grading and chain condition. For a
`GradedComplex` choose the field explicitly if it differs from the default.
Floating point grades are converted to their exact binary rational values.
Rows are sorted, comments are discarded and nonterminating decimals are
written as fractions. A stream supplied by the caller stays open.
"""
write_scc(io::IO, S::SCC2020) = _write_scc(io, _scc_validate(S))
function write_scc(path::AbstractString, S::SCC2020)
    _scc_validate(S)
    return open(io -> _write_scc(io, S), path, "w")
end
write_scc(dest::Union{IO,AbstractString}, G::GradedComplex; field=PrimeField(2)) =
    write_scc(dest, SCC2020(G; field))
