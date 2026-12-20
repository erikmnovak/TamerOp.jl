# The order on finite grades. Keep the written generators for interchange.
# A sparse order needs storage only for vertices incident to an edge.
function _fringe_read_order(io)
    line = _fringe_record(io)
    tokens = _fringe_words(line, "vertices")
    vertices = length(tokens) == 1 && occursin(r"^[0-9]+$", only(tokens)) ?
        _fringe_nat(only(tokens)) : _fringe_list(line, "vertices")
    line = _fringe_record(io)
    h = _fringe_words(line, "relations")
    isempty(h) && _fringe_error("missing relation count or order")
    records = String[line]
    if length(h) == 1 && h[1] != "chain"
        for i in 1:_fringe_nat(h[1])
            record = _fringe_record(io)
            record === nothing && _fringe_error("missing relation $i")
            push!(records, record)
        end
    end
    return _FringeOrder(vertices, records)
end

const _FringeEdges = Dict{Int,Vector{Int}}
struct _FiniteGrades
    n::Int
    labels::Union{Nothing,Dict{String,Int}}
    # Empty sizes indicate an explicit graph. Otherwise use mixed radix
    # coordinates, with the last axis varying fastest.
    sizes::Vector{Int}
    succ::_FringeEdges
    pred::_FringeEdges
end

function _fringe_vertex(P::_FiniteGrades, s)
    if isnothing(P.labels)
        v = _fringe_nat(s)
        1 <= v <= P.n || _fringe_error("vertex $s outside 1..$(P.n)")
        return v
    end
    v = get(P.labels, s, 0)
    v > 0 || _fringe_error("undeclared vertex '$s'")
    return v
end

function _fringe_edge!(P, a, b)
    push!(get!(Vector{Int}, P.succ, a), b)
    push!(get!(Vector{Int}, P.pred, b), a)
end

function _fringe_generator!(P, record)
    args = split(record)
    if isnothing(P.labels) && length(args) == 2 && args[1] == "chain"
        span = _fringe_span(args[2], P.n)
        for i in first(span):last(span)-1
            _fringe_edge!(P, i, i+1)
        end
    elseif isnothing(P.labels) && length(args) == 3 && args[1] == "pairs"
        a = _fringe_span(args[2], P.n)
        b = _fringe_span(args[3], P.n)
        length(a) == length(b) || _fringe_error("pairs requires equally long ranges")
        for (i,j) in zip(a,b)
            _fringe_edge!(P, i, j)
        end
    elseif length(args) == 2
        _fringe_edge!(P, _fringe_vertex(P,args[1]), _fringe_vertex(P,args[2]))
    else
        _fringe_error("invalid relation '$record'")
    end
end

function _fringe_acyclic(P)
    incoming = Dict(i => length(v) for (i,v) in P.pred)
    ready = Int[i for i in keys(P.succ) if !haskey(incoming,i)]
    while !isempty(ready)
        i = pop!(ready)
        haskey(P.succ, i) || continue
        for j in P.succ[i]
            incoming[j] -= 1
            iszero(incoming[j]) && push!(ready, j)
        end
    end
    all(iszero, values(incoming)) || _fringe_error("cycle in vertex relations")
end

function _fringe_order(o, validation)
    n = _fringe_nvertices(o)
    labels = nothing
    if o.vertices isa Vector{String}
        all(_fringe_name, o.vertices) && allunique(o.vertices) ||
            _fringe_error("expected distinct vertex names")
        labels = Dict(v=>i for (i,v) in enumerate(o.vertices))
    end
    isempty(o.relations) && _fringe_error("missing relations")
    for line in o.relations
        occursin(r"[^\t -~]|#", line) && _fringe_error("invalid character in relation")
    end
    h = _fringe_words(first(o.relations), "relations")
    isempty(h) && _fringe_error("missing relations")
    P = _FiniteGrades(n, labels, Int[], _FringeEdges(), _FringeEdges())
    if labels === nothing && h == ["chain"]
        push!(P.sizes, n)
    elseif labels === nothing && first(h) == "grid" && length(h) > 1
        remaining = n
        for s in h[2:end]
            width = _fringe_nat(s)
            width > 0 && remaining % width == 0 ||
                _fringe_error("grid sizes must be positive and multiply to $n")
            remaining = div(remaining, width)
            push!(P.sizes, width)
        end
        remaining == 1 || _fringe_error("grid sizes must multiply to $n")
    else
        length(h) == 1 && _fringe_nat(first(h)) == length(o.relations)-1 ||
            _fringe_error("expected a matching count of relations")
        for record in Iterators.drop(o.relations, 1)
            _fringe_generator!(P, record)
        end
        validation === :strict && _fringe_acyclic(P)
        # The same chain can be spelled with one range, with adjacent
        # pairs, or with redundant comparisons in addition to those pairs.
        if n > 1 && length(P.succ) == n-1 &&
           all(i -> haskey(P.succ,i) && i+1 in P.succ[i] && all(>(i), P.succ[i]), 1:n-1)
            push!(P.sizes, n)
        end
        return P
    end
    length(o.relations) == 1 || _fringe_error("extra order records")
    return P
end

# Visit the closure of a set of generators, including each generator.
function _fringe_reachable(edges, seeds)
    seen = Set{Int}(seeds)
    stack = collect(seen)
    while !isempty(stack)
        a = pop!(stack)
        haskey(edges, a) || continue
        for b in edges[a]
            b in seen && continue
            push!(seen, b)
            push!(stack, b)
        end
    end
    return seen
end

function _fringe_leq(P::_FiniteGrades, a, b)
    a == b && return true
    if isempty(P.sizes)
        haskey(P.succ,a) && haskey(P.pred,b) || return false
        return b in _fringe_reachable(P.succ, (a,))
    end
    a > b && return false
    x, y = a-1, b-1
    for width in Iterators.reverse(P.sizes)
        x, i = divrem(x, width)
        y, j = divrem(y, width)
        i <= j || return false
    end
    return true
end

struct _FiniteRegion
    kind::Symbol
    generators::Vector{Int}
end

function _fringe_finite_region(P, text, index=nothing)
    text == "true" && return _FiniteRegion(:all, Int[])
    text == "false" && return _FiniteRegion(:empty, Int[])
    m = match(r"\A(up|down)[ \t]*\(([^()]*)\)\z", text)
    m === nothing && _fringe_error("invalid finite region '$text'")
    args = strip(m[2])
    isempty(args) && return _FiniteRegion(:empty, Int[])
    # Zero marks a bound index. A literal zero is never a vertex.
    gens = Int[strip(s) == index ? 0 : _fringe_vertex(P,strip(s)) for s in split(args, ',')]
    return _FiniteRegion(Symbol(m[1]), unique!(gens))
end

function _fringe_finite_spec(d, validation)
    P = _fringe_order(d.order, validation)
    defs = Dict{String,_FiniteRegion}()
    for (name,text) in d.regions
        _fringe_definition(defs, name, text)
        defs[name] = _fringe_finite_region(P, text)
    end
    families = Set{String}()
    for f in d.families
        isnothing(P.labels) && _fringe_name(f.index) ||
            _fringe_error("expected a bound index over numbered vertices")
        _fringe_definition(defs, f.name, f.formula)
        f.name in families && _fringe_error("duplicate family '$(f.name)'")
        push!(families, f.name)
        template = _fringe_finite_region(P, f.formula, f.index)
        for i in 1:P.n
            name = string(f.name, '_', i)
            (haskey(defs, name) || name in families) &&
                _fringe_error("duplicate generated name '$name'")
            defs[name] = _FiniteRegion(template.kind,
                Int[iszero(g) ? i : g for g in template.generators])
        end
    end
    return (; _fringe_resolve(d, defs)..., order=P, definitions=defs)
end

function _fringe_contains(P, e::_FiniteRegion, v)
    e.kind === :all && return true
    e.kind === :empty && return false
    e.kind === :up && return any(g -> _fringe_leq(P, g, v), e.generators)
    return any(g -> _fringe_leq(P, v, g), e.generators)
end

# A downset used as a column (or an upset used as a row) is valid exactly
# when its closure also holds in the other direction.
function _fringe_role(P, e::_FiniteRegion, column)
    e.kind === (column ? :down : :up) || return true
    if !isempty(P.sizes)
        return _fringe_contains(P, e, column ? P.n : 1)
    end
    members = _fringe_reachable(column ? P.pred : P.succ, e.generators)
    edges = column ? P.succ : P.pred
    return all(v -> !haskey(edges,v) || all(in(members), edges[v]), members)
end

function _fringe_intersect(P, u::_FiniteRegion, d::_FiniteRegion)
    (P.n == 0 || u.kind === :empty || d.kind === :empty) && return false
    (u.kind === :all || d.kind === :all) && return true
    # For a shared vertex, some column generator lies below it, hence
    # belongs to the downset. A column generated downward has also passed
    # the upset test. Its generators then lie in the same order components.
    if u.kind === :down && d.kind === :down
        return any(v -> _fringe_contains(P, u, v), d.generators)
    end
    return any(v -> _fringe_contains(P, d, v), u.generators)
end
