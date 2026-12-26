"""A Fringe language, operation or resource requirement that TamerOp cannot handle."""
struct UnsupportedFringe <: Exception
    reason::String
end
Base.showerror(io::IO, e::UnsupportedFringe) = print(io, "Fringe: ", e.reason)

_fringe_error(msg) = throw(ArgumentError("Fringe: $msg"))
_fringe_unsupported(msg) = throw(UnsupportedFringe(msg))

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

function _fringe_edge!(P, a, b)
    push!(get!(Vector{Int}, P.succ, a), b)
    push!(get!(Vector{Int}, P.pred, b), a)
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

function _fringe_contains(P, e::_FiniteRegion, v)
    e.kind === :all && return true
    e.kind === :empty && return false
    e.kind === :up && return any(g -> _fringe_leq(P, g, v), e.generators)
    return any(g -> _fringe_leq(P, v, g), e.generators)
end

function _fringe_poset(order)
    if order.n > 0 && !isempty(order.sizes)
        # Julia's product changes the first coordinate fastest.
        return ProductOfChainsPoset(Tuple(reverse(order.sizes)))
    end
    L = falses(order.n, order.n)
    for i in 1:order.n
        L[i,i] = true
    end
    for i in keys(order.succ), j in _fringe_reachable(order.succ, (i,))
        L[i,j] = true
    end
    # The graph has already passed the acyclicity check.
    return FinitePoset(L; check=false)
end

# Queries in the original grading domain. Distinct, even incomparable, grades
# can have the same label in a finite encoding.
function _fringe_grade(P::_FiniteGrades, x)
    if isnothing(P.labels)
        x isa Integer && !(x isa Bool) && 1 <= x <= P.n ||
            _fringe_error("expected a vertex index in 1..$(P.n)")
        return Int(x)
    end
    x isa AbstractString || _fringe_error("expected a vertex name")
    i = get(P.labels, x, 0)
    i > 0 || _fringe_error("undeclared vertex '$x'")
    return i
end

function _fringe_coordinates(n, x, lattice)
    (x isa Tuple || x isa AbstractVector) && length(x) == n ||
        throw(DimensionMismatch("expected $n coordinates"))
    if lattice
        all(t -> t isa Integer && !(t isa Bool), x) ||
            _fringe_error("lattice coordinates must be integers")
        return x
    end
    all(t -> t isa Real && isfinite(t), x) || _fringe_error("expected finite real coordinates")
    return map(_grade_value, x)
end

_sparse_order(n) = _FiniteGrades(n,nothing,Int[],_FringeEdges(),_FringeEdges())
function _product_order(widths)
    n = foldl(Base.checked_mul, widths; init=1)
    return _FiniteGrades(n,nothing,widths,_FringeEdges(),_FringeEdges())
end

function _foreach_order_edge(f,P)
    P.n == 0 && return
    if isempty(P.sizes)
        for (a,bs) in P.succ, b in bs
            f(a,b)
        end
    else
        stride = 1
        for width in Iterators.reverse(P.sizes)
            for base in 1:stride*width:P.n, a in base:base+stride*(width-1)-1
                f(a,a+stride)
            end
            stride *= width
        end
    end
end

function _finite_grades(source, cells)
    source.labels === nothing && return collect(cells)
    names = Dict(v=>k for (k,v) in source.labels)
    return [names[i] for i in cells]
end

# Queries that resolve regions of a Fringe document.
function _fringe_pair(d, spec, x, y)
    if d.domain === :finite
        p, q = _fringe_grade(spec.order, x), _fringe_grade(spec.order, y)
        _fringe_leq(spec.order, p, q) || _fringe_error("expected source <= target")
        return p, q
    end
    return _fringe_coordinate_pair(length(d.parameters), d.domain === :lattice, x, y)
end

function _fringe_coordinate_pair(n, lattice, x, y)
    p = _fringe_coordinates(n, x, lattice)
    q = _fringe_coordinates(n, y, lattice)
    all(i -> p[i] <= q[i], 1:n) || _fringe_error("expected source <= target")
    return p, q
end
