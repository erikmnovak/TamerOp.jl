# Exact coordinates and the two supported kinds of source order.
"""A Fringe language, operation or resource requirement that TamerOp cannot handle."""
struct UnsupportedFringe <: Exception
    reason::String
end
Base.showerror(io::IO, e::UnsupportedFringe) = print(io, "Fringe: ", e.reason)

_fringe_error(msg) = throw(ArgumentError("Fringe: $msg"))
_fringe_unsupported(msg) = throw(UnsupportedFringe(msg))

const _COORDINATE_POLYNOMIAL_RING = first(Nemo.polynomial_ring(Nemo.ZZ, :x; cached=false))

function _coordinate_roots(p)
    roots = sort!(filter(isreal, Nemo.roots(Nemo.QQBar, p)))
    return unique!(roots)
end

function _coordinate_root_data(x::AlgebraicReal)
    p = Nemo.minpoly(_COORDINATE_POLYNOMIAL_RING, x.value)
    roots = _coordinate_roots(p)
    index = findfirst(==(x.value), roots)
    index === nothing && error("exact coordinate has no real root in its minimal polynomial")
    return p, roots, index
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

function _project_edge!(P, a, b, generated)
    a==b && return
    if generated
        _fringe_edge!(P,a,b)
    else
        _fringe_leq(P,a,b) || _encoding_error("classifier reverses or loses a comparison")
    end
end

# Intersect the runs with a copy shifted back by one stride. Two constant
# runs contribute one pair. If either label varies, visit each such step.
# The final slab in each block has no successor along this coordinate.
function _project_runs!(T,Q,labels,generated)
    stride = 1
    for width in Iterators.reverse(Q.sizes)
        width == 1 && continue
        block = stride*width
        i = left = right = 1
        while i <= Q.n-stride
            offset = (i-1) % block
            if offset >= block-stride
                i += block-offset
                continue
            end
            while labels.ends[left] < i
                left += 1
            end
            while labels.ends[right] < i+stride
                right += 1
            end
            a = _assignment_value(labels,left,i)
            b = _assignment_value(labels,right,i+stride)
            _project_edge!(T,a,b,generated)
            if labels.ranges[left] || labels.ranges[right]
                i += 1
            else
                i = min(labels.ends[left],labels.ends[right]-stride)+1
            end
        end
        stride = block
    end
end
