# Integer lattice regions and the shared checks for discrete orders.
struct _LatticeRegion
    flat::Bool
    bounds::Vector{Union{Nothing,BigInt}}
end

function _fringe_lattice_spec(d)
    defs = Dict{String,_LatticeRegion}()
    for (name, text) in d.regions
        _fringe_definition(defs, name, text)
        m = match(r"\A(flat|injective)[ \t]*\(([^()]*)\)\z", text)
        m === nothing && _fringe_error("invalid Flange expression for '$name'")
        args = split(m[2], ',')
        length(args) == length(d.parameters) ||
            _fringe_error("expected one bound per parameter in '$name'")
        bounds = Union{Nothing,BigInt}[]
        for token in args
            s = strip(token)
            s == "*" || occursin(r"\A[+-]?[0-9]+\z", s) ||
                _fringe_error("expected an integer or '*' in '$name'")
            push!(bounds, s == "*" ? nothing : parse(BigInt, s))
        end
        defs[name] = _LatticeRegion(m[1] == "flat", bounds)
    end
    return (; _fringe_resolve(d, defs)..., order=nothing, definitions=defs)
end

function _fringe_contains(::Nothing, e::_LatticeRegion, x)
    return all(eachindex(e.bounds)) do i
        b = e.bounds[i]
        isnothing(b) || (e.flat ? b <= x[i] : x[i] <= b)
    end
end

_fringe_role(::Nothing, e::_LatticeRegion, column) =
    e.flat == column || all(isnothing, e.bounds)

function _fringe_intersect(::Nothing, u::_LatticeRegion, d::_LatticeRegion)
    return all(eachindex(u.bounds)) do i
        a, b = u.bounds[i], d.bounds[i]
        isnothing(a) || isnothing(b) || a <= b
    end
end

function _fringe_discrete_checks(d, spec)
    P = spec.order
    for c in unique(spec.cols)
        _fringe_role(P, spec.exprs[c], true) ||
            _fringe_error("column region '$(spec.names[c])' is not an upset")
    end
    for r in unique(spec.rows)
        _fringe_role(P, spec.exprs[r], false) ||
            _fringe_error("row region '$(spec.names[r])' is not a downset")
    end
    # Check before constructing a native flange, which drops disjoint entries.
    _fringe_overlaps(d.matrix, spec) do i, j, r, c
        _fringe_intersect(P, spec.exprs[c], spec.exprs[r]) ||
            _fringe_error("entry ($i, $j) is nonzero but '$(spec.names[r])' and '$(spec.names[c])' are disjoint")
    end
end

# The native integer backend stores translations as machine integers.
# Reading, checking and direct queries retain arbitrary integer bounds.
function _fringe_summand(T, e, n)
    free = BitVector(isnothing(b) for b in e.bounds)
    translation = ntuple(n) do i
        b = e.bounds[i]
        isnothing(b) && return 0
        typemin(Int) < b < typemax(Int) ||
            _fringe_unsupported("lattice bound $b exceeds the native encoding range")
        return Int(b)
    end
    return T(Face(n, free), translation)
end

function _fringe_flange(d, spec)
    n = length(d.parameters)
    flats = IndFlat{n}[_fringe_summand(IndFlat, spec.exprs[i], n) for i in spec.cols]
    injectives = IndInj{n}[_fringe_summand(IndInj, spec.exprs[i], n) for i in spec.rows]
    return Flange(n, flats, injectives, d.matrix; field=d.field)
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

function _fringe_native(d, spec, P)
    order = spec.order
    masks = map(spec.exprs) do e
        e.kind === :all && return trues(order.n)
        e.kind === :empty && return falses(order.n)
        if isempty(order.sizes)
            mask = falses(order.n)
            edges = e.kind === :up ? order.succ : order.pred
            for i in _fringe_reachable(edges, e.generators)
                mask[i] = true
            end
            return mask
        end
        return BitVector(_fringe_contains(order, e, i) for i in 1:order.n)
    end
    U = FiniteFringe.Upset{typeof(P)}[FiniteFringe.Upset(P, masks[i]) for i in spec.cols]
    D = FiniteFringe.Downset{typeof(P)}[FiniteFringe.Downset(P, masks[i]) for i in spec.rows]
    return FringeModule{eltype(d.matrix)}(P, U, D, _fringe_native_matrix(d.matrix); field=d.field)
end
