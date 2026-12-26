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
