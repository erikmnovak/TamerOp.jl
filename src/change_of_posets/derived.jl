# Left derived pushforward uses P_i in degree -i. Right derived pushforward
# uses E^i in degree i. Select the prefix before translating any terms.
function _resolution_prefix(side, M, supplied, n, session_cache, threads)
    left = side === :left
    res = supplied
    if res === nothing
        resolve = left ? projective_resolution : injective_resolution
        cache = _resolution_cache_from_session(nothing, session_cache, M)
        res = resolve(M, ResolutionOptions(maxlen=n); threads, cache)
    end
    expected = left ? ProjectiveResolution : InjectiveResolution
    res isa expected || throw(ArgumentError("expected a $expected for the $side pushforward"))
    DerivedFunctors.source_module(res) === M ||
        throw(ArgumentError("the resolution must belong to the specified module"))
    terms = left ? res.Pmods : res.Emods
    length(terms) >= n+1 && length(res.d_mor) >= n && length(res.gens) >= n+1 &&
        (!left || length(res.d_mat) >= n) ||
        throw(ArgumentError("derived degrees through $(n-1) require a resolution through degree $n"))
    # Increasing cochain order gives every differential endpoints i and i+1.
    order = left ? (n+1:-1:1) : (1:n+1)
    diffs = left ? (n:-1:1) : (1:n)
    return (; res, order, terms=view(terms,order), diffs=view(res.d_mor,diffs), tmin=left ? -n : 0)
end

function _pushed_resolution(plan, prefix, cache, check, threads)
    key = (:pushed_resolution, plan.pi, plan.side, prefix.res, length(prefix.diffs), check)
    return _cached_translation(cache, key) do
        images = [_kan_image(plan, M, cache, threads) for M in prefix.terms]
        terms = [image.value for image in images]
        diffs = [_kan_morphism(plan, d, images[i], images[i+1], threads)
                 for (i,d) in enumerate(prefix.diffs)]
        complex = ModuleCochainComplex(terms, diffs; tmin=prefix.tmin, check)
        (; complex, images)
    end
end

# Both lifts give ordinary module morphisms in resolution order. Only the
# projective lift is stored as coefficients on the principal summands.
function _lift_components(f, a::ProjectiveResolution, b::ProjectiveResolution, n)
    coeffs = lift_chainmap(a, b, f; maxlen=n)
    return [_projective_component(a, b, i, C) for (i,C) in enumerate(coeffs)]
end
_lift_components(f, a::InjectiveResolution, b::InjectiveResolution, n) =
    lift_injective_chainmap(f, a, b; upto=n)

function _translate_resolution(pi, side, M::PModule, n, check, threads, session_cache; res=nothing)
    prefix = _resolution_prefix(side, M, res, n, session_cache, threads)
    cache = _translation_cache(session_cache, pi)
    plan = _kan_plan(pi, side, cache)
    return _pushed_resolution(plan, prefix, cache, check, threads).complex
end

function _translate_resolution(pi, side, f::PMorphism{K}, n, check, threads, session_cache;
                                res_dom=nothing, res_cod=nothing) where {K}
    a = _resolution_prefix(side, f.dom, res_dom, n, session_cache, threads)
    b = f.dom === f.cod && res_dom === res_cod ? a :
        _resolution_prefix(side, f.cod, res_cod, n, session_cache, threads)
    cache = _translation_cache(session_cache, pi)
    key = (:pushed_lift, pi, side, f, a.res, b.res, n, check)
    return _cached_translation(cache, key) do
        plan = _kan_plan(pi, side, cache)
        dom = _pushed_resolution(plan, a, cache, check, threads)
        cod = a.res === b.res ? dom : _pushed_resolution(plan, b, cache, check, threads)
        lift = _lift_components(f, a.res, b.res, n)
        comps = PMorphism{K}[_kan_morphism(plan, lift[k], dom.images[i], cod.images[i], threads)
                             for (i,k) in enumerate(a.order)]
        ModuleCochainMap(dom.complex, cod.complex, comps; check)
    end
end

function _push_complex(pi, side, object, df; check::Bool=true, threads::Bool=Threads.nthreads()>1,
                       session_cache::Union{Nothing,SessionCache}=nothing, kwargs...)
    model = side === :left ? :projective : :injective
    DerivedFunctors._validate_native_derived_options(df, "pushforward_$(side)_complex", model)
    check && _check_translation(pi, object, pi.Q)
    # Computing H in the last requested degree needs its adjacent differential.
    return _translate_resolution(pi, side, object, df.maxdeg+1, check, threads, session_cache; kwargs...)
end

_cohomology(C::ModuleCochainComplex, t) = cohomology_module(C,t)
_cohomology(F::ModuleCochainMap, t) = induced_map_on_cohomology_modules(F,t)

function _derived_pushforward(pi, side, object, df; session_cache=nothing, kwargs...)
    C = _push_complex(pi, side, object, df; session_cache, kwargs...)
    cache = _translation_cache(session_cache, pi)
    return _cached_translation(cache, (:kan_cohomology, pi, side, C)) do
        [_cohomology(C, side === :left ? -i : i) for i in 0:df.maxdeg]
    end
end

"""
    pushforward_left_complex(pi, object, opts; check=true, threads=Threads.nthreads()>1, session_cache=nothing)

Apply the left Kan extension to a projective resolution of a module, or to
a lift of a morphism between resolutions. For `d = opts.maxdeg`, the result
has degrees `-(d+1):0`. Its cohomology in degree `-i` computes the left
derived pushforward in degree `i` for `0 <= i <= d`.

Supply a projective resolution with `res` for a module, or `res_dom` and
`res_cod` for a morphism. Only terms through index `d+1` are used.
"""
pushforward_left_complex(pi::EncodingMap, object::Union{PModule,PMorphism},
                         df::DerivedFunctorOptions; kwargs...) =
    _push_complex(pi, :left, object, df; kwargs...)
pushforward_left_complex(pi::EncodingMap, object::Union{PModule,PMorphism};
                         opts::DerivedFunctorOptions=DerivedFunctorOptions(), kwargs...) =
    pushforward_left_complex(pi, object, opts; kwargs...)

"""
    pushforward_right_complex(pi, object, opts; check=true, threads=Threads.nthreads()>1, session_cache=nothing)

Apply the right Kan extension to an injective resolution of a module, or to
a lift of a morphism between resolutions. For `d = opts.maxdeg`, the result
has degrees `0:d+1`. Its cohomology in degree `i` computes the right derived
pushforward in degree `i` for `0 <= i <= d`.

Supply an injective resolution with `res` for a module, or `res_dom` and
`res_cod` for a morphism. Only terms through index `d+1` are used.
"""
pushforward_right_complex(pi::EncodingMap, object::Union{PModule,PMorphism},
                          df::DerivedFunctorOptions; kwargs...) =
    _push_complex(pi, :right, object, df; kwargs...)
pushforward_right_complex(pi::EncodingMap, object::Union{PModule,PMorphism};
                          opts::DerivedFunctorOptions=DerivedFunctorOptions(), kwargs...) =
    pushforward_right_complex(pi, object, opts; kwargs...)

"""
    derived_pushforward_left(pi, object; opts=DerivedFunctorOptions(), kwargs...)
    derived_pushforward_left(pi, object, opts; kwargs...)

Return the left derived pushforwards of a module or morphism on `pi.Q`.
Entry `i+1` is the cohomology module or induced map in degree `-i` on
`pi.P`. The options accept the projective model or `:auto`. For resolution
and cache arguments see [`pushforward_left_complex`](@ref).
"""
derived_pushforward_left(pi::EncodingMap, object::Union{PModule,PMorphism},
                         df::DerivedFunctorOptions; kwargs...) =
    _derived_pushforward(pi, :left, object, df; kwargs...)
derived_pushforward_left(pi::EncodingMap, object::Union{PModule,PMorphism};
                         opts::DerivedFunctorOptions=DerivedFunctorOptions(), kwargs...) =
    derived_pushforward_left(pi, object, opts; kwargs...)

"""
    derived_pushforward_right(pi, object; opts=DerivedFunctorOptions(), kwargs...)
    derived_pushforward_right(pi, object, opts; kwargs...)

Return the right derived pushforwards of a module or morphism on `pi.Q`.
Entry `i+1` is the cohomology module or induced map in degree `i` on
`pi.P`. The options accept the injective model or `:auto`. For resolution
and cache arguments see [`pushforward_right_complex`](@ref).
"""
derived_pushforward_right(pi::EncodingMap, object::Union{PModule,PMorphism},
                          df::DerivedFunctorOptions; kwargs...) =
    _derived_pushforward(pi, :right, object, df; kwargs...)
derived_pushforward_right(pi::EncodingMap, object::Union{PModule,PMorphism};
                          opts::DerivedFunctorOptions=DerivedFunctorOptions(), kwargs...) =
    derived_pushforward_right(pi, object, opts; kwargs...)

"""Left derived pushforward in increasing homological degree."""
const Lpushforward_left = derived_pushforward_left
"""Right derived pushforward in increasing cohomological degree."""
const Rpushforward_right = derived_pushforward_right
