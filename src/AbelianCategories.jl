module AbelianCategories

"""
    AbelianCategories

This module collects basic abelian-category constructions for the category of
finite-poset modules (PModule / PMorphism).

Design intent
- Keep these constructions independent of the indicator-resolution algorithms.
- Provide a single home for kernels/cokernels/images, pushouts/pullbacks,
  short exact sequences, and snake lemma output.
- Keep code ASCII-only.

Canonical public story
- Object only: `kernel`, `image`, `cokernel`, `coimage`.
- Object plus universal map: `kernel_with_inclusion`, `image_with_inclusion`,
  `cokernel_with_projection`, `coimage_with_projection`.
- Selected coordinates: `propagate`, then optional `generated_submodule`.
- Submodule bridge: `kernel_submodule`, `image_submodule`, then
  `quotient(S)` or `quotient_with_projection(S)`.
- For exact sequences, prefer constructing with `short_exact_sequence(...)`;
  `ShortExactSequence` is the concrete container type.

Cache usage
- Normal use: leave the documented default `cache=:auto`.
- If you will make many low-level calls on the same poset, call `build_cache!(Q)` once
  and then pass a reused `CoverCache` as `cache=cc`.
- The explicit `cache=cc` form is mainly for advanced/internal loops; most users
  should stay with `cache=:auto`.

Category-theoretic wrappers
- `limit` / `colimit` and the small diagram structs are kept as advanced
  category-theory surfaces.
- For everyday use, prefer the more concrete entrypoints such as `equalizer`,
  `coequalizer`, `pushout`, and `pullback`.

FieldLinAlg computes ranks and solves equations over the coefficient field.

Downstream modules (DerivedFunctors, ModuleComplexes, ChangeOfPosets, ...)
should depend on this module rather than IndicatorResolutions when they only
need general categorical operations.
"""

using LinearAlgebra
using SparseArrays

using ..CoreModules: eye
using ..FiniteFringe: nvertices, leq, cover_edges

using ..FieldLinAlg
import ..Modules

using ..Modules: CoverCache, _get_cover_cache,
                 PModule, PMorphism, id_morphism,
                 direct_sum, direct_sum_with_maps

# ------------------------------- helpers -------------------------------------

@inline function _abelian_validation_error(fn::AbstractString, issues::Vector{String})
    error("$(fn): validation failed:\n - " * join(issues, "\n - "))
end

"""
    ValidationSummary

Display wrapper for validation reports returned by helpers such as
`check_submodule`, `check_short_exact_sequence`, and `check_snake_lemma`.

The canonical validation helpers still return structured `NamedTuple`s for easy
programmatic inspection. Wrap one of those reports with `validation_summary(...)`
when you want a compact REPL/notebook presentation of the same information.
"""
struct ValidationSummary{R}
    report::R
end

"""
    validation_summary(report) -> ValidationSummary

Wrap a validation report in a small display-oriented object.

Use this when you want the report returned by `check_*` helpers to print as a
compact mathematical summary with the issue list laid out line by line.

Best practices
- keep the original `NamedTuple` report for programmatic branching,
- call `validation_summary(report)` when you want a readable notebook or REPL
  display.
"""
@inline validation_summary(report::NamedTuple) = ValidationSummary(report)

@inline function _zero_composition(g::PMorphism, f::PMorphism)::Bool
    f.cod === g.dom || throw(ArgumentError("zero composition: incompatible middle modules"))
    n = nvertices(f.dom.Q)
    length(g.comps) == length(f.comps) == n ||
        throw(DimensionMismatch("zero composition: expected one component per vertex"))
    for v in 1:n
        size(f.comps[v]) == (f.cod.dims[v], f.dom.dims[v]) &&
            size(g.comps[v]) == (g.cod.dims[v], g.dom.dims[v]) ||
            throw(DimensionMismatch("zero composition: incompatible component sizes at vertex $v"))
        Modules._coefficient_product_zero(g.comps[v], f.comps[v]) || return false
    end
    return true
end

_resolve_cover_cache(Q, cc::CoverCache) = Modules._module_cover_cache(Q, cc)

function _resolve_cover_cache(Q, cache::Symbol)
    cache === :auto || error("cache must be :auto or a CoverCache")
    return _get_cover_cache(Q)
end

include("abelian_categories/stalks.jl")
include("abelian_categories/transport.jl")

# ------------------- Kernels, images and cokernels ---------------------------

"""
    kernel_with_inclusion(f; cache=:auto, incremental_cache=nothing) -> (K, iota)

Compute the kernel submodule of `f` together with its inclusion into `dom(f)`.

Inputs:
- `f : A -> B`, a morphism of `PModule`s on a common poset,
- `cache`, either `:auto` or a prebuilt `CoverCache`,
- `incremental_cache`, an optional internal reuse buffer for nearby repeated
  kernel calls.

Returns:
- `K`, the kernel module `ker(f)`,
- `iota : K -> A`, the universal inclusion.

Best practice:
- use `kernel(f)` when you only need the object,
- use `kernel_submodule(f)` when the next step is a quotient,
- keep `cache=:auto` unless you are running a low-level repeated-call loop on a
  fixed poset, in which case `build_cache!(Q)` once and reuse `cache=cc`.
"""
function kernel_with_inclusion(
    f::PMorphism{K};
    cache::Union{Symbol,CoverCache}=:auto,
    incremental_cache::Union{Nothing,AbstractVector}=nothing,
) where {K}
    cc = _resolve_cover_cache(f.dom.Q, cache)
    stalks = _stalks(_kernel_stalk, f, incremental_cache)
    return _with_inclusion(f.dom, stalks, cc; cached=incremental_cache !== nothing)
end

"""
    image_with_inclusion(f; cache=:auto) -> (Im, iota)

Compute the image of a morphism together with its universal inclusion.

Returns:
- `Im`: the image module, supported on the same poset as `cod(f)`,
- `iota`: the inclusion morphism `Im -> cod(f)`.

Best practice:
- use `image(f)` if you only need the object,
- use `image_submodule(f)` if your next step is `quotient(S)`,
- leave `cache=:auto` unless you are explicitly reusing a `CoverCache`.
"""
@inline function image_with_inclusion(f::PMorphism{K}; cache::Union{Symbol,CoverCache}=:auto) where {K}
    cc = _resolve_cover_cache(f.cod.Q, cache)
    return _with_inclusion(f.cod, _stalks(_image_stalk, f), cc)
end

"""
    cokernel_with_projection(f; cache=:auto, incremental_cache=nothing) -> (C, q)

Compute the cokernel of a morphism `f : A -> B`.

Mathematically, this returns the quotient module `C = B / im(f)` together with
the canonical projection `q : B -> C`.

Returns:
- `C`, the cokernel object,
- `q : B -> C`, the universal quotient map.

In this functor category, cokernels are computed stalkwise and the cover-edge
maps of the quotient are induced from those of `B`.

Caching:
- normal use: keep `cache=:auto`
- repeated low-level calls on one poset: call `build_cache!(Q)` once and reuse `cache=cc`
- `incremental_cache` optionally reuses bases between steps of a resolution.

See also: `cokernel`, `image_with_inclusion`, `quotient_with_projection`.
"""
function cokernel_with_projection(
    f::PMorphism{K};
    cache::Union{Symbol,CoverCache}=:auto,
    incremental_cache::Union{Nothing,AbstractVector}=nothing,
) where {K}
    cc = _resolve_cover_cache(f.cod.Q, cache)
    stalks = _stalks(_cokernel_stalk, f, incremental_cache)
    C = _induced_module(f.cod, stalks, cc; dual=true)
    return C, PMorphism(f.cod, C, Matrix{K}[transpose(S.basis) for S in stalks])
end

# ---------------------------------------------------------------------------
# Equalizers / coequalizers (abelian category = kernels / cokernels of f - g)
# ---------------------------------------------------------------------------

"""
    _difference_morphism(f, g) -> PMorphism

Return the stalkwise difference `f - g` of two parallel morphisms.

Both morphisms must have the same domain and codomain. This helper underlies
the equalizer/coequalizer implementations.
"""
function _difference_morphism(f::PMorphism{K}, g::PMorphism{K}) where {K}
    if f.dom !== g.dom || f.cod !== g.cod
        error("need parallel morphisms with the same domain and codomain")
    end
    comps = Matrix{K}[f.comps[i] - g.comps[i] for i in 1:nvertices(f.dom.Q)]
    return PMorphism(f.dom, f.cod, comps)
end

"""
    equalizer(f, g; cache=:auto) -> (E, e)

Equalizer of parallel morphisms `f, g : A -> B`.

In an abelian category, the equalizer is `ker(f - g)` with inclusion map
`e : E -> A`.

Returns:
- `E` : the equalizer object
- `e` : the inclusion `E -> A`

Requirements:
- `f` and `g` must have the same domain and codomain.

Best practice:
- use `equalizer` directly for ordinary computations,
- use `limit(ParallelPairDiagram(f, g))` only when you are intentionally
  writing in the small-diagram categorical layer,
- leave `cache=:auto` unless you already hold a `CoverCache`.

See also: `coequalizer`, `kernel_with_inclusion`, `limit`.
"""
@inline function equalizer(f::PMorphism{K}, g::PMorphism{K}; cache::Union{Symbol,CoverCache}=:auto) where {K}
    cc = _resolve_cover_cache(f.dom.Q, cache)
    f === g && return f.dom, id_morphism(f.dom)
    return kernel_with_inclusion(_difference_morphism(f, g); cache=cc)
end

"""
    coequalizer(f, g; cache=:auto) -> (Q, q)

Coequalizer of parallel morphisms `f, g : A -> B`.

In an abelian category, the coequalizer is `coker(f - g)` with projection map
`q : B -> Q`.

Returns:
- `Q` : the coequalizer object
- `q` : the projection `B -> Q`

Requirements:
- `f` and `g` must be parallel morphisms.

Best practice:
- use `coequalizer` directly for ordinary computations,
- use `colimit(ParallelPairDiagram(f, g))` only in advanced diagram-level code,
- leave `cache=:auto` unless you already hold a `CoverCache`.

See also: `equalizer`, `cokernel_with_projection`, `colimit`.
"""
@inline function coequalizer(f::PMorphism{K}, g::PMorphism{K}; cache::Union{Symbol,CoverCache}=:auto) where {K}
    cc = _resolve_cover_cache(f.cod.Q, cache)
    f === g && return f.cod, id_morphism(f.cod)
    return cokernel_with_projection(_difference_morphism(f, g); cache=cc)
end


"""
    cokernel(f; cache=:auto) -> C

Return only the cokernel object of `f`.

This is the object-only companion of `cokernel_with_projection`.

Returns:
- `C`, the quotient module `cod(f) / im(f)`.

Best practice:
- use this when the quotient map is not needed,
- switch to `cokernel_with_projection` when you need the universal morphism,
- keep `cache=:auto` for normal use.
"""
@inline function cokernel(f::PMorphism{K}; cache::Union{Symbol,CoverCache}=:auto) where {K}
    cc = _resolve_cover_cache(f.cod.Q, cache)
    return _induced_module(f.cod, _stalks(_cokernel_stalk, f), cc; dual=true)
end

"""
    kernel(f; cache=:auto) -> K

Return only the kernel object of `f`.

This is the object-only companion of `kernel_with_inclusion`.

Returns:
- `K`, the submodule `ker(f)` as a `PModule`.

Best practice:
- use this when the inclusion map is not needed,
- switch to `kernel_with_inclusion` or `kernel_submodule` when you need the
  universal morphism or quotient bridge,
- keep `cache=:auto` for normal use.
"""
@inline function kernel(f::PMorphism{K}; cache::Union{Symbol,CoverCache}=:auto) where {K}
    cc = _resolve_cover_cache(f.dom.Q, cache)
    return _induced_module(f.dom, _stalks(_kernel_stalk, f), cc)
end

"""
    image(f; cache=:auto) -> Im

Return only the image object of `f`.

Returns:
- `Im`, the image module viewed as a `PModule` on the codomain poset.

Best practice:
- use this when the inclusion `Im -> cod(f)` is not needed,
- use `image_with_inclusion` for the universal map,
- use `image_submodule` when the next step is `quotient(S)`.
"""
@inline function image(f::PMorphism{K}; cache::Union{Symbol,CoverCache}=:auto) where {K}
    cc = _resolve_cover_cache(f.cod.Q, cache)
    return _induced_module(f.cod, _stalks(_image_stalk, f), cc)
end

"""
    coimage_with_projection(f; cache=:auto) -> (Coim, p)

Compute the coimage of f : A -> B, defined as Coim = A / ker(f),
together with the canonical projection p : A -> Coim.

In an abelian category, the canonical map Coim -> Im is an isomorphism.

Returns:
- `Coim`, the coimage module,
- `p : dom(f) -> Coim`, the canonical quotient projection.

Best practice:
- use `coimage(f)` when you only need the object,
- keep `cache=:auto` unless you are already reusing a `CoverCache`.
"""
@inline function coimage_with_projection(f::PMorphism{K}; cache::Union{Symbol,CoverCache}=:auto) where {K}
    cc = _resolve_cover_cache(f.dom.Q, cache)
    _, inclusion = kernel_with_inclusion(f; cache=cc)
    return cokernel_with_projection(inclusion; cache=cc)
end

"""
    coimage(f; cache=:auto) -> Coim

Return only the coimage object `dom(f) / ker(f)`.

This is the object-only companion of `coimage_with_projection`.

Returns:
- `Coim`, the coimage module.

Best practice:
- use this when the quotient map is not needed,
- use `coimage_with_projection` when you need the universal morphism.
"""
@inline function coimage(f::PMorphism{K}; cache::Union{Symbol,CoverCache}=:auto) where {K}
    return first(coimage_with_projection(f; cache))
end

# Quotients of submodules: for now we represent a submodule by its inclusion morphism.
"""
    quotient_with_projection(iota; cache=:auto) -> (Q, q)

Given a monomorphism iota : N -> M (typically an inclusion), compute the quotient module
Q = M / N together with the projection q : M -> Q.

This is an advanced convenience when you already have an inclusion morphism.
The canonical public path is to build a `Submodule` via `kernel_submodule` or
`image_submodule`, then call `quotient_with_projection(S)`.

Returns:
- `Q`, the quotient module `cod(iota) / dom(iota)`,
- `q : cod(iota) -> Q`, the canonical projection.

Best practice:
- prefer `quotient_with_projection(S::Submodule)` in ordinary code,
- use this overload only when you already have an inclusion morphism in hand.
"""
@inline function quotient_with_projection(iota::PMorphism{K}; cache::Union{Symbol,CoverCache}=:auto) where {K}
    _is_monomorphism(iota) || error("quotient_with_projection: expected a monomorphism (inclusion-like morphism)")
    return cokernel_with_projection(iota; cache)
end

"""
    quotient(iota; cache=:auto) -> Q

Return only the quotient module M/N for an inclusion iota : N -> M.

This is an advanced convenience when you already have an inclusion morphism.
The canonical public path is `quotient(S)` for a `Submodule`.

Returns:
- `Q`, the quotient module `cod(iota) / dom(iota)`.

Best practice:
- prefer `quotient(S::Submodule)` in ordinary user-facing code,
- use this overload only when the inclusion morphism is already available.
"""
@inline function quotient(iota::PMorphism{K}; cache::Union{Symbol,CoverCache}=:auto) where {K}
    return first(quotient_with_projection(iota; cache))
end

# Small predicates

"""
    is_zero_morphism(f) -> Bool

Return `true` exactly when every stalk component of `f` is the zero matrix.

Best practice:
- use this predicate for contract checks and algorithm guards,
- do not infer anything stronger than pointwise zero from it.
"""
function is_zero_morphism(f::PMorphism)
    for A in f.comps
        iszero(A) || return false
    end
    return true
end

"""
    _is_monomorphism(f) -> Bool

Check whether f is a monomorphism in the functor category of P-modules.
For these representations, this is equivalent to f_i being injective for every vertex i.

"""
_is_monomorphism(f::PMorphism) = all(A -> FieldLinAlg.rank(A) == size(A,2), f.comps)

# -----------------------------------------------------------------------------
# Submodules as first-class objects
# -----------------------------------------------------------------------------

"""
    Submodule(incl)

A lightweight categorical wrapper for a submodule `N <= M`.

If `incl : N -> M` is an inclusion morphism, `Submodule(incl)` packages that
subobject as a first-class value. The wrapper is intentionally minimal: it
stores only the inclusion morphism, and the represented module and ambient
module are recovered through accessors.

Best practices
- construct user-facing values with `submodule(incl; ...)` so monicity checks
  and clearer error messages are available,
- inspect with `describe(S)` and `dimensions(S)` before reaching into the stored
  morphism,
- use `submodule_object(S)`, `ambient_module(S)`, and `inclusion_map(S)` rather
  than raw field access.
"""
struct Submodule{K}
    incl::PMorphism{K}  # incl : sub -> ambient
end

"""
    submodule(incl; check_mono=true) -> Submodule

Build a `Submodule` from an inclusion map.

Inputs:
- `incl : N -> M`, intended to represent an inclusion,
- `check_mono`, whether to verify pointwise injectivity first.

Returns:
- `S`, a lightweight `Submodule` wrapper storing the inclusion map.

Best practice:
- leave `check_mono=true` unless the caller already proved monicity and needs to
  avoid duplicate work,
- prefer `kernel_submodule(f)` or `image_submodule(f)` when those canonical
  constructions already provide the submodule you need.
"""
function submodule(incl::PMorphism{K}; check_mono::Bool=true) where {K}
    check_mono && !_is_monomorphism(incl) && error("submodule: given inclusion is not a monomorphism")
    return Submodule{K}(incl)
end

"""
    submodule_object(S::Submodule) -> PModule

Return the module represented by the subobject `S`.

If `S` was built from an inclusion `N <= M`, this returns `N`.

Best practice:
- use this accessor instead of reaching into internal fields or internal helpers
  when you want the stored submodule object explicitly.
"""
@inline submodule_object(S::Submodule) = S.incl.dom

"""
    ambient_module(S::Submodule) -> PModule

Return the ambient module of the subobject `S`.

If `S` represents `N <= M`, this returns `M`.

Best practice:
- use this accessor when you want the ambient object for quotient or image
  constructions, instead of reaching into stored fields.
"""
@inline ambient_module(S::Submodule) = S.incl.cod

"""
    inclusion_map(S::Submodule) -> PMorphism

Return the inclusion morphism stored by `S`.

Best practice:
- use this accessor when passing a `Submodule` back into categorical routines,
  rather than reaching into `S.incl` directly.
"""
@inline inclusion_map(S::Submodule) = S.incl

"""
    dimensions(S::Submodule) -> NamedTuple

Return a compact dimension summary for a `Submodule`.

The result records:
- the number of vertices,
- the stalk dimensions of the represented submodule,
- the stalk dimensions of the ambient module,
- the corresponding total dimensions.
"""
@inline _submodule_dimensions(S::Submodule) = (
    vertices = nvertices(ambient_module(S).Q),
    submodule = copy(submodule_object(S).dims),
    ambient = copy(ambient_module(S).dims),
    submodule_total = sum(submodule_object(S).dims),
    ambient_total = sum(ambient_module(S).dims),
)

"""
    describe(S::Submodule) -> NamedTuple

Return a compact mathematical summary of a `Submodule`.

This is the notebook/REPL companion to `show(S)`: it exposes the field, number
of vertices, and the dimension summary in a structured form.
"""
@inline _submodule_describe(S::Submodule{K}) where {K} = (
    kind = :submodule,
    field = _scalar_name(K),
    dimensions = _submodule_dimensions(S),
)

"""
    check_submodule(S; throw=false) -> NamedTuple

Validate a `Submodule` wrapper built from an inclusion map.

The returned report has fields:
- `kind = :submodule`
- `valid::Bool`
- `issues::Vector{String}`

What is checked
- structural validity of the inclusion morphism,
- structural validity of the represented and ambient modules,
- pointwise monomorphism of the inclusion.

Best practices
- use this after constructing a `Submodule` by hand or after wrapping a map you
  believe to be an inclusion,
- use `throw=true` in tests and scripts when invalid input should stop
  execution immediately.
"""
function check_submodule(S::Submodule{K}; throw::Bool=false) where {K}
    issues = String[]
    rep_sub = Modules.check_module(submodule_object(S))
    rep_amb = Modules.check_module(ambient_module(S))
    rep_incl = Modules.check_morphism(S.incl)
    rep_sub.valid || append!(issues, "submodule object: " .* rep_sub.issues)
    rep_amb.valid || append!(issues, "ambient module: " .* rep_amb.issues)
    rep_incl.valid || append!(issues, "inclusion morphism: " .* rep_incl.issues)
    _is_monomorphism(S.incl) || push!(issues, "expected the stored inclusion map to be a monomorphism")
    report = (
        kind = :submodule,
        valid = isempty(issues),
        issues = issues,
        dimensions = _submodule_dimensions(S),
    )
    throw && !report.valid && _abelian_validation_error("check_submodule", issues)
    return report
end

"""
    quotient_with_projection(S::Submodule; cache=:auto) -> (Q, q)

Compute the quotient of the ambient module by the represented submodule.

If `S` represents `N <= M`, this returns:
- `Q = M / N`,
- `q : M -> Q`, the canonical projection.

This is the canonical public quotient interface for ordinary user code.
Prefer this overload over the inclusion-morphism convenience overload unless
you specifically need to work with raw monomorphisms.
"""
@inline function quotient_with_projection(S::Submodule{K}; cache::Union{Symbol,CoverCache}=:auto) where {K}
    return cokernel_with_projection(S.incl; cache)
end
"""
    quotient(S::Submodule; cache=:auto) -> Q

Return only the quotient object associated to a `Submodule`.

If `S` represents `N <= M`, the returned module is `Q = M / N`.

Best practice:
- use this as the default quotient entrypoint in examples and user-facing code,
- use `quotient_with_projection(S)` when the canonical projection is also
  needed.
"""
@inline function quotient(S::Submodule{K}; cache::Union{Symbol,CoverCache}=:auto) where {K}
    return cokernel(S.incl; cache)
end

"""
    kernel_submodule(f; cache=:auto) -> Submodule

Return ker(f) <= dom(f) as a `Submodule`.

This is part of the canonical bridge from universal constructions to quotients:
`kernel_submodule(f)` / `image_submodule(f)` followed by `quotient(S)`.

Returns:
- `S`, a `Submodule` whose ambient object is `dom(f)` and whose underlying
  inclusion is the universal kernel inclusion.
"""
@inline function kernel_submodule(f::PMorphism{K}; cache::Union{Symbol,CoverCache}=:auto) where {K}
    _, iota = kernel_with_inclusion(f; cache)
    return Submodule{K}(iota)
end

"""
    image_submodule(f; cache=:auto) -> Submodule

Return im(f) <= cod(f) as a `Submodule`.

This is part of the canonical bridge from universal constructions to quotients:
`kernel_submodule(f)` / `image_submodule(f)` followed by `quotient(S)`.

Returns:
- `S`, a `Submodule` whose ambient object is `cod(f)` and whose inclusion is the
  universal image inclusion.
"""
@inline function image_submodule(f::PMorphism{K}; cache::Union{Symbol,CoverCache}=:auto) where {K}
    _, iota = image_with_inclusion(f; cache)
    return Submodule{K}(iota)
end

# -----------------------------------------------------------------------------
# Pushouts and pullbacks
# -----------------------------------------------------------------------------

"""
    pushout(f, g; cache=:auto) -> (P, inB, inC, q, phi)

Compute the pushout of a span A --f--> B and A --g--> C.

Construction:
    P = (B oplus C) / im( (f, -g) : A -> B oplus C )

Returns:
- P : the pushout module
- inB : B -> P
- inC : C -> P
- q : (B oplus C) -> P (the quotient map)
- phi : A -> (B oplus C) (the map whose cokernel defines the pushout)

The maps satisfy inB o f == inC o g.

For most users, leave `cache=:auto`. If you are building many pushouts on the same
poset in a low-level loop, call `build_cache!(Q)` once and pass `cache=cc`.

Best practice:
- prefer `pushout` over `colimit(SpanDiagram(...))` unless you are explicitly
  coding at the diagram level,
- use the returned `inB` and `inC` as the canonical structure maps into the
  pushout object.
"""
function pushout(f::PMorphism{K}, g::PMorphism{K}; cache::Union{Symbol,CoverCache}=:auto) where {K}
    f.dom === g.dom || throw(ArgumentError("pushout requires a common domain"))
    B, C = f.cod, g.cod
    S = direct_sum(B, C)
    phi = PMorphism(f.dom, S, [vcat(F, -G) for (F, G) in zip(f.comps, g.comps)])
    P, q = cokernel_with_projection(phi; cache)
    inB = PMorphism(B, P, [Q[:, 1:b] for (Q, b) in zip(q.comps, B.dims)])
    inC = PMorphism(C, P, [Q[:, b+1:end] for (Q, b) in zip(q.comps, B.dims)])
    return P, inB, inC, q, phi
end

# ---------------------------------------------------------------------------
# Diagram objects + limit/colimit dispatch (small but useful categorical layer)
# ---------------------------------------------------------------------------

"""
Abstract supertype for small diagram objects valued in `PModule{K}`.

This is intentionally minimal: it supports the common finite shapes needed in
everyday categorical algebra:
- discrete pair (product/coproduct)
- parallel pair (equalizer/coequalizer)
- span (pushout)
- cospan (pullback)

This layer is intended for advanced/category-theoretic workflows. For ordinary use,
prefer the concrete constructions `product`, `coproduct`, `equalizer`, `coequalizer`,
`pushout`, and `pullback`.
"""
abstract type AbstractDiagram{K} end

"""
    DiscretePairDiagram(A, B)

The discrete diagram on two objects `A` and `B` (no arrows).

Advanced/category-theory surface for use with `limit` and `colimit`.
"""
struct DiscretePairDiagram{K} <: AbstractDiagram{K}
    A::PModule{K}
    B::PModule{K}
end

"""
    ParallelPairDiagram(f, g)

A parallel pair of morphisms `f, g : A -> B`.

Advanced/category-theory surface for use with `limit` and `colimit`.
"""
struct ParallelPairDiagram{K} <: AbstractDiagram{K}
    f::PMorphism{K}
    g::PMorphism{K}
end

"""
    SpanDiagram(f, g)

A span-shaped diagram `A --f--> B` and `A --g--> C`.

Its colimit is the pushout.

Advanced/category-theory surface for use with `colimit`.
"""
struct SpanDiagram{K} <: AbstractDiagram{K}
    f::PMorphism{K}  # A -> B
    g::PMorphism{K}  # A -> C
end

"""
    CospanDiagram(f, g)

A cospan-shaped diagram `B --f--> D` and `C --g--> D`.

Its limit is the pullback.

Advanced/category-theory surface for use with `limit`.
"""
struct CospanDiagram{K} <: AbstractDiagram{K}
    f::PMorphism{K}  # B -> D
    g::PMorphism{K}  # C -> D
end

"""
    limit(D::DiscretePairDiagram; cache=:auto) -> (P, pA, pB)

Compute the categorical product of the two objects in a discrete pair diagram.

Returns the product object and its two canonical projections. The `cache`
keyword is accepted for API uniformity but is not used in this shape.
"""
@inline function limit(D::DiscretePairDiagram{K}; cache::Union{Symbol,CoverCache}=:auto) where {K}
    _resolve_cover_cache(D.A.Q, cache)
    return product(D.A, D.B)
end

"""
    limit(D::ParallelPairDiagram; cache=:auto) -> (E, e)

Compute the limit of a parallel pair, i.e. the equalizer of the two maps.

Returns the equalizer object together with its inclusion into the common domain.
Prefer `equalizer(f, g)` in ordinary code; this overload is mainly for
advanced/category-theory workflows.
"""
@inline function limit(D::ParallelPairDiagram{K}; cache::Union{Symbol,CoverCache}=:auto) where {K}
    return equalizer(D.f, D.g; cache)
end

"""
    limit(D::CospanDiagram; cache=:auto) -> (P, prB, prC, iota, psi)

Compute the limit of a cospan, i.e. the pullback of the two maps.

Returns the same tuple as `pullback(f, g)`. Prefer `pullback` directly unless
you are intentionally working in the diagram API.
"""
@inline function limit(D::CospanDiagram{K}; cache::Union{Symbol,CoverCache}=:auto) where {K}
    return pullback(D.f, D.g; cache)
end

"""
    colimit(D::DiscretePairDiagram; cache=:auto) -> (S, iA, iB)

Compute the categorical coproduct of the two objects in a discrete pair
diagram.

Returns the coproduct object and its canonical injections. The `cache` keyword
is accepted for API uniformity but is not used in this shape.
"""
@inline function colimit(D::DiscretePairDiagram{K}; cache::Union{Symbol,CoverCache}=:auto) where {K}
    _resolve_cover_cache(D.A.Q, cache)
    return coproduct(D.A, D.B)
end

"""
    colimit(D::ParallelPairDiagram; cache=:auto) -> (Q, q)

Compute the colimit of a parallel pair, i.e. the coequalizer of the two maps.

Returns the coequalizer object together with its quotient map. Prefer
`coequalizer(f, g)` in ordinary code.
"""
@inline function colimit(D::ParallelPairDiagram{K}; cache::Union{Symbol,CoverCache}=:auto) where {K}
    return coequalizer(D.f, D.g; cache)
end

"""
    colimit(D::SpanDiagram; cache=:auto) -> (P, inB, inC, q, phi)

Compute the colimit of a span, i.e. the pushout of the two maps.

Returns the same tuple as `pushout(f, g)`. Prefer `pushout` directly unless you
are intentionally working in the diagram API.
"""
@inline function colimit(D::SpanDiagram{K}; cache::Union{Symbol,CoverCache}=:auto) where {K}
    return pushout(D.f, D.g; cache)
end

"""
    pullback(f, g; cache=:auto) -> (P, prB, prC, iota, psi)

Compute the pullback of a cospan B --f--> D and C --g--> D.

Construction:
    P = ker( (f, -g) : B oplus C -> D )

Returns:
- P : the pullback module
- prB : P -> B
- prC : P -> C
- iota : P -> (B oplus C) (the kernel inclusion)
- psi : (B oplus C) -> D (the map whose kernel defines the pullback)

The projections satisfy f o prB == g o prC.

For most users, leave `cache=:auto`. If you are building many pullbacks on the same
poset in a low-level loop, call `build_cache!(Q)` once and pass `cache=cc`.

Best practice:
- prefer `pullback` over `limit(CospanDiagram(...))` unless you are explicitly
  coding at the diagram level,
- use the returned `prB` and `prC` as the canonical projections.
"""
function pullback(f::PMorphism{K}, g::PMorphism{K}; cache::Union{Symbol,CoverCache}=:auto) where {K}
    f.cod === g.cod || throw(ArgumentError("pullback requires a common codomain"))
    B, C = f.dom, g.dom
    S = direct_sum(B, C)
    psi = PMorphism(S, f.cod, [hcat(F, -G) for (F, G) in zip(f.comps, g.comps)])
    P, iota = kernel_with_inclusion(psi; cache)
    prB = PMorphism(P, B, [J[1:b, :] for (J, b) in zip(iota.comps, B.dims)])
    prC = PMorphism(P, C, [J[b+1:end, :] for (J, b) in zip(iota.comps, B.dims)])
    return P, prB, prC, iota, psi
end

# -----------------------------------------------------------------------------
# Exactness utilities: short exact sequences and snake lemma
# -----------------------------------------------------------------------------

"""
    ShortExactSequence

Concrete container type for a short exact sequence

    0 -> A --i--> B --p--> C -> 0.

Prefer constructing user-facing values with `short_exact_sequence(i, p; ...)`.
Use `ShortExactSequence(...)` directly when you explicitly want the concrete container type.

If `check=true` (default), we verify:
- p o i = 0
- i is a monomorphism (pointwise injective)
- p is an epimorphism (pointwise surjective)
- im(i) = ker(p) as submodules of B (pointwise equality)


This object caches `ker(p)` and `im(i)` once computed, since many downstream
constructions (Ext/Tor LES, snake lemma, etc.) use them repeatedly.

Recommended cache usage:
- normal use: keep `cache=:auto`
- repeated low-level exactness checks on one poset: call `build_cache!(Q)` first and reuse `cache=cc`

For user-facing inspection, prefer:
- `describe(ses)` for a structured summary,
- `dimensions(ses)` for the size data,
- `exactness_summary(ses)` for the cheap cached exactness state,
- `check_short_exact_sequence(ses)` when you want an explicit validation report.
"""
mutable struct ShortExactSequence{K}
    A::PModule{K}
    B::PModule{K}
    C::PModule{K}
    i::PMorphism{K}
    p::PMorphism{K}
    checked::Bool
    exact::Bool
    ker_p::Union{Nothing,Tuple{PModule{K},PMorphism{K}}}
    img_i::Union{Nothing,Tuple{PModule{K},PMorphism{K}}}
end

"""
    ShortExactSequence(i, p; check=true, cache=:auto) -> ShortExactSequence

Construct the concrete `ShortExactSequence` container from two composable maps
`i : A -> B` and `p : B -> C`.

Returns a `ShortExactSequence` object storing the three modules, the two maps,
and lazy caches for `ker(p)` and `im(i)`.

Best practice:
- prefer `short_exact_sequence(i, p; ...)` in user-facing code,
- call this constructor directly only when you explicitly want the concrete type.
"""
function ShortExactSequence(i::PMorphism{K}, p::PMorphism{K};
                           check::Bool=true,
                           cache::Union{Symbol,CoverCache}=:auto) where {K}
    @assert i.cod === p.dom
    ses = ShortExactSequence{K}(i.dom, i.cod, p.cod, i, p, false, false, nothing, nothing)
    if check
        ok = is_exact(ses; cache=cache)
        ok || error("ShortExactSequence: maps do not form a short exact sequence")
    end
    return ses
end

"""
    short_exact_sequence(i, p; check=true, cache=:auto) -> ShortExactSequence

Canonical public constructor for a short exact sequence container.

Returns a validated `ShortExactSequence` when `check=true`, or an unchecked
container when `check=false`.

Best practice:
- use this in examples and user-facing code,
- set `check=false` only when the exactness has already been established
  elsewhere and you want to avoid duplicate work.
"""
@inline short_exact_sequence(i::PMorphism{K}, p::PMorphism{K};
                             check::Bool=true,
                             cache::Union{Symbol,CoverCache}=:auto) where {K} =
    ShortExactSequence(i, p; check=check, cache=cache)

"""
    inclusion_map(ses::ShortExactSequence) -> PMorphism

Return the left map `i : A -> B` stored in the short exact sequence

`0 -> A -i-> B -p-> C -> 0`.

Best practice:
- use this accessor rather than `ses.i` when passing the sequence back into
  categorical code.
"""
@inline inclusion_map(ses::ShortExactSequence) = ses.i

"""
    projection_map(ses::ShortExactSequence) -> PMorphism

Return the right map `p : B -> C` stored in the short exact sequence

`0 -> A -i-> B -p-> C -> 0`.

Best practice:
- use this accessor rather than `ses.p` when you want the canonical quotient map
  from the stored sequence.
"""
@inline projection_map(ses::ShortExactSequence) = ses.p

"""
    exactness_summary(ses::ShortExactSequence) -> NamedTuple

Return a cheap summary of the current exactness state of `ses`.

This helper never recomputes exactness. It only reports:
- whether exactness has already been checked,
- the cached exactness value (or `nothing` if unchecked),
- whether `ker(p)` and `im(i)` have been cached.

Use this when you want a quick status report before deciding whether to call
`is_exact(ses; ...)` or inspect the full sequence more closely.
"""
@inline exactness_summary(ses::ShortExactSequence) = (
    checked = ses.checked,
    exact = ses.checked ? ses.exact : nothing,
    ker_cached = ses.ker_p !== nothing,
    img_cached = ses.img_i !== nothing,
)

"""
    dimensions(ses::ShortExactSequence) -> NamedTuple

Return a compact dimension summary for a `ShortExactSequence`.

The summary records the number of vertices, the stalk dimensions of `A`, `B`,
and `C`, their total dimensions, and the current cached exactness state.
"""
@inline _short_exact_sequence_dimensions(ses::ShortExactSequence) = (
    vertices = nvertices(ses.B.Q),
    A = copy(ses.A.dims),
    B = copy(ses.B.dims),
    C = copy(ses.C.dims),
    A_total = sum(ses.A.dims),
    B_total = sum(ses.B.dims),
    C_total = sum(ses.C.dims),
    checked = ses.checked,
    exact = ses.checked ? ses.exact : nothing,
)

"""
    describe(ses::ShortExactSequence) -> NamedTuple

Return a compact mathematical summary of a `ShortExactSequence`.

This is the structured companion to the pretty-printer and is intended for
notebooks and programmatic inspection.
"""
@inline _short_exact_sequence_describe(ses::ShortExactSequence{K}) where {K} = (
    kind = :short_exact_sequence,
    field = _scalar_name(K),
    dimensions = _short_exact_sequence_dimensions(ses),
    ker_cached = ses.ker_p !== nothing,
    img_cached = ses.img_i !== nothing,
)

"""
    check_short_exact_sequence(ses; throw=false, cache=:auto) -> NamedTuple

Validate a `ShortExactSequence` container.

The returned report has fields:
- `kind = :short_exact_sequence`
- `valid::Bool`
- `issues::Vector{String}`

What is checked
- structural validity of `A`, `B`, `C`,
- structural validity of the maps `i` and `p`,
- composability `i.cod === p.dom`,
- vanishing of `p circ i`,
- exactness via `is_exact(ses; cache=...)`.

Best practices
- use this on hand-built short exact sequence containers,
- leave `cache=:auto` in ordinary code,
- use `throw=true` in tests when any failure should stop execution immediately.
"""
function check_short_exact_sequence(ses::ShortExactSequence{K};
                                    throw::Bool=false,
                                    cache::Union{Symbol,CoverCache}=:auto) where {K}
    issues = String[]
    repA = Modules.check_module(ses.A)
    repB = Modules.check_module(ses.B)
    repC = Modules.check_module(ses.C)
    repi = Modules.check_morphism(ses.i)
    repp = Modules.check_morphism(ses.p)
    repA.valid || append!(issues, "module A: " .* repA.issues)
    repB.valid || append!(issues, "module B: " .* repB.issues)
    repC.valid || append!(issues, "module C: " .* repC.issues)
    repi.valid || append!(issues, "map i: " .* repi.issues)
    repp.valid || append!(issues, "map p: " .* repp.issues)
    ses.i.cod === ses.p.dom || push!(issues, "expected i.cod === p.dom so that the maps are composable")
    if ses.i.cod === ses.p.dom
        _zero_composition(ses.p, ses.i) ||
            push!(issues, "expected the composite p circ i to be the zero morphism")
    end
    is_exact(ses; cache=cache) || push!(issues, "expected the stored sequence to be exact")
    report = (
        kind = :short_exact_sequence,
        valid = isempty(issues),
        issues = issues,
        dimensions = _short_exact_sequence_dimensions(ses),
    )
    throw && !report.valid && _abelian_validation_error("check_short_exact_sequence", issues)
    return report
end

"""
    is_exact(ses; cache=:auto) -> Bool

Check whether the stored maps define a short exact sequence.

Returns `true` exactly when:
- `p circ i = 0`,
- `i` is pointwise injective,
- `p` is pointwise surjective,
- `im(i) = ker(p)` at every vertex.

The result is memoized inside `ses`, so repeated calls are cheap after the first
successful or failed check.
"""
function is_exact(ses::ShortExactSequence{K}; cache::Union{Symbol,CoverCache}=:auto) where {K}
    cc = _resolve_cover_cache(ses.B.Q, cache)
    ses.checked && return ses.exact
    i, p = ses.i, ses.p
    @assert i.dom === ses.A && i.cod === ses.B && p.dom === ses.B && p.cod === ses.C

    # The zero composite gives im(i) <= ker(p). Their already computed
    # dimensions certify equality, injectivity and surjectivity by rank-nullity.
    if _zero_composition(p, i)
        ses.ker_p = kernel_with_inclusion(p; cache=cc)
        ses.img_i = image_with_inclusion(i; cache=cc)
        ker_dims = first(ses.ker_p).dims
        img_dims = first(ses.img_i).dims
        ses.exact = ses.A.dims == img_dims == ker_dims && ses.B.dims == ker_dims + ses.C.dims
    else
        ses.exact = false
    end
    ses.checked = true
    return ses.exact
end

"""
    _assert_exact(ses; cache=:auto) -> Nothing

Internal exactness guard.

Throws an error if `ses` is not exact and otherwise returns `nothing`. This is
used by internal routines such as `snake_lemma` when `check=true`.
"""
function _assert_exact(ses::ShortExactSequence{K}; cache::Union{Symbol,CoverCache}=:auto) where {K}
    is_exact(ses; cache=cache) || error("ShortExactSequence: sequence is not exact")
    return nothing
end

"""
    _induced_map_to_kernel(g, kA, kB) -> PMorphism

Build the morphism induced by `g` on kernels.

Inputs:
- `g : A -> B`,
- `kA : ker(fA) -> A`,
- `kB : ker(fB) -> B`.

Returns the unique morphism `ker(fA) -> ker(fB)` making the evident square
commute.
"""
function _induced_map_to_kernel(g::PMorphism{K},
                                 kA::PMorphism{K},
                                 kB::PMorphism{K}) where {K}
    Q = g.dom.Q
    @assert kA.cod === g.dom
    @assert g.cod === kB.cod
    Kdom = kA.dom
    Kcod = kB.dom
    comps = Vector{Matrix{K}}(undef, nvertices(Q))
    for u in 1:nvertices(Q)
        rhs = g.comps[u] * kA.comps[u]  # B_u x dim kerA_u
        comps[u] = FieldLinAlg.solve_fullcolumn(kB.comps[u], rhs)  # dim kerB_u x dim kerA_u
    end
    return PMorphism(Kdom, Kcod, comps)
end

"""
    _induced_map_from_cokernel(h, qA, qB) -> PMorphism

Build the morphism induced by `h` on cokernels.

Inputs:
- `h : A -> B`,
- `qA : A -> cokerA`,
- `qB : B -> cokerB`.

Returns the unique morphism `cokerA -> cokerB` compatible with the quotient
projections.
"""
function _induced_map_from_cokernel(h::PMorphism{K},
                                    qA::PMorphism{K},
                                    qB::PMorphism{K}) where {K}
    Q = h.dom.Q
    @assert qA.dom === h.dom
    @assert h.cod === qB.dom
    Cdom = qA.cod
    Ccod = qB.cod
    comps = Vector{Matrix{K}}(undef, nvertices(Q))
    for u in 1:nvertices(Q)
        rhs = qB.comps[u] * h.comps[u]
        comps[u] = transpose(FieldLinAlg.solve_fullcolumn(transpose(qA.comps[u]), transpose(rhs)))
    end
    return PMorphism(Cdom, Ccod, comps)
end

"""
    SnakeLemmaResult

Result of `snake_lemma`: it packages the six objects and five maps in the snake lemma
exact sequence, including the connecting morphism delta.

The long exact sequence has the form:

    ker(fA) -> ker(fB) -> ker(fC) --delta--> coker(fA) -> coker(fB) -> coker(fC)

All maps are returned as actual morphisms of P-modules (natural transformations).

For user-facing inspection, prefer:
- `describe(sn)` for a structured overview,
- `dimensions(sn)` for the size data,
- `kernel_objects(sn)` / `cokernel_objects(sn)` for the six stored objects,
- `kernel_inclusions(sn)` / `cokernel_projections(sn)` for the associated
  universal maps,
- `connecting_map(sn)` for the snake-lemma connecting morphism,
- `check_snake_lemma(sn)` for an explicit validation report.
"""
struct SnakeLemmaResult{K}
    kerA::Tuple{PModule{K},PMorphism{K}}   # (KerA, inclusion KerA -> A)
    kerB::Tuple{PModule{K},PMorphism{K}}
    kerC::Tuple{PModule{K},PMorphism{K}}
    cokA::Tuple{PModule{K},PMorphism{K}}   # (CokA, projection A' -> CokA) where A' is cod(fA)
    cokB::Tuple{PModule{K},PMorphism{K}}
    cokC::Tuple{PModule{K},PMorphism{K}}
    k1::PMorphism{K}                       # ker(fA) -> ker(fB)
    k2::PMorphism{K}                       # ker(fB) -> ker(fC)
    delta::PMorphism{K}                    # ker(fC) -> coker(fA)
    c1::PMorphism{K}                       # coker(fA) -> coker(fB)
    c2::PMorphism{K}                       # coker(fB) -> coker(fC)
end

"""
    connecting_map(sn::SnakeLemmaResult) -> PMorphism

Return the connecting morphism `delta : ker(fC) -> coker(fA)` in the snake
lemma exact sequence.
"""
@inline connecting_map(sn::SnakeLemmaResult) = sn.delta

"""
    kernel_objects(sn::SnakeLemmaResult) -> NamedTuple

Return the three kernel objects in the snake-lemma sequence as a named tuple
`(A=..., B=..., C=...)`.

This avoids unpacking the stored `(object, map)` tuples manually.
"""
@inline kernel_objects(sn::SnakeLemmaResult) = (A = sn.kerA[1], B = sn.kerB[1], C = sn.kerC[1])

"""
    kernel_inclusions(sn::SnakeLemmaResult) -> NamedTuple

Return the three kernel inclusions in the snake-lemma sequence as a named tuple
`(A=..., B=..., C=...)`.
"""
@inline kernel_inclusions(sn::SnakeLemmaResult) = (A = sn.kerA[2], B = sn.kerB[2], C = sn.kerC[2])

"""
    cokernel_objects(sn::SnakeLemmaResult) -> NamedTuple

Return the three cokernel objects in the snake-lemma sequence as a named tuple
`(A=..., B=..., C=...)`.
"""
@inline cokernel_objects(sn::SnakeLemmaResult) = (A = sn.cokA[1], B = sn.cokB[1], C = sn.cokC[1])

"""
    cokernel_projections(sn::SnakeLemmaResult) -> NamedTuple

Return the three cokernel projections in the snake-lemma sequence as a named
tuple `(A=..., B=..., C=...)`.
"""
@inline cokernel_projections(sn::SnakeLemmaResult) = (A = sn.cokA[2], B = sn.cokB[2], C = sn.cokC[2])

"""
    dimensions(sn::SnakeLemmaResult) -> NamedTuple

Return a compact dimension summary of the snake-lemma exact sequence.

The summary records the stalk dimensions of the three kernel objects and the
three cokernel objects that appear in the sequence.
"""
@inline _snake_lemma_dimensions(sn::SnakeLemmaResult) = (
    vertices = nvertices(sn.kerA[1].Q),
    kerA = copy(sn.kerA[1].dims),
    kerB = copy(sn.kerB[1].dims),
    kerC = copy(sn.kerC[1].dims),
    cokA = copy(sn.cokA[1].dims),
    cokB = copy(sn.cokB[1].dims),
    cokC = copy(sn.cokC[1].dims),
    kerA_total = sum(sn.kerA[1].dims),
    kerB_total = sum(sn.kerB[1].dims),
    kerC_total = sum(sn.kerC[1].dims),
    cokA_total = sum(sn.cokA[1].dims),
    cokB_total = sum(sn.cokB[1].dims),
    cokC_total = sum(sn.cokC[1].dims),
)

"""
    describe(sn::SnakeLemmaResult) -> NamedTuple

Return a compact mathematical summary of a `SnakeLemmaResult`.

The summary records the scalar type, the size of the underlying poset, and the
dimension summary of the kernel/cokernel sequence.
"""
@inline _snake_lemma_describe(sn::SnakeLemmaResult{K}) where {K} = (
    kind = :snake_lemma,
    field = _scalar_name(K),
    dimensions = _snake_lemma_dimensions(sn),
)

"""
    check_snake_lemma(sn; throw=false) -> NamedTuple

Validate a `SnakeLemmaResult`.

The returned report has fields:
- `kind = :snake_lemma`
- `valid::Bool`
- `issues::Vector{String}`

What is checked
- structural validity of the stored kernel and cokernel objects,
- structural validity of the five sequence maps,
- composability of consecutive maps,
- vanishing of consecutive compositions in the snake-lemma sequence.

Best practices
- use this on hand-built or experimentally modified snake-lemma output,
- use `throw=true` in tests when any contract failure should abort execution.
"""
function check_snake_lemma(sn::SnakeLemmaResult{K}; throw::Bool=false) where {K}
    issues = String[]
    kernel_data = (sn.kerA, sn.kerB, sn.kerC)
    cokernel_data = (sn.cokA, sn.cokB, sn.cokC)
    for (label, pair) in zip((:kerA, :kerB, :kerC), kernel_data)
        M, iota = pair
        repM = Modules.check_module(M)
        repf = Modules.check_morphism(iota)
        repM.valid || append!(issues, "$(label) object: " .* repM.issues)
        repf.valid || append!(issues, "$(label) inclusion: " .* repf.issues)
    end
    for (label, pair) in zip((:cokA, :cokB, :cokC), cokernel_data)
        M, proj = pair
        repM = Modules.check_module(M)
        repf = Modules.check_morphism(proj)
        repM.valid || append!(issues, "$(label) object: " .* repM.issues)
        repf.valid || append!(issues, "$(label) projection: " .* repf.issues)
    end
    for (label, f) in zip((:k1, :k2, :delta, :c1, :c2), (sn.k1, sn.k2, sn.delta, sn.c1, sn.c2))
        rep = Modules.check_morphism(f)
        rep.valid || append!(issues, "$(label): " .* rep.issues)
    end
    consecutive = ((:k1, sn.k1, :k2, sn.k2),
                   (:k2, sn.k2, :delta, sn.delta),
                   (:delta, sn.delta, :c1, sn.c1),
                   (:c1, sn.c1, :c2, sn.c2))
    for (f_label, f, g_label, g) in consecutive
        f.cod === g.dom || push!(issues, "expected $(g_label) to be composable after $(f_label)")
        if f.cod === g.dom
            _zero_composition(g, f) ||
                push!(issues, "expected the consecutive composite $(g_label) circ $(f_label) to be zero")
        end
    end
    report = (
        kind = :snake_lemma,
        valid = isempty(issues),
        issues = issues,
        dimensions = _snake_lemma_dimensions(sn),
    )
    throw && !report.valid && _abelian_validation_error("check_snake_lemma", issues)
    return report
end

"""
    _check_commutative_square(g1, f1, g2, f2) -> Bool

Check whether the square `g1 circ f1 = g2 circ f2` commutes at every stalk.

"""
function _check_commutative_square(g1::PMorphism{K}, f1::PMorphism{K},
                                   g2::PMorphism{K}, f2::PMorphism{K}) where {K}
    Q = f1.dom.Q
    @assert f1.cod === g1.dom
    @assert f2.cod === g2.dom
    @assert f1.dom === f2.dom
    @assert g1.cod === g2.cod
    for u in 1:nvertices(Q)
        left = g1.comps[u] * f1.comps[u]
        right = g2.comps[u] * f2.comps[u]
        left == right || return false
    end
    return true
end

"""
    snake_lemma(top, bottom, fA, fB, fC; check=true, cache=:auto) -> SnakeLemmaResult

Compute the maps and objects in the snake lemma exact sequence for a commutative diagram
with exact rows:

    0 -> A  --i-->  B  --p-->  C  -> 0
          |        |        |
         fA       fB       fC
          |        |        |
    0 -> A' --i'->  B' --p'-> C' -> 0

Inputs:
- top    : ShortExactSequence for the top row (A,B,C,i,p)
- bottom : ShortExactSequence for the bottom row (A',B',C',i',p')
- fA, fB, fC : vertical morphisms A->A', B->B', C->C'

If `check=true`, we verify that both rows are exact and that the two squares commute.

The connecting morphism `delta : ker(fC) -> coker(fA)` is computed explicitly using
linear algebra in each stalk.

This is the canonical public snake-lemma entrypoint.

Recommended cache usage:
- normal use: keep `cache=:auto`
- repeated low-level snake-lemma calls on one poset: call `build_cache!(Q)` first and reuse `cache=cc`
"""
function snake_lemma(top::ShortExactSequence{K},
                     bottom::ShortExactSequence{K},
                     fA::PMorphism{K},
                     fB::PMorphism{K},
                     fC::PMorphism{K};
                     check::Bool=true,
                     cache::Union{Symbol,CoverCache}=:auto) where {K}
    cc = _resolve_cover_cache(top.B.Q, cache)

    if check
        _assert_exact(top; cache=cc)
        _assert_exact(bottom; cache=cc)

        # Squares must commute:
        # fB o i = i' o fA
        ok1 = _check_commutative_square(fB, top.i, bottom.i, fA)
        ok1 || error("snake_lemma: left square does not commute")
        # p' o fB = fC o p
        ok2 = _check_commutative_square(bottom.p, fB, fC, top.p)
        ok2 || error("snake_lemma: right square does not commute")
    end

    # Kernels of vertical maps
    kerA = kernel_with_inclusion(fA; cache=cc)
    kerB = kernel_with_inclusion(fB; cache=cc)
    kerC = kernel_with_inclusion(fC; cache=cc)

    # Cokernels of vertical maps
    cokA = cokernel_with_projection(fA; cache=cc)
    cokB = cokernel_with_projection(fB; cache=cc)
    cokC = cokernel_with_projection(fC; cache=cc)

    (KerA, incKerA) = kerA
    (KerB, incKerB) = kerB
    (KerC, incKerC) = kerC

    (CokA, qA) = cokA
    (CokB, qB) = cokB
    (CokC, qC) = cokC

    Q = top.A.Q

    # Induced maps on kernels: ker(fA) -> ker(fB) -> ker(fC)
    # k1 : KerA -> KerB induced by top.i : A -> B
    k1 = _induced_map_to_kernel(top.i, incKerA, incKerB)

    # k2 : KerB -> KerC induced by top.p : B -> C
    k2 = _induced_map_to_kernel(top.p, incKerB, incKerC)

    # Induced maps on cokernels: coker(fA) -> coker(fB) -> coker(fC)
    # c1 induced by bottom.i : A' -> B'
    c1 = _induced_map_from_cokernel(bottom.i, qA, qB)

    # c2 induced by bottom.p : B' -> C'
    c2 = _induced_map_from_cokernel(bottom.p, qB, qC)

    # Connecting morphism delta : ker(fC) -> coker(fA)
    delta_comps = Vector{Matrix{K}}(undef, nvertices(Q))
    for u in 1:nvertices(Q)
        kdim = KerC.dims[u]
        if kdim == 0 || CokA.dims[u] == 0
            delta_comps[u] = zeros(K, CokA.dims[u], kdim)
            continue
        end

        # Kc is C_u x kdim, columns are a basis of ker(fC_u) (embedded into C_u).
        Kc = incKerC.comps[u]

        # Lift basis elements in C_u to B_u via p : B -> C (top row).
        # Since p_u is surjective in a short exact sequence, we can use a right inverse.
        rinv_p = FieldLinAlg.right_inverse(top.p.comps[u])  # B_u x C_u
        B_lift = rinv_p * Kc  # B_u x kdim

        # Apply fB to get elements in B'_u.
        Bp = fB.comps[u] * B_lift  # B'_u x kdim

        # Since Kc is in ker(fC), commutativity implies Bp is in ker(p') = im(i').
        Ap = FieldLinAlg.solve_fullcolumn(bottom.i.comps[u], Bp)  # A'_u x kdim

        # Project to coker(fA): qA : A' -> CokA
        delta_comps[u] = qA.comps[u] * Ap  # CokA_u x kdim
    end
    delta = PMorphism(KerC, CokA, delta_comps)

    return SnakeLemmaResult{K}(kerA, kerB, kerC, cokA, cokB, cokC, k1, k2, delta, c1, c2)
end

# ---------------------------------------------------------------------------
# Categorical biproduct/product/coproduct wrappers (mathematician-friendly API)
# ---------------------------------------------------------------------------

"""
    biproduct(M, N) -> (S, iM, iN, pM, pN)

Binary biproduct in the abelian category of `PModule`s.

Concretely, this is the direct sum `S = M \\oplus N` with its canonical
injections and projections:

- `iM : M -> S`, `iN : N -> S`
- `pM : S -> M`, `pN : S -> N`

This is a readability wrapper around `direct_sum_with_maps`.

Returns:
- `S`, the biproduct object,
- `iM`, `iN`, the canonical injections,
- `pM`, `pN`, the canonical projections.

See also: `direct_sum_with_maps`, `product`, `coproduct`.
"""
@inline biproduct(M::PModule{K}, N::PModule{K}) where {K} = direct_sum_with_maps(M, N)

"""
    coproduct(M, N) -> (S, iM, iN)

Categorical coproduct of two modules.

In an additive category (in particular for modules), the coproduct is the same
object as the product: the biproduct `M \\oplus N`.

Returns:
- `S`, the coproduct object,
- `iM : M -> S`,
- `iN : N -> S`.

Best practice:
- use `coproduct` for category-theoretic readability,
- use `biproduct` when you want both injections and projections at once.
"""
@inline function coproduct(M::PModule{K}, N::PModule{K}) where {K}
    S, iM, iN, _, _ = direct_sum_with_maps(M, N)
    return S, iM, iN
end

"""
    product(M, N) -> (P, pM, pN)

Categorical product of two modules.

In an additive category (in particular for modules), the product is the same
object as the coproduct: the biproduct `M \\oplus N`.

Returns:
- `P`, the product object,
- `pM : P -> M`,
- `pN : P -> N`.

Best practice:
- use `product` for category-theoretic readability,
- use `biproduct` when you also need the injections.
"""
@inline function product(M::PModule{K}, N::PModule{K}) where {K}
    P, _, _, pM, pN = direct_sum_with_maps(M, N)
    return P, pM, pN
end

# --- Finite products/coproducts (n-ary) ------------------------------------
#
# These are convenient in categorical workflows and are implemented using a
# single-pass block construction for speed (rather than iterating binary sums).

"""
    coproduct(mods::AbstractVector{<:PModule}) -> (S, injections)

Finite coproduct of a list of modules.

Returns:
- `S` : the direct sum object
- `injections[i] : mods[i] -> S` : the canonical injection maps

For an empty list, throws an error.

Best practice:
- use this n-ary form when you already have a collection of modules,
- use repeated binary `coproduct` only when the binary structure itself matters
  semantically.
"""
function coproduct(mods::AbstractVector{<:PModule{K}}) where {K}
    return _finite_sum(mods; projections=false)
end

"""
    product(mods::AbstractVector{<:PModule}) -> (P, projections)

Finite product of a list of modules.

Returns:
- `P` : the direct sum object
- `projections[i] : P -> mods[i]` : the canonical projection maps

For an empty list, throws an error.

Best practice:
- use this n-ary form when you already have a collection of modules,
- use repeated binary `product` only when the binary structure itself matters
  semantically.
"""
function product(mods::AbstractVector{<:PModule{K}}) where {K}
    return _finite_sum(mods; projections=true)
end

# Compute the offsets once for all summands. Each product needs only its
# projections and each coproduct needs only its injections.
function _finite_sum(mods::AbstractVector{<:PModule{K}}; projections::Bool) where {K}
    isempty(mods) && error("a finite sum needs at least one module")
    first_mod = first(mods)
    length(mods) == 1 && return first_mod, PMorphism{K}[id_morphism(first_mod)]
    all(M -> M.Q === first_mod.Q, mods) || error("modules must live on the same poset")

    n = nvertices(first_mod.Q)
    offsets = zeros(Int, n, length(mods)+1)
    for (i, M) in enumerate(mods)
        @views offsets[:,i+1] .= offsets[:,i] .+ M.dims
    end
    dims = offsets[:,end]
    maps = Modules._outgoing_cover_maps(Matrix{K}, first_mod.edge_maps.succs) do u, v, j
        edge = zeros(K, dims[v], dims[u])
        for (i, M) in enumerate(mods)
            rows = offsets[v,i]+1:offsets[v,i+1]
            cols = offsets[u,i]+1:offsets[u,i+1]
            copyto!(view(edge, rows, cols), M.edge_maps.maps_to_succ[u][j])
        end
        return edge
    end
    cc = _get_cover_cache(first_mod.Q)
    S = Modules._module_from_cover_maps(first_mod, dims, maps, cc; outgoing=true)
    arrows = PMorphism{K}[Modules._summand_map(S, M, view(offsets, :, i); projection=projections)
                           for (i, M) in enumerate(mods)]
    return S, arrows
end

# -----------------------------------------------------------------------------
# Pretty-printing / display (ASCII-only)
# -----------------------------------------------------------------------------
#
# Goals:
# - Mathematician-friendly summaries for 
# -  PModule / PMorphism (for REPL ergonomics when doing lots of algebra),
# Submodule, ShortExactSequence, and SnakeLemmaResult.
# - ASCII-only output (no Unicode arrows, symbols, etc).
# - Do NOT trigger heavy computations during printing:
#     * show(ShortExactSequence) must NOT call is_exact(ses)
#     * show(SnakeLemmaResult) must NOT recompute anything
# - Respect IOContext(:limit=>true) by truncating long dim vectors.

"""
    _scalar_name(K) -> String

Return a compact human-readable name for the scalar type `K`.

Used only by the display helpers in this file.
"""
_scalar_name(::Type{K}) where {K} = string(K)

"""
    _dims_stats(dims) -> (total, nnz, maxd)

Compute cheap summary statistics for a dimension vector.

Returns:
- `total`: the sum of all entries,
- `nnz`: the number of nonzero entries,
- `maxd`: the maximum entry.

This helper is allocation-free and is used by the lightweight pretty-printers.
"""
function _dims_stats(dims::AbstractVector{<:Integer})
    total = 0
    nnz = 0
    maxd = 0
    @inbounds for d0 in dims
        d = Int(d0)
        total += d
        if d != 0
            nnz += 1
            if d > maxd
                maxd = d
            end
        end
    end
    return total, nnz, maxd
end

"""
    _print_int_vec(io, v; max_elems=12, head=4, tail=3) -> Nothing

Print an integer vector to `io`, truncating when `IOContext(io, :limit=>true)`
requests compact output.

Returns `nothing` after writing to `io`. This helper is intentionally cheap and
is used by the ASCII-only pretty-printers in this module.
"""
function _print_int_vec(io::IO, v::AbstractVector{<:Integer};
                        max_elems::Int=12, head::Int=4, tail::Int=3)
    n = length(v)
    print(io, "[")
    if n == 0
        print(io, "]")
        return
    end

    limit = get(io, :limit, false)

    # Full print if not limiting or short enough.
    if !limit || n <= max_elems
        @inbounds for i in 1:n
            i > 1 && print(io, ", ")
            print(io, Int(v[i]))
        end
        print(io, "]")
        return
    end

    # Truncated print: head entries, "...", tail entries.
    h = min(head, n)
    t = min(tail, max(0, n - h))

    @inbounds for i in 1:h
        i > 1 && print(io, ", ")
        print(io, Int(v[i]))
    end

    if h < n - t
        print(io, ", ..., ")
    elseif h < n && t > 0
        print(io, ", ")
    end

    @inbounds for i in (n - t + 1):n
        i > (n - t + 1) && print(io, ", ")
        print(io, Int(v[i]))
    end

    print(io, "]")
    return
end

"""
    Base.show(io::IO, summary::ValidationSummary)

Compact one-line summary for a wrapped validation report.
"""
function Base.show(io::IO, summary::ValidationSummary)
    report = summary.report
    kind = get(report, :kind, :validation)
    valid = get(report, :valid, false)
    issues = get(report, :issues, String[])
    print(io, "ValidationSummary(kind=", kind,
          ", valid=", valid,
          ", issues=", length(issues), ")")
end

"""
    Base.show(io::IO, ::MIME"text/plain", summary::ValidationSummary)

Verbose multi-line summary for a wrapped validation report.
"""
function Base.show(io::IO, ::MIME"text/plain", summary::ValidationSummary)
    report = summary.report
    kind = get(report, :kind, :validation)
    valid = get(report, :valid, false)
    issues = get(report, :issues, String[])
    println(io, "ValidationSummary")
    println(io, "  kind = ", kind)
    println(io, "  valid = ", valid)
    if haskey(report, :dimensions)
        println(io, "  dimensions = ", report.dimensions)
    end
    if isempty(issues)
        println(io, "  issues = none")
    else
        println(io, "  issues:")
        for msg in issues
            println(io, "    - ", msg)
        end
    end
end

"""
    Base.show(io::IO, S::Submodule)

Compact one-line summary for `Submodule`.
"""
function Base.show(io::IO, S::Submodule{K}) where {K}
    N = submodule_object(S)
    M = ambient_module(S)
    nverts = nvertices(M.Q)
    sub_sum, _, _ = _dims_stats(N.dims)
    amb_sum, _, _ = _dims_stats(M.dims)
    print(io,
          "Submodule(",
          "nverts=", nverts,
          ", sub_sum=", sub_sum,
          ", ambient_sum=", amb_sum,
          ")")
end

"""
    Base.show(io::IO, ::MIME"text/plain", S::Submodule)

Verbose multi-line summary for `Submodule`. ASCII-only.
"""
function Base.show(io::IO, ::MIME"text/plain", S::Submodule{K}) where {K}
    N = submodule_object(S)
    M = ambient_module(S)
    nverts = nvertices(M.Q)

    sub_sum, sub_nnz, sub_max = _dims_stats(N.dims)
    amb_sum, amb_nnz, amb_max = _dims_stats(M.dims)

    println(io, "Submodule")
    println(io, "  scalars = ", _scalar_name(K))
    println(io, "  nverts = ", nverts)

    print(io, "  sub dims = ")
    _print_int_vec(io, N.dims)
    println(io)
    println(io, "    sum = ", sub_sum, ", nnz = ", sub_nnz, ", max = ", sub_max)

    print(io, "  ambient dims = ")
    _print_int_vec(io, M.dims)
    println(io)
    println(io, "    sum = ", amb_sum, ", nnz = ", amb_nnz, ", max = ", amb_max)

    println(io, "  inclusion : submodule_object(S) -> ambient_module(S)  (stored in field incl)")
end


"""
    Base.show(io::IO, ses::ShortExactSequence)

Compact one-line summary for `ShortExactSequence`.

NOTE: This does NOT call `is_exact(ses)`; it only reports cached status.
"""
function Base.show(io::IO, ses::ShortExactSequence{K}) where {K}
    nverts = nvertices(ses.B.Q)
    Asum, _, _ = _dims_stats(ses.A.dims)
    Bsum, _, _ = _dims_stats(ses.B.dims)
    Csum, _, _ = _dims_stats(ses.C.dims)

    print(io,
          "ShortExactSequence(",
          "nverts=", nverts,
          ", A_sum=", Asum,
          ", B_sum=", Bsum,
          ", C_sum=", Csum,
          ", checked=", ses.checked,
          ", exact=")
    if ses.checked
        print(io, ses.exact)
    else
        print(io, "unknown")
    end
    print(io, ")")
end

"""
    Base.show(io::IO, ::MIME"text/plain", ses::ShortExactSequence)

Verbose multi-line summary for `ShortExactSequence`. ASCII-only.

NOTE: This does NOT call `is_exact(ses)`; it only reports cached status.
"""
function Base.show(io::IO, ::MIME"text/plain", ses::ShortExactSequence{K}) where {K}
    nverts = nvertices(ses.B.Q)

    Asum, Annz, Amax = _dims_stats(ses.A.dims)
    Bsum, Bnnz, Bmax = _dims_stats(ses.B.dims)
    Csum, Cnnz, Cmax = _dims_stats(ses.C.dims)

    println(io, "ShortExactSequence")
    println(io, "  0 -> A -(i)-> B -(p)-> C -> 0")
    println(io, "  scalars = ", _scalar_name(K))
    println(io, "  nverts = ", nverts)

    println(io, "  checked = ", ses.checked)
    if ses.checked
        println(io, "  exact = ", ses.exact)
    else
        println(io, "  exact = unknown (call is_exact(ses) to check and cache)")
    end
    println(io, "  caches: ker(p) = ", ses.ker_p !== nothing,
                ", im(i) = ", ses.img_i !== nothing)

    print(io, "  A dims = ")
    _print_int_vec(io, ses.A.dims)
    println(io)
    println(io, "    sum = ", Asum, ", nnz = ", Annz, ", max = ", Amax)

    print(io, "  B dims = ")
    _print_int_vec(io, ses.B.dims)
    println(io)
    println(io, "    sum = ", Bsum, ", nnz = ", Bnnz, ", max = ", Bmax)

    print(io, "  C dims = ")
    _print_int_vec(io, ses.C.dims)
    println(io)
    println(io, "    sum = ", Csum, ", nnz = ", Cnnz, ", max = ", Cmax)

    println(io, "  maps: use ses.i and ses.p (both are PMorphism objects)")
end


"""
    Base.show(io::IO, sn::SnakeLemmaResult)

Compact one-line summary for `SnakeLemmaResult`.
"""
function Base.show(io::IO, sn::SnakeLemmaResult{K}) where {K}
    nverts = nvertices(sn.delta.dom.Q)
    kerCsum, _, _ = _dims_stats(sn.kerC[1].dims)
    cokAsum, _, _ = _dims_stats(sn.cokA[1].dims)

    print(io,
          "SnakeLemmaResult(",
          "nverts=", nverts,
          ", delta: kerC_sum=", kerCsum,
          " -> cokerA_sum=", cokAsum,
          ")")
end

"""
    Base.show(io::IO, ::MIME"text/plain", sn::SnakeLemmaResult)

Verbose multi-line summary for `SnakeLemmaResult`. ASCII-only.
"""
function Base.show(io::IO, ::MIME"text/plain", sn::SnakeLemmaResult{K}) where {K}
    nverts = nvertices(sn.delta.dom.Q)

    println(io, "SnakeLemmaResult")
    println(io, "  kerA -> kerB -> kerC --delta--> cokerA -> cokerB -> cokerC")
    println(io, "  scalars = ", _scalar_name(K))
    println(io, "  nverts = ", nverts)

    """
        _print_obj(io2, name, tup) -> Nothing

    Local pretty-print helper for one kernel/cokernel entry of a
    `SnakeLemmaResult`.

    Writes a compact multi-line summary of the module in `tup[1]` and returns
    `nothing`.
    """
    function _print_obj(io2::IO, name::AbstractString, tup)
        M = tup[1]
        s, nnz, mx = _dims_stats(M.dims)
        print(io2, "  ", name, " dims = ")
        _print_int_vec(io2, M.dims)
        println(io2)
        println(io2, "    sum = ", s, ", nnz = ", nnz, ", max = ", mx)
    end

    _print_obj(io, "kerA", sn.kerA)
    _print_obj(io, "kerB", sn.kerB)
    _print_obj(io, "kerC", sn.kerC)
    _print_obj(io, "cokerA", sn.cokA)
    _print_obj(io, "cokerB", sn.cokB)
    _print_obj(io, "cokerC", sn.cokC)

    println(io, "  maps: k1, k2, delta, c1, c2  (access as fields on the result)")
end


include("abelian_categories/propagation.jl")

end
