# Realized joint images and abstract Cartesian products of finite posets.

# -----------------------------------------------------------------------------
# Product posets and "common refinement" encoding for modules on different posets
# -----------------------------------------------------------------------------
#
# Motivation (Case C):
# If M1 is a PModule on P1 and M2 is a PModule on P2, the library's Hom(M1,M2)
# requires the SAME poset object. Mathematically, a standard way to compare them
# is to choose a common refinement poset and pull both modules back.
#
# The abstract product comparison uses the cartesian product P = P1 x P2 with:
#   (i1,j1) <= (i2,j2)  iff  i1 <= i2 in P1  AND  j1 <= j2 in P2.
#
# Then we pull back M1 along pr1 : P -> P1 and M2 along pr2 : P -> P2, and compute
# Hom on the resulting common-poset modules.
# This is not the realized joint image of two classifiers on an ambient source.
# Use joint_encoding when the classifiers on a common source are known.
# Neither construction alone identifies finite-poset Ext/Tor with ambient Ext/Tor.
#
# Performance notes:
#   * Constructing the product leq matrix is inherently O((n1*n2)^2) bits.
#   * Computing cover edges from scratch on the product is very expensive; we
#     pre-populate the per-poset cover cache using the known cover-edge structure of a
#     cartesian product poset:
#         covers are exactly "change one coordinate by a cover edge, keep the other fixed".
#   * Pullback along projections is implemented without calling map_leq on every edge
#     (which would allocate tons of identity matrices). We reuse identity matrices
#     and reuse the original cover-edge maps by reference.
#
# This is meant as a convenience layer for common-poset workflows:
#     out = encode_pmodules_to_common_poset(M1, M2)
#     H = Hom(translated_modules(out).left, translated_modules(out).right)

"""
    ProductPosetResult

Typed result object returned by [`product_poset`](@ref).

Mathematically, this stores the common product poset `P1 x P2` together with
its two projection maps back to the original factors.

Canonical data:
- `P` is the product poset,
- `pi1 : P -> P1` is the left projection,
- `pi2 : P -> P2` is the right projection.

This object stores only the mathematical output of [`product_poset`](@ref).
It does not expose the internal session-cache entries used to reuse product
constructions across calls.

Inspect this result via `describe(res)`, [`common_poset`](@ref), and
[`projection_maps`](@ref) rather than unpacking fields manually.
"""
struct ProductPosetResult{PType,Pi1Type,Pi2Type}
    P::PType
    pi1::Pi1Type
    pi2::Pi2Type
end

"""
    CommonRefinementTranslationResult

Typed result object returned by [`encode_pmodules_to_common_poset`](@ref).

Mathematically, this packages the common refinement poset, the translated
modules on that common poset, and the projection maps used to translate them.

Canonical data:
- `P` is the common refinement poset,
- `Ms` stores the two translated modules in the same order as the input
  modules,
- `pi1` and `pi2` are the refinement maps from `P` back to the original
  ambient posets.

For a realized refinement constructed from two encodings, `encoding_map(res)`
retains the common classifier. `TamerOp.Advanced.translated_encodings(res)`
pairs it with each translated module. Abstract products have no such classifier.

Inspect this result via `describe(res)`, [`common_poset`](@ref),
[`projection_maps`](@ref), and [`translated_modules`](@ref).
"""
struct CommonRefinementTranslationResult{PType,MsType,Pi1Type,Pi2Type,Encodings}
    P::PType
    Ms::MsType
    pi1::Pi1Type
    pi2::Pi2Type
    refinement::Symbol
    encodings::Encodings
end

CommonRefinementTranslationResult(P,Ms,p1,p2,kind::Symbol) =
    CommonRefinementTranslationResult(P,Ms,p1,p2,kind,nothing)

function encoding_map(res::CommonRefinementTranslationResult)
    res.encodings === nothing && throw(ArgumentError("no common source classifier was supplied"))
    return res.encodings.left.pi
end

CommonRefinementTranslationResult(P, Ms, pi1, pi2; refinement::Symbol=:unspecified) =
    CommonRefinementTranslationResult(P, Ms, pi1, pi2, refinement)

"""
    JointEncodingResult

The realized image of two monotone classifiers on the same source.
`encoding_map(result)` is the surjection from that source to its joint image;
`projection_maps(result)` recovers the two classifiers by composition. The
image has the order induced from the product of the classifier targets.
This finite construction makes no claim about unenumerated ambient points or
invariance of Ext/Tor under changing the encoding.
"""
struct JointEncodingResult{J<:AbstractPLikeEncodingMap,L<:EncodingMap,R<:EncodingMap}
    pi::J
    pi1::L
    pi2::R
end

"""
    JointEncodingValidationSummary

Validation report for a finite joint encoding, including surjectivity,
projection monotonicity, and the induced product order.
"""
struct JointEncodingValidationSummary{R}
    report::R
end

Base.getproperty(r::JointEncodingValidationSummary, s::Symbol) =
    s === :report ? getfield(r, :report) : getproperty(getfield(r, :report), s)
Base.propertynames(r::JointEncodingValidationSummary, private::Bool=false) =
    private ? (:report, propertynames(getfield(r, :report), true)...) : propertynames(getfield(r, :report))
describe(r::JointEncodingValidationSummary) = getfield(r, :report)
function Base.show(io::IO, r::JointEncodingValidationSummary)
    print(io, "JointEncodingValidationSummary(valid=", r.valid,
          ", nregions=", r.nregions, ", nissues=", length(r.issues), ")")
end
function Base.show(io::IO, ::MIME"text/plain", r::JointEncodingValidationSummary)
    show(io, r)
    isempty(r.issues) || print(io, "\n  issues: ", join(r.issues, "\n          "))
end

"""
    joint_encoding(left::EncodingMap, right::EncodingMap) -> JointEncodingResult
    joint_encoding(A, B; max_regions=10_000,
                   max_cells=250_000, lazy=false)

For encoding inputs, `lazy=true` returns the pair of vertex numbers at any
requested grade via `locate(encoding_map(result), grade)`. It does not list
the image or assign a single vertex number to each pair.

For classifiers `left : Q -> P1` and `right : Q -> P2`, construct exactly the
realized pairs `{(left(q), right(q)) : q in Q}`, with the order induced from
`P1 x P2`. Both maps must be monotone and their source posets must agree as
labelled posets. Pairs are labelled lexicographically. The full Cartesian
product is never materialized.

The returned factorization `j = encoding_map(result)` satisfies
`projection_maps(result).left * j = left` and the corresponding right identity
(composition here denotes composition of vertex labels). Consequently,
restriction along these factorizations agrees on modules and morphisms.
Surjectivity of `j` does not assert that restriction is fully faithful or
preserves Ext/Tor. For infinite/geometric classifiers, a finite sample is not
a certificate of the complete realized joint image. For encoding results,
intersect the exact source partitions. You can also pass grid, Fenc or
compiled classifiers directly when they contain their definitions.
The two sources must agree, including
their coordinate directions. The limits bound realized pairs and the work
to refine the source, respectively.
"""
function joint_encoding(left::EncodingMap, right::EncodingMap)
    check_monotone_map(left; throw=true)
    check_monotone_map(right; throw=true)
    poset_equal(left.Q, right.Q) ||
        throw(ArgumentError("joint_encoding: classifiers must have the same labelled source poset."))
    labels = Tuple{Int,Int}[(left.pi_of_q[q], right.pi_of_q[q]) for q in 1:nvertices(left.Q)]
    return _joint_image(left.P, right.P, labels) do P, indices
        EncodingMap(left.Q, P, Int[indices[pair] for pair in labels])
    end
end

function _joint_image(classifier, L, R, labels)
    pairs = sort!(unique(labels))
    indices = Dict{Tuple{Int,Int},Int}(pair => i for (i, pair) in enumerate(pairs))
    relation = falses(length(pairs), length(pairs))
    for j in eachindex(pairs), i in eachindex(pairs)
        relation[i, j] = leq(L, pairs[i][1], pairs[j][1]) && leq(R, pairs[i][2], pairs[j][2])
    end
    P = FinitePoset(relation)
    pi = classifier(P, indices)
    pi1 = EncodingMap(P, L, Int[pair[1] for pair in pairs])
    pi2 = EncodingMap(P, R, Int[pair[2] for pair in pairs])
    return JointEncodingResult(pi, pi1, pi2)
end

_joint_source(pi::EncodingMap) = pi.Q
_joint_source_size(pi::EncodingMap) = nvertices(pi.Q)
function _check_joint_classifier!(issues,pi::EncodingMap,pairs)
    report = check_monotone_map(pi)
    append!(issues, ["joint classifier: " * issue for issue in report.issues])
    length(unique(pi.pi_of_q)) == nvertices(pi.P) ||
        push!(issues,"the joint classifier must be onto its image poset.")
end

"""
    check_joint_encoding(result; throw=false) -> JointEncodingValidationSummary
    check_joint_encoding(result, A, B; throw=false, max_regions=10_000, max_cells=250_000)

For supplied input encodings A and B, also verify both projection equations
on the common source. The single argument form checks the joint data alone.

Check the finite-source joint-image contract, including monotonicity, image
surjectivity, distinct projected pairs and the exact induced product order.
This validates finite combinatorial data, not coverage of an external ambient
space or a derived-category equivalence.
"""
function check_joint_encoding(res::JointEncodingResult; throw::Bool=false)
    issues = String[]
    P = common_poset(res)
    pairs = collect(zip(res.pi1.pi_of_q, res.pi2.pi_of_q))
    _check_joint_classifier!(issues,res.pi,pairs)
    maps_valid = true
    for (name, pi) in (("left projection", res.pi1), ("right projection", res.pi2))
        report = check_monotone_map(pi)
        maps_valid &= report.valid
        append!(issues, [name * ": " * issue for issue in report.issues])
    end
    projections_match = res.pi1.Q === P && res.pi2.Q === P
    projections_match || push!(issues, "projection sources must be the joint image poset.")
    if maps_valid && projections_match
        length(unique(pairs)) == nvertices(P) ||
            push!(issues, "distinct joint regions must have distinct projected pairs.")
        for j in eachindex(pairs), i in eachindex(pairs)
            expected = leq(res.pi1.P, pairs[i][1], pairs[j][1]) &&
                       leq(res.pi2.P, pairs[i][2], pairs[j][2])
            if leq(P, i, j) != expected
                push!(issues, "joint image order must equal the induced product order.")
                break
            end
        end
    end
    report = (; valid=isempty(issues), nsource=_joint_source_size(res.pi), nregions=nvertices(P), issues)
    throw && !report.valid && Base.throw(ArgumentError("check_joint_encoding: " * join(issues, " ")))
    return JointEncodingValidationSummary(report)
end

encoding_map(res::JointEncodingResult) = res.pi
common_poset(res::JointEncodingResult) = encoding_poset(res.pi)
projection_maps(res::JointEncodingResult) = (; left=res.pi1, right=res.pi2)
describe(res::JointEncodingResult) = (;
    kind=:joint_encoding_result, category=:finite_poset_representations,
    refinement=:realized_joint_image, ambient_identification=:not_asserted,
    source_nvertices=_joint_source_size(res.pi), common_nvertices=nvertices(common_poset(res)),
    left_nvertices=nvertices(res.pi1.P), right_nvertices=nvertices(res.pi2.P),
    provenance=provenance(res),
)
provenance(res::JointEncodingResult) = (;
    category=:finite_poset_representations, base_poset=common_poset(res),
    source_poset=_joint_source(res.pi), refinement=:realized_joint_image,
    encoding=res.pi, projection_maps=projection_maps(res),
    ambient_identification=:not_asserted,
)
common_refinement_summary(res::JointEncodingResult) = describe(res)
function Base.show(io::IO, res::JointEncodingResult)
    print(io, "JointEncodingResult(source_nvertices=", _joint_source_size(res.pi),
          ", realized_pairs=", nvertices(common_poset(res)), ")")
end
function Base.show(io::IO, ::MIME"text/plain", res::JointEncodingResult)
    show(io, res)
    source = _joint_source_size(res.pi) === nothing ? "grading domain" : "finite source"
    print(io, "\n  order: induced product order\n  scope: supplied ", source)
end

"""
    common_poset(res::ProductPosetResult)
    common_poset(res::CommonRefinementTranslationResult)

Return the common finite poset carried by a `ChangeOfPosets` result object.
"""
@inline common_poset(res::ProductPosetResult) = res.P
@inline common_poset(res::CommonRefinementTranslationResult) = res.P

"""
    projection_maps(res::ProductPosetResult) -> NamedTuple
    projection_maps(res::CommonRefinementTranslationResult) -> NamedTuple

Return the two refinement/projection maps carried by a `ChangeOfPosets` result
object as `(left=..., right=...)`.
"""
@inline projection_maps(res::ProductPosetResult) = (; left=res.pi1, right=res.pi2)
@inline projection_maps(res::CommonRefinementTranslationResult) = (; left=res.pi1, right=res.pi2)

"""
    translated_modules(res::CommonRefinementTranslationResult) -> NamedTuple

Return the two translated modules produced by
[`encode_pmodules_to_common_poset`](@ref) as `(left=..., right=...)`.
"""
@inline translated_modules(res::CommonRefinementTranslationResult) = (; left=res.Ms[1], right=res.Ms[2])

@inline function _product_poset_result_describe(res::ProductPosetResult)
    return (;
        kind=:product_poset_result,
        category=:finite_poset_representations,
        refinement=:abstract_product,
        ambient_identification=:not_asserted,
        common_nvertices=nvertices(res.P),
        left_nvertices=nvertices(res.pi1.P),
        right_nvertices=nvertices(res.pi2.P),
        common_poset_type=nameof(typeof(res.P)),
        left_poset_type=nameof(typeof(res.pi1.P)),
        right_poset_type=nameof(typeof(res.pi2.P)),
        provenance=provenance(res),
    )
end

@inline function _common_refinement_translation_describe(res::CommonRefinementTranslationResult)
    return (;
        kind=:common_refinement_translation_result,
        category=:finite_poset_representations,
        refinement=res.refinement,
        ambient_identification=:not_asserted,
        field=res.Ms[1].field,
        common_nvertices=nvertices(res.P),
        left_nvertices=nvertices(res.pi1.P),
        right_nvertices=nvertices(res.pi2.P),
        left_total_dim=_module_total_dim(res.Ms[1]),
        right_total_dim=_module_total_dim(res.Ms[2]),
        translated_on_common_poset=(res.Ms[1].Q === res.P) && (res.Ms[2].Q === res.P),
        provenance=provenance(res),
    )
end

describe(res::ProductPosetResult) = _product_poset_result_describe(res)
describe(res::CommonRefinementTranslationResult) = _common_refinement_translation_describe(res)
provenance(res::ProductPosetResult) = (;
    category=:finite_poset_representations, base_poset=res.P,
    refinement=:abstract_product, projection_maps=projection_maps(res),
    ambient_identification=:not_asserted,
)
provenance(res::CommonRefinementTranslationResult) = (;
    category=:finite_poset_representations, base_poset=res.P, field=res.Ms[1].field,
    refinement=res.refinement, projection_maps=projection_maps(res),
    ambient_identification=:not_asserted,
)

function Base.show(io::IO, res::ProductPosetResult)
    d = describe(res)
    print(io, "ProductPosetResult(common_nvertices=", d.common_nvertices,
          ", left_nvertices=", d.left_nvertices,
          ", right_nvertices=", d.right_nvertices, ")")
end

function Base.show(io::IO, res::CommonRefinementTranslationResult)
    d = describe(res)
    print(io, "CommonRefinementTranslationResult(field=", d.field,
          ", refinement=", d.refinement,
          ", common_nvertices=", d.common_nvertices,
          ", left_total_dim=", d.left_total_dim,
          ", right_total_dim=", d.right_total_dim, ")")
end

function Base.show(io::IO, ::MIME"text/plain", res::ProductPosetResult)
    d = describe(res)
    print(io, "ProductPosetResult",
          "\n  common_nvertices: ", d.common_nvertices,
          "\n  left_nvertices: ", d.left_nvertices,
          "\n  right_nvertices: ", d.right_nvertices,
          "\n  common_poset_type: ", d.common_poset_type)
end

function Base.show(io::IO, ::MIME"text/plain", res::CommonRefinementTranslationResult)
    d = describe(res)
    print(io, "CommonRefinementTranslationResult",
          "\n  field: ", d.field,
          "\n  refinement: ", d.refinement,
          "\n  common_nvertices: ", d.common_nvertices,
          "\n  left_nvertices: ", d.left_nvertices,
          "\n  right_nvertices: ", d.right_nvertices,
          "\n  left_total_dim: ", d.left_total_dim,
          "\n  right_total_dim: ", d.right_total_dim,
          "\n  translated_on_common_poset: ", d.translated_on_common_poset)
end

Base.length(::ProductPosetResult) = 3
Base.length(::CommonRefinementTranslationResult) = 4

function Base.iterate(res::ProductPosetResult, state::Int=1)
    state == 1 && return (res.P, 2)
    state == 2 && return (res.pi1, 3)
    state == 3 && return (res.pi2, 4)
    return nothing
end

function Base.iterate(res::CommonRefinementTranslationResult, state::Int=1)
    state == 1 && return (res.P, 2)
    state == 2 && return (res.Ms, 3)
    state == 3 && return (res.pi1, 4)
    state == 4 && return (res.pi2, 5)
    return nothing
end

@inline _product_dense_cache(session_cache::Union{Nothing,SessionCache}) =
    session_cache === nothing ? nothing : session_cache.product_dense

@inline _product_obj_cache(session_cache::Union{Nothing,SessionCache}) =
    session_cache === nothing ? nothing : session_cache.product_obj

# Pre-populate the FiniteFringe cover-edges cache for the cartesian product poset.
# This avoids the expensive generic cover-edge computation on P1 x P2.
function _cache_product_cover_edges!(Pprod::FinitePoset, P1::FinitePoset, P2::FinitePoset)
    n1, n2 = P1.n, P2.n
    n = n1 * n2

    C1 = cover_edges(P1)
    C2 = cover_edges(P2)

    # cover adjacency matrix + edge list
    mat = falses(n, n)
    edges = Vector{Tuple{Int,Int}}()
    sizehint!(edges, length(C1) * n2 + n1 * length(C2))

    @inbounds begin
        # Horizontal covers: (i1,j) <. (i2,j) for each cover i1<.i2 in P1, for each j.
        for (i1, i2) in C1
            base1 = (i1 - 1) * n2
            base2 = (i2 - 1) * n2
            for j in 1:n2
                u = base1 + j
                v = base2 + j
                mat[u, v] = true
                push!(edges, (u, v))
            end
        end

        # Vertical covers: (i,j1) <. (i,j2) for each cover j1<.j2 in P2, for each i.
        for i in 1:n1
            base = (i - 1) * n2
            for (j1, j2) in C2
                u = base + j1
                v = base + j2
                mat[u, v] = true
                push!(edges, (u, v))
            end
        end
    end

    # Pre-populate per-poset cover-edge cache (lazy cover-cache builder reuses this).
    FiniteFringe._set_cover_edges_cache!(Pprod, FiniteFringe.CoverEdges(mat, edges))
    return nothing
end

"""
    product_poset(P1::FinitePoset, P2::FinitePoset;
                  check=false, cache_cover_edges=true, use_cache=true,
                  session_cache=nothing) -> ProductPosetResult

Construct the cartesian product poset `P = P1 x P2` and package it in a
[`ProductPosetResult`](@ref).

Use [`common_poset`](@ref) and [`projection_maps`](@ref) for semantic
inspection of the result.

Index convention:
  Vertex `(i,j)` with `i in 1:P1.n`, `j in 1:P2.n` is stored at linear index
  `k = (i-1)*P2.n + j`.

Performance:
  - If `use_cache=true` and `check=false`, repeated calls with the same `P1` and `P2`
    objects reuse the previously constructed product poset when `session_cache` is set.
  - If `cache_cover_edges=true`, we also pre-fill the cover-edge cache for the product,
    which makes downstream homological algebra much faster.

# Examples

```jldoctest
julia> using TamerOp

julia> const CO = TamerOp.ChangeOfPosets;

julia> const FF = TamerOp.FiniteFringe;

julia> P1 = FF.FinitePoset(Bool[1 1; 0 1]);

julia> P2 = FF.FinitePoset(Bool[1;;]);

julia> out = CO.product_poset(P1, P2);

julia> TamerOp.describe(out).kind
:product_poset_result

julia> CO.common_poset(out) === out.P
true
```
"""
function product_poset(
    P1::FinitePoset,
    P2::FinitePoset;
    check::Bool = false,
    cache_cover_edges::Bool = true,
    use_cache::Bool = true,
    session_cache::Union{Nothing,SessionCache}=nothing,
)
    dense_cache = _product_dense_cache(session_cache)
    cache_enabled = use_cache && !check && cache_cover_edges && dense_cache !== nothing
    L1 = leq_matrix(P1)
    L2 = leq_matrix(P2)
    # Fast cache path (only for the common "production" settings).
    if cache_enabled
        cache_key = _SessionProductKey(L1, L2)
        entry = _session_product_lookup(session_cache, dense_cache, cache_key)
        if entry !== nothing
            return ProductPosetResult(entry.P, entry.pi1, entry.pi2)
        end
    end

    n1, n2 = P1.n, P2.n
    n = n1 * n2

    # Build leq matrix as a block matrix:
    #   block(i1,i2) = leq_matrix(P2) if leq(P1,i1,i2) else 0.
    L = falses(n, n)

    @views @inbounds for i1 in 1:n1
        rr = ((i1 - 1) * n2 + 1):(i1 * n2)
        row1 = L1[i1, :]
        i2 = findnext(row1, 1)
        while i2 !== nothing
            cc = ((i2 - 1) * n2 + 1):(i2 * n2)
            copyto!(L[rr, cc], L2)
            i2 = findnext(row1, i2 + 1)
        end
    end

    P = FinitePoset(L; check = check)

    # Projections P -> P1 and P -> P2 as EncodingMap objects.
    pi1_of_q = Vector{Int}(undef, n)
    pi2_of_q = Vector{Int}(undef, n)
    @inbounds for k in 1:n
        pi1_of_q[k] = div((k - 1), n2) + 1
        pi2_of_q[k] = (k - 1) % n2 + 1
    end

    pi1 = EncodingMap(P, P1, pi1_of_q)
    pi2 = EncodingMap(P, P2, pi2_of_q)

    if cache_cover_edges
        _cache_product_cover_edges!(P, P1, P2)
    end

    out = ProductPosetResult(P, pi1, pi2)

    if cache_enabled
        cache_key = _SessionProductKey(L1, L2)
        entry = _session_product_publish!(session_cache, dense_cache, cache_key, ProductPosetCacheEntry{Any,Any,Any,Any,Any}(L1, L2, out.P, out.pi1, out.pi2))
        return ProductPosetResult(entry.P, entry.pi1, entry.pi2)
    end

    return out
end

function product_poset(
    P1::AbstractPoset,
    P2::AbstractPoset;
    check::Bool = false,
    cache_cover_edges::Bool = true,
    use_cache::Bool = true,
    session_cache::Union{Nothing,SessionCache}=nothing,
)
    obj_cache = _product_obj_cache(session_cache)
    cache_enabled = use_cache && obj_cache !== nothing
    if cache_enabled
        cache_key = _SessionProductKey(P1, P2)
        entry = _session_product_lookup(session_cache, obj_cache, cache_key)
        if entry !== nothing
            return ProductPosetResult(entry.P, entry.pi1, entry.pi2)
        end
    end

    n1, n2 = nvertices(P1), nvertices(P2)
    n = n1 * n2

    # Structured fallback: avoid materializing leq unless requested elsewhere.
    P = ProductPoset(P1, P2)

    # Projections P -> P1 and P -> P2 as EncodingMap objects.
    pi1_of_q = Vector{Int}(undef, n)
    pi2_of_q = Vector{Int}(undef, n)
    @inbounds for k in 1:n
        pi1_of_q[k] = ((k - 1) % n1) + 1
        pi2_of_q[k] = div((k - 1), n1) + 1
    end

    pi1 = EncodingMap(P, P1, pi1_of_q)
    pi2 = EncodingMap(P, P2, pi2_of_q)

    out = ProductPosetResult(P, pi1, pi2)
    if cache_enabled
        cache_key = _SessionProductKey(P1, P2)
        entry = _session_product_publish!(session_cache, obj_cache, cache_key, ProductPosetCacheEntry{Any,Any,Any,Any,Any}(P1, P2, out.P, out.pi1, out.pi2))
        return ProductPosetResult(entry.P, entry.pi1, entry.pi2)
    end

    return out
end

"""
    encode_pmodules_to_common_poset(M1::PModule, M2::PModule;
        method=:product, check_poset=false, cache_cover_edges=true, use_cache=true) -> CommonRefinementTranslationResult

Turn "Case C" into the same UX pattern as Cases A/B.

Given:
  - `M1` a poset module on poset `P1 = M1.Q`,
  - `M2` a poset module on poset `P2 = M2.Q`,

return a [`CommonRefinementTranslationResult`](@ref) whose semantic accessors
are:
- [`common_poset`](@ref) for the refinement poset,
- [`translated_modules`](@ref) for the two translated modules,
- [`projection_maps`](@ref) for the refinement maps.

Default refinement (`method=:product`):
  P = P1 x P2 (cartesian product poset).

This is an abstract product comparison, not the realized intersection of two
ambient classifiers. It does not identify this Hom space, or Ext/Tor on the
product, with an ambient persistence-module computation. When both classifiers
on a common finite source are available, pass their [`joint_encoding`](@ref)
as the third argument to use the realized joint image instead.

Special case (performance + usability):
  If P1 and P2 have identical leq matrices (even if they are different objects),
  this function rebases M2 onto P1 so that Hom works without blowing up to a product.

# Examples

```jldoctest
julia> using TamerOp

julia> const CO = TamerOp.ChangeOfPosets;

julia> const FF = TamerOp.FiniteFringe;

julia> const IR = TamerOp.IndicatorResolutions;

julia> field = TamerOp.CoreModules.QQField();

julia> P1 = FF.FinitePoset(Bool[1 1; 0 1]);

julia> P2 = FF.FinitePoset(Bool[1;;]);

julia> M1 = IR.pmodule_from_fringe(FF.one_by_one_fringe(P1,
                                                       FF.principal_upset(P1, 1),
                                                       FF.principal_downset(P1, 2),
                                                       1//1; field=field));

julia> M2 = IR.pmodule_from_fringe(FF.one_by_one_fringe(P2,
                                                       FF.principal_upset(P2, 1),
                                                       FF.principal_downset(P2, 1),
                                                       1//1; field=field));

julia> out = CO.encode_pmodules_to_common_poset(M1, M2);

julia> TamerOp.describe(out).kind
:common_refinement_translation_result

julia> CO.translated_modules(out).left.Q === CO.common_poset(out)
true

julia> mods = translated_modules(out);

julia> TamerOp.Advanced.dim(TamerOp.Advanced.Hom(mods.left, mods.right))
1
```
"""
function encode_pmodules_to_common_poset(
    M1::PModule{K},
    M2::PModule{K};
    method::Symbol = :product,
    check_poset::Bool = false,
    cache_cover_edges::Bool = true,
    use_cache::Bool = true,
    session_cache::Union{Nothing,SessionCache}=nothing,
) where {K}
    method == :product || throw(ArgumentError("encode_pmodules_to_common_poset: only method=:product is implemented."))
    _check_translation_fields(M1, M2)
    P1, P2 = M1.Q, M2.Q
    if P1 === P2 || (nvertices(P1) == nvertices(P2) && poset_equal(P1, P2))
        ids = collect(1:nvertices(P1))
        left = EncodingMap(P1, P1, ids)
        right = EncodingMap(P1, P2, ids)
        return _translate_projections(P1, left, right, M1, M2, :same_poset, session_cache)
    end
    product = product_poset(P1, P2; check=check_poset, cache_cover_edges, use_cache, session_cache)
    return _translate_projections(product.P, product.pi1, product.pi2, M1, M2,
                                  :abstract_product, session_cache; check=check_poset)
end

function _check_translation_fields(M1, M2)
    _coefficient_field(M1) == _coefficient_field(M2) ||
        throw(ArgumentError("encode_pmodules_to_common_poset: coefficient fields must agree."))
end

# Target selection is separate from applying the projections. In particular,
# equal targets need not imply equal classifiers on the original source.
function _translate_projections(P, left, right, M1, M2, kind, session_cache; check=false)
    left.Q === P && right.Q === P ||
        throw(ArgumentError("the projections must have the common poset as their source"))
    left.P === _query_poset(M1) && right.P === _query_poset(M2) ||
        throw(ArgumentError("each diagram must live on the target of its projection"))

    modules = if kind === :same_poset
        (M1, _rebase_translation(M2, P))
    elseif kind === :abstract_product
        _translate_product(P, left, right, M1, M2, session_cache)
    else
        (restriction(left, M1; check, session_cache), restriction(right, M2; check, session_cache))
    end
    return CommonRefinementTranslationResult(P, modules, left, right, kind)
end

# The order and vertex numbering have already been compared.
function _rebase_translation(M::PModule{K}, P) where {K}
    M.Q === P && return M
    return PModule(P, M.dims, M.edge_maps)
end

# On the product each cover changes just one coordinate. The projections
# already encode the vertex numbering in either product representation.
function _translate_product(P, left, right, M1, M2, session_cache)
    cache = _translation_cache(session_cache, left)
    layout = _cached_translation(cache, (:product_covers, P)) do
        _cover_layout(P)
    end
    return (_restrict(left, M1, layout, cache),
            _restrict(right, M2, layout, _translation_cache(session_cache, right)))
end

"""
    encode_pmodules_to_common_poset(M1, M2, joint::JointEncodingResult;
                                  check=true, session_cache=nothing)

Restrict the modules along the projections of a verified finite realized joint
image. The module posets must be the corresponding classifier targets. Pulling
the result back along `encoding_map(joint)` recovers the original modules
restricted to the supplied common finite source, including their structure
maps. No Ext/Tor invariance is asserted by this factorization.
"""
function encode_pmodules_to_common_poset(M1::_QueryDiagram, M2::_QueryDiagram,
                                       joint::JointEncodingResult;
                                       check::Bool=true,
                                       session_cache::Union{Nothing,SessionCache}=nothing)
    check && check_joint_encoding(joint; throw=true)
    _check_translation_fields(M1, M2)
    return _translate_projections(common_poset(joint), joint.pi1, joint.pi2, M1, M2,
                                  :realized_joint_image, session_cache)
end
