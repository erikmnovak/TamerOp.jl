"""
Chain complexes, cochain complexes and their maps over a coefficient field.
Homology, cohomology and spectral sequence terms use the same subquotient
operations for coordinates, representatives and induced maps.
"""
module ChainComplexes

using LinearAlgebra
using SparseArrays
import Base.Threads

using ..CoreModules: _CoefficientObject, _coefficient_property, _check_field, _foreach_workchunk, QQ
using ..Options: FiltrationSpec, ConstructionBudget, ConstructionOptions, DataFileOptions,
                 PipelineOptions, EncodingOptions, ResolutionOptions, InvariantOptions,
                 DerivedFunctorOptions, ModuleOptions, _option_describe
using ..DataTypes: PointCloud, GraphData, EmbeddedPlanarGraph2D, GradedComplex,
                   MultiCriticalGradedComplex, SimplexTreeMulti, _datatype_describe
using ..FiniteFringe: OppositePoset, FinitePoset, ProductOfChainsPoset, GridPoset, ProductPoset, RegionsPoset,
                      Upset, Downset, FringeModule, _fringe_describe, _fringe_dimensions
using ..IndicatorTypes: UpsetPresentation, DownsetCopresentation, _indicator_describe
using ..FlangeZn: Face, IndFlat, IndInj, Flange, _flange_describe
using ..ZnEncoding: ZnEncodingMap, SignaturePoset, ZnEncodingCache, _znencoding_describe
using ..PLPolyhedra: HPoly, PolyUnion, PLUpset, PLDownset, PLFringe, PLEncodingMap,
                     PolyInBoxCache, _plpoly_describe
using ..PLBackend: BoxUpset, BoxDownset, PLEncodingMapBoxes, _plbackend_describe
using ..EncodingCore: CompiledEncoding, GridEncodingMap, _encoding_describe
using ..Encoding: EncodingMap, UptightEncoding, PostcomposedEncodingMap, _encoding_sibling_describe
using ..Results: EncodingResult, EncodedComplexResult, CohomologyDimsResult, ModuleTranslationResult, ResolutionResult, InvariantResult,
                 _result_describe, _encoding_result_dimensions, _cohomology_dims_payload
using ..RegionGeometry: RegionGeometrySummary, RegionPrincipalDirectionsSummary
using ..IndicatorResolutions: ProjectiveCoverResult, InjectiveHullResult,
                              UpsetResolutionResult, DownsetResolutionResult,
                              IndicatorResolutionsResult, ProjectiveGenerators,
                              InjectiveGenerators, _indicator_resolution_describe,
                              _indicator_generator_describe
import ..Modules: component
using ..FieldLinAlg
import ..IndicatorResolutions
using ..IndicatorResolutions: PresentationStalk, PresentationMap

function dimensions end
function basis end
function representatives end
function coordinates end
function image_basis end
function describe end
import ..CoreModules: SessionCache, session_cache_summary
describe(session::SessionCache) = session_cache_summary(session)
import ..AbelianCategories
describe(r::AbelianCategories.VectorPropagation) = AbelianCategories.propagation_summary(r)
dimensions(r::AbelianCategories.VectorPropagation) = copy(r.image_dimensions)

function degree_range end
function source end
function target end
function component_labels end
function filtration_steps end
function filtration_dimensions end
function filtration_dimension end
function graded_piece end
function extension_pieces end
function splitting_matrix end
function piece_range end
function sequence_dimensions end
function sequence_maps end
function sequence_entry end
function complex_summary end
function bicomplex_summary end
function spectral_sequence_summary end
function filtration_summary end
function extension_summary end
function long_exact_sequence_summary end

describe(s::Union{PresentationStalk,PresentationMap}) = IndicatorResolutions.presentation_summary(s)
"""
    dimensions(s::PresentationStalk) -> Int
    dimensions(m::PresentationMap) -> Tuple{Int,Int}

Return the selected image dimension, or the induced matrix's (target, source)
dimensions. These accessors do no additional linear algebra.
"""
dimensions(s::PresentationStalk) = IndicatorResolutions.presentation_summary(s).dimension
dimensions(m::PresentationMap) = size(IndicatorResolutions.induced_map(m))
"""
    image_basis(s::PresentationStalk)

Return the stored image embedding in active downset coordinates, or `nothing`
when it was not requested. Use `presentation_stalk(H; vertex=q, basis=true)` to
compute it. This accessor never computes a missing basis.
"""
image_basis(s::PresentationStalk) = IndicatorResolutions.image_basis(s)

"""
    describe(opts::OptionsType) -> NamedTuple

Return a compact semantic or mathematical summary of an inspectable object.

For user-facing option objects, `describe(...)` is the preferred inspection
entrypoint in notebooks and the REPL. It exposes the operational contract of an
options object without requiring field archaeology. Other subsystems attach
method-specific docstrings so `describe(...)` can also serve as the compact
mathematical summary surface for modules, categorical constructions, workflow
results, and region-geometry summaries.
"""
describe(b::ConstructionBudget) = _option_describe(b)
describe(opts::ConstructionOptions) = _option_describe(opts)
describe(opts::DataFileOptions) = _option_describe(opts)
describe(opts::PipelineOptions) = _option_describe(opts)
describe(opts::EncodingOptions) = _option_describe(opts)
describe(opts::ResolutionOptions) = _option_describe(opts)
describe(opts::InvariantOptions) = _option_describe(opts)
describe(opts::DerivedFunctorOptions) = _option_describe(opts)
describe(opts::ModuleOptions) = _option_describe(opts)
describe(data::PointCloud) = _datatype_describe(data)
describe(data::GraphData) = _datatype_describe(data)
describe(data::EmbeddedPlanarGraph2D) = _datatype_describe(data)
describe(data::GradedComplex) = _datatype_describe(data)
describe(data::MultiCriticalGradedComplex) = _datatype_describe(data)
describe(data::SimplexTreeMulti) = _datatype_describe(data)
"""
    describe(P::FinitePoset) -> NamedTuple
    describe(U::Upset) -> NamedTuple
    describe(D::Downset) -> NamedTuple
    describe(M::FringeModule) -> NamedTuple

Return a compact semantic summary of a finite-fringe object.

These summaries are the shared inspection surface for finite posets, upsets,
downsets, and fringe modules. They expose mathematical information such as
ambient size, support, presentation sizes, and cached summary quantities without
requiring direct field inspection.
"""
describe(P::FinitePoset) = _fringe_describe(P)
describe(P::OppositePoset) = _fringe_describe(P)
describe(P::ProductOfChainsPoset) = _fringe_describe(P)
describe(P::GridPoset) = _fringe_describe(P)
describe(P::ProductPoset) = _fringe_describe(P)
describe(P::RegionsPoset) = _fringe_describe(P)
describe(U::Upset) = _fringe_describe(U)
describe(D::Downset) = _fringe_describe(D)
describe(M::FringeModule) = _fringe_describe(M)
"""
    describe(F::UpsetPresentation) -> NamedTuple
    describe(E::DownsetCopresentation) -> NamedTuple

Return a compact semantic summary of a one-step indicator presentation or
copresentation.

These summaries expose the ambient poset size, coefficient field, label counts,
matrix size, and attached-fringe availability without requiring direct field
inspection.

# Examples

```jldoctest
julia> using TamerOp

julia> const FF = TamerOp.FiniteFringe;

julia> const IT = TamerOp.IndicatorTypes;

julia> P = FF.FinitePoset(Bool[1 1; 0 1]);

julia> F = IT.UpsetPresentation{QQ}(P,
                                   [FF.principal_upset(P, 1)],
                                   [FF.principal_upset(P, 2)],
                                   reshape(QQ[1], 1, 1),
                                   nothing);

julia> describe(F).matrix_size
(1, 1)
```
"""
describe(F::UpsetPresentation) = _indicator_describe(F)
describe(E::DownsetCopresentation) = _indicator_describe(E)
"""
    describe(tau::Face) -> NamedTuple
    describe(F::IndFlat) -> NamedTuple
    describe(E::IndInj) -> NamedTuple
    describe(FG::Flange) -> NamedTuple

Return a compact semantic summary of a `FlangeZn` object.

These summaries are the shared inspection surface for orthant faces, indexed
flats, indexed injectives, and flanges. They expose ambient dimension,
translation data, free-coordinate information, coefficient field, and matrix
shape without requiring direct field inspection.
"""
describe(tau::Face) = _flange_describe(tau)
describe(F::IndFlat) = _flange_describe(F)
describe(E::IndInj) = _flange_describe(E)
describe(FG::Flange) = _flange_describe(FG)
"""
    describe(hp::HPoly) -> NamedTuple
    describe(U::PolyUnion) -> NamedTuple
    describe(U::PLUpset) -> NamedTuple
    describe(D::PLDownset) -> NamedTuple
    describe(F::PLFringe) -> NamedTuple
    describe(pi::PLEncodingMap) -> NamedTuple
    describe(cache::PolyInBoxCache) -> NamedTuple

Return a compact semantic summary of a `PLPolyhedra` object.

These summaries expose ambient dimension, piece counts, region counts, matrix
shape, spatial/bucket lookup availability, and cache metadata without requiring
direct field inspection.
"""
describe(hp::HPoly) = _plpoly_describe(hp)
describe(U::PolyUnion) = _plpoly_describe(U)
describe(U::PLUpset) = _plpoly_describe(U)
describe(D::PLDownset) = _plpoly_describe(D)
describe(F::PLFringe) = _plpoly_describe(F)
describe(pi::PLEncodingMap) = _plpoly_describe(pi)
describe(cache::PolyInBoxCache) = _plpoly_describe(cache)
"""
    describe(U::BoxUpset) -> NamedTuple
    describe(D::BoxDownset) -> NamedTuple
    describe(pi::PLEncodingMapBoxes) -> NamedTuple

Return a compact semantic summary of a `PLBackend` object.

These summaries expose ambient dimension, generator counts, region count,
cell-grid shape, direct-lookup availability, and per-axis uniformity without
requiring direct field inspection.
"""
describe(U::BoxUpset) = _plbackend_describe(U)
describe(D::BoxDownset) = _plbackend_describe(D)
describe(pi::PLEncodingMapBoxes) = _plbackend_describe(pi)
"""
    describe(pi::ZnEncodingMap) -> NamedTuple
    describe(P::SignaturePoset) -> NamedTuple
    describe(cache::ZnEncodingCache) -> NamedTuple

Return a compact semantic summary of a `ZnEncoding` object.

These summaries expose the ambient dimension, region count, flat/injective
counts, poset kind, direct-lookup availability, and critical-coordinate counts
without requiring direct field inspection.
"""
describe(pi::ZnEncodingMap) = _znencoding_describe(pi)
describe(P::SignaturePoset) = _znencoding_describe(P)
describe(cache::ZnEncodingCache) = _znencoding_describe(cache)
"""
    describe(pi::EncodingMap) -> NamedTuple
    describe(enc::UptightEncoding) -> NamedTuple
    describe(pi::PostcomposedEncodingMap) -> NamedTuple

Return a compact semantic summary of a finite encoding object owned by
`TamerOp.Encoding`.

The summary reports the finite source/target poset kinds and sizes, image size,
and whether the relevant lazy caches are populated. Use it for quick REPL or
notebook inspection instead of reading storage fields directly.

```jldoctest
julia> using TamerOp

julia> P = TamerOp.FiniteFringe.FinitePoset(Bool[1 1; 0 1]);

julia> pi = TamerOp.Encoding.EncodingMap(P, P, [1, 2]);

julia> describe(pi).image_size
2
```
"""
describe(pi::EncodingMap) = _encoding_sibling_describe(pi)
describe(enc::UptightEncoding) = _encoding_sibling_describe(enc)
describe(pi::PostcomposedEncodingMap) = _encoding_sibling_describe(pi)
@doc raw"""
    describe(enc::TamerOp.EncodingCore.CompiledEncoding) -> NamedTuple
    describe(pi::TamerOp.EncodingCore.GridEncodingMap) -> NamedTuple
    describe(res::TamerOp.ChangeOfPosets.ProductPosetResult) -> NamedTuple
    describe(res::TamerOp.ChangeOfPosets.CommonRefinementTranslationResult) -> NamedTuple
    describe(H::TamerOp.ChangeOfPosets.CommonRefinementHomSpace) -> NamedTuple
    describe(B::TamerOp.ChangeOfPosets.CommonRefinementHomBasis) -> NamedTuple
    describe(res::TamerOp.Results.EncodingResult) -> NamedTuple
    describe(res::TamerOp.Results.EncodedComplexResult) -> NamedTuple
    describe(res::TamerOp.Results.CohomologyDimsResult) -> NamedTuple
    describe(res::TamerOp.Results.ModuleTranslationResult) -> NamedTuple
    describe(res::TamerOp.Results.ResolutionResult) -> NamedTuple
    describe(res::TamerOp.Results.InvariantResult) -> NamedTuple

Return a compact semantic summary of a helper, encoding, or workflow result
object that participates in the shared `describe(...)` surface.

- EncodingCore summaries report finite poset type, ambient/query dimension,
  and whether optional axes or representatives are available.
- ChangeOfPosets summaries report common-poset sizes, translated-module sizes,
  cached Hom dimension, and materialization state.
- Results summaries report workflow-result kind, backend/provenance shape, and
  cheap scalar metadata such as dimensions or invariant names.

Use owner-local helpers such as `encoding_summary(...)`,
`common_refinement_summary(...)`, or `result_summary(...)` when you want to
stay inside owner-module vocabulary before materializing heavier payloads.
""" describe
describe(enc::CompiledEncoding) = _encoding_describe(enc)
describe(pi::GridEncodingMap) = _encoding_describe(pi)
describe(res::EncodingResult) = _result_describe(res)
describe(res::EncodedComplexResult) = _result_describe(res)
describe(res::CohomologyDimsResult) = _result_describe(res)
describe(res::ModuleTranslationResult) = _result_describe(res)
describe(res::ResolutionResult) = _result_describe(res)
describe(res::InvariantResult) = _result_describe(res)
describe(res::ProjectiveCoverResult) = _indicator_resolution_describe(res)
describe(res::InjectiveHullResult) = _indicator_resolution_describe(res)
describe(res::UpsetResolutionResult) = _indicator_resolution_describe(res)
describe(res::DownsetResolutionResult) = _indicator_resolution_describe(res)
describe(res::IndicatorResolutionsResult) = _indicator_resolution_describe(res)
describe(gens::ProjectiveGenerators) = _indicator_generator_describe(gens)
describe(gens::InjectiveGenerators) = _indicator_generator_describe(gens)
describe(summary::RegionGeometrySummary) = summary.report
describe(summary::RegionPrincipalDirectionsSummary) = summary.report

dimensions(res::EncodingResult) = _encoding_result_dimensions(res)
dimensions(res::CohomologyDimsResult) = _cohomology_dims_payload(res)
"""
    dimensions(M::FringeModule) -> NamedTuple
    dimensions(M::FringeModule, q::Int) -> NamedTuple

Return pointwise fiber-dimension summaries for a fringe module.

Use `dimensions(M)` for an all-vertices summary and `dimensions(M, q)` for the
single fiber over vertex `q`.
"""
dimensions(M::FringeModule) = _fringe_dimensions(M)
dimensions(M::FringeModule, q::Int) = _fringe_dimensions(M, q)
cohomology_dims(res::CohomologyDimsResult) = _cohomology_dims_payload(res)

# ----------------------------
# Cochain complexes
# ----------------------------

struct CochainComplex{K,A} <: _CoefficientObject{K}
    tmin::Int
    tmax::Int
    dims::Vector{Int}                         # dims[t - tmin + 1] = dim C^t
    d::Vector{SparseMatrixCSC{K, Int}}        # d[idx] : C^t -> C^{t+1}
    labels::Vector{Vector{Int}}               # typed compute labels, per degree
    annotations::Union{Nothing,Vector{Vector{A}}}  # optional heterogeneous boundary metadata

    function CochainComplex{K,A}(tmin, tmax, dims, d, labels, annotations) where {K,A}
        _check_field(K)
        return new{K,A}(tmin, tmax, dims, d, labels, annotations)
    end
end

# Max cohomological degree stored in a cochain complex.
maxdeg_of_complex(C::CochainComplex) = C.tmax

function degree_index(C::CochainComplex, t::Int)
    if t < C.tmin || t > C.tmax
        error("degree out of range")
    end
    return t - C.tmin + 1
end

"""
    CochainComplex(tmin, tmax, dims, d; labels=nothing)
    CochainComplex{K}(tmin, tmax, dims, d; labels=nothing)

Construct a bounded cochain complex C with degrees tmin..tmax.

- dims[i] = dim C^{tmin + i - 1}.
- d[i] is d^{tmin + i - 1} : C^{tmin + i - 1} -> C^{tmin + i}.

`labels` is optional per-degree metadata: a vector of length length(dims),
where labels[i] is a vector of basis labels for C^{tmin + i - 1}. Core compute
paths keep typed integer labels; heterogeneous user metadata is preserved in
`annotations` and stays out of hot loops.

If labels is omitted, each degree stores an empty label list.
The element type of the differentials determines the coefficient field,
even when the vector of differentials is empty.
"""
function CochainComplex(tmin::Int, tmax::Int, dims::Vector{Int},
                        d::Vector{SparseMatrixCSC{K,Int}}; kwargs...) where {K}
    return CochainComplex{K}(tmin, tmax, dims, d; kwargs...)
end

function CochainComplex{K}(tmin::Int,
                           tmax::Int,
                           dims::Vector{Int},
                           d::Vector{SparseMatrixCSC{K,Int}};
                           labels=nothing) where {K}
    if tmax < tmin
        error("CochainComplex: require tmax >= tmin.")
    end
    if length(dims) != tmax - tmin + 1
        error("CochainComplex: dims must have length tmax - tmin + 1.")
    end
    if length(d) != tmax - tmin
        error("CochainComplex: d must have length tmax - tmin.")
    end
    for i in 1:length(d)
        src = dims[i]
        tgt = dims[i+1]
        if size(d[i], 1) != tgt || size(d[i], 2) != src
            error("CochainComplex: differential size mismatch at index $(i).")
        end
    end

    labs = Vector{Vector{Int}}(undef, length(dims))
    anns = nothing
    annT = Any
    if labels === nothing
        for i in 1:length(dims)
            labs[i] = Int[]
        end
    else
        if length(labels) != length(dims)
            error("CochainComplex: labels must have the same length as dims.")
        end
        # Fast typed boundary: integer labels remain in the compute path.
        all_int = true
        for i in 1:length(dims)
            li = labels[i]
            for x in li
                if !(x isa Int)
                    all_int = false
                    break
                end
            end
            all_int || break
        end
        if all_int
            for i in 1:length(dims)
                labs[i] = Int.(labels[i])
            end
        else
            accT = Union{}
            for i in 1:length(dims)
                li = labels[i]
                for x in li
                    accT = typejoin(accT, typeof(x))
                end
            end
            annT = accT === Union{} ? Any : accT
            anns = Vector{Vector{annT}}(undef, length(dims))
            for i in 1:length(dims)
                anns[i] = Vector{annT}(labels[i])
                # Keep compute-time metadata concrete and dimension-aligned.
                labs[i] = collect(1:dims[i])
            end
        end
    end

    return CochainComplex{K,annT}(tmin, tmax, dims, d, labs, anns)
end

@inline function _check_zero_matrix(M::SparseMatrixCSC)
    # Sparse multiplication can retain explicit zeros after cancellation.
    return all(iszero, nonzeros(M))
end

@inline function _validation_error(fn::AbstractString, issues::Vector{String})
    error("$(fn): validation failed:\n - " * join(issues, "\n - "))
end

"""
    check_complex(C; throw=false) -> NamedTuple

Validate a hand-built cochain complex without running any derived constructions.

The returned report has fields:
- `kind = :cochain_complex`
- `valid::Bool`
- `degree_range`
- `dims`
- `issues::Vector{String}`

Set `throw=true` to raise an error when validation fails.
"""
function check_complex(C::CochainComplex{K}; throw::Bool=false) where {K}
    issues = String[]
    expected_len = C.tmax - C.tmin + 1
    length(C.dims) == expected_len || push!(issues,
        "expected dims to have length $(expected_len) for degrees $(C.tmin):$(C.tmax); got $(length(C.dims))")
    length(C.d) == max(expected_len - 1, 0) || push!(issues,
        "expected one differential per adjacent degree pair, so length(d) = $(max(expected_len - 1, 0)); got $(length(C.d))")
    any(<(0), C.dims) && push!(issues, "expected all cochain-group dimensions to be nonnegative")
    length(C.labels) == length(C.dims) || push!(issues,
        "expected labels to have the same length as dims; got $(length(C.labels)) vs $(length(C.dims))")
    if C.annotations !== nothing && length(C.annotations) != length(C.dims)
        push!(issues, "expected annotations to have the same length as dims; got $(length(C.annotations)) vs $(length(C.dims))")
    end

    ndeg = min(length(C.dims), length(C.labels))
    for i in 1:ndeg
        (isempty(C.labels[i]) || length(C.labels[i]) == C.dims[i]) || push!(issues,
            "expected labels for degree $(C.tmin + i - 1) to be empty or have length $(C.dims[i]); got $(length(C.labels[i]))")
        if C.annotations !== nothing
            (isempty(C.annotations[i]) || length(C.annotations[i]) == C.dims[i]) || push!(issues,
                "expected annotations for degree $(C.tmin + i - 1) to be empty or have length $(C.dims[i]); got $(length(C.annotations[i]))")
        end
    end

    ndiff = min(length(C.d), max(length(C.dims) - 1, 0))
    for i in 1:ndiff
        src = C.dims[i]
        tgt = C.dims[i + 1]
        size(C.d[i]) == (tgt, src) || push!(issues,
            "expected d^$(C.tmin + i - 1) : C^$(C.tmin + i - 1) -> C^$(C.tmin + i) to have size ($(tgt), $(src)); got $(size(C.d[i]))")
    end

    for i in 1:max(ndiff - 1, 0)
        try
            _check_zero_matrix(C.d[i + 1] * C.d[i]) || push!(issues,
                 "expected d^$(C.tmin + i) circ d^$(C.tmin + i - 1) = 0")
        catch
            push!(issues,
                 "could not form d^$(C.tmin + i) circ d^$(C.tmin + i - 1) because the differential sizes are incompatible")
        end
    end

    report = (
        kind = :cochain_complex,
        valid = isempty(issues),
        degree_range = (C.tmin, C.tmax),
        dims = copy(C.dims),
        issues = issues,
    )
    throw && !report.valid && _validation_error("check_complex", issues)
    return report
end

"""
    degree_range(C::CochainComplex) -> UnitRange{Int}

Return the stored cohomological degree window of a cochain complex.

This is the canonical cheap inspection helper when you want to know where a
complex lives before asking for specific components or differentials.
"""
@inline degree_range(C::CochainComplex) = C.tmin:C.tmax

"""
    component(C, t) -> NamedTuple

Return a compact description of the cochain group `C^t`.

The returned named tuple records the requested degree, the stored dimension,
and the visible basis labels at that degree. Degrees outside the stored range
are treated as zero components.
"""
function component(C::CochainComplex, t::Int)
    return (
        degree = t,
        dimension = _dim_at(C, t),
        labels = component_labels(C, t),
    )
end

"""
    differential(C, t) -> SparseMatrixCSC

Return the cochain differential `d^t : C^t -> C^(t+1)`.

Degrees outside the stored range return the correctly sized zero matrix, so the
accessor is safe to use in exploratory notebook code and small hand-built
examples.
"""
@inline differential(C::CochainComplex{K}, t::Int) where {K} = _diff_at(C, t)

"""
    component_labels(C, t) -> Vector

Return the visible basis labels for the cochain group `C^t`.

If the complex was built with heterogeneous user labels, those annotations are
returned. Otherwise this falls back to the typed integer labels stored on the
compute path. Degrees outside the stored range return an empty vector.
"""
function component_labels(C::CochainComplex, t::Int)
    if t < C.tmin || t > C.tmax
        return Any[]
    end
    idx = t - C.tmin + 1
    if C.annotations !== nothing && !isempty(C.annotations[idx])
        return copy(C.annotations[idx])
    end
    return copy(C.labels[idx])
end

"""
    complex_summary(C) -> NamedTuple

Owner-local summary alias for `describe(C)`.

Use this for cheap first-pass inspection of a cochain complex before requesting
particular components, differentials, or derived constructions.
"""
@inline complex_summary(C::CochainComplex) = describe(C)

struct _DiffSummary{K}
    rank::Int
    ker::Matrix{K}
    img::Matrix{K}
end

const CHAIN_DIFF_SUMMARIES_THREADS_MIN_DIFFS = Ref(2)
const CHAIN_DIFF_SUMMARIES_THREADS_MIN_WORK = Ref(0)

@inline _empty_mat(::Type{K}, m::Int, n::Int) where {K} = zeros(K, m, n)
@inline _eye_mat(::Type{K}, n::Int) where {K} = Matrix{K}(I, n, n)
@inline _concrete_mat(A::Matrix{K}) where {K} = A
@inline _concrete_mat(A::AbstractMatrix{K}) where {K} = Matrix{K}(A)
@inline _use_long_exact_precompute(::Type{K}, X::CochainComplex{K}) where {K} =
    K !== QQ

function _diff_summary(d::AbstractMatrix{K}) where {K}
    m, n = size(d)
    if isempty(d) || (d isa SparseMatrixCSC && nnz(d) == 0)
        return _DiffSummary{K}(0, _eye_mat(K, n), _empty_mat(K, m, 0))
    end
    summary = FieldLinAlg._kernel_image_summary(d)
    return _DiffSummary{K}(summary.rank, summary.ker, summary.img)
end

@inline function _diff_summaries_threaded(maps, indices::UnitRange{Int})
    nd = length(indices)
    nd >= CHAIN_DIFF_SUMMARIES_THREADS_MIN_DIFFS[] || return false
    work = 0
    @inbounds for i in indices
        d = maps[i]
        work += size(d, 1) * size(d, 2)
    end
    return work >= CHAIN_DIFF_SUMMARIES_THREADS_MIN_WORK[]
end

function _diff_summaries(maps::AbstractVector{<:AbstractMatrix{K}},
                         indices::UnitRange{Int}; threads::Bool) where {K}
    out = Vector{_DiffSummary{K}}(undef, length(indices))
    first_idx = first(indices)
    if threads && _diff_summaries_threaded(maps, indices)
        Threads.@threads for i in eachindex(out)
            out[i] = _diff_summary(maps[first_idx + i - 1])
        end
    else
        for i in eachindex(out)
            out[i] = _diff_summary(maps[first_idx + i - 1])
        end
    end
    return out
end

include("chain_complexes/subspaces.jl")
include("chain_complexes/subquotients.jl")
include("chain_complexes/quotient_bases.jl")
include("chain_complexes/graded_quotients.jl")
include("chain_complexes/induced_maps.jl")

function cohomology_data(C::CochainComplex{K}, t::Int) where {K}
    if t < C.tmin || t > C.tmax
        error("cohomology_data: requested degree $(t) lies outside the cochain-complex range [$(C.tmin), $(C.tmax)]")
    end
    return _group_at(CohomologyData{K}, C.d, C.dims, degree_index(C, t), t)
end

"""
    cohomology_data(C::CochainComplex{K}; degrees=C.tmin:C.tmax) -> Vector{CohomologyData{K}}

Return cohomology data in the contiguous range `degrees`, defaulting to every
degree in `C.tmin:C.tmax`. Differentials into and out of the requested range
are retained when computing its boundary groups; this does not truncate `C`.
Differentials that cannot affect the requested groups are not summarized.
An empty range returns an empty vector. Nonempty ranges must lie inside `C`.

The output is ordered by increasing degree:
the entry at index i corresponds to t = first(degrees) + i - 1.

This whole-complex overload is required by higher-level routines (notably
`spectral_sequence`) that need all cohomology groups (and chosen bases) at once.

If you only need a single degree, use `cohomology_data(C, t)` instead.
"""
function cohomology_data(C::CochainComplex{K};
                         degrees::AbstractUnitRange{<:Integer}=C.tmin:C.tmax) where {K}
    isempty(degrees) && return CohomologyData{K}[]
    C.tmin <= first(degrees) <= last(degrees) <= C.tmax ||
        throw(ArgumentError("cohomology_data: degrees must lie within $(C.tmin):$(C.tmax)"))
    first_idx = degree_index(C, Int(first(degrees)))
    last_idx = degree_index(C, Int(last(degrees)))
    return _graded_range(CohomologyData{K}, C.d, C.dims, first_idx:last_idx, C.tmin)
end

"""
    cohomology_dims(C::CochainComplex; rank_options...) -> Vector{Int}

Return the cohomology dimensions in order of degree. In degree t the
dimension is `dim C^t - rank(d^{t-1}) - rank(d^t)`. Compute the rank of
each differential once. Keyword arguments pass to `FieldLinAlg.rank`,
including the backend and the options for rational certification.
"""
cohomology_dims(C::CochainComplex; rank_options...) = _cohomology_dims(C, false; rank_options...)

function _cohomology_dims(C::CochainComplex, threads::Bool; rank_options...)::Vector{Int}
    ndeg = C.tmax - C.tmin + 1
    out = Vector{Int}(undef, ndeg)
    ranks = Vector{Int}(undef, max(0, ndeg - 1))

    _foreach_workchunk(length(ranks); threads) do indices, _
        for i in indices
            ranks[i] = FieldLinAlg.rank(C.d[i]; rank_options...)
        end
    end

    for i in 1:ndeg
        r_in = i > 1 ? ranks[i - 1] : 0
        r_out = i <= ndeg - 1 ? ranks[i] : 0
        out[i] = C.dims[i] - r_in - r_out
    end
    return out
end

@inline function _validate_chain_degree(fn::AbstractString, degree)
    if degree === :all || degree isa Int
        return nothing
    end
    error("$(fn): degree must be :all or an integer cohomological degree")
end

@inline function _validate_chain_output(fn::AbstractString, output::Symbol, allowed::Tuple)
    output in allowed && return nothing
    error("$(fn): output must be one of $(collect(allowed))")
end

function _degree_dict(C::CochainComplex, vals::AbstractVector)
    out = Dict{Int,eltype(vals)}()
    for (i, val) in enumerate(vals)
        out[C.tmin + i - 1] = val
    end
    return out
end

function _cohomology_basis_dict(H::AbstractVector{CohomologyData{K}}) where {K}
    out = Dict{Int,Matrix{K}}()
    for h in H
        out[h.t] = h.Hrep
    end
    return out
end

"""
    cohomology(C; degree=:all, output=:dims)

Canonical public front door for cohomology of a cochain complex.

Arguments
- `degree=:all` returns all degrees; `degree=t` returns only degree `t`.
- `output=:dims` returns cohomology dimensions.
- `output=:basis` returns the chosen cocycle representative basis `Hrep`.
- `output=:full` returns the full `CohomologyData` object(s).

Return convention
- `degree=:all, output=:dims`  -> `Dict{Int,Int}`
- `degree=:all, output=:basis` -> `Dict{Int,Matrix}`
- `degree=:all, output=:full`  -> `Vector{CohomologyData}`
- `degree=t, output=:dims`     -> `Int`
- `degree=t, output=:basis`    -> `Matrix`
- `degree=t, output=:full`     -> `CohomologyData`

For lower-level control, use `cohomology_dims`, `cohomology_data`,
`cohomology_coordinates`, and `cohomology_representative` directly.
"""
function cohomology(C::CochainComplex{K};
                    degree::Union{Int,Symbol}=:all,
                    output::Symbol=:dims) where {K}
    _validate_chain_degree("cohomology", degree)
    _validate_chain_output("cohomology", output, (:dims, :basis, :full))

    if degree === :all
        if output === :dims
            return _degree_dict(C, cohomology_dims(C))
        elseif output === :basis
            return _cohomology_basis_dict(cohomology_data(C))
        end
        return cohomology_data(C)
    end

    idx = degree_index(C, degree)
    if output === :dims
        return cohomology_dims(C)[idx]
    end
    H = cohomology_data(C, degree)
    if output === :basis
        return H.Hrep
    end
    return H
end


"""
    homology_dims(C::CochainComplex{K}) -> Vector{Int}

Alias for `cohomology_dims` on cochain complexes.

Rationale: in derived-category style code one often speaks informally about
"the homology of a complex" even when the grading is cohomological.
This alias is purely a convenience and does not change any grading conventions.
"""
homology_dims(C::CochainComplex{K}) where {K} = cohomology_dims(C)

# -----------------------------------------------------------------------------
# Typed accessors for chain-level result objects
# -----------------------------------------------------------------------------

"""
    dimensions(data)

Return a compact dimension summary for a typed ChainComplexes result object.

Conventions:
- `CohomologyData` uses cohomological degree `t`,
- `HomologyData` uses homological degree `s`,
- `SubquotientData` reports numerator/denominator/quotient dimensions.
"""
dimensions(H::CohomologyData) = (ambient=H.dimC, cycles=H.dimZ, boundaries=H.dimB, cohomology=H.dimH)
dimensions(H::HomologyData) = (ambient=H.dimC, cycles=H.dimZ, boundaries=H.dimB, homology=H.dimH)

"""
    basis(data)

Return the chosen basis of the mathematical quotient object, represented by
ambient vectors as columns.

For `CohomologyData` and `HomologyData`, this is a basis of `H^t` or `H_s`
written in the ambient chain/cochain basis.
For `SubquotientData`, this is a basis of the quotient term written in its
ambient vector space.
"""
basis(H::_GradedQuotient) = _representatives(H.quotient)

"""
    representatives(data)

Alias for `basis(data)`. The columns are explicit ambient representatives of
the chosen quotient basis.

This is the preferred public name when the mathematical meaning is "chosen
representatives of quotient classes".
"""
representatives(H::_GradedQuotient) = basis(H)

"""
    coordinates(data, x)

Return the coordinate vector(s) of `x` in the chosen quotient basis.

Inputs are expected to be actual cocycles/cycles/numerator elements for the
relevant quotient. If they are not, the function throws an error explaining
which mathematical condition failed.
"""
coordinates(H::_GradedQuotient{K}, z::AbstractVecOrMat{K}) where {K} = _graded_coordinates(H, z)

"""
    describe(data)

Return a structured, compact mathematical summary of a ChainComplexes result
object as a `NamedTuple`.

This is intended for notebooks and programmatic inspection when `show(...)`
would be too display-oriented. For option/specification objects, the same
shared `describe(...)` surface exposes the operational contract without
requiring field archaeology.
"""
describe(H::CohomologyData{K}) where {K} =
    (kind=:cohomology, degree=H.t, field=H.field, dimensions=dimensions(H))
describe(H::HomologyData{K}) where {K} =
    (kind=:homology, degree=H.s, field=H.field, dimensions=dimensions(H))
dimensions(SQ::SubquotientData) = (ambient=SQ.ambient_dim, numerator=SQ.dimZ, denominator=SQ.dimB, quotient=SQ.dimH)
basis(SQ::SubquotientData) = _representatives(SQ)
representatives(SQ::SubquotientData) = basis(SQ)
coordinates(SQ::SubquotientData{K}, z::AbstractVecOrMat{K}) where {K} = subquotient_coordinates(SQ, z)
describe(SQ::SubquotientData{K}) where {K} =
    (kind=:subquotient, field=SQ.field, dimensions=dimensions(SQ))




# ---------------------------------------------------------------------------
# Additional chain-level and derived-category infrastructure
# ---------------------------------------------------------------------------

# Safe accessors: treat degrees outside the stored range as zero objects.
function _dim_at(C::CochainComplex, t::Int)
    if t < C.tmin || t > C.tmax
        return 0
    end
    return C.dims[t - C.tmin + 1]
end

function _labels_at(C::CochainComplex, t::Int)
    if t < C.tmin || t > C.tmax
        return Int[]
    end
    return C.labels[t - C.tmin + 1]
end

function _diff_at(C::CochainComplex{K}, t::Int) where {K}
    # d^t : C^t -> C^{t+1}
    if t < C.tmin || t >= C.tmax
        return spzeros(K, _dim_at(C, t+1), _dim_at(C, t))
    end
    return C.d[t - C.tmin + 1]
end

"""
    extend_range(C, tmin, tmax) -> CochainComplex

Return a complex isomorphic to `C`, but regarded as living on the larger degree range
`tmin..tmax`, padding missing degrees with zero vector spaces and zero differentials.
"""
function extend_range(C::CochainComplex{K}, tmin::Int, tmax::Int) where {K}
    if tmax < tmin
        error("extend_range: require tmax >= tmin.")
    end
    dims_new = [ _dim_at(C, t) for t in tmin:tmax ]
    d_new = SparseMatrixCSC{K,Int}[]
    for t in tmin:(tmax-1)
        push!(d_new, _diff_at(C, t))
    end
    labels_new = [ Vector{Int}(_labels_at(C, t)) for t in tmin:tmax ]
    return CochainComplex{K}(tmin, tmax, dims_new, d_new; labels=labels_new)
end

"""
    shift(C::CochainComplex, k::Int) -> CochainComplex

Return the cohomological shift `C[k]`: `(C[k])^t = C^(t+k)` and
`d_(C[k])^t = (-1)^k d_C^(t+k)`. Thus positive `k` moves the stored degree
range down by `k`, and `H^t(C[k]) = H^(t+k)(C)`.

The same convention is used for module-valued cochain complexes. In
particular, the cone triangle ends in `C[1]`, with degree-`t` projection
`D^t + C^(t+1) -> C^(t+1)`.
"""
function shift(C::CochainComplex{K}, k::Int) where {K}
    tmin = C.tmin - k
    tmax = C.tmax - k
    dims = [ _dim_at(C, t+k) for t in tmin:tmax ]
    d = SparseMatrixCSC{K,Int}[]
    for t in tmin:(tmax-1)
        dt = _diff_at(C, t+k)
        if isodd(k)
            dt = -dt
        end
        push!(d, dt)
    end
    labels = [ Vector{Int}(_labels_at(C, t+k)) for t in tmin:tmax ]
    return CochainComplex{K}(tmin, tmax, dims, d; labels=labels)
end

"""
A cochain map f : C -> D, stored on a chosen degree interval f.tmin..f.tmax.

For degrees outside this interval, `f` is treated as the zero map.
This makes mapping cones and triangles robust under differing degree ranges.
"""
struct CochainMap{K} <: _CoefficientObject{K}
    C::CochainComplex{K}
    D::CochainComplex{K}
    tmin::Int
    tmax::Int
    maps::Vector{SparseMatrixCSC{K,Int}}  # maps[t - tmin + 1] : C^t -> D^t
end

function _map_at(f::CochainMap{K}, t::Int) where {K}
    if t < f.tmin || t > f.tmax
        return spzeros(K, _dim_at(f.D, t), _dim_at(f.C, t))
    end
    return f.maps[t - f.tmin + 1]
end

# Both f^t and f^(t+1) enter the equation, including the step into
# the first stored component from an implicit zero map.
_cochain_equation_degrees(tmin, tmax) = (tmin-1):tmax

function is_cochain_map(f::CochainMap{K})::Bool where {K}
    for t in _cochain_equation_degrees(f.tmin, f.tmax)
        # Compare as sparse, do not densify:
        lhs = _diff_at(f.D, t) * _map_at(f, t)
        rhs = _map_at(f, t + 1) * _diff_at(f.C, t)
        lhs == rhs || return false
    end
    return true
end

"""
    CochainMap(C, D, maps; tmin=nothing, tmax=nothing, check=true)

Construct a cochain map C -> D.

If tmin/tmax are omitted, they default to min/max of the degree ranges of C and D.
The vector `maps` must have length tmax - tmin + 1 and contain maps C^t -> D^t.
Components outside this interval are zero. With `check=true`, the cochain
equation is checked from degree `tmin-1` through `tmax`, including both ends.
"""
function CochainMap(C::CochainComplex{K},
                    D::CochainComplex{K},
                    maps::Vector{<:AbstractMatrix{K}};
                    tmin::Union{Nothing,Int}=nothing,
                    tmax::Union{Nothing,Int}=nothing,
                    check::Bool=true) where {K}
    tmin2 = tmin === nothing ? min(C.tmin, D.tmin) : tmin
    tmax2 = tmax === nothing ? max(C.tmax, D.tmax) : tmax
    if length(maps) != tmax2 - tmin2 + 1
        error("CochainMap: maps must have length tmax - tmin + 1.")
    end

    smaps = SparseMatrixCSC{K,Int}[]
    for (i, M) in enumerate(maps)
        t = tmin2 + i - 1
        Mi = sparse(M)
        if size(Mi, 1) != _dim_at(D, t) || size(Mi, 2) != _dim_at(C, t)
            error("CochainMap: map size mismatch at degree $t.")
        end
        push!(smaps, Mi)
    end

    f = CochainMap{K}(C, D, tmin2, tmax2, smaps)
    if check && !is_cochain_map(f)
        error("CochainMap: maps do not satisfy d_D f = f d_C.")
    end
    return f
end

"""
    degree_range(f::CochainMap) -> UnitRange{Int}

Return the stored degree window on which a cochain map is packaged.

Outside this range, [`component(f, t)`](@ref) returns the correctly sized zero
map.
"""
@inline degree_range(f::CochainMap) = f.tmin:f.tmax

"""
    source(f::CochainMap) -> CochainComplex

Return the source complex of a cochain map.
"""
@inline source(f::CochainMap) = f.C

"""
    target(f::CochainMap) -> CochainComplex

Return the target complex of a cochain map.
"""
@inline target(f::CochainMap) = f.D

"""
    component(f, t) -> SparseMatrixCSC

Return the degree-`t` component of a cochain map.

If `t` lies outside the stored degree window, this returns the correctly sized
zero map `C^t -> D^t`.
"""
@inline component(f::CochainMap{K}, t::Int) where {K} = _map_at(f, t)

"""
    mapping_cone(f) -> CochainComplex

Return the mapping cone Cone(f) of a cochain map f : C -> D.

Convention:
Cone(f)^t = D^t oplus C^{t+1},
d_Cone^t = [ d_D^t   f^{t+1} ]
           [   0   -d_C^{t+1} ].

The degree range of the cone is the smallest interval supporting all required terms:
tmin = min(D.tmin, C.tmin - 1), tmax = max(D.tmax, C.tmax - 1).
"""
function mapping_cone(f::CochainMap{K}) where {K}
    C, D = f.C, f.D
    tmin = min(D.tmin, C.tmin - 1)
    tmax = max(D.tmax, C.tmax - 1)

    dims = Int[]
    labels = Vector{Vector{Int}}()
    for t in tmin:tmax
        dimD = _dim_at(D, t)
        dimC1 = _dim_at(C, t+1)
        push!(dims, dimD + dimC1)

        labs = Int[]
        append!(labs, _labels_at(D, t))
        append!(labs, _labels_at(C, t+1))
        push!(labels, labs)
    end

    d = SparseMatrixCSC{K,Int}[]
    for t in tmin:(tmax-1)
        dimD_t  = _dim_at(D, t)
        dimD_t1 = _dim_at(D, t+1)
        dimC_t1 = _dim_at(C, t+1)
        dimC_t2 = _dim_at(C, t+2)

        dD = _diff_at(D, t)
        dC = _diff_at(C, t+1)
        f_tp1 = _map_at(f, t+1)  # C^{t+1} -> D^{t+1}

        Z = spzeros(K, dimC_t2, dimD_t)
        d_cone_t = [dD f_tp1; Z -dC]
        push!(d, d_cone_t)
    end

    return CochainComplex{K}(tmin, tmax, dims, d; labels=labels)
end

struct DistinguishedTriangle{K} <: _CoefficientObject{K}
    C::CochainComplex{K}
    D::CochainComplex{K}
    cone::CochainComplex{K}
    Cshift::CochainComplex{K}
    f::CochainMap{K}
    i::CochainMap{K}
    p::CochainMap{K}
end

"""
    mapping_cone_triangle(f) -> DistinguishedTriangle

Return the standard distinguished triangle
C --f--> D --i--> Cone(f) --p--> C[1].
"""
function mapping_cone_triangle(f::CochainMap{K}) where {K}
    C, D = f.C, f.D
    cone = mapping_cone(f)
    Cshift = shift(C, 1)

    # i : D -> cone (inclusion into the first summand)
    tmin_i = min(D.tmin, cone.tmin)
    tmax_i = max(D.tmax, cone.tmax)
    imaps = SparseMatrixCSC{K,Int}[]
    for t in tmin_i:tmax_i
        dimD = _dim_at(D, t)
        dimCone = _dim_at(cone, t)
        I_D = spdiagm(0 => fill(one(K), dimD))
        Z = spzeros(K, dimCone - dimD, dimD)
        push!(imaps, [I_D; Z])
    end
    i = CochainMap(D, cone, imaps; tmin=tmin_i, tmax=tmax_i, check=true)

    # p : cone -> Cshift (projection onto the second summand)
    tmin_p = min(cone.tmin, Cshift.tmin)
    tmax_p = max(cone.tmax, Cshift.tmax)
    pmaps = SparseMatrixCSC{K,Int}[]
    for t in tmin_p:tmax_p
        dimD = _dim_at(D, t)
        dimC1 = _dim_at(C, t+1)
        Z = spzeros(K, dimC1, dimD)
        I_C = spdiagm(0 => fill(one(K), dimC1))
        push!(pmaps, [Z I_C])
    end
    p = CochainMap(cone, Cshift, pmaps; tmin=tmin_p, tmax=tmax_p, check=true)

    return DistinguishedTriangle{K}(C, D, cone, Cshift, f, i, p)
end

"""
    LongExactSequence{K}

Explicit long exact sequence in cohomology, indexed by cohomological degree `t`.

Each degree stores the groups `H^t(C)`, `H^t(D)`, `H^t(Cone)`, `H^t(C[1])`
and the induced maps `f`, `i`, `p`, and `delta`.

Use `long_exact_sequence(...; output=:dims)` for a cheap summary and request
`output=:maps` or `output=:full` only when those heavier objects are needed.
"""
struct LongExactSequence{K} <: _CoefficientObject{K}
    triangle::DistinguishedTriangle{K}
    tmin::Int
    tmax::Int
    HC::Vector{CohomologyData{K}}
    HD::Vector{CohomologyData{K}}
    Hcone::Vector{CohomologyData{K}}
    HCshift::Vector{CohomologyData{K}}
    fH::Vector{Matrix{K}}      # H^t(C) -> H^t(D)
    iH::Vector{Matrix{K}}      # H^t(D) -> H^t(Cone)
    pH::Vector{Matrix{K}}      # H^t(Cone) -> H^t(C[1])
    delta::Vector{Matrix{K}}  # H^t(Cone) -> H^{t+1}(C)
end

function _long_exact_sequence_full(tri::DistinguishedTriangle{K}) where {K}
    C, D, cone, Cshift = tri.C, tri.D, tri.cone, tri.Cshift
    tmin = min(C.tmin, D.tmin, cone.tmin, Cshift.tmin)
    tmax = max(C.tmax, D.tmax, cone.tmax, Cshift.tmax)
    ndeg = tmax - tmin + 1

    function _cohomology_range(X::CochainComplex{K}) where {K}
        out = Vector{CohomologyData{K}}(undef, ndeg)
        if _use_long_exact_precompute(K, X)
            local_data = cohomology_data(X)
            for t in tmin:tmax
                idx = t - tmin + 1
                if X.tmin <= t <= X.tmax
                    out[idx] = local_data[t - X.tmin + 1]
                else
                    out[idx] = _zero_cohomology_data(K, t)
                end
            end
        else
            for t in tmin:tmax
                idx = t - tmin + 1
                if X.tmin <= t <= X.tmax
                    out[idx] = cohomology_data(X, t)
                else
                    out[idx] = _zero_cohomology_data(K, t)
                end
            end
        end
        return out
    end

    HC = _cohomology_range(C)
    HD = _cohomology_range(D)
    Hcone = _cohomology_range(cone)
    HCshift = Vector{CohomologyData{K}}(undef, ndeg)
    for (k, t) in enumerate(tmin:tmax)
        if t + 1 <= tmax
            HCshift[k] = CohomologyData(t, HC[k + 1].quotient)
        else
            HCshift[k] = _zero_cohomology_data(K, t)
        end
    end

    fH = Vector{Matrix{K}}(undef, ndeg)
    iH = Vector{Matrix{K}}(undef, ndeg)
    pH = Vector{Matrix{K}}(undef, ndeg)
    delta = Vector{Matrix{K}}(undef, ndeg)
    for (k, t) in enumerate(tmin:tmax)
        fH[k] = induced_map_on_cohomology(HC[k], HD[k], _map_at(tri.f, t))
        iH[k] = induced_map_on_cohomology(HD[k], Hcone[k], _map_at(tri.i, t))
        if t + 1 > tmax
            pH[k] = induced_map_on_cohomology(Hcone[k], HCshift[k], _map_at(tri.p, t))
            delta[k] = zeros(K, 0, Hcone[k].dimH)
            continue
        end
        p_map = _map_at(tri.p, t)
        pH[k] = induced_map_on_cohomology(Hcone[k], HC[k + 1], p_map)
        delta[k] = pH[k]
    end

    return LongExactSequence{K}(tri, tmin, tmax, HC, HD, Hcone, HCshift, fH, iH, pH, delta)
end

@inline function _validate_les_degree(les::LongExactSequence, degree::Int)
    les.tmin <= degree <= les.tmax || error(
        "long_exact_sequence: degree $(degree) is outside the long exact sequence range [$(les.tmin), $(les.tmax)]",
    )
end

@inline function _les_degree_index(les::LongExactSequence, degree::Int)
    _validate_les_degree(les, degree)
    return degree - les.tmin + 1
end

@inline function _les_dims_entry(les::LongExactSequence, degree::Int)
    idx = _les_degree_index(les, degree)
    return (C=les.HC[idx].dimH,
            D=les.HD[idx].dimH,
            cone=les.Hcone[idx].dimH,
            Cshift=les.HCshift[idx].dimH)
end

@inline function _les_maps_entry(les::LongExactSequence{K}, degree::Int) where {K}
    idx = _les_degree_index(les, degree)
    return (f=les.fH[idx], i=les.iH[idx], p=les.pH[idx], delta=les.delta[idx])
end

@inline function _les_full_entry(les::LongExactSequence{K}, degree::Int) where {K}
    idx = _les_degree_index(les, degree)
    return (C=les.HC[idx],
            D=les.HD[idx],
            cone=les.Hcone[idx],
            Cshift=les.HCshift[idx],
            f=les.fH[idx],
            i=les.iH[idx],
            p=les.pH[idx],
            delta=les.delta[idx])
end

function _les_dims_dict(les::LongExactSequence)
    out = Dict{Int,NamedTuple{(:C,:D,:cone,:Cshift),Tuple{Int,Int,Int,Int}}}()
    for degree in les.tmin:les.tmax
        out[degree] = _les_dims_entry(les, degree)
    end
    return out
end

function _les_maps_dict(les::LongExactSequence{K}) where {K}
    out = Dict{Int,NamedTuple{(:f,:i,:p,:delta),NTuple{4,Matrix{K}}}}()
    for degree in les.tmin:les.tmax
        out[degree] = _les_maps_entry(les, degree)
    end
    return out
end

describe(les::LongExactSequence{K}) where {K} = (
    kind=:long_exact_sequence,
    field=_field_label(K),
    degree_range=(les.tmin, les.tmax),
    dims_C=[H.dimH for H in les.HC],
    dims_D=[H.dimH for H in les.HD],
    dims_cone=[H.dimH for H in les.Hcone],
    dims_shift=[H.dimH for H in les.HCshift],
)

"""
    degree_range(les::LongExactSequence) -> UnitRange{Int}

Return the cohomological degree window covered by a packaged long exact
sequence.
"""
@inline degree_range(les::LongExactSequence) = les.tmin:les.tmax

"""
    sequence_dimensions(les, t)
    sequence_dimensions(les; degree=t)

Return the dimension-only entry of the long exact sequence in cohomological
degree `t`.
"""
@inline sequence_dimensions(les::LongExactSequence, degree::Int) = _les_dims_entry(les, degree)
@inline sequence_dimensions(les::LongExactSequence; degree::Int) = sequence_dimensions(les, degree)

"""
    sequence_maps(les, t)
    sequence_maps(les; degree=t)

Return the induced maps `(f, i, p, delta)` on the long exact sequence in degree
`t`.
"""
@inline sequence_maps(les::LongExactSequence{K}, degree::Int) where {K} = _les_maps_entry(les, degree)
@inline sequence_maps(les::LongExactSequence{K}; degree::Int) where {K} = sequence_maps(les, degree)

"""
    sequence_entry(les, t)
    sequence_entry(les; degree=t)

Return the full long-exact-sequence slice in degree `t`, including the four
cohomology groups and the induced maps between them.
"""
@inline sequence_entry(les::LongExactSequence{K}, degree::Int) where {K} = _les_full_entry(les, degree)
@inline sequence_entry(les::LongExactSequence{K}; degree::Int) where {K} = sequence_entry(les, degree)

"""
    long_exact_sequence_summary(les) -> NamedTuple

Owner-local summary alias for `describe(les)`.

Use this cheap summary to inspect degree range and group dimensions before
requesting explicit sequence entries or induced maps.
"""
@inline long_exact_sequence_summary(les::LongExactSequence) = describe(les)

"""
    long_exact_sequence(f; degree=:all, output=:dims)
    long_exact_sequence(tri; degree=:all, output=:dims)

Canonical public front door for the long exact sequence on cohomology.

Inputs
- `f::CochainMap` uses the standard triangle `C --f--> D -> Cone(f) -> C[1]`.
- `tri::DistinguishedTriangle` uses the supplied distinguished triangle directly.

Arguments
- `degree=:all` returns the whole long exact sequence; `degree=t` restricts to one degree.
- `output=:dims` returns only cohomology dimensions.
- `output=:maps` returns only the induced maps `(f, i, p, delta)`.
- `output=:full` returns the full `LongExactSequence` object for `degree=:all`,
  or the degree-`t` slice `(C, D, cone, Cshift, f, i, p, delta)` for `degree=t`.
"""
function long_exact_sequence(tri::DistinguishedTriangle{K};
                             degree::Union{Int,Symbol}=:all,
                             output::Symbol=:dims) where {K}
    _validate_chain_degree("long_exact_sequence", degree)
    _validate_chain_output("long_exact_sequence", output, (:dims, :maps, :full))

    les = _long_exact_sequence_full(tri)
    if degree === :all
        if output === :dims
            return _les_dims_dict(les)
        elseif output === :maps
            return _les_maps_dict(les)
        end
        return les
    end

    if output === :dims
        return _les_dims_entry(les, degree)
    elseif output === :maps
        return _les_maps_entry(les, degree)
    end
    return _les_full_entry(les, degree)
end

function long_exact_sequence(f::CochainMap{K};
                             degree::Union{Int,Symbol}=:all,
                             output::Symbol=:dims) where {K}
    return long_exact_sequence(mapping_cone_triangle(f); degree=degree, output=output)
end

# -------------------------------------------------------------------------------------
# Spectral sequences from (finite) double complexes
# -------------------------------------------------------------------------------------

"""
    DoubleComplex{K}

A finite first-quadrant style cochain bicomplex with bidegrees (a,b):

- Objects:  C^{a,b}  for amin <= a <= amax and bmin <= b <= bmax
- Vertical differential:   dv^{a,b} : C^{a,b} -> C^{a,b+1}
- Horizontal differential: dh^{a,b} : C^{a,b} -> C^{a+1,b}

We assume:
- dv circ dv = 0 and dh circ dh = 0 (within range),
- dv circ dh + dh circ dv = 0 (anti-commutation), as is standard for a bicomplex.

Storage convention:
- `dims[aidx,bidx] = dim(C^{a,b})` where aidx = a-amin+1 and bidx = b-bmin+1.
- `dv[aidx,bidx]` is the matrix for dv^{a,b} (or a correctly-sized zero matrix at the boundary).
- `dh[aidx,bidx]` is the matrix for dh^{a,b} (or a correctly-sized zero matrix at the boundary).

The same coefficient field is
used in total cohomology, spectral pages, quotient coordinates, and validation.
"""
struct DoubleComplex{K} <: _CoefficientObject{K}
    amin::Int
    amax::Int
    bmin::Int
    bmax::Int
    dims::Matrix{Int}
    dv::Array{SparseMatrixCSC{K,Int},2}
    dh::Array{SparseMatrixCSC{K,Int},2}

    function DoubleComplex{K}(amin::Int, amax::Int, bmin::Int, bmax::Int,
                               dims, dv, dh) where {K}
        _check_field(K)
        return new{K}(amin, amax, bmin, bmax, dims, dv, dh)
    end
end

function DoubleComplex(amin::Int, amax::Int, bmin::Int, bmax::Int,
                       dims, dv::Array{SparseMatrixCSC{K,Int},2},
                       dh::Array{SparseMatrixCSC{K,Int},2}) where {K}
    return DoubleComplex{K}(amin, amax, bmin, bmax, dims, dv, dh)
end

"""
    check_bicomplex(DC; throw=false) -> NamedTuple

Validate a hand-built bicomplex.

The returned report has fields:
- `kind = :bicomplex`
- `valid::Bool`
- `a_range`
- `b_range`
- `total_degree_range`
- `issues::Vector{String}`

Set `throw=true` to raise an error when validation fails.
"""
function check_bicomplex(DC::DoubleComplex{K}; throw::Bool=false) where {K}
    issues = String[]
    expected_shape = (DC.amax - DC.amin + 1, DC.bmax - DC.bmin + 1)
    size(DC.dims) == expected_shape || push!(issues,
        "expected dims to have shape $(expected_shape) for a-range $(DC.amin):$(DC.amax) and b-range $(DC.bmin):$(DC.bmax); got $(size(DC.dims))")
    size(DC.dv) == size(DC.dims) || push!(issues,
        "expected dv blocks to have the same array shape as dims; got $(size(DC.dv)) vs $(size(DC.dims))")
    size(DC.dh) == size(DC.dims) || push!(issues,
        "expected dh blocks to have the same array shape as dims; got $(size(DC.dh)) vs $(size(DC.dims))")
    any(<(0), DC.dims) && push!(issues, "expected all bicomplex component dimensions to be nonnegative")

    na = min(size(DC.dims, 1), size(DC.dv, 1), size(DC.dh, 1))
    nb = min(size(DC.dims, 2), size(DC.dv, 2), size(DC.dh, 2))
    for ai in 1:na, bi in 1:nb
        a = DC.amin + ai - 1
        b = DC.bmin + bi - 1
        src = DC.dims[ai, bi]
        dv_tgt = bi < size(DC.dims, 2) ? DC.dims[ai, bi + 1] : 0
        dh_tgt = ai < size(DC.dims, 1) ? DC.dims[ai + 1, bi] : 0
        size(DC.dv[ai, bi]) == (dv_tgt, src) || push!(issues,
            "expected d_v^($(a),$(b)) : C^($(a),$(b)) -> C^($(a),$(b + 1)) to have size ($(dv_tgt), $(src)); got $(size(DC.dv[ai, bi]))")
        size(DC.dh[ai, bi]) == (dh_tgt, src) || push!(issues,
            "expected d_h^($(a),$(b)) : C^($(a),$(b)) -> C^($(a + 1),$(b)) to have size ($(dh_tgt), $(src)); got $(size(DC.dh[ai, bi]))")
    end

    for ai in 1:na, bi in 1:nb
        a = DC.amin + ai - 1
        b = DC.bmin + bi - 1
        if bi < nb
            try
                _check_zero_matrix(DC.dv[ai, bi + 1] * DC.dv[ai, bi]) || push!(issues,
                    "expected d_v^($(a),$(b + 1)) circ d_v^($(a),$(b)) = 0")
            catch
                push!(issues, "could not form d_v^($(a),$(b + 1)) circ d_v^($(a),$(b)) because the block sizes are incompatible")
            end
        end
        if ai < na
            try
                _check_zero_matrix(DC.dh[ai + 1, bi] * DC.dh[ai, bi]) || push!(issues,
                    "expected d_h^($(a + 1),$(b)) circ d_h^($(a),$(b)) = 0")
            catch
                push!(issues, "could not form d_h^($(a + 1),$(b)) circ d_h^($(a),$(b)) because the block sizes are incompatible")
            end
        end
        if ai < na && bi < nb
            try
                mixed = DC.dv[ai + 1, bi] * DC.dh[ai, bi] + DC.dh[ai, bi + 1] * DC.dv[ai, bi]
                _check_zero_matrix(mixed) || push!(issues,
                    "expected d_v d_h + d_h d_v = 0 at bidegree ($(a),$(b))")
            catch
                push!(issues, "could not form d_v d_h + d_h d_v at bidegree ($(a),$(b)) because the block sizes are incompatible")
            end
        end
    end

    report = (
        kind = :bicomplex,
        valid = isempty(issues),
        a_range = (DC.amin, DC.amax),
        b_range = (DC.bmin, DC.bmax),
        total_degree_range = (DC.amin + DC.bmin, DC.amax + DC.bmax),
        issues = issues,
    )
    throw && !report.valid && _validation_error("check_bicomplex", issues)
    return report
end

"""
    check_filtered_complex(F; first=:vertical, throw=false) -> NamedTuple

Validate a filtered cochain complex presented in split bicomplex form.

This checks the underlying bicomplex relations and records the induced
filtration range for the chosen `first` convention.

The returned report has fields:
- `kind = :filtered_complex`
- `valid::Bool`
- `first`
- `filtration_range`
- `degree_range`
- `issues::Vector{String}`

Set `throw=true` to raise an error when validation fails.
"""
function check_filtered_complex(DC::DoubleComplex{K}; first::Symbol=:vertical, throw::Bool=false) where {K}
    issues = String[]
    try
        _ss_check_first(first)
    catch err
        push!(issues, sprint(showerror, err))
    end

    base = check_bicomplex(DC)
    append!(issues, base.issues)
    filtration_range = first == :horizontal ? (DC.bmin, DC.bmax) : (DC.amin, DC.amax)
    report = (
        kind = :filtered_complex,
        valid = isempty(issues),
        first = first,
        filtration_range = filtration_range,
        degree_range = (DC.amin + DC.bmin, DC.amax + DC.bmax),
        issues = issues,
    )
    throw && !report.valid && _validation_error("check_filtered_complex", issues)
    return report
end

"""
    ChainComplexValidationSummary

Pretty-printable wrapper for raw reports returned by the owner-local
`ChainComplexes` validation helpers.

Use [`chain_complex_validation_summary`](@ref) to turn the raw report from
[`check_complex`](@ref), [`check_bicomplex`](@ref), or
[`check_filtered_complex`](@ref) into a notebook- and REPL-friendly object.
"""
struct ChainComplexValidationSummary{R}
    report::R
end

"""
    chain_complex_validation_summary(report) -> ChainComplexValidationSummary

Wrap a raw chain-complex validation report in a display-oriented summary
object.
"""
@inline chain_complex_validation_summary(report::NamedTuple) = ChainComplexValidationSummary(report)

"""
    filtered_cochain_complex(::Type{K};
        first=:vertical,
        pieces,
        d0=Dict(),
        d1=Dict(),
        p_range=nothing,
        t_range=nothing,
        check=true) -> DoubleComplex{K}

Build the split bicomplex attached to a filtered cochain complex from
filtration/degree data.

Input convention
- `pieces[(p,t)] = dim Gr^p C^t`
- `d0[(p,t)] : Gr^p C^t -> Gr^p C^{t+1}` preserves filtration
- `d1[(p,t)] : Gr^p C^t -> Gr^{p+1} C^{t+1}` raises filtration by one

The `first` keyword chooses how the filtration index is embedded into the
bicomplex:
- `first=:vertical`   uses `a = p`, `b = t - p`
- `first=:horizontal` uses `b = p`, `a = t - p`

This constructor is the canonical user-facing path when the spectral input is
known in filtration/degree coordinates rather than raw bicomplex indices.
"""
function filtered_cochain_complex(::Type{K};
                                  first::Symbol=:vertical,
                                  pieces,
                                  d0=Dict{Tuple{Int,Int},SparseMatrixCSC{K,Int}}(),
                                  d1=Dict{Tuple{Int,Int},SparseMatrixCSC{K,Int}}(),
                                  p_range=nothing,
                                  t_range=nothing,
                                  check::Bool=true) where {K}
    _ss_check_first(first)

    isempty(pieces) && error("filtered_cochain_complex: expected at least one graded piece `(p,t) => dim`")

    key_to_ab(p::Int, t::Int) = first == :vertical ? (p, t - p) : (t - p, p)

    if p_range === nothing
        ps = [pt[1] for pt in keys(pieces)]
        pvals = minimum(ps):maximum(ps)
    else
        pvals = p_range
    end
    if t_range === nothing
        ts = [pt[2] for pt in keys(pieces)]
        tvals = minimum(ts):maximum(ts)
    else
        tvals = t_range
    end

    ab_keys = [key_to_ab(p, t) for p in pvals for t in tvals]
    avals = getindex.(ab_keys, 1)
    bvals = getindex.(ab_keys, 2)
    amin = minimum(avals)
    amax = maximum(avals)
    bmin = minimum(bvals)
    bmax = maximum(bvals)

    dims = zeros(Int, amax - amin + 1, bmax - bmin + 1)
    for p in pvals, t in tvals
        dim = get(pieces, (p, t), 0)
        dim < 0 && error("filtered_cochain_complex: expected nonnegative dimensions for Gr^p C^t; got $(dim) at (p,t)=($(p),$(t))")
        a, b = key_to_ab(p, t)
        dims[a - amin + 1, b - bmin + 1] = dim
    end

    dv = Array{SparseMatrixCSC{K,Int},2}(undef, size(dims)...)
    dh = Array{SparseMatrixCSC{K,Int},2}(undef, size(dims)...)

    for a in amin:amax
        for b in bmin:bmax
            if first == :vertical
                p = a
                t = a + b
            else
                p = b
                t = a + b
            end

            src_dim = dims[a - amin + 1, b - bmin + 1]
            dv_tgt_dim = (b < bmax ? dims[a - amin + 1, b - bmin + 2] : 0)
            dh_tgt_dim = (a < amax ? dims[a - amin + 2, b - bmin + 1] : 0)

            # d0 preserves p and d1 raises p. With horizontal filtration
            # b=p, so d0 moves in a and d1 in b; both retain their coefficients.
            dv_data, dh_data = first == :vertical ? (d0, d1) : (d1, d0)
            dv_name, dh_name = first == :vertical ? ("d0", "d1") : ("d1", "d0")
            dv_mat = sparse(get(dv_data, (p, t), spzeros(K, dv_tgt_dim, src_dim)))
            dh_mat = sparse(get(dh_data, (p, t), spzeros(K, dh_tgt_dim, src_dim)))

            size(dv_mat) == (dv_tgt_dim, src_dim) || error(
                "filtered_cochain_complex: expected $(dv_name) at (p,t)=($(p),$(t)) to have size ($(dv_tgt_dim), $(src_dim)); got $(size(dv_mat))",
            )
            size(dh_mat) == (dh_tgt_dim, src_dim) || error(
                "filtered_cochain_complex: expected $(dh_name) at (p,t)=($(p),$(t)) to have size ($(dh_tgt_dim), $(src_dim)); got $(size(dh_mat))",
            )

            dv[a - amin + 1, b - bmin + 1] = dv_mat
            dh[a - amin + 1, b - bmin + 1] = dh_mat
        end
    end

    DC = DoubleComplex{K}(amin, amax, bmin, bmax, dims, dv, dh)
    check && check_bicomplex(DC; throw=true)
    return DC
end

# Max total degree stored in a bounded double complex.
maxdeg_of_complex(DC::DoubleComplex) = DC.amax + DC.bmax

# Internal helpers: safe access to dv^{a,b} and dh^{a,b} blocks.
#
# These are convenience functions for debugging / small hand-built examples.
# They return the stored sparse block if (a,b) is in range, otherwise a 0x0
# sparse matrix.
function _dv_at(DC::DoubleComplex{K}, a::Int, b::Int) where {K}
    if a < DC.amin || a > DC.amax || b < DC.bmin || b > DC.bmax
        return spzeros(K, 0, 0)
    end
    return DC.dv[a - DC.amin + 1, b - DC.bmin + 1]
end

function _dh_at(DC::DoubleComplex{K}, a::Int, b::Int) where {K}
    if a < DC.amin || a > DC.amax || b < DC.bmin || b > DC.bmax
        return spzeros(K, 0, 0)
    end
    return DC.dh[a - DC.amin + 1, b - DC.bmin + 1]
end

"""
    a_range(DC::DoubleComplex) -> UnitRange{Int}

Return the stored horizontal bidegree window of a bicomplex.
"""
@inline a_range(DC::DoubleComplex) = DC.amin:DC.amax

"""
    b_range(DC::DoubleComplex) -> UnitRange{Int}

Return the stored vertical bidegree window of a bicomplex.
"""
@inline b_range(DC::DoubleComplex) = DC.bmin:DC.bmax

@inline function _block_dim_at(DC::DoubleComplex, a::Int, b::Int)
    if a < DC.amin || a > DC.amax || b < DC.bmin || b > DC.bmax
        return 0
    end
    return DC.dims[a - DC.amin + 1, b - DC.bmin + 1]
end

"""
    block(DC, a, b) -> NamedTuple

Return a compact description of the bicomplex block `C^(a,b)`.

The result records the bidegree, the total degree `a+b`, and the stored block
dimension. Out-of-range bidegrees are treated as zero blocks.
"""
function block(DC::DoubleComplex, a::Int, b::Int)
    return (
        a = a,
        b = b,
        total_degree = a + b,
        dimension = _block_dim_at(DC, a, b),
    )
end

"""
    vertical_differential(DC, a, b) -> SparseMatrixCSC

Return the vertical differential `d_v^(a,b) : C^(a,b) -> C^(a,b+1)`.
"""
@inline vertical_differential(DC::DoubleComplex{K}, a::Int, b::Int) where {K} = _dv_at(DC, a, b)

"""
    horizontal_differential(DC, a, b) -> SparseMatrixCSC

Return the horizontal differential `d_h^(a,b) : C^(a,b) -> C^(a+1,b)`.
"""
@inline horizontal_differential(DC::DoubleComplex{K}, a::Int, b::Int) where {K} = _dh_at(DC, a, b)

"""
    bicomplex_summary(DC) -> NamedTuple

Owner-local summary alias for `describe(DC)`.

This is the cheapest way to inspect the bidegree window, total degree range,
and aggregate block sizes of a bicomplex.
"""
@inline bicomplex_summary(DC::DoubleComplex) = describe(DC)


# The differential and maps on Tot use the same order on each diagonal.
# A nonzero summand contributes (a, b, first coordinate, dimension).
function _total_degree_blocks(DC::DoubleComplex, t::Int)
    blocks = NTuple{4,Int}[]
    offset = 1
    for a in max(DC.amin, t-DC.bmax):min(DC.amax, t-DC.bmin)
        b = t - a
        dim = DC.dims[a-DC.amin+1, b-DC.bmin+1]
        iszero(dim) && continue
        push!(blocks, (a, b, offset, dim))
        offset += dim
    end
    return blocks
end

"""
    total_complex(DC) -> CochainComplex{K}

Form the total cochain complex Tot(DC) with grading t = a+b and differential d = dv + dh.
(We assume dh already carries whatever sign convention was used to enforce anti-commutation.)

This produces a *concrete* cochain complex suitable for cohomology computations.
"""
function total_complex(DC::DoubleComplex{K}) where {K}
    Tot, _ = _total_complex_with_blocks(DC)
    return Tot
end


# -----------------------------------------------------------------------------
# Spectral sequences from double complexes
# -----------------------------------------------------------------------------

struct SSPageData{K}
    r::Int
    dims::Matrix{Int}
    spaces::Union{Nothing,Matrix{SubquotientData{K}}}
end

struct SSSplitData{K}
    t::Int
    B::Matrix{K}
    Binv::Matrix{K}
    ranges::Dict{Tuple{Int,Int},UnitRange{Int}}
end

mutable struct _LazyValue{T}
    value::Union{Nothing,T}
end

# Public views may reverse both degrees while retaining the native cochain data.
abstract type _AbstractSpectralSequence{K} <: _CoefficientObject{K} end

"""
    SpectralSequence{K}

Explicit spectral sequence attached to a filtered cochain complex or a bounded
bicomplex.

Public notation:
- cohomological total degree is written `t`,
- spectral bidegrees are written `(p,q)`,
- pages are written `E_r^{p,q}`.

Cheap exploration first:
- `page_dims(ss, r)` or `term_dims(ss, r)` for dimensions,
- `nonzero_terms(ss, r)` for support,
- `convergence_page(ss)` for dimension-level stabilization.

Heavier opt-in:
- `page_terms(ss, r)` for explicit term objects,
- `page_differentials(ss, r)` for explicit differentials,
- `filtration_basis(ss; filtration=p, degree=t)` or `image_basis(...)` for filtration data.

Implementation note:
the stored bicomplex axes are still indexed internally in matrix order, but the
public-facing accessors use spectral notation `(p,q)`.
"""
struct SpectralSequence{K} <: _AbstractSpectralSequence{K}
    DC::DoubleComplex{K}
    first::Symbol

    E1_dims::Matrix{Int}
    d1::Array{SparseMatrixCSC{K,Int},2}
    E2_dims::Matrix{Int}
    Einf_dims::Matrix{Int}
    Htot_dims::Vector{Int}

    Tot::CochainComplex{K}
    Htot::Vector{CohomologyData{K}}

    pmin::Int
    pmax::Int
    rmax_possible::Int

    fp_ranges::Matrix{UnitRange{Int}}
    filt_img::Matrix{Matrix{K}}
    Einf_spaces::_LazyValue{Array{SubquotientData{K},2}}

    page_cache::Dict{Int,SSPageData{K}}
    diff_cache::Dict{Int,Array{SparseMatrixCSC{K,Int},2}}
    split_cache::Dict{Int,SSSplitData{K}}
end

"""
    SpectralPage

User-facing wrapper for E_r dimension tables.
Supports:
  * matrix indexing P[i,j]
  * spectral bidegree indexing P[(p,q)]
"""
struct SpectralPage{K} <: AbstractMatrix{Int}
    ss::SpectralSequence{K}
    r::Union{Int,Symbol}
    dims::Matrix{Int}
end

Base.IndexStyle(::Type{<:SpectralPage}) = IndexCartesian()
Base.size(P::SpectralPage) = size(P.dims)
Base.getindex(P::SpectralPage, i::Int, j::Int) = P.dims[i,j]

# Tuples name bidegrees, including when either axis starts below zero.
function _ss_index(ss, ab)
    a, b = ab
    a in a_range(ss.DC) && b in b_range(ss.DC) || return nothing
    return CartesianIndex(a - ss.DC.amin + 1, b - ss.DC.bmin + 1)
end

function Base.getindex(P::SpectralPage, ab::Tuple{Int,Int})
    index = _ss_index(P.ss, ab)
    return index === nothing ? 0 : P.dims[index]
end

"""
    SpectralTermsPage

A page wrapper like `SpectralPage`, but storing the actual `SubquotientData`
models of the terms, not just dimensions.

Indexing conventions:
- `P[i,j]` uses matrix indices.
- `P[(a,b)]` uses bidegree indices.

This is intended as the "give me E2 as objects" entry point.
"""
struct SpectralTermsPage{K} <: AbstractMatrix{SubquotientData{K}}
    ss::SpectralSequence{K}
    r::Union{Int,Symbol}
    terms::Matrix{SubquotientData{K}}
end

Base.size(P::SpectralTermsPage) = size(P.terms)
Base.getindex(P::SpectralTermsPage, i::Int, j::Int) = P.terms[i, j]

function Base.getindex(P::SpectralTermsPage{K}, ab::Tuple{Int,Int}) where {K}
    index = _ss_index(P.ss, ab)
    return index === nothing ? _zero_subquotient(K, 0) : P.terms[index]
end

# -----------------------------------------------------------------------------
# Internal helpers
# -----------------------------------------------------------------------------

function _ss_check_first(first::Symbol)
    if !(first == :vertical || first == :horizontal)
        error("spectral_sequence: expected first=:vertical or first=:horizontal; horizontal-first spectral sequence requires a filtered bicomplex with the same bicomplex conventions")
    end
end

_ss_p(first::Symbol, a::Int, b::Int) = (first == :vertical ? a : b)

# On matrix indices the first total degree occurs at (1, 1).
_ss_indices(first, i, j) = (_ss_p(first, i, j), i + j - 1)
_ss_dr_step(first, r) = first === :vertical ? (r, 1-r) : (1-r, r)

@inline function _ss_blocks_dim(blocks_t::Vector{NTuple{4,Int}})
    isempty(blocks_t) && return 0
    blk = blocks_t[end]
    return blk[3] + blk[4] - 1
end

"""
    ss_key(first, a, b) -> (p, t)

Return the filtration/total-degree key for bidegree `(a,b)` under the
chosen filtration `first` (`:vertical` or `:horizontal`). The total degree
is `t = a + b`.
"""
ss_key(first::Symbol, a::Int, b::Int) = (_ss_p(first, a, b), a + b)

"""
    ss_key(ss, a, b) -> (p, t)

Convenience wrapper using `ss.first`.
"""
ss_key(ss::SpectralSequence, a::Int, b::Int) = ss_key(ss.first, a, b)

function _ss_Fp_range(first::Symbol,
                      blocks_t::Vector{NTuple{4,Int}},
                      dim_t::Int,
                      t::Int,
                      p::Int)
    if dim_t == 0
        return 1:0
    end

    if first == :vertical
        for blk in blocks_t
            a = blk[1]
            start = blk[3]
            if a >= p
                return start:dim_t
            end
        end
        return 1:0
    else
        athresh = t - p
        endpos = 0
        for blk in blocks_t
            a = blk[1]
            start = blk[3]
            dim = blk[4]
            if a <= athresh
                endpos = start + dim - 1
            else
                break
            end
        end
        if endpos == 0
            return 1:0
        end
        return 1:endpos
    end
end

include("chain_complexes/spectral_pages.jl")

function _total_complex_with_blocks(DC::DoubleComplex{K}; tmax::Int=DC.amax + DC.bmax) where {K}
    amin, amax = DC.amin, DC.amax
    bmin, bmax = DC.bmin, DC.bmax

    tmin = amin + bmin
    blocks = [_total_degree_blocks(DC, t) for t in tmin:tmax]
    na = amax - amin + 1
    start_tables = Vector{Vector{Int}}(undef, length(blocks))
    for tidx in eachindex(blocks)
        tab = zeros(Int, na)
        @inbounds for blk in blocks[tidx]
            tab[blk[1] - amin + 1] = blk[3]
        end
        start_tables[tidx] = tab
    end

    dims_tot = Int[_ss_blocks_dim(blocks_t) for blocks_t in blocks]
    d_tot = Vector{SparseMatrixCSC{K,Int}}(undef, max(0, length(dims_tot) - 1))

    for tidx in 1:length(d_tot)
        blocks_t = blocks[tidx]
        starts_tp1 = start_tables[tidx + 1]
        dom_dim = dims_tot[tidx]
        cod_dim = dims_tot[tidx + 1]

        I = Int[]
        J = Int[]
        V = K[]

        nnz_cap = 0
        @inbounds for blk in blocks_t
            a = blk[1]
            b = blk[2]
            aidx = a - amin + 1
            bidx = b - bmin + 1
            b < bmax && (nnz_cap += nnz(DC.dv[aidx, bidx]))
            a < amax && (nnz_cap += nnz(DC.dh[aidx, bidx]))
        end
        sizehint!(I, nnz_cap)
        sizehint!(J, nnz_cap)
        sizehint!(V, nnz_cap)

        @inbounds for blk in blocks_t
            a = blk[1]
            b = blk[2]
            dom0 = blk[3]
            aidx = a - amin + 1
            bidx = b - bmin + 1

            if b < bmax
                cod0 = starts_tp1[a - amin + 1]
                if cod0 != 0
                    B = DC.dv[aidx, bidx]
                    @inbounds for col in 1:size(B, 2)
                        j = dom0 + col - 1
                        for ptr in B.colptr[col]:(B.colptr[col + 1] - 1)
                            push!(I, cod0 + B.rowval[ptr] - 1)
                            push!(J, j)
                            push!(V, B.nzval[ptr])
                        end
                    end
                end
            end

            if a < amax
                cod0 = starts_tp1[a - amin + 2]
                if cod0 != 0
                    B = DC.dh[aidx, bidx]
                    @inbounds for col in 1:size(B, 2)
                        j = dom0 + col - 1
                        for ptr in B.colptr[col]:(B.colptr[col + 1] - 1)
                            push!(I, cod0 + B.rowval[ptr] - 1)
                            push!(J, j)
                            push!(V, B.nzval[ptr])
                        end
                    end
                end
            end
        end

        d_tot[tidx] = sparse(I, J, V, cod_dim, dom_dim)
    end

    return CochainComplex{K}(tmin, tmax, dims_tot, d_tot), blocks
end

function _ss_fp_ranges(Tot, blocks, first, pmin, pmax)
    return [_ss_Fp_range(first, blocks[it], Tot.dims[it], Tot.tmin + it - 1, p)
            for p in pmin:pmax, it in eachindex(blocks)]
end

include("chain_complexes/filtration_images.jl")

function _ss_limit(DC, Tot, ranges, first)
    Htot = cohomology_data(Tot)
    images = _ss_filtration_images(Tot, Htot, ranges)
    return Htot, images, _ss_limit_dims(DC, first, images)
end

function _spectral_sequence_full(DC::DoubleComplex{K}, Tot, ranges, first, pmin, pmax) where {K}
    Htot, images, Einf_dims = _ss_limit(DC, Tot, ranges, first)
    Htot_dims = [H.dimH for H in Htot]
    E1 = _ss_compute_page_data(DC, Tot, ranges, first, 1)
    d1 = _ss_compute_differential(Tot, first, E1)
    E2_dims = _ss_E2_dims_from_d1(first, E1.dims, d1)
    return SpectralSequence{K}(DC, first, E1.dims, d1, E2_dims, Einf_dims, Htot_dims,
                               Tot, Htot, pmin, pmax, pmax - pmin, ranges, images,
                               _LazyValue{Matrix{SubquotientData{K}}}(nothing),
                               Dict(1 => E1), Dict(1 => d1), Dict{Int,SSSplitData{K}}())
end

# Validate before constructing a sequence or touching any of its caches.
function _ss_page_selector(r::Int)
    r >= 1 || error("spectral sequence pages start at 1")
    return r
end

function _ss_page_selector(r::Symbol)
    r in (:inf, :infty) || error("expected an integer page, :inf or :infty")
    return :inf
end

function _ss_page_key(ss, r)
    key = _ss_page_selector(r)
    return (key === :inf || key >= ss.rmax_possible) ? :inf : key
end

_ss_native(ss::SpectralSequence) = ss
_ss_degree(::SpectralSequence, n) = n
_ss_bidegree(ss, ab) = map(n -> _ss_degree(ss, n), ab)

function _ss_dictionary(DC::DoubleComplex, entries::AbstractMatrix{T}, nonzero_only, is_empty, degree=identity) where {T}
    out = Dict{Tuple{Int,Int},T}()
    for (i, a) in enumerate(a_range(DC)), (j, b) in enumerate(b_range(DC))
        value = entries[i, j]
        nonzero_only && is_empty(value) && continue
        out[(degree(a), degree(b))] = value
    end
    return out
end

_ss_dictionary(ss::_AbstractSpectralSequence, entries, nonzero_only, is_empty) =
    _ss_dictionary(_ss_native(ss).DC, entries, nonzero_only, is_empty, n -> _ss_degree(ss, n))

_ss_zero_maps(::DoubleComplex{K}, dims) where {K} = map(n -> spzeros(K, 0, n), dims)
_ss_empty_map(d) = size(d) == (0, 0)
_ss_empty_term(term) = term.dimH == 0

# Validate the request before building resolutions. For a bounded filtration,
# the width suffices even for the limit, so never add an unbounded page index.
function _ss_request(build, first, page, output, degree=identity)
    _validate_chain_output("spectral_sequence", output, (:dims, :terms, :differentials, :full))
    _ss_check_first(first)
    key = _ss_page_selector(something(page, 2))
    DC = build()
    Tot, blocks = _total_complex_with_blocks(DC)
    pmin = _ss_p(first, DC.amin, DC.bmin)
    pmax = _ss_p(first, DC.amax, DC.bmax) + 1  # include the zero filtration step
    ranges = _ss_fp_ranges(Tot, blocks, first, pmin, pmax)
    output === :full && return _spectral_sequence_full(DC, Tot, ranges, first, pmin, pmax)

    width = pmax - pmin
    r = key === :inf ? width : min(key, width)
    if output === :dims
        dims = _ss_page_dims(DC, Tot, ranges, first, r)
        return _ss_dictionary(DC, dims, true, iszero, degree)
    elseif r == width
        # Limit terms carry coordinates in total cohomology. Limit maps
        # are zero and need only the dimensions of their sources.
        if output === :terms
            _, images, dims = _ss_limit(DC, Tot, ranges, first)
            terms = _ss_limit_spaces(first, dims, images)
            return _ss_dictionary(DC, terms, true, _ss_empty_term, degree)
        end
        dims = _ss_page_dims(DC, Tot, ranges, first, r)
        maps = _ss_zero_maps(DC, dims)
    else
        data = _ss_compute_page_data(DC, Tot, ranges, first, r)
        output === :terms && return _ss_dictionary(DC, data.spaces, true, _ss_empty_term, degree)
        maps = _ss_compute_differential(Tot, first, data)
    end
    return _ss_dictionary(DC, maps, true, _ss_empty_map, degree)
end

"""
    page_differentials(ss, r; nonzero_only=true)
    page_differentials(ss; page=1, nonzero_only=true)

Return the explicit `d_r` differentials on page `r`, keyed by source spectral
bidegree `(p,q)`.

By default only maps between two zero spaces are omitted. A zero matrix
with a nonzero source or target still records their dimensions. Use
`nonzero_only=false` to include every bidegree.
"""
function page_differentials(ss::_AbstractSpectralSequence, r::Union{Int,Symbol}; nonzero_only::Bool=true)
    # A zero map with a nonzero source or target carries dimension data.
    return _ss_dictionary(ss, differential(ss, r), nonzero_only, _ss_empty_map)
end

function page_differentials(ss::_AbstractSpectralSequence; page::Union{Int,Symbol}=1, nonzero_only::Bool=true)
    return page_differentials(ss, page; nonzero_only=nonzero_only)
end

"""
    spectral_sequence(DC; page=2, output=:dims, first=:vertical)

Compute just the requested page of a bounded double complex. Dimensions
use ranks of blocks of the total differential. Only explicit limit terms
and the full sequence require total cohomology.

If your input is naturally described by filtration index and total cohomological
degree, first build a bicomplex with `filtered_cochain_complex(...)`.

Use a positive integer for `page`, or `:inf` (also `:infty`) for the limit.

- `output=:dims` returns the dimensions of nonzero terms by bidegree.
- `output=:terms` returns the nonzero terms by bidegree.
- `output=:differentials` returns page differentials keyed by source spectral bidegree `(p,q)`.
- `output=:full` returns the full `SpectralSequence` object.

For the whole bidegree window including zeros, pass `output=:full` and
call `page_dims_dict(ss, r; nonzero_only=false)` or
`page_terms_dict(ss, r; nonzero_only=false)`.

For first-pass exploration, prefer the cheap dimension-only helpers
`page_dims`, `term_dims`, and `nonzero_terms`. Request `output=:terms` or
`output=:differentials` only when explicit term or map objects are needed.
"""
function spectral_sequence(DC::DoubleComplex{K};
                           page::Union{Int,Symbol}=2,
                           output::Symbol=:dims,
                           first::Symbol=:vertical) where {K}
    return _ss_request(() -> DC, first, page, output)
end

@inline _page_label(r::Int) = string(r)
@inline _page_label(r::Symbol) = (r == :inf || r == :infty) ? "\\infty" : string(r)

function _ss_checked_index(view, r, ab, fn)
    index = _ss_index(_ss_native(view), _ss_bidegree(view, ab))
    if index === nothing
        a, b = spectral_sequence_summary(view).bidegree_ranges
        error("$fn: requested term E_$(_page_label(r))^$ab is outside the supported bidegree window " *
              "a in [$(a[1]), $(a[2])], b in [$(b[1]), $(b[2])]")
    end
    return index
end

function page(ss::SpectralSequence, r::Union{Int,Symbol})
    key = _ss_page_key(ss, r)
    dims = if key === :inf
        ss.Einf_dims
    elseif key == 2
        ss.E2_dims
    else
        _ss_finite_page(ss, key; terms=false).dims
    end
    return SpectralPage(ss, key, dims)
end

"""
    page(ss; page=2)

Named-keyword access to a spectral-sequence page.

This is equivalent to `page(ss, page)`.
"""
function page(ss::_AbstractSpectralSequence; page::Union{Int,Symbol}=2)
    return ChainComplexes.page(ss, page)
end

function term(ss::_AbstractSpectralSequence, r::Union{Int,Symbol}, ab::Tuple{Int,Int})
    index = _ss_checked_index(ss, r, ab, "term")
    return page_terms(_ss_native(ss), r)[index]
end

"""
    term(ss; page=2, p, q)

Named-keyword access to a single spectral-sequence term.

This is equivalent to `term(ss, page, (p, q))`, but is easier to read in
mathematical notation.
"""
function term(ss::_AbstractSpectralSequence;
              page::Union{Int,Symbol}=2,
              p::Int,
              q::Int)
    return term(ss, page, (p, q))
end

function differential(view::_AbstractSpectralSequence, r::Union{Int,Symbol})
    ss = _ss_native(view)
    key = _ss_page_key(ss, r)
    key === :inf && return _ss_zero_maps(ss.DC, ss.Einf_dims)
    return get!(ss.diff_cache, key) do
        data = _ss_finite_page(ss, key; retain=false)
        _ss_compute_differential(ss.Tot, ss.first, data)
    end
end

function differential(ss::_AbstractSpectralSequence, r::Union{Int,Symbol}, ab::Tuple{Int,Int})
    index = _ss_checked_index(ss, r, ab, "differential")
    return differential(ss, r)[index]
end

"""
    differential(ss; page=1, p, q)

Named-keyword access to a single spectral-sequence differential component.

This is equivalent to `differential(ss, page, (p, q))`.
"""
function differential(ss::_AbstractSpectralSequence;
                      page::Union{Int,Symbol}=1,
                      p::Int,
                      q::Int)
    return differential(ss, page, (p, q))
end

# -----------------------------------------------------------------------------
# Convenience helpers for mathematician-friendly access
# -----------------------------------------------------------------------------

"""
    E_r(ss, r) -> SpectralPage

Alias for `page(ss, r)`. This matches the common notation `E_r`.
"""
E_r(ss::_AbstractSpectralSequence, r::Union{Int,Symbol}) = page(ss, r)

"""
    E_r(ss; page=2)

Named-keyword alias for `page(ss; page=page)`.
"""
E_r(ss::_AbstractSpectralSequence; page::Union{Int,Symbol}=2) = ChainComplexes.E_r(ss, page)

"""
    page_terms(ss, r) -> Array{SubquotientData{K},2}

Return explicit `SubquotientData` models for all spectral bidegrees `(p,q)` on
page `r`.

- For `r::Int < ss.rmax_possible`, this returns the cached/constructed page data.
- For `r >= ss.rmax_possible` and for `r == :inf/:infty`, this returns the `E_infty`
  terms (the graded pieces of the induced filtration on total cohomology).

This is useful when you want to iterate over all `(p,q)` and not just access
dimensions via `page_dims(ss, r)` or `term_dims(ss, r)`.

This is a heavier operation than `page_dims` because it materializes explicit
quotient objects.
"""
function page_terms(ss::SpectralSequence, r::Union{Int,Symbol})
    return E_r_terms(ss, r).terms
end

"""
    page_terms(ss; page=2)

Named-keyword access to the explicit term models on page `page`.
"""
function page_terms(ss::_AbstractSpectralSequence; page::Union{Int,Symbol}=2)
    return ChainComplexes.page_terms(ss, page)
end

function _ss_neighbor(view, r, ab, shift)
    ss = _ss_native(view)
    _ss_page_key(ss, r) === :inf && return nothing
    other = shift.(_ss_bidegree(view, ab), _ss_dr_step(ss.first, r))
    return _ss_index(ss, other) === nothing ? nothing : _ss_bidegree(view, other)
end

"""
    dr_target(ss, r, (a,b)) -> Union{Tuple{Int,Int},Nothing}

Return the bidegree target of the r-th differential `d_r` starting at `(a,b)`.

Conventions:
- If `ss.first == :vertical`, then `d_r : E_r^{a,b} -> E_r^{a+r, b-r+1}`.
- If `ss.first == :horizontal`, then `d_r : E_r^{a,b} -> E_r^{a-r+1, b+r}`.

Returns `nothing` if the target lies outside the bidegree window of `ss.DC`.
"""
dr_target(ss::_AbstractSpectralSequence, r::Int, ab::Tuple{Int,Int}) = _ss_neighbor(ss, r, ab, +)

dr_target(ss::_AbstractSpectralSequence, r::Int, a::Int, b::Int) = dr_target(ss, r, (a, b))

dr_target(ss::_AbstractSpectralSequence; page::Int, p::Int, q::Int) = dr_target(ss, page, (p, q))

"""
    dr_source(ss, r, (a,b)) -> Union{Tuple{Int,Int},Nothing}

Return the bidegree source of the r-th differential `d_r` that lands in `(a,b)`.

This is the inverse of `dr_target` on bidegrees:
- If `ss.first == :vertical`, then sources are at `(a-r, b+r-1)`.
- If `ss.first == :horizontal`, then sources are at `(a+r-1, b-r)`.

Returns `nothing` if the source lies outside the bidegree window of `ss.DC`.
"""
dr_source(ss::_AbstractSpectralSequence, r::Int, ab::Tuple{Int,Int}) = _ss_neighbor(ss, r, ab, -)

dr_source(ss::_AbstractSpectralSequence, r::Int, a::Int, b::Int) = dr_source(ss, r, (a, b))

dr_source(ss::_AbstractSpectralSequence; page::Int, p::Int, q::Int) = dr_source(ss, page, (p, q))

# Allow `ss[r]` and `ss[r,(a,b)]` for quick interactive exploration.
Base.getindex(ss::_AbstractSpectralSequence, r::Union{Int,Symbol}) = page(ss, r)
Base.getindex(ss::_AbstractSpectralSequence, r::Union{Int,Symbol}, ab::Tuple{Int,Int}) = page(ss, r)[ab]

# -----------------------------------------------------------------------------
# Multiplicative structures (optional)
# -----------------------------------------------------------------------------

"""
    product_matrix(ss, r, (a,b), (c,d), mul) -> Matrix{K}

Given a multiplication `mul` on the total complex `Tot`, compute the induced bilinear
product on the E_r page as a matrix.

The induced product is

    E_r^{a,b} (x) E_r^{c,d}  ->  E_r^{a+c, b+d}.

Inputs:
- `r` must be an integer page number.
- `mul` must be a function with signature

      mul(t1::Int, x::Vector{K}, t2::Int, y::Vector{K}) -> Vector{K}

  where `x` is a cochain in Tot^{t1} (in the cochain basis used internally by `ss.Tot`)
  and `y` is a cochain in Tot^{t2}. The output must be a cochain in Tot^{t1+t2}.

The output is a matrix of size (dim_target x (dim1*dim2)), representing the bilinear map
on the chosen bases. Column ordering is lexicographic with the first input varying
fastest: columns correspond to pairs (i,j) with i in 1:dim1 and j in 1:dim2.

Important:
- This function does not (and cannot) verify that `mul` is compatible with the
  filtration or differential. If it is not, an error may be thrown when projecting
  the product back to E_r^{a+c,b+d}.
"""
function product_matrix(
    ss::SpectralSequence{K},
    r::Int,
    ab1::Tuple{Int,Int},
    ab2::Tuple{Int,Int},
    mul::Function
) where {K}
    a1, b1 = ab1
    a2, b2 = ab2
    tgt = (a1 + a2, b1 + b2)

    SQ1 = term(ss, r, ab1)
    SQ2 = term(ss, r, ab2)
    SQt = term(ss, r, tgt)

    m = SQ1.dimH
    n = SQ2.dimH
    k = SQt.dimH

    M = zeros(K, k, m * n)
    if m == 0 || n == 0 || k == 0
        return M
    end

    t1 = a1 + b1
    t2 = a2 + b2
    expected_len = SQt.ambient_dim

    R1, R2 = basis(SQ1), basis(SQ2)
    col = 1
    for j in 1:n
        y = R2[:, j]
        for i in 1:m
            x = R1[:, i]
            z = mul(t1, x, t2, y)
            zv = Vector{K}(z)
            if length(zv) != expected_len
                error("product_matrix: mul returned length " * string(length(zv)) *
                      " but expected " * string(expected_len))
            end
            coords = subquotient_coordinates(SQt, zv)
            M[:, col] = coords
            col += 1
        end
    end
    return M
end

"""
    product_coords(ss, r, (a,b), x, (c,d), y, mul) -> Matrix{K}

Multiply two elements on the E_r page, given in coordinates on the chosen bases.

Inputs:
- `x` is a column vector of length dim(E_r^{a,b})
- `y` is a column vector of length dim(E_r^{c,d})

The output is a column vector (as a 1-column Matrix{K}) of length dim(E_r^{a+c,b+d}).
"""
function product_coords(
    ss::SpectralSequence{K},
    r::Int,
    ab1::Tuple{Int,Int},
    xcoords::Vector{K},
    ab2::Tuple{Int,Int},
    ycoords::Vector{K},
    mul::Function
) where {K}
    a1, b1 = ab1
    a2, b2 = ab2
    tgt = (a1 + a2, b1 + b2)

    SQ1 = term(ss, r, ab1)
    SQ2 = term(ss, r, ab2)
    SQt = term(ss, r, tgt)

    if length(xcoords) != SQ1.dimH
        error("product_coords: xcoords has wrong length")
    end
    if length(ycoords) != SQ2.dimH
        error("product_coords: ycoords has wrong length")
    end
    if SQt.dimH == 0
        return zeros(K, 0, 1)
    end

    xrep = subquotient_representative(SQ1, xcoords)
    yrep = subquotient_representative(SQ2, ycoords)

    t1 = a1 + b1
    t2 = a2 + b2
    z = mul(t1, xrep, t2, yrep)
    zv = Vector{K}(z)
    if length(zv) != SQt.ambient_dim
        error("product_coords: mul returned wrong length")
    end
    return subquotient_coordinates(SQt, zv)
end


# -----------------------------------------------------------------------------
# Filtration and edge maps
# -----------------------------------------------------------------------------

"""
    filtration_dims(ss, t) -> Dict{Int,Int}
    filtration_dims(ss, p, t) -> Int
    filtration_dims(ss; degree=t) -> Dict{Int,Int}
    filtration_dims(ss; filtration=p, degree=t) -> Int

Return dimensions of the induced filtration on total cohomology.

Public notation:
- `t` is the cohomology degree,
- `p` is the filtration index,
- `F^p H^t` denotes the `p`th filtration step on `H^t`.

Use the keyword forms in public-facing code when clarity matters:
- `filtration_dims(ss; degree=t)` returns the whole dictionary `p => dim F^p H^t`,
- `filtration_dims(ss; filtration=p, degree=t)` returns the single dimension
  `dim F^p H^t`.
"""
function filtration_dims(ss::SpectralSequence, t::Int)
    ss.Tot.tmin <= t <= ss.Tot.tmax || return Dict{Int,Int}()
    return Dict(p => filtration_dims(ss, p, t) for p in ss.pmin:ss.pmax)
end

function filtration_dims(ss::SpectralSequence, p::Int, t::Int)
    ss.Tot.tmin <= t <= ss.Tot.tmax || return 0
    return size(filtration_basis(ss, p, t), 2)
end

function filtration_dims(ss::SpectralSequence{K}; filtration::Union{Nothing,Int}=nothing, degree::Int) where {K}
    return filtration === nothing ? filtration_dims(ss, degree) : filtration_dims(ss, filtration, degree)
end

"""
    filtration_basis(ss, p, t) -> Matrix
    filtration_basis(ss; filtration=p, degree=t) -> Matrix

Return a basis for the filtration step `F^p H^t` inside the chosen coordinate
space for `H^t`. The returned basis can be shared by successive steps.
Treat it as read-only.

Public notation:
- `t` is the cohomology degree,
- `p` is the filtration index.

Prefer the keyword form in public-facing code:
`filtration_basis(ss; filtration=p, degree=t)`.
"""
function filtration_basis(ss::SpectralSequence{K}, p::Int, t::Int) where {K}
    if t < ss.Tot.tmin || t > ss.Tot.tmax
        return zeros(K, 0, 0)
    end
    ip = clamp(p, ss.pmin, ss.pmax) - ss.pmin + 1
    return ss.filt_img[ip, t - ss.Tot.tmin + 1]
end

function filtration_basis(ss::SpectralSequence{K}; filtration::Int, degree::Int) where {K}
    return filtration_basis(ss, filtration, degree)
end

"""
    image_basis(ss, p, q)
    image_basis(ss; filtration=p, degree=t)
    image_basis(ss; p, q)

Return a basis for the filtration image corresponding to the `E_inf^{p,q}` piece,
or explicitly for the filtration step `F^p H^t`.
"""
function image_basis(ss::SpectralSequence{K}, p::Int, q::Int) where {K}
    filtration = _ss_p(ss.first, p, q)
    return filtration_basis(ss, filtration, p + q)
end

function image_basis(ss::SpectralSequence{K};
                     filtration::Union{Nothing,Int}=nothing,
                     degree::Union{Nothing,Int}=nothing,
                     p::Union{Nothing,Int}=nothing,
                     q::Union{Nothing,Int}=nothing) where {K}
    if filtration !== nothing || degree !== nothing
        filtration === nothing && error("image_basis: expected both filtration and degree")
        degree === nothing && error("image_basis: expected both filtration and degree")
        (p === nothing && q === nothing) || error("image_basis: use either (filtration, degree) or (p, q), not both")
        return filtration_basis(ss, filtration, degree)
    end
    p === nothing && error("image_basis: expected both p and q")
    q === nothing && error("image_basis: expected both p and q")
    return image_basis(ss, p, q)
end

# -----------------------------------------------------------------------------
# E_infty edge maps and explicit splittings (vector-space case)
# -----------------------------------------------------------------------------

"""
    filtration_subquotient(ss, p, t) -> SubquotientData{K}
    filtration_subquotient(ss; filtration=p, degree=t) -> SubquotientData{K}

Return the graded piece `gr^p H^t = F^p H^t / F^{p+1} H^t` as an explicit subquotient.

This is, by definition, the `E_infty` term on total degree `t` at filtration index `p`.
We return a `SubquotientData` whose ambient space is the chosen coordinate space
for `H^t(Tot)` (so `ambient_dim == dim H^t`).

Notes:
- When `t` is out of range, an empty (0-dim) object is returned.
- When the corresponding bidegree lies outside the double complex window, the
  graded piece is zero and we return a 0-dimensional quotient in ambient_dim = dim H^t.

Prefer the keyword form in public-facing code:
`filtration_subquotient(ss; filtration=p, degree=t)`.
"""
function filtration_subquotient(ss::SpectralSequence{K}, p::Int, t::Int) where {K}
    if t < ss.Tot.tmin || t > ss.Tot.tmax
        return _zero_subquotient(K, 0)
    end
    tidx = t - ss.Tot.tmin + 1
    dimH = ss.Htot_dims[tidx]
    if dimH == 0
        return _zero_subquotient(K, 0)
    end

    a, b = if ss.first == :vertical
        (p, t - p)
    else
        (t - p, p)
    end

    if a < ss.DC.amin || a > ss.DC.amax || b < ss.DC.bmin || b > ss.DC.bmax
        return _zero_subquotient(K, dimH)
    end

    return term(ss, :inf, (a, b))
end

function filtration_subquotient(ss::SpectralSequence{K}; filtration::Int, degree::Int) where {K}
    return filtration_subquotient(ss, filtration, degree)
end

# Build (and cache) an explicit splitting of H^t into a direct sum of its E_infty pieces.
function _ss_split_tot_cohomology!(ss::SpectralSequence{K}, t::Int) where {K}
    if haskey(ss.split_cache, t)
        return ss.split_cache[t]
    end

    if t < ss.Tot.tmin || t > ss.Tot.tmax
        sd = SSSplitData{K}(t, zeros(K, 0, 0), zeros(K, 0, 0),
                             Dict{Tuple{Int,Int},UnitRange{Int}}())
        ss.split_cache[t] = sd
        return sd
    end

    tidx = t - ss.Tot.tmin + 1
    dimH = ss.Htot_dims[tidx]
    if dimH == 0
        sd = SSSplitData{K}(t, zeros(K, 0, 0), zeros(K, 0, 0),
                             Dict{Tuple{Int,Int},UnitRange{Int}}())
        ss.split_cache[t] = sd
        return sd
    end

    # Collect the E_infty pieces along the diagonal a+b=t, together with their filtration index p.
    pieces = Vector{Tuple{Int,Tuple{Int,Int},Matrix{K}}}()
    for a in ss.DC.amin:ss.DC.amax
        b = t - a
        if b < ss.DC.bmin || b > ss.DC.bmax
            continue
        end
        p = _ss_p(ss.first, a, b)
        SQ = term(ss, :inf, (a, b))
        push!(pieces, (p, (a, b), SQ.Hrep))
    end
    sort!(pieces, by=x->x[1])

    # Concatenate the chosen bases of the graded pieces to form a basis B of H^t.
    blocks = Matrix{K}[]
    ranges = Dict{Tuple{Int,Int},UnitRange{Int}}()
    col = 0
    for (_, ab, Hrep) in pieces
        d = size(Hrep, 2)
        if d == 0
            continue
        end
        push!(blocks, Hrep)
        ranges[ab] = (col + 1):(col + d)
        col += d
    end

    if col != dimH
        error("_ss_split_tot_cohomology!: graded pieces do not sum to dim H^$(t)")
    end

    B = hcat(blocks...)
    # Invert B exactly via a full-column solve against the identity.
    Binv = FieldLinAlg.solve_fullcolumn(B, _eye_mat(K, dimH))

    sd = SSSplitData{K}(t, B, Binv, ranges)
    ss.split_cache[t] = sd
    return sd
end

"""
    split_total_cohomology(ss, t) -> NamedTuple
    split_total_cohomology(ss; degree=t) -> NamedTuple

Return a noncanonical splitting of `H^t(Tot)` into the direct sum of its `E_infty`
pieces along the diagonal `a+b=t`.

The return value is a NamedTuple `(B, Binv, ranges)`:

- `B`    : dimH x dimH, columns form a basis of `H^t` adapted to the filtration.
           It is obtained by concatenating the chosen bases of each `E_infty^{a,b}`.
- `Binv` : inverse of `B`.
- `ranges[(a,b)]` : the coordinate range in the `B`-basis corresponding to the
                    summand `E_infty^{a,b}`.

Because we work over a field, the filtration always splits as vector spaces.
This function chooses one explicit splitting by linear algebra and caches it.

This is useful for "edge projections" and for writing elements of `H^t` as sums
of `E_infty` components.
"""
function split_total_cohomology(ss::SpectralSequence{K}, t::Int) where {K}
    sd = _ss_split_tot_cohomology!(ss, t)
    return (B=sd.B, Binv=sd.Binv, ranges=sd.ranges)
end

split_total_cohomology(ss::SpectralSequence{K}; degree::Int) where {K} =
    split_total_cohomology(ss, degree)

# ---------------------------------------------------------------------------
# Spectral sequence workflow helpers (term-level pages, filtrations, extensions)
# ---------------------------------------------------------------------------

"""
    E_r_terms(ss, r) -> SpectralTermsPage

Return the `E_r` page as explicit `SubquotientData` objects (not just dimensions).

This is a thin wrapper around `page_terms(ss, r)` with bidegree indexing via
`P[(a,b)]`.

See also: `E_r`, `page_terms`, `term`.
"""
function E_r_terms(ss::SpectralSequence{K}, r::Union{Int,Symbol}) where {K}
    key = _ss_page_key(ss, r)
    terms = key === :inf ? _ss_einf_spaces!(ss) : _ss_finite_page(ss, key).spaces
    return SpectralTermsPage(ss, key, terms)
end

"""
    E_r_terms(ss; page=2)

Named-keyword access to explicit page terms.
"""
E_r_terms(ss::_AbstractSpectralSequence; page::Union{Int,Symbol}=2) = ChainComplexes.E_r_terms(ss, page)

"""
    E2_terms(ss) -> SpectralTermsPage

Convenience wrapper for the E2 page as subquotient objects.
"""
E2_terms(ss::_AbstractSpectralSequence) = E_r_terms(ss, 2)

"""
    page_terms_dict(ss, r; nonzero_only=true)
        -> Dict{Tuple{Int,Int},SubquotientData{K}}

Return a dictionary keyed by spectral bidegree `(p,q)` whose values are the
term models on the `E_r` page.

By default, omit terms of dimension zero. Pass `nonzero_only=false` for
the entire bidegree window, or use `page_dims_dict` for dimensions alone.
"""
function page_terms_dict(ss::_AbstractSpectralSequence, r::Union{Int,Symbol}; nonzero_only::Bool=true)
    return _ss_dictionary(ss, page_terms(ss, r), nonzero_only, _ss_empty_term)
end

"""
    page_terms_dict(ss; page=2, nonzero_only=true)

Named-keyword dictionary view of explicit page terms.
"""
function page_terms_dict(ss::_AbstractSpectralSequence;
                         page::Union{Int,Symbol}=2,
                         nonzero_only::Bool=true)
    return ChainComplexes.page_terms_dict(ss, page; nonzero_only=nonzero_only)
end

"""
    page_dims_dict(ss, r; nonzero_only=true) -> Dict{Tuple{Int,Int},Int}

Return a dictionary keyed by spectral bidegree `(p,q)` whose values are the
dimensions on the `E_r` page.

This is the cheap dimension-only companion to `page_terms_dict`.
"""
function page_dims_dict(ss::_AbstractSpectralSequence, r::Union{Int,Symbol}; nonzero_only::Bool=true)
    return _ss_dictionary(ss, page_dims(ss, r), nonzero_only, iszero)
end

"""
    page_dims_dict(ss; page=2, nonzero_only=true)

Named-keyword dictionary view of page dimensions.
"""
function page_dims_dict(ss::_AbstractSpectralSequence;
                        page::Union{Int,Symbol}=2,
                        nonzero_only::Bool=true)
    return ChainComplexes.page_dims_dict(ss, page; nonzero_only=nonzero_only)
end

"""
    page_dict(ss, r; nonzero_only=true) -> Dict{Tuple{Int,Int},Int}

Alias for `page_dims_dict`; returns E_r dimensions keyed by bidegree `(a,b)`.
"""
page_dict(ss::_AbstractSpectralSequence, r::Union{Int,Symbol}; nonzero_only::Bool=true) =
    page_dims_dict(ss, r; nonzero_only=nonzero_only)

"""
    page_dict(ss; page=2, nonzero_only=true)

Named-keyword alias for `page_dims_dict(ss; page=page, ...)`.
"""
page_dict(ss::_AbstractSpectralSequence; page::Union{Int,Symbol}=2, nonzero_only::Bool=true) =
    ChainComplexes.page_dict(ss, page; nonzero_only=nonzero_only)

"""
    page_dims(ss, r)
    page_dims(ss; page=2)

Return the raw dimension matrix of page `E_r`. As for `page_terms`, matrix
indices follow the underlying cochain order. For homological bidegrees on
a Tor sequence, use `page_dims_dict` or `page(ss, r)[a,b]`.
"""
page_dims(ss::_AbstractSpectralSequence, r::Union{Int,Symbol}) = page(_ss_native(ss), r).dims
page_dims(ss::_AbstractSpectralSequence; page::Union{Int,Symbol}=2) = page_dims(ss, page)

"""
    term_dims(ss, r; nonzero_only=true)
    term_dims(ss; page=2, nonzero_only=true)

Return page dimensions keyed by bidegree.
"""
term_dims(ss::_AbstractSpectralSequence, r::Union{Int,Symbol}; nonzero_only::Bool=true) =
    page_dims_dict(ss, r; nonzero_only=nonzero_only)
term_dims(ss::_AbstractSpectralSequence; page::Union{Int,Symbol}=2, nonzero_only::Bool=true) =
    term_dims(ss, page; nonzero_only=nonzero_only)

"""
    nonzero_terms(ss, r)
    nonzero_terms(ss; page=2)

Return the nonzero bidegrees on page `E_r`, sorted lexicographically.
"""
function nonzero_terms(ss::_AbstractSpectralSequence, r::Union{Int,Symbol})
    ks = collect(keys(page_dims_dict(ss, r; nonzero_only=true)))
    sort!(ks)
    return ks
end
nonzero_terms(ss::_AbstractSpectralSequence; page::Union{Int,Symbol}=2) = nonzero_terms(ss, page)

"""
    convergence_page(ss) -> Int

Return the first page on which the dimension tables stabilize.
This explicit computation may populate intermediate page terms. For inspection
without additional computation, use `describe(ss).convergence_page`, which is
`nothing` until the stored dimension tables certify the first stable page.
"""
convergence_page(ss::_AbstractSpectralSequence) = collapse_page(ss)

# Earlier pages must all be known before identifying the *first* stable page.
# Equality at a later cached page alone does not certify earliest convergence.
function _cached_convergence_page(ss::SpectralSequence)
    for r in 1:ss.rmax_possible
        r >= ss.rmax_possible && return r
        dims = if r == 1
            ss.E1_dims
        elseif r == 2
            ss.E2_dims
        else
            data = get(ss.page_cache, r, nothing)
            data === nothing && return nothing
            data.dims
        end
        dims == ss.Einf_dims && return r
    end
    return ss.rmax_possible
end

function _ss_summary(view::_AbstractSpectralSequence)
    ss = _ss_native(view)
    orient(lo, hi) = minmax(_ss_degree(view, lo), _ss_degree(view, hi))
    return (field=ss.DC.field, first=ss.first,
            bidegree_ranges=(a=orient(ss.DC.amin, ss.DC.amax), b=orient(ss.DC.bmin, ss.DC.bmax)),
            total_degree_range=orient(ss.Tot.tmin, ss.Tot.tmax),
            convergence_page=_cached_convergence_page(ss),
            convergence_bound=ss.rmax_possible,
            cached_pages=sort!(collect(keys(ss.page_cache))),
            cached_differentials=sort!(collect(keys(ss.diff_cache))))
end

describe(ss::SpectralSequence) = (;
    kind=:spectral_sequence, _ss_summary(ss)...,
    p_range=(ss.pmin, ss.pmax), total_cohomology_dims=copy(ss.Htot_dims),
)

"""
    spectral_sequence_summary(ss) -> NamedTuple

Owner-local summary alias for the cheap inspection surface of a spectral
sequence.
This reads stored data only. `convergence_page` is the first stable page when
already certified by stored dimension tables, and `nothing` otherwise;
`convergence_bound` always reports the bound from the finite filtration width.

Consider a single copy of the rationals in bidegree (0,0). Both
differentials have zero target. The first page is already stable.

```julia
using TamerOp, SparseArrays
import TamerOp.Advanced as A

z = fill(spzeros(QQ, 0, 1), 1, 1)
DC = A.DoubleComplex(0, 0, 0, 0, [1;;], z, z)
ss_dims = A.spectral_sequence(DC; output=:dims)
ss = A.spectral_sequence(DC; output=:full)
@assert A.page_dims(ss, 2) == [1;;]
@assert A.term_dims(ss; page=2) == ss_dims == Dict((0, 0) => 1)
@assert A.convergence_page(ss) == 1
A.spectral_sequence_summary(ss)
```
"""
@inline spectral_sequence_summary(ss::SpectralSequence) = describe(ss)

"""
    diagonal_criterion(ss; r=:inf) -> Bool
    diagonal_criterion(ss, t; r=:inf) -> Bool
    diagonal_criterion(ss; degree=t, page=:inf) -> Bool

Dimension-only diagonal check for convergence.

For a fixed total degree `t`, the criterion is:
    sum_{a+b=t} dim(E_r^{a,b}) == dim(H^t(Tot))

If `t` is omitted, checks all total degrees in the range of the total complex.

This is necessary but not sufficient for convergence; it is a very useful
workflow/diagnostic check (and a good regression test).
"""
function diagonal_criterion(view::_AbstractSpectralSequence, degree::Int; r::Union{Int,Symbol}=:inf)
    ss = _ss_native(view)
    t = _ss_degree(view, degree)
    if t < ss.Tot.tmin || t > ss.Tot.tmax
        return true
    end
    pg = page(ss, r)
    s = 0
    for a in ss.DC.amin:ss.DC.amax
        b = t - a
        if b < ss.DC.bmin || b > ss.DC.bmax
            continue
        end
        s += pg[(a,b)]
    end
    hdim = ss.Htot_dims[t - ss.Tot.tmin + 1]
    return s == hdim
end

function diagonal_criterion(ss::_AbstractSpectralSequence;
                            degree::Union{Nothing,Int}=nothing,
                            page::Union{Nothing,Int,Symbol}=nothing,
                            r::Union{Nothing,Int,Symbol}=nothing)
    page !== nothing && r !== nothing &&
        error("diagonal_criterion: use either page=... or r=..., not both")
    target = page === nothing ? (r === nothing ? :inf : r) : page
    if degree === nothing
        native = _ss_native(ss)
        for t in native.Tot.tmin:native.Tot.tmax
            if !diagonal_criterion(native, t; r=target)
                return false
            end
        end
        return true
    end
    return diagonal_criterion(ss, degree; r=target)
end

"""
    FiltrationData

A packaged view of the induced filtration on `H^t(Tot)` coming from `E_infty`.

Fields:
- `t`    : total cohomology degree
- `pmin` : minimal filtration index in the spectral sequence
- `pmax` : maximal filtration index (one past the last "graded piece" index)
- `dims[p]`  : dim(F^p H^t)
- `bases[p]` : a basis matrix for F^p H^t embedded in H^t (columns in H^t)
- `graded[p]`: subquotient model for gr^p H^t = F^p/F^{p+1} as `SubquotientData`
"""
struct FiltrationData{K} <: _CoefficientObject{K}
    t::Int
    pmin::Int
    pmax::Int
    dims::Dict{Int,Int}
    bases::Dict{Int,Matrix{K}}
    graded::Dict{Int,SubquotientData{K}}
end

"""
    filtration_data(ss, t) -> FiltrationData
    filtration_data(ss; degree=t) -> FiltrationData

Build explicit filtration data for the total cohomology group H^t(Tot):
- dimensions of all filtration steps
- explicit bases (as columns) for each filtration step
- explicit subquotient models for the graded pieces (E_infty terms)
"""
function filtration_data(ss::SpectralSequence{K}, t::Int) where {K}
    dims = Dict{Int,Int}()
    bases = Dict{Int,Matrix{K}}()
    graded = Dict{Int,SubquotientData{K}}()

    # Filtration steps include extremes:
    for p in ss.pmin:ss.pmax
        dims[p] = filtration_dims(ss, p, t)
        bases[p] = filtration_basis(ss, p, t)
    end

    # Graded pieces exist for p in [pmin, pmax-1]:
    for p in ss.pmin:(ss.pmax - 1)
        graded[p] = filtration_subquotient(ss, p, t)
    end

    return FiltrationData(t, ss.pmin, ss.pmax, dims, bases, graded)
end

function filtration_data(ss::SpectralSequence{K}; degree::Union{Nothing,Int}=nothing) where {K}
    degree !== nothing && return filtration_data(ss, degree)
    out = Dict{Int,FiltrationData}()
    for t in ss.Tot.tmin:ss.Tot.tmax
        out[t] = filtration_data(ss, t)
    end
    return out
end

"""
    filtration_steps(fd::FiltrationData) -> UnitRange{Int}

Return the packaged filtration indices `p` for which `F^p H^t` data is stored.
"""
@inline filtration_steps(fd::FiltrationData) = fd.pmin:fd.pmax

"""
    filtration_dimensions(fd) -> Dict{Int,Int}

Return the stored dimensions of the filtration steps `F^p H^t`.
"""
@inline filtration_dimensions(fd::FiltrationData) = Dict(fd.dims)

"""
    filtration_dimension(fd, p) -> Int

Return `dim(F^p H^t)` for a packaged filtration object.

Indices outside the stored filtration range return `0`.
"""
@inline filtration_dimension(fd::FiltrationData, p::Int) = get(fd.dims, p, 0)

"""
    filtration_basis(fd, p) -> Matrix

Return the chosen basis matrix for the filtration step `F^p H^t`.
"""
function filtration_basis(fd::FiltrationData{K}, p::Int) where {K}
    haskey(fd.bases, p) || throw(DomainError(p, "p must lie in filtration_steps(fd) = $(fd.pmin):$(fd.pmax)."))
    return fd.bases[p]
end

"""
    graded_piece(fd, p) -> SubquotientData

Return the packaged graded piece `gr^p H^t = F^p / F^(p+1)`.
"""
function graded_piece(fd::FiltrationData{K}, p::Int) where {K}
    haskey(fd.graded, p) || throw(DomainError(p, "p must index a stored graded piece in $(collect(keys(fd.graded)))."))
    return fd.graded[p]
end

"""
    filtration_summary(fd) -> NamedTuple

Owner-local summary alias for `describe(fd)`.

This is the cheap-first inspection entrypoint for packaged filtration data:
start here before asking for explicit bases or graded-piece models.
"""
@inline filtration_summary(fd::FiltrationData) = describe(fd)

"""
    collapse_data(ss; r=collapse_page(ss)) -> NamedTuple
    collapse_data(ss; page=collapse_page(ss)) -> NamedTuple

Machine-friendly convergence summary.

Returns a named tuple with:
- `collapse_r`  : smallest r where page dimensions stabilize to E_infty dimensions
- `diagonal_ok` : diagonal criterion check on that page
- `filtrations` : explicit filtrations for all total degrees (as `FiltrationData`)
"""
function collapse_data(ss::SpectralSequence{K};
                       page::Union{Nothing,Int}=nothing,
                       r::Union{Nothing,Int}=nothing) where {K}
    page !== nothing && r !== nothing && error("collapse_data: use either page=... or r=..., not both")
    target = page === nothing ? (r === nothing ? collapse_page(ss) : r) : page
    return (
        collapse_r = target,
        diagonal_ok = diagonal_criterion(ss; page=target),
        filtrations = filtration_data(ss),
    )
end

"""
    ExtensionProblem

A packaged view of the "extension problem" on a fixed total degree t.

Over a field, extensions always split, but in many workflows one still wants:
- the graded pieces (E_infty terms on the diagonal a+b=t)
- an explicit splitting of H^t as a direct sum of those pieces

Fields:
- `t`      : total degree
- `pieces` : vector of named tuples (a, b, p, term)
- `B`      : splitting matrix (maps graded-basis coords -> H^t coords)
- `Binv`   : inverse of B
- `ranges` : column ranges in B corresponding to each diagonal piece
"""
struct ExtensionProblem{K} <: _CoefficientObject{K}
    t::Int
    pieces::Vector{NamedTuple{(:a,:b,:p,:term),Tuple{Int,Int,Int,SubquotientData{K}}}}
    B::Matrix{K}
    Binv::Matrix{K}
    ranges::Dict{Tuple{Int,Int},UnitRange{Int}}
end

"""
    extension_problem(ss, t) -> ExtensionProblem{K}
    extension_problem(ss; degree=t) -> ExtensionProblem{K}

Return the E_infty diagonal pieces with total degree t and an explicit splitting
of H^t(Tot) as a direct sum of those pieces.

This is the "helper to extract extension problems" for typical spectral sequence
workflows.

Implementation details:
- Diagonal pieces are taken from E_infty (r = :inf).
- Splitting is obtained from `split_total_cohomology(ss, t)` (cached internally).
"""
function extension_problem(ss::SpectralSequence{K}, t::Int) where {K}
    pieces = NamedTuple{(:a,:b,:p,:term),Tuple{Int,Int,Int,SubquotientData{K}}}[]
    for a in a_range(ss.DC)
        b = t - a
        b in b_range(ss.DC) || continue
        sq = term(ss, :inf, (a, b))
        sq.dimH == 0 && continue
        push!(pieces, (a=a, b=b, p=_ss_p(ss.first, a, b), term=sq))
    end
    spl = split_total_cohomology(ss, t)
    return ExtensionProblem(t, pieces, spl.B, spl.Binv, spl.ranges)
end

function extension_problem(ss::SpectralSequence{K}; degree::Union{Nothing,Int}=nothing) where {K}
    degree !== nothing && return extension_problem(ss, degree)
    out = Dict{Int,ExtensionProblem{K}}()
    for t in ss.Tot.tmin:ss.Tot.tmax
        out[t] = extension_problem(ss, t)
    end
    return out
end

"""
    extension_pieces(ep) -> Vector

Return the ordered diagonal `E_infty` pieces participating in an extension
problem package.

Each entry records the bidegree `(a,b)`, the filtration index `p`, and the
explicit `SubquotientData` model of that graded piece.
"""
@inline extension_pieces(ep::ExtensionProblem) = copy(ep.pieces)

"""
    splitting_matrix(ep) -> Matrix

Return the explicit splitting matrix whose columns embed the diagonal graded
pieces into `H^t(Tot)`.

This is the heavy linear-algebra object in an `ExtensionProblem`. Start with
`extension_summary(ep)` or `extension_pieces(ep)` unless you actually need the
ambient-coordinate embedding.
"""
@inline splitting_matrix(ep::ExtensionProblem) = ep.B

"""
    piece_range(ep, (a,b)) -> Union{UnitRange{Int},Nothing}

Return the column range of the diagonal piece `(a,b)` inside the splitting
matrix, or `nothing` if that piece is absent.

This is useful when you want to locate one graded piece inside the columns of
[`splitting_matrix(ep)`](@ref) without manually reconstructing offsets.
"""
@inline piece_range(ep::ExtensionProblem, ab::Tuple{Int,Int}) = get(ep.ranges, ab, nothing)

"""
    extension_summary(ep) -> NamedTuple

Owner-local summary alias for `describe(ep)`.

Use this to inspect the diagonal-piece layout and splitting size of an
extension problem before requesting the full splitting matrix.
"""
@inline extension_summary(ep::ExtensionProblem) = describe(ep)


"""
    edge_inclusion(ss, (a,b)) -> Matrix{K}
    edge_inclusion(ss; p, q) -> Matrix{K}

Return the inclusion map

    E_infty^{a,b} -> H^{a+b}(Tot)

expressed in the chosen basis of `H^{a+b}(Tot)`.

The output is a matrix of size (dimH x dimEinf), whose columns are coordinate
vectors in `H^{a+b}(Tot)` representing a basis of the graded piece.
"""
edge_inclusion(ss::_AbstractSpectralSequence, ab::Tuple{Int,Int}) = term(ss, :inf, ab).Hrep

edge_inclusion(ss::_AbstractSpectralSequence; p::Int, q::Int) = edge_inclusion(ss, (p, q))

"""
    edge_projection(ss, (a,b)) -> Matrix{K}
    edge_projection(ss; p, q) -> Matrix{K}

Return a (noncanonical) projection

    H^{a+b}(Tot) -> E_infty^{a,b}

expressed in the chosen basis of `H^{a+b}(Tot)` and the basis of `E_infty^{a,b}`
used by `edge_inclusion`.

This projection is defined by the explicit splitting returned by
`split_total_cohomology(ss, a+b)`.
"""
function edge_projection(view::_AbstractSpectralSequence{K}, degree::Tuple{Int,Int}) where {K}
    ab = _ss_bidegree(view, degree)
    sd = _ss_split_tot_cohomology!(_ss_native(view), sum(ab))

    dimH = size(sd.Binv, 1)
    if dimH == 0
        return zeros(K, 0, 0)
    end

    if !haskey(sd.ranges, ab)
        return zeros(K, 0, dimH)
    end

    rng = sd.ranges[ab]
    return sd.Binv[rng, :]
end

edge_projection(ss::_AbstractSpectralSequence; p::Int, q::Int) = edge_projection(ss, (p, q))


function collapse_page(view::_AbstractSpectralSequence)
    ss = _ss_native(view)
    for r in 1:ss.rmax_possible
        if page(ss, r).dims == ss.Einf_dims
            return r
        end
    end
    return ss.rmax_possible
end

function convergence_report(view::_AbstractSpectralSequence; verbose::Bool=false)
    ss = _ss_native(view)
    info = spectral_sequence_summary(view)
    a, b = info.bidegree_ranges
    io = IOBuffer()
    println(io, "SpectralSequence report")
    println(io, "  first = ", ss.first)
    println(io, "  a in [", a[1], ", ", a[2], "]")
    println(io, "  b in [", b[1], ", ", b[2], "]")
    println(io, "  rmax_possible = ", ss.rmax_possible)
    println(io, "  collapse_page (dims) = ", collapse_page(ss))
    println(io, "  diagonal check: ", diagonal_criterion(ss) ? "OK" : "FAILED")

    if verbose
        homological = view !== ss
        pg = page(view, :inf)
        println(io, "  per-total-degree summary:")
        for n in UnitRange(info.total_degree_range...)
            t = _ss_degree(view, n)
            dimH = ss.Htot_dims[t - ss.Tot.tmin + 1]
            println(io, "    t = ", n, homological ? "  dim Tor_$n" : "  dim H^$n", " = ", dimH)
            dimH == 0 && continue
            pieces = String[]
            for i in UnitRange(a...)
                j = n - i
                b[1] <= j <= b[2] || continue
                d = pg[(i, j)]
                d > 0 && push!(pieces, "($i,$j):$d")
            end
            println(io, "      E_inf pieces: ", join(pieces, ", "))
            label = homological ? "F_" : "F^"
            fd = filtration_dims(ss, t)
            parts = [string(label, p, "=", fd[_ss_degree(view, p)]) for p in UnitRange(info.p_range...)]
            println(io, "      filtration dims: ", join(parts, ", "))
        end
    end
    return String(take!(io))
end

describe(C::CochainComplex{K,A}) where {K,A} = (
    kind = :cochain_complex,
    field = C.field,
    degree_range = (C.tmin, C.tmax),
    dimensions = copy(C.dims),
    stored_differentials = length(C.d),
    has_annotations = C.annotations !== nothing,
)

describe(f::CochainMap{K}) where {K} = (
    kind = :cochain_map,
    field = f.C.field,
    degree_range = (f.tmin, f.tmax),
    source_degree_range = (f.C.tmin, f.C.tmax),
    target_degree_range = (f.D.tmin, f.D.tmax),
    stored_components = length(f.maps),
)

describe(tri::DistinguishedTriangle{K}) where {K} = (
    kind = :distinguished_triangle,
    field = tri.C.field,
    source_degree_range = (tri.C.tmin, tri.C.tmax),
    target_degree_range = (tri.D.tmin, tri.D.tmax),
    cone_degree_range = (tri.cone.tmin, tri.cone.tmax),
    shift_degree_range = (tri.Cshift.tmin, tri.Cshift.tmax),
)

describe(DC::DoubleComplex{K}) where {K} = (
    kind = :bicomplex,
    field = DC.field,
    a_range = (DC.amin, DC.amax),
    b_range = (DC.bmin, DC.bmax),
    total_degree_range = (DC.amin + DC.bmin, DC.amax + DC.bmax),
    shape = size(DC.dims),
    total_dimension = sum(DC.dims),
    nonzero_blocks = count(x -> x != 0, DC.dims),
)

describe(fd::FiltrationData{K}) where {K} = (
    kind = :filtration_data,
    field = _field_label(K),
    degree = fd.t,
    filtration_range = (fd.pmin, fd.pmax),
    step_dimensions = filtration_dimensions(fd),
    graded_steps = sort!(collect(keys(fd.graded))),
)

describe(ep::ExtensionProblem{K}) where {K} = (
    kind = :extension_problem,
    field = _field_label(K),
    degree = ep.t,
    npieces = length(ep.pieces),
    piece_bidegrees = [(piece.a, piece.b) for piece in ep.pieces],
    splitting_size = size(ep.B),
)

# -----------------------------------------------------------------------------
# Pretty-printing (ASCII)
# -----------------------------------------------------------------------------

@inline _field_label(::Type{K}) where {K} = string(K)

function Base.show(io::IO, C::CochainComplex{K,A}) where {K,A}
    print(io, "CochainComplex(field=", C.field, ", degrees=", C.tmin, ":", C.tmax, ")")
end

function Base.show(io::IO, ::MIME"text/plain", C::CochainComplex{K,A}) where {K,A}
    println(io, "CochainComplex")
    println(io, "  field = ", C.field)
    println(io, "  degree range = [", C.tmin, ", ", C.tmax, "]")
    println(io, "  dimensions = ", C.dims)
    println(io, "  stored differentials = ", length(C.d))
    println(io, "  annotations = ", C.annotations === nothing ? "none" : "present")
end

function Base.show(io::IO, f::CochainMap{K}) where {K}
    print(io, "CochainMap(field=", _field_label(K), ", degrees=", f.tmin, ":", f.tmax, ")")
end

function Base.show(io::IO, ::MIME"text/plain", f::CochainMap{K}) where {K}
    println(io, "CochainMap")
    println(io, "  field = ", _field_label(K))
    println(io, "  degree range = [", f.tmin, ", ", f.tmax, "]")
    println(io, "  source degrees = [", f.C.tmin, ", ", f.C.tmax, "]")
    println(io, "  target degrees = [", f.D.tmin, ", ", f.D.tmax, "]")
    println(io, "  stored components = ", length(f.maps))
end

function Base.show(io::IO, tri::DistinguishedTriangle{K}) where {K}
    print(io, "DistinguishedTriangle(field=", _field_label(K), ", source=", tri.C.tmin, ":", tri.C.tmax, ")")
end

function Base.show(io::IO, ::MIME"text/plain", tri::DistinguishedTriangle{K}) where {K}
    println(io, "DistinguishedTriangle")
    println(io, "  field = ", _field_label(K))
    println(io, "  source degrees = [", tri.C.tmin, ", ", tri.C.tmax, "]")
    println(io, "  target degrees = [", tri.D.tmin, ", ", tri.D.tmax, "]")
    println(io, "  cone degrees = [", tri.cone.tmin, ", ", tri.cone.tmax, "]")
    println(io, "  shift degrees = [", tri.Cshift.tmin, ", ", tri.Cshift.tmax, "]")
end

function Base.show(io::IO, DC::DoubleComplex{K}) where {K}
    print(io,
          "DoubleComplex(field=",
          DC.field,
          ", a=",
          DC.amin,
          ":",
          DC.amax,
          ", b=",
          DC.bmin,
          ":",
          DC.bmax,
          ")")
end

function Base.show(io::IO, ::MIME"text/plain", DC::DoubleComplex{K}) where {K}
    println(io, "DoubleComplex")
    println(io, "  field = ", DC.field)
    println(io, "  a range = [", DC.amin, ", ", DC.amax, "]")
    println(io, "  b range = [", DC.bmin, ", ", DC.bmax, "]")
    println(io, "  shape = ", size(DC.dims))
    println(io, "  total degree range = [", DC.amin + DC.bmin, ", ", DC.amax + DC.bmax, "]")
    println(io, "  total dimension = ", sum(DC.dims))
end

function Base.show(io::IO, summary::ChainComplexValidationSummary)
    r = summary.report
    print(io, "ChainComplexValidationSummary(kind=", r.kind,
          ", valid=", r.valid,
          ", issues=", length(r.issues), ")")
end

function Base.show(io::IO, ::MIME"text/plain", summary::ChainComplexValidationSummary)
    r = summary.report
    println(io, "ChainComplexValidationSummary")
    println(io, "  kind: ", r.kind)
    println(io, "  valid: ", r.valid)
    for key in propertynames(r)
        key in (:kind, :valid, :issues) && continue
        println(io, "  ", key, ": ", repr(getproperty(r, key)))
    end
    if isempty(r.issues)
        print(io, "  issues: []")
    else
        println(io, "  issues:")
        for issue in r.issues
            println(io, "    - ", issue)
        end
    end
end

function Base.show(io::IO, H::CohomologyData{K}) where {K}
    print(io, "CohomologyData(t=", H.t, ", dimH=", H.dimH, ")")
end

function Base.show(io::IO, ::MIME"text/plain", H::CohomologyData{K}) where {K}
    println(io, "CohomologyData")
    println(io, "  degree = ", H.t)
    println(io, "  field = ", H.field)
    println(io, "  ambient_dim = ", H.dimC)
    println(io, "  dimZ = ", H.dimZ)
    println(io, "  dimB = ", H.dimB)
    println(io, "  dimH = ", H.dimH)
end

function Base.show(io::IO, H::HomologyData{K}) where {K}
    print(io, "HomologyData(s=", H.s, ", dimH=", H.dimH, ")")
end

function Base.show(io::IO, ::MIME"text/plain", H::HomologyData{K}) where {K}
    println(io, "HomologyData")
    println(io, "  degree = ", H.s)
    println(io, "  field = ", H.field)
    println(io, "  ambient_dim = ", H.dimC)
    println(io, "  dimZ = ", H.dimZ)
    println(io, "  dimB = ", H.dimB)
    println(io, "  dimH = ", H.dimH)
end

function Base.show(io::IO, ss::SpectralSequence{K}) where {K}
    print(io,
          "SpectralSequence(first=",
          ss.first,
          ", field=",
          ss.DC.field,
          ", a=",
          ss.DC.amin,
          ":",
          ss.DC.amax,
          ", b=",
          ss.DC.bmin,
          ":",
          ss.DC.bmax,
          ")")
end

function Base.show(io::IO, ::MIME"text/plain", ss::SpectralSequence{K}) where {K}
    println(io, "SpectralSequence")
    println(io, "  field = ", ss.DC.field)
    println(io, "  first = ", ss.first)
    println(io, "  a in [", ss.DC.amin, ", ", ss.DC.amax, "]")
    println(io, "  b in [", ss.DC.bmin, ", ", ss.DC.bmax, "]")
    println(io, "  total degrees = [", ss.Tot.tmin, ", ", ss.Tot.tmax, "]")
    println(io, "  rmax_possible = ", ss.rmax_possible)
    known_page = _cached_convergence_page(ss)
    println(io, "  convergence_page (dims) = ", known_page === nothing ? "not computed" : known_page)
    println(io, "  total cohomology dims = ", ss.Htot_dims)
    println(io, "  cached pages = ", sort!(collect(keys(ss.page_cache))))
    println(io, "  cached differentials = ", sort!(collect(keys(ss.diff_cache))))
end

function Base.show(io::IO, P::SpectralPage{K}) where {K}
    rstr = (P.r == :inf ? "inf" : string(P.r))
    print(io, "SpectralPage(E_", rstr, " dimensions)")
end

function Base.show(io::IO, ::MIME"text/plain", P::SpectralPage{K}) where {K}
    ss = P.ss
    rstr = (P.r == :inf ? "inf" : string(P.r))
    println(io, "E_", rstr, " page (dimensions)")
    println(io, "  first = ", ss.first)

    arange = ss.DC.amin:ss.DC.amax
    brange = ss.DC.bmin:ss.DC.bmax

    # Choose a uniform cell width large enough for all dims on the page.
    w = 1
    for x in P.dims
        w = max(w, length(string(x)))
    end
    w = max(w, 2)

    # Header
    print(io, rpad("a\\b", 6))
    for b in brange
        print(io, " ", lpad(string(b), w))
    end
    println(io)

    # Rows
    for (i, a) in enumerate(arange)
        print(io, lpad(string(a), 5))
        for (j, _) in enumerate(brange)
            print(io, " ", lpad(string(P.dims[i, j]), w))
        end
        println(io)
    end
end

function Base.show(io::IO, SQ::SubquotientData{K}) where {K}
    print(io, "SubquotientData(dimH=", SQ.dimH, ")")
end

function Base.show(io::IO, ::MIME"text/plain", SQ::SubquotientData{K}) where {K}
    println(io, "SubquotientData (explicit Z/B model)")
    println(io, "  field = ", SQ.field)
    println(io, "  ambient_dim = ", SQ.ambient_dim)
    println(io, "  dimZ = ", SQ.dimZ)
    println(io, "  dimB = ", SQ.dimB)
    println(io, "  dimH = ", SQ.dimH)
end

function Base.show(io::IO, les::LongExactSequence{K}) where {K}
    print(io, "LongExactSequence(field=", _field_label(K), ", degrees=", les.tmin, ":", les.tmax, ")")
end

function Base.show(io::IO, ::MIME"text/plain", les::LongExactSequence{K}) where {K}
    println(io, "LongExactSequence")
    println(io, "  field = ", _field_label(K))
    println(io, "  degree range = [", les.tmin, ", ", les.tmax, "]")
    println(io, "  dims C = ", [H.dimH for H in les.HC])
    println(io, "  dims D = ", [H.dimH for H in les.HD])
    println(io, "  dims cone = ", [H.dimH for H in les.Hcone])
end

function Base.show(io::IO, fd::FiltrationData{K}) where {K}
    print(io, "FiltrationData(t=", fd.t, ", steps=", fd.pmin, ":", fd.pmax, ")")
end

function Base.show(io::IO, ::MIME"text/plain", fd::FiltrationData{K}) where {K}
    println(io, "FiltrationData")
    println(io, "  field = ", _field_label(K))
    println(io, "  total degree = ", fd.t)
    println(io, "  filtration range = [", fd.pmin, ", ", fd.pmax, "]")
    println(io, "  step dimensions = ", filtration_dimensions(fd))
    println(io, "  graded steps = ", sort!(collect(keys(fd.graded))))
end

function Base.show(io::IO, ep::ExtensionProblem{K}) where {K}
    print(io, "ExtensionProblem(t=", ep.t, ", pieces=", length(ep.pieces), ")")
end

function Base.show(io::IO, ::MIME"text/plain", ep::ExtensionProblem{K}) where {K}
    println(io, "ExtensionProblem")
    println(io, "  field = ", _field_label(K))
    println(io, "  total degree = ", ep.t)
    println(io, "  pieces = ", [(piece.a, piece.b) for piece in ep.pieces])
    println(io, "  splitting matrix size = ", size(ep.B))
end


total_cohomology_dims(ss::SpectralSequence{K}) where {K} = copy(ss.Htot_dims)



end
