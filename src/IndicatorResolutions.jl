module IndicatorResolutions

# Covers and hulls use the same generator coordinates for modules,
# structure maps and presentations. The resolution steps keep adjacent
# differentials factored. This module reads indicator coefficients directly.
# DerivedFunctors.Resolutions composes the factors for explicit resolutions.

using SparseArrays, LinearAlgebra
using ..FiniteFringe
using ..IndicatorTypes: UpsetPresentation, DownsetCopresentation,
                        check_upset_presentation, check_downset_copresentation
import ..IndicatorTypes: presentation_matrix
using ..CoreModules: _CoefficientObject, _foreach_workchunk, AbstractCoeffField, QQField, PrimeField,
                     ResolutionCache, ResolutionKey3, _resolution_key3,
                     IndicatorResolutionPayload, coeff_type, eye
using ..FieldLinAlg
using ..Options: _check_resolution_length
import ..Results: provenance
import ..Results

using ..Modules: CoverCache, _get_cover_cache, CoverEdgeMapStore,
                 _module_from_cover_maps, _outgoing_cover_maps, PModule, PMorphism,
                 zero_morphism, map_leq_many!, check_module, check_morphism
import ..Modules: id_morphism, _restricted_diagram

using ..AbelianCategories: kernel_with_inclusion, cokernel_with_projection, _VertexIncrementalCacheEntry

import ..FiniteFringe: AbstractPoset, Upset, Downset,
                       principal_upset, principal_downset,
                       nvertices, leq, _succs, _preds,
                       upset_indices, downset_indices
import ..FiniteFringe: build_cache!
import Base.Threads

const INDICATOR_THREADS_MIN_VERTICES = Ref(24)
const INDICATOR_THREADS_MIN_TOTAL_DIMS = Ref(192)
const INDICATOR_THREADS_MIN_WORK = Ref(12_000)
const INDICATOR_PREFIX_CACHE_ENABLED = Ref(true)
const INDICATOR_INCREMENTAL_LINALG = Ref(true)
const INDICATOR_PREFIX_CACHE_SHARDS = Ref(8)

const INDICATOR_PMODULE_TARGET_FACTOR_MIN_ROWS_SAVED = Ref(8)
const INDICATOR_PMODULE_TARGET_FACTOR_MIN_SHRINK = Ref(2)
const INDICATOR_UPSET_PREFIX_CACHE_MIN_STEPS = Ref(3)
const INDICATOR_UPSET_PREFIX_CACHE_MIN_VERTICES = Ref(96)
const INDICATOR_UPSET_PREFIX_CACHE_MIN_TOTAL_DIMS = Ref(384)

const INDICATOR_INCREMENTAL_LINALG_MIN_MAPS = Ref(4)
const INDICATOR_INCREMENTAL_LINALG_MIN_ENTRIES = Ref(4_096)
const INDICATOR_INCREMENTAL_VERTEX_CACHE = Ref(true)
const INDICATOR_INCREMENTAL_VERTEX_CACHE_MIN_VERTICES = Ref(96)
const INDICATOR_INCREMENTAL_VERTEX_CACHE_MIN_TOTAL_DIMS = Ref(256)
const INDICATOR_DOWNSET_INCREMENTAL_LINALG_MIN_MAPS = Ref(12)
const INDICATOR_DOWNSET_INCREMENTAL_LINALG_MIN_ENTRIES = Ref(24_576)

const _INDICATOR_DOWNSET_INJECTIVE_REUSE = Ref(true)
const _INDICATOR_DOWNSET_INJECTIVE_REUSE_MIN_VERTICES = Ref(25)
const _INDICATOR_DOWNSET_INJECTIVE_REUSE_MIN_TOTAL_DIMS = Ref(96)

# Keep only the preceding step of this resolution. The socle at u depends
# exactly on the source dimension and the outgoing maps, including their
# coordinates. A change in any of those inputs invalidates its left inverse.
mutable struct _InjectiveHullReuseCache{K}
    previous::Union{Nothing,PModule{K}}
    coordinates::Vector{Matrix{K}}
end

const _INDICATOR_INCREMENTAL_LINALG_MIN_MAPS_DEFAULT = 4
const _INDICATOR_INCREMENTAL_LINALG_MIN_ENTRIES_DEFAULT = 4_096
const _INDICATOR_INCREMENTAL_VERTEX_CACHE_MIN_VERTICES_DEFAULT = 96
const _INDICATOR_INCREMENTAL_VERTEX_CACHE_MIN_TOTAL_DIMS_DEFAULT = 256
const _INDICATOR_DOWNSET_INCREMENTAL_LINALG_MIN_MAPS_DEFAULT = 12
const _INDICATOR_DOWNSET_INCREMENTAL_LINALG_MIN_ENTRIES_DEFAULT = 24_576

const _INDICATOR_INCREMENTAL_LINALG_MIN_MAPS_QQ = 6
const _INDICATOR_INCREMENTAL_LINALG_MIN_ENTRIES_QQ = 8_192
const _INDICATOR_INCREMENTAL_LINALG_MIN_MAPS_PRIME = 8
const _INDICATOR_INCREMENTAL_LINALG_MIN_ENTRIES_PRIME = 16_384

const _INDICATOR_INCREMENTAL_VERTEX_CACHE_MIN_VERTICES_QQ = 128
const _INDICATOR_INCREMENTAL_VERTEX_CACHE_MIN_TOTAL_DIMS_QQ = 384
const _INDICATOR_INCREMENTAL_VERTEX_CACHE_MIN_VERTICES_PRIME = 160
const _INDICATOR_INCREMENTAL_VERTEX_CACHE_MIN_TOTAL_DIMS_PRIME = 640
const _INDICATOR_DOWNSET_INCREMENTAL_LINALG_MIN_MAPS_QQ = 16
const _INDICATOR_DOWNSET_INCREMENTAL_LINALG_MIN_ENTRIES_QQ = 49_152
const _INDICATOR_DOWNSET_INCREMENTAL_LINALG_MIN_MAPS_PRIME = 14
const _INDICATOR_DOWNSET_INCREMENTAL_LINALG_MIN_ENTRIES_PRIME = 40_960

const _INDICATOR_PREFIX_FAMILY_LOCK = Base.ReentrantLock()
const _INDICATOR_PREFIX_FAMILIES = IdDict{DataType,Any}()

@inline _indicator_shard_index(x, nshards::Int) = Int(mod(UInt(objectid(x)), UInt(nshards))) + 1
@inline _indicator_use_target_factor_plan(full_rows::Int, reduced_rows::Int) =
    full_rows - reduced_rows >= INDICATOR_PMODULE_TARGET_FACTOR_MIN_ROWS_SAVED[] &&
    full_rows >= INDICATOR_PMODULE_TARGET_FACTOR_MIN_SHRINK[] * max(1, reduced_rows)
@inline function _nonzero_dim_vertices(dims::AbstractVector{Int})
    verts = Int[]
    @inbounds for u in eachindex(dims)
        dims[u] == 0 && continue
        push!(verts, Int(u))
    end
    return verts
end

@inline _indicator_incremental_linalg_enabled(::Val{:upset}) = INDICATOR_INCREMENTAL_LINALG[]
@inline _indicator_incremental_linalg_enabled(::Val{:downset}) = true

@inline _indicator_vertex_cache_enabled(::Val{:upset}) = INDICATOR_INCREMENTAL_VERTEX_CACHE[]

@inline _indicator_prefix_cache_enabled(::Val{:upset}) = INDICATOR_PREFIX_CACHE_ENABLED[]

@inline function _indicator_incremental_union_thresholds(field::AbstractCoeffField)
    return _indicator_incremental_union_thresholds(field, Val(:upset))
end

@inline function _indicator_incremental_union_thresholds(field::AbstractCoeffField, ::Val{:upset})
    maps = INDICATOR_INCREMENTAL_LINALG_MIN_MAPS[]
    entries = INDICATOR_INCREMENTAL_LINALG_MIN_ENTRIES[]
    if maps != _INDICATOR_INCREMENTAL_LINALG_MIN_MAPS_DEFAULT ||
       entries != _INDICATOR_INCREMENTAL_LINALG_MIN_ENTRIES_DEFAULT
        return maps, entries
    end
    if field isa QQField
        return _INDICATOR_INCREMENTAL_LINALG_MIN_MAPS_QQ, _INDICATOR_INCREMENTAL_LINALG_MIN_ENTRIES_QQ
    elseif field isa PrimeField
        return _INDICATOR_INCREMENTAL_LINALG_MIN_MAPS_PRIME, _INDICATOR_INCREMENTAL_LINALG_MIN_ENTRIES_PRIME
    end
    return maps, entries
end

@inline function _indicator_incremental_union_thresholds(field::AbstractCoeffField, ::Val{:downset})
    maps = INDICATOR_DOWNSET_INCREMENTAL_LINALG_MIN_MAPS[]
    entries = INDICATOR_DOWNSET_INCREMENTAL_LINALG_MIN_ENTRIES[]
    if maps != _INDICATOR_DOWNSET_INCREMENTAL_LINALG_MIN_MAPS_DEFAULT ||
       entries != _INDICATOR_DOWNSET_INCREMENTAL_LINALG_MIN_ENTRIES_DEFAULT
        return maps, entries
    end
    if field isa QQField
        return _INDICATOR_DOWNSET_INCREMENTAL_LINALG_MIN_MAPS_QQ,
               _INDICATOR_DOWNSET_INCREMENTAL_LINALG_MIN_ENTRIES_QQ
    elseif field isa PrimeField
        return _INDICATOR_DOWNSET_INCREMENTAL_LINALG_MIN_MAPS_PRIME,
               _INDICATOR_DOWNSET_INCREMENTAL_LINALG_MIN_ENTRIES_PRIME
    end
    return maps, entries
end

@inline function _indicator_vertex_cache_thresholds(field::AbstractCoeffField)
    return _indicator_vertex_cache_thresholds(field, Val(:upset))
end

@inline function _indicator_vertex_cache_thresholds(field::AbstractCoeffField, ::Val{:upset})
    min_vertices = INDICATOR_INCREMENTAL_VERTEX_CACHE_MIN_VERTICES[]
    min_total_dims = INDICATOR_INCREMENTAL_VERTEX_CACHE_MIN_TOTAL_DIMS[]
    if min_vertices != _INDICATOR_INCREMENTAL_VERTEX_CACHE_MIN_VERTICES_DEFAULT ||
       min_total_dims != _INDICATOR_INCREMENTAL_VERTEX_CACHE_MIN_TOTAL_DIMS_DEFAULT
        return min_vertices, min_total_dims
    end
    if field isa QQField
        return _INDICATOR_INCREMENTAL_VERTEX_CACHE_MIN_VERTICES_QQ,
               _INDICATOR_INCREMENTAL_VERTEX_CACHE_MIN_TOTAL_DIMS_QQ
    elseif field isa PrimeField
        return _INDICATOR_INCREMENTAL_VERTEX_CACHE_MIN_VERTICES_PRIME,
               _INDICATOR_INCREMENTAL_VERTEX_CACHE_MIN_TOTAL_DIMS_PRIME
    end
    return min_vertices, min_total_dims
end

@inline function _indicator_use_incremental_union(
    field::AbstractCoeffField,
    nrows::Int,
    total_cols::Int,
    nmats::Int,
)
    return _indicator_use_incremental_union(field, nrows, total_cols, nmats, Val(:upset))
end

@inline function _indicator_use_incremental_union(
    field::AbstractCoeffField,
    nrows::Int,
    total_cols::Int,
    nmats::Int,
    side::Val,
)
    _indicator_incremental_linalg_enabled(side) || return false
    min_maps, min_entries = _indicator_incremental_union_thresholds(field, side)
    return nmats >= min_maps && nrows * total_cols >= min_entries
end

@inline function _indicator_use_incremental_vertex_cache(
    field::AbstractCoeffField,
    n::Int,
    total_dims::Int,
)
    return _indicator_use_incremental_vertex_cache(field, n, total_dims, Val(:upset))
end

@inline function _indicator_use_incremental_vertex_cache(
    field::AbstractCoeffField,
    n::Int,
    total_dims::Int,
    side::Val,
)
    _indicator_vertex_cache_enabled(side) || return false
    min_vertices, min_total_dims = _indicator_vertex_cache_thresholds(field, side)
    if side isa Val{:upset}
        min_total_dims = max(min_total_dims, 3 * max(1, n))
    end
    return n >= min_vertices && total_dims >= min_total_dims
end

@inline function _indicator_use_incremental_vertex_cache(
    field::AbstractCoeffField,
    n::Int,
    total_dims::Int,
    ::Val{:downset},
)
    return false
end

@inline function _indicator_use_prefix_cache(
    field::AbstractCoeffField,
    n::Int,
    total_dims::Int,
    target_steps::Int,
    side::Val,
)
    _indicator_prefix_cache_enabled(side) || return false
    if side isa Val{:upset}
        target_steps >= INDICATOR_UPSET_PREFIX_CACHE_MIN_STEPS[] || return false
        n >= INDICATOR_UPSET_PREFIX_CACHE_MIN_VERTICES[] || return false
        min_total_dims = max(INDICATOR_UPSET_PREFIX_CACHE_MIN_TOTAL_DIMS[], 3 * max(1, n))
        if field isa QQField
            min_total_dims = max(min_total_dims, 4 * max(1, n))
        end
        total_dims >= min_total_dims || return false
    end
    return true
end

@inline function _indicator_use_prefix_cache(
    field::AbstractCoeffField,
    n::Int,
    total_dims::Int,
    target_steps::Int,
    ::Val{:downset},
)
    return false
end

@inline function _indicator_upset_auto_profile(M::PModule; maxlen::Union{Nothing,Int}=nothing)
    field = M.field
    n = nvertices(M.Q)
    total_dims = sum(M.dims)
    return (
        n=n,
        total_dims=total_dims,
        vertex_cache=_indicator_use_incremental_vertex_cache(field, n, total_dims, Val(:upset)),
        prefix_cache=(maxlen !== nothing &&
                      _indicator_use_prefix_cache(field, n, total_dims, maxlen, Val(:upset))),
        incremental_linalg_thresholds=_indicator_incremental_union_thresholds(field, Val(:upset)),
    )
end

@inline function _indicator_use_downset_injective_reuse(
    n::Int,
    total_dims::Int,
    maxlen::Union{Nothing,Int},
)
    _INDICATOR_DOWNSET_INJECTIVE_REUSE[] || return false
    maxlen !== nothing && maxlen <= 1 && return false
    if maxlen !== nothing
        n >= _INDICATOR_DOWNSET_INJECTIVE_REUSE_MIN_VERTICES[] ||
            total_dims >= _INDICATOR_DOWNSET_INJECTIVE_REUSE_MIN_TOTAL_DIMS[] || return false
    end
    return true
end

@inline function _indicator_downset_auto_profile(M::PModule; maxlen::Union{Nothing,Int}=nothing)
    field = M.field
    n = nvertices(M.Q)
    total_dims = sum(M.dims)
    injective_reuse = _indicator_use_downset_injective_reuse(n, total_dims, maxlen)
    return (
        n=n,
        total_dims=total_dims,
        vertex_cache=false,
        prefix_cache=(maxlen !== nothing &&
                      _indicator_use_prefix_cache(field, n, total_dims, maxlen, Val(:downset))),
        injective_reuse=injective_reuse,
        incremental_linalg_thresholds=_indicator_incremental_union_thresholds(field, Val(:downset)),
    )
end

@inline _indicator_memo_index(n::Int, u::Int, v::Int) = (u - 1) * n + v

@inline function _indicator_new_array_memo(::Type{K}, n::Int) where {K}
    memo = Vector{Union{Nothing,Matrix{K}}}(undef, n * n)
    fill!(memo, nothing)
    return memo
end

@inline function _indicator_memo_get(memo::AbstractVector{Union{Nothing,Matrix{K}}}, n::Int, u::Int, v::Int) where {K}
    return memo[_indicator_memo_index(n, u, v)]
end

@inline function _indicator_memo_set!(memo::AbstractVector{Union{Nothing,Matrix{K}}}, n::Int, u::Int, v::Int, val::Matrix{K}) where {K}
    memo[_indicator_memo_index(n, u, v)] = val
    return val
end

@inline function _indicator_memo_for_module!(
    pool::IdDict{Any,Vector{Union{Nothing,Matrix{K}}}},
    M::PModule{K},
) where {K}
    return get!(pool, M) do
        _indicator_new_array_memo(K, nvertices(M.Q))
    end
end

@inline function _sparse_from_workspace!(
    ws, m::Int, n::Int; transpose_result::Bool=false,
)
    I, J = ws.I, ws.J
    if transpose_result
        I, J = J, I
        m, n = n, m
    end
    nnz_trip = length(I)
    if m == 0 || n == 0 || nnz_trip == 0
        return spzeros(eltype(ws.V), m, n)
    end
    resize!(ws.klasttouch, n)
    resize!(ws.csrrowptr, m + 1)
    resize!(ws.csrcolval, nnz_trip)
    resize!(ws.csrnzval, nnz_trip)

    # Reuse scratch space. The CSC output arrays belong to the result.
    return SparseArrays.sparse!(I, J, ws.V, m, n, +,
                                ws.klasttouch, ws.csrrowptr, ws.csrcolval, ws.csrnzval)
end

@inline function _gather_selected_columns!(
    cols::Matrix{K},
    col0::Int,
    A::Matrix{K},
    chosen_cols::Vector{Int},
) where {K}
    Mi = size(A, 1)
    @inbounds for s in eachindex(chosen_cols)
        j = chosen_cols[s]
        col = col0 + s - 1
        for r in 1:Mi
            cols[r, col] = A[r, j]
        end
    end
    return col0 + length(chosen_cols)
end

include("indicator_resolutions/generator_coordinates.jl")

function cover_module end
function cover_map end
function hull_module end
function hull_map end
function resolution_modules end
function resolution_maps end
function resolution_generators end
function projective_resolution end
function injective_resolution end
function augmentation end
function coaugmentation end
function presentation_module end
function presentation_map end
function generator_vertices end
function generator_blocks end
function materialize_generators end
function resolution_length end
function generator_count end
function generator_count_by_degree end
function cover_summary end
function hull_summary end
function resolution_summary end
function presentation_summary end
function check_projective_cover end
function check_injective_hull end
function check_resolution end
function check_fringe_presentation end
function indicator_resolution_validation_summary end

"""
    IndicatorResolutionValidationSummary

Display-oriented wrapper for validation reports returned by the
`check_*` helpers in `IndicatorResolutions`.

The canonical validation helpers return structured `NamedTuple`s for easy
programmatic use. Wrap one of those reports with
[`indicator_resolution_validation_summary`](@ref) when you want a compact
notebook/REPL summary instead of field-by-field inspection.
"""
struct IndicatorResolutionValidationSummary{R}
    report::R
end

"""
    ProjectiveCoverResult

Typed result object returned by [`projective_cover`](@ref).

The object stores the projective cover module, the augmentation map onto the
source module, and the generator data (either lazy public generator views or the
packed internal plan when `materialize_gens=false`). It iterates as
`(cover_module, cover_map, generators)` for compatibility with tuple
destructuring in existing code.

Canonical accessors are:
- [`cover_module`](@ref)
- [`cover_map`](@ref) / [`augmentation`](@ref)
- [`resolution_generators`](@ref)
- [`cover_summary`](@ref) or `describe(...)`

Prefer the summary/accessor surface over direct field inspection. The default
public path keeps generator labels lazy; packed generators are for internal or
benchmark-sensitive workflows.
"""
struct ProjectiveCoverResult{MType,MapType,GenType}
    module_object::MType
    map::MapType
    generators::GenType
    minimal_requested::Bool
    checks_requested::Bool
end

"""
    InjectiveHullResult

Typed result object returned by [`injective_hull`](@ref).

The object stores the injective hull module, the coaugmentation map from the
source module, and the generator data (lazy public views by default, or the
packed internal plan when `materialize_gens=false`). It iterates as
`(hull_module, hull_map, generators)` for compatibility with tuple
destructuring.

Canonical accessors are:
- [`hull_module`](@ref)
- [`hull_map`](@ref) / [`coaugmentation`](@ref)
- [`resolution_generators`](@ref)
- [`hull_summary`](@ref) or `describe(...)`
"""
struct InjectiveHullResult{MType,MapType,GenType}
    module_object::MType
    map::MapType
    generators::GenType
    minimal_requested::Bool
    checks_requested::Bool
end

"""
    UpsetResolutionResult

Typed result object returned by [`upset_resolution`](@ref).

It stores the presentation objects in degree order, the differential matrices,
the packed generator plans backing each stage, and the augmentation
`F_0 -> M`. It iterates as `(F, dF)` for compatibility with existing tuple
destructuring.

Use [`resolution_modules`](@ref), [`resolution_maps`](@ref),
[`resolution_generators`](@ref), and [`augmentation`](@ref) for semantic access.
Use [`resolution_summary`](@ref) or `describe(...)` when you want a cheap
overview before touching the full presentation data.
"""
struct UpsetResolutionResult{PresType,DiffType,PlanType,MapType,ModuleType}
    presentations::PresType
    differentials::DiffType
    generator_plans::PlanType
    augmentation_map::MapType
    source_module::ModuleType
    minimal_requested::Bool
    checks_requested::Bool
end

"""
    DownsetResolutionResult

Typed result object returned by [`downset_resolution`](@ref).

It stores the copresentation objects in degree order, the differential
matrices, the packed generator plans backing each stage, and the coaugmentation
`M -> E^0`. It iterates as `(E, dE)` for compatibility with existing tuple
destructuring.

Use [`resolution_modules`](@ref), [`resolution_maps`](@ref),
[`resolution_generators`](@ref), and [`coaugmentation`](@ref) for semantic
access. Use [`resolution_summary`](@ref) or `describe(...)` for cheap-first
inspection.
"""
struct DownsetResolutionResult{PresType,DiffType,PlanType,MapType,ModuleType}
    presentations::PresType
    differentials::DiffType
    generator_plans::PlanType
    coaugmentation_map::MapType
    source_module::ModuleType
    minimal_requested::Bool
    checks_requested::Bool
end

"""
    IndicatorResolutionsResult

Typed result object returned by [`indicator_resolutions`](@ref).

It stores the projective/upset and injective/downset resolution data together.
The object iterates as `(F, dF, E, dE)` so existing tuple-destructuring call
sites continue to work unchanged.

Use [`projective_resolution`](@ref) and [`injective_resolution`](@ref) instead
of reaching for raw `.upset` / `.downset` fields. Use
[`resolution_summary`](@ref) or `describe(...)` for a compact overview.
"""
struct IndicatorResolutionsResult{UpsetType,DownsetType}
    upset::UpsetType
    downset::DownsetType
end

function _indicator_provenance(M, degree, model, degree_convention)
    return (category=:finite_poset_representations, base_poset=M.Q, field=M.field,
            degree=degree, degree_convention=degree_convention, model=model,
            orientation=:forward, degree_scope=:stored_resolution_prefix,
            ambient_identification=:not_asserted)
end
provenance(res::ProjectiveCoverResult) = _indicator_provenance(res.map.cod, 0:0, :projective_cover, :homological)
provenance(res::InjectiveHullResult) = _indicator_provenance(res.map.dom, 0:0, :injective_hull, :cohomological)
provenance(res::UpsetResolutionResult) = _indicator_provenance(res.source_module,
    0:length(res.differentials), :projective_indicator, :homological)
provenance(res::DownsetResolutionResult) = _indicator_provenance(res.source_module,
    0:length(res.differentials), :injective_indicator, :cohomological)
provenance(res::IndicatorResolutionsResult) =
    (projective=provenance(res.upset), injective=provenance(res.downset))

@inline function indicator_resolution_validation_summary(report::NamedTuple)
    return IndicatorResolutionValidationSummary(report)
end

"""
    cover_module(res::ProjectiveCoverResult)
    cover_map(res::ProjectiveCoverResult)
    hull_module(res::InjectiveHullResult)
    hull_map(res::InjectiveHullResult)

Semantic accessors for the cover/hull result wrappers.

Use these instead of reaching into raw result fields. They return the underlying
`PModule` and `PMorphism` objects represented by the cover or hull result.
"""

"""
    resolution_modules(res)
    resolution_maps(res)
    resolution_generators(res)

Semantic accessors for resolution-style result objects.

- `resolution_modules(res)` returns the presentation or copresentation objects.
- `resolution_maps(res)` returns the differential matrices.
- `resolution_generators(res)` returns the generator data in the cheap/default
  lazy form whenever possible.

For combined [`IndicatorResolutionsResult`](@ref) objects, these return named
tuples with `projective`/`injective` data split by side.
"""

"""
    projective_resolution(res::IndicatorResolutionsResult)
    injective_resolution(res::IndicatorResolutionsResult)

Extract the projective/upset or injective/downset half of a combined
[`IndicatorResolutionsResult`](@ref).

These are the canonical accessors for the combined result; prefer them over raw
field access.
"""

"""
    generator_vertices(gens)
    generator_blocks(gens)

Cheap inspection helpers for lazy or packed generator data.

- `generator_vertices(gens)` returns the ambient vertices carrying nonzero
  generator blocks.
- `generator_blocks(gens)` returns the multiplicity/count for each such block.

These helpers are the preferred way to inspect lazy generator wrappers without
materializing explicit `(vertex, local_index)` tuples.
"""

"""
    materialize_generators(obj)

Explicitly materialize lazy generator wrappers used by `IndicatorResolutions`.

Mathematically, this converts the cheap lazy generator view into explicit
generator labels `(vertex, local_index)` that can be stored, serialized, or
handed to downstream code that expects fully realized tuple data.

For lazy [`ProjectiveGenerators`](@ref) / [`InjectiveGenerators`](@ref), this
returns the concrete nested generator lists `Vector{Vector{Tuple{Int,Int}}}`.
For result wrappers, it returns the materialized generator payload associated to
that result:

- cover/hull results return one materialized generator collection,
- resolution results return one materialized generator collection per degree,
- combined results return `(; projective=..., injective=...)`.

Best practice:
- stay on the lazy wrappers for inspection, summaries, and most algebraic
  workflows,
- call `materialize_generators(...)` only when a downstream consumer truly
  needs explicit tuple labels.

The lazy/default path is cheaper in memory and usually cheaper in runtime. Full
materialization is an explicit opt-in.
"""

"""
    resolution_length(res)
    generator_count(res)
    generator_count_by_degree(res)

Cheap scalar helpers for `IndicatorResolutions` result wrappers.

These are cheap inspection helpers for the mathematical size of a cover, hull,
or resolution:

- `resolution_length(res)` returns the number of differentials on the chosen
  side, so covers/hulls have length `0` and multi-step resolutions have one
  entry per computed differential.
- `generator_count(res)` returns the total number of generators stored by that
  result.
- `generator_count_by_degree(res)` returns the per-degree generator counts used
  in the compact summaries.

For combined [`IndicatorResolutionsResult`](@ref), these return named tuples
with `projective`/`injective` entries.

Use these when you want a cheap quantitative summary without touching the full
presentation/copresentation data or materializing generators.
"""

"""
    cover_summary(res::ProjectiveCoverResult)
    hull_summary(res::InjectiveHullResult)
    resolution_summary(res)
    presentation_summary(H)

Owner-local summary helpers for `IndicatorResolutions`.

Use these when you want a discoverable, cheap summary from this owner module
without relying on the shared `describe(...)` generic.
"""

"""
    check_projective_cover(res; throw=false)
    check_injective_hull(res; throw=false)
    check_resolution(res; throw=false)
    check_fringe_presentation(obj; throw=false)

Notebook-friendly validation helpers for the main `IndicatorResolutions`
results.

They return structured `NamedTuple` reports for programmatic use. Wrap those
reports with [`indicator_resolution_validation_summary`](@ref) when you want a
compact REPL/notebook display.

Set `throw=true` to raise an `ArgumentError` on failure instead of returning a
report.
"""

@inline Base.length(::ProjectiveCoverResult) = 3
@inline Base.length(::InjectiveHullResult) = 3
@inline Base.length(::UpsetResolutionResult) = 2
@inline Base.length(::DownsetResolutionResult) = 2
@inline Base.length(::IndicatorResolutionsResult) = 4

@inline function Base.iterate(res::ProjectiveCoverResult, state::Int=1)
    state == 1 && return (res.module_object, 2)
    state == 2 && return (res.map, 3)
    state == 3 && return (res.generators, 4)
    return nothing
end

@inline function Base.iterate(res::InjectiveHullResult, state::Int=1)
    state == 1 && return (res.module_object, 2)
    state == 2 && return (res.map, 3)
    state == 3 && return (res.generators, 4)
    return nothing
end

@inline function Base.iterate(res::UpsetResolutionResult, state::Int=1)
    state == 1 && return (res.presentations, 2)
    state == 2 && return (res.differentials, 3)
    return nothing
end

@inline function Base.iterate(res::DownsetResolutionResult, state::Int=1)
    state == 1 && return (res.presentations, 2)
    state == 2 && return (res.differentials, 3)
    return nothing
end

@inline function Base.iterate(res::IndicatorResolutionsResult, state::Int=1)
    state == 1 && return (res.upset.presentations, 2)
    state == 2 && return (res.upset.differentials, 3)
    state == 3 && return (res.downset.presentations, 4)
    state == 4 && return (res.downset.differentials, 5)
    return nothing
end

@inline _indicator_resolution_field_label(::QQField) = "QQ"
@inline _indicator_resolution_field_label(field::PrimeField) = "Fp($(field.p))"
@inline _indicator_resolution_field_label(field::AbstractCoeffField) = string(nameof(typeof(field)))

generator_vertices(gens::_GeneratorViews) = generator_vertices(gens.plan)
generator_blocks(gens::_GeneratorViews) = generator_blocks(gens.plan)
generator_vertices(plan::_GeneratorPlan) = plan.active_vertices
generator_blocks(plan::_GeneratorPlan) = plan.counts

materialize_generators(gens::_GeneratorViews) = collect.(gens)
materialize_generators(plan::_ProjectiveGeneratorPlan) = materialize_generators(ProjectiveGenerators(plan))
materialize_generators(plan::_InjectiveGeneratorPlan) = materialize_generators(InjectiveGenerators(plan))

@inline _generator_total(gens) = sum(generator_blocks(gens))
@inline _generator_storage(gens) = gens isa _GeneratorViews ? :lazy : :packed

@inline cover_module(res::ProjectiveCoverResult) = res.module_object
@inline cover_map(res::ProjectiveCoverResult) = res.map
@inline hull_module(res::InjectiveHullResult) = res.module_object
@inline hull_map(res::InjectiveHullResult) = res.map
@inline resolution_modules(res::UpsetResolutionResult) = res.presentations
@inline resolution_modules(res::DownsetResolutionResult) = res.presentations
@inline resolution_modules(res::IndicatorResolutionsResult) = (; projective=res.upset.presentations, injective=res.downset.presentations)
@inline resolution_maps(res::UpsetResolutionResult) = res.differentials
@inline resolution_maps(res::DownsetResolutionResult) = res.differentials
@inline resolution_maps(res::IndicatorResolutionsResult) = (; projective=res.upset.differentials, injective=res.downset.differentials)
@inline resolution_generators(res::ProjectiveCoverResult) = res.generators
@inline resolution_generators(res::InjectiveHullResult) = res.generators
@inline resolution_generators(res::UpsetResolutionResult) = ProjectiveGenerators.(res.generator_plans)
@inline resolution_generators(res::DownsetResolutionResult) = InjectiveGenerators.(res.generator_plans)
@inline resolution_generators(res::IndicatorResolutionsResult) = (; projective=resolution_generators(res.upset), injective=resolution_generators(res.downset))
@inline materialize_generators(res::ProjectiveCoverResult) = materialize_generators(res.generators)
@inline materialize_generators(res::InjectiveHullResult) = materialize_generators(res.generators)
@inline materialize_generators(res::UpsetResolutionResult) = [materialize_generators(plan) for plan in res.generator_plans]
@inline materialize_generators(res::DownsetResolutionResult) = [materialize_generators(plan) for plan in res.generator_plans]
@inline materialize_generators(res::IndicatorResolutionsResult) = (; projective=materialize_generators(res.upset), injective=materialize_generators(res.downset))
@inline projective_resolution(res::IndicatorResolutionsResult) = res.upset
@inline injective_resolution(res::IndicatorResolutionsResult) = res.downset
@inline augmentation(res::ProjectiveCoverResult) = res.map
@inline augmentation(res::UpsetResolutionResult) = res.augmentation_map
@inline coaugmentation(res::InjectiveHullResult) = res.map
@inline coaugmentation(res::DownsetResolutionResult) = res.coaugmentation_map
@inline presentation_module(H::FiniteFringe.FringeModule) = H

@inline function _indicator_resolution_describe(res::ProjectiveCoverResult)
    M = cover_module(res)
    counts = (_generator_total(res.generators),)
    return (
        kind=:projective_cover,
        provenance=provenance(res),
        side=:projective,
        field=M.field,
        poset_kind=Symbol(nameof(typeof(M.Q))),
        nvertices=nvertices(M.Q),
        generator_counts=counts,
        resolution_length=0,
        generator_storage=_generator_storage(res.generators),
        lazy_generators=res.generators isa ProjectiveGenerators,
        packed_generators=res.generators isa _ProjectiveGeneratorPlan,
        minimal_requested=res.minimal_requested,
        checks_requested=res.checks_requested,
    )
end

@inline function _indicator_generator_describe(gens::ProjectiveGenerators)
    return (
        kind=:projective_generators,
        side=:projective,
        active_vertices=generator_vertices(gens),
        block_counts=generator_blocks(gens),
        total_generators=_generator_total(gens),
        storage_mode=_generator_storage(gens),
    )
end

@inline function _indicator_generator_describe(gens::InjectiveGenerators)
    return (
        kind=:injective_generators,
        side=:injective,
        active_vertices=generator_vertices(gens),
        block_counts=generator_blocks(gens),
        total_generators=_generator_total(gens),
        storage_mode=_generator_storage(gens),
    )
end

@inline function _indicator_resolution_describe(res::InjectiveHullResult)
    M = hull_module(res)
    counts = (_generator_total(res.generators),)
    return (
        kind=:injective_hull,
        provenance=provenance(res),
        side=:injective,
        field=M.field,
        poset_kind=Symbol(nameof(typeof(M.Q))),
        nvertices=nvertices(M.Q),
        generator_counts=counts,
        resolution_length=0,
        generator_storage=_generator_storage(res.generators),
        lazy_generators=res.generators isa InjectiveGenerators,
        packed_generators=res.generators isa _InjectiveGeneratorPlan,
        minimal_requested=res.minimal_requested,
        checks_requested=res.checks_requested,
    )
end

@inline function _indicator_resolution_describe(res::UpsetResolutionResult)
    M = res.source_module
    return (
        kind=:upset_resolution,
        provenance=provenance(res),
        side=:upset,
        field=M.field,
        poset_kind=Symbol(nameof(typeof(M.Q))),
        nvertices=nvertices(M.Q),
        generator_counts=Tuple(length(F.U0) for F in res.presentations),
        resolution_length=length(res.differentials),
        generator_storage=:packed_plan,
        lazy_generators=true,
        packed_generators=true,
        minimal_requested=res.minimal_requested,
        checks_requested=res.checks_requested,
    )
end

@inline function _indicator_resolution_describe(res::DownsetResolutionResult)
    M = res.source_module
    return (
        kind=:downset_resolution,
        provenance=provenance(res),
        side=:downset,
        field=M.field,
        poset_kind=Symbol(nameof(typeof(M.Q))),
        nvertices=nvertices(M.Q),
        generator_counts=Tuple(length(E.D0) for E in res.presentations),
        resolution_length=length(res.differentials),
        generator_storage=:packed_plan,
        lazy_generators=true,
        packed_generators=true,
        minimal_requested=res.minimal_requested,
        checks_requested=res.checks_requested,
    )
end

@inline function _indicator_resolution_describe(res::IndicatorResolutionsResult)
    return (
        kind=:indicator_resolutions,
        provenance=provenance(res),
        projective=_indicator_resolution_describe(res.upset),
        injective=_indicator_resolution_describe(res.downset),
    )
end

@inline function _fringe_presentation_describe(H::FiniteFringe.FringeModule)
    return (
        kind=:fringe_presentation,
        field=FiniteFringe.field(H),
        poset_kind=Symbol(nameof(typeof(H.P))),
        nvertices=nvertices(H.P),
        ngenerators=FiniteFringe.ngenerators(H),
        nrelations=FiniteFringe.nrelations(H),
        matrix_size=size(FiniteFringe.fringe_coefficients(H)),
    )
end

@inline cover_summary(res::ProjectiveCoverResult) = _indicator_resolution_describe(res)
@inline hull_summary(res::InjectiveHullResult) = _indicator_resolution_describe(res)
@inline resolution_summary(res::UpsetResolutionResult) = _indicator_resolution_describe(res)
@inline resolution_summary(res::DownsetResolutionResult) = _indicator_resolution_describe(res)
@inline resolution_summary(res::IndicatorResolutionsResult) = _indicator_resolution_describe(res)
@inline presentation_summary(H::FiniteFringe.FringeModule) = _fringe_presentation_describe(H)
@inline resolution_length(res::ProjectiveCoverResult) = 0
@inline resolution_length(res::InjectiveHullResult) = 0
@inline resolution_length(res::UpsetResolutionResult) = length(res.differentials)
@inline resolution_length(res::DownsetResolutionResult) = length(res.differentials)
@inline resolution_length(res::IndicatorResolutionsResult) = (; projective=resolution_length(res.upset), injective=resolution_length(res.downset))
@inline generator_count_by_degree(res::ProjectiveCoverResult) = (_generator_total(res.generators),)
@inline generator_count_by_degree(res::InjectiveHullResult) = (_generator_total(res.generators),)
@inline generator_count_by_degree(res::UpsetResolutionResult) = Tuple(length(F.U0) for F in res.presentations)
@inline generator_count_by_degree(res::DownsetResolutionResult) = Tuple(length(E.D0) for E in res.presentations)
@inline generator_count_by_degree(res::IndicatorResolutionsResult) = (; projective=generator_count_by_degree(res.upset), injective=generator_count_by_degree(res.downset))
@inline generator_count(res::ProjectiveCoverResult) = only(generator_count_by_degree(res))
@inline generator_count(res::InjectiveHullResult) = only(generator_count_by_degree(res))
@inline generator_count(res::UpsetResolutionResult) = sum(generator_count_by_degree(res))
@inline generator_count(res::DownsetResolutionResult) = sum(generator_count_by_degree(res))
@inline generator_count(res::IndicatorResolutionsResult) = (; projective=generator_count(res.upset), injective=generator_count(res.downset))

@noinline function _indicator_resolution_invalid_output(fname::Symbol, output)
    Base.throw(ArgumentError("$(fname): output must be :full or :summary, got $(repr(output))"))
end

@inline function _indicator_resolution_with_output(
    fname::Symbol,
    result,
    summary_fn,
    output::Symbol,
)
    output === :full && return result
    output === :summary && return summary_fn(result)
    return _indicator_resolution_invalid_output(fname, output)
end

function Base.show(io::IO, gens::ProjectiveGenerators)
    print(io, "ProjectiveGenerators(active_vertices=", length(generator_vertices(gens)),
          ", total_generators=", _generator_total(gens), ")")
end

function Base.show(io::IO, ::MIME"text/plain", gens::ProjectiveGenerators)
    print(io, "ProjectiveGenerators",
          "\n  active_birth_vertices: ", repr(generator_vertices(gens)),
          "\n  block_counts: ", repr(generator_blocks(gens)),
          "\n  total_generators: ", _generator_total(gens))
end

function Base.show(io::IO, gens::InjectiveGenerators)
    print(io, "InjectiveGenerators(active_vertices=", length(generator_vertices(gens)),
          ", total_generators=", _generator_total(gens), ")")
end

function Base.show(io::IO, ::MIME"text/plain", gens::InjectiveGenerators)
    print(io, "InjectiveGenerators",
          "\n  active_socle_vertices: ", repr(generator_vertices(gens)),
          "\n  multiplicities: ", repr(generator_blocks(gens)),
          "\n  total_generators: ", _generator_total(gens))
end

function Base.show(io::IO, res::ProjectiveCoverResult)
    d = _indicator_resolution_describe(res)
    print(io, "ProjectiveCoverResult(field=", _indicator_resolution_field_label(d.field),
          ", nvertices=", d.nvertices,
          ", generator_count=", only(d.generator_counts),
          ", generator_storage=", d.generator_storage, ")")
end

function Base.show(io::IO, ::MIME"text/plain", res::ProjectiveCoverResult)
    d = _indicator_resolution_describe(res)
    print(io, "ProjectiveCoverResult",
          "\n  side: ", d.side,
          "\n  field: ", _indicator_resolution_field_label(d.field),
          "\n  poset_kind: ", d.poset_kind,
          "\n  nvertices: ", d.nvertices,
          "\n  generator_counts: ", repr(d.generator_counts),
          "\n  resolution_length: ", d.resolution_length,
          "\n  lazy_generators: ", d.lazy_generators,
          "\n  packed_generators: ", d.packed_generators,
          "\n  minimal_requested: ", d.minimal_requested,
          "\n  checks_requested: ", d.checks_requested)
end

function Base.show(io::IO, res::InjectiveHullResult)
    d = _indicator_resolution_describe(res)
    print(io, "InjectiveHullResult(field=", _indicator_resolution_field_label(d.field),
          ", nvertices=", d.nvertices,
          ", generator_count=", only(d.generator_counts),
          ", generator_storage=", d.generator_storage, ")")
end

function Base.show(io::IO, ::MIME"text/plain", res::InjectiveHullResult)
    d = _indicator_resolution_describe(res)
    print(io, "InjectiveHullResult",
          "\n  side: ", d.side,
          "\n  field: ", _indicator_resolution_field_label(d.field),
          "\n  poset_kind: ", d.poset_kind,
          "\n  nvertices: ", d.nvertices,
          "\n  generator_counts: ", repr(d.generator_counts),
          "\n  resolution_length: ", d.resolution_length,
          "\n  lazy_generators: ", d.lazy_generators,
          "\n  packed_generators: ", d.packed_generators,
          "\n  minimal_requested: ", d.minimal_requested,
          "\n  checks_requested: ", d.checks_requested)
end

function Base.show(io::IO, res::UpsetResolutionResult)
    d = _indicator_resolution_describe(res)
    print(io, "UpsetResolutionResult(length=", d.resolution_length,
          ", field=", _indicator_resolution_field_label(d.field),
          ", generator_counts=", repr(d.generator_counts), ")")
end

function Base.show(io::IO, ::MIME"text/plain", res::UpsetResolutionResult)
    d = _indicator_resolution_describe(res)
    print(io, "UpsetResolutionResult",
          "\n  side: ", d.side,
          "\n  field: ", _indicator_resolution_field_label(d.field),
          "\n  poset_kind: ", d.poset_kind,
          "\n  nvertices: ", d.nvertices,
          "\n  generator_counts: ", repr(d.generator_counts),
          "\n  resolution_length: ", d.resolution_length,
          "\n  lazy_generators: ", d.lazy_generators,
          "\n  packed_generators: ", d.packed_generators,
          "\n  minimal_requested: ", d.minimal_requested,
          "\n  checks_requested: ", d.checks_requested)
end

function Base.show(io::IO, res::DownsetResolutionResult)
    d = _indicator_resolution_describe(res)
    print(io, "DownsetResolutionResult(length=", d.resolution_length,
          ", field=", _indicator_resolution_field_label(d.field),
          ", generator_counts=", repr(d.generator_counts), ")")
end

function Base.show(io::IO, ::MIME"text/plain", res::DownsetResolutionResult)
    d = _indicator_resolution_describe(res)
    print(io, "DownsetResolutionResult",
          "\n  side: ", d.side,
          "\n  field: ", _indicator_resolution_field_label(d.field),
          "\n  poset_kind: ", d.poset_kind,
          "\n  nvertices: ", d.nvertices,
          "\n  generator_counts: ", repr(d.generator_counts),
          "\n  resolution_length: ", d.resolution_length,
          "\n  lazy_generators: ", d.lazy_generators,
          "\n  packed_generators: ", d.packed_generators,
          "\n  minimal_requested: ", d.minimal_requested,
          "\n  checks_requested: ", d.checks_requested)
end

function Base.show(io::IO, res::IndicatorResolutionsResult)
    d = _indicator_resolution_describe(res)
    print(io, "IndicatorResolutionsResult(projective_length=", d.projective.resolution_length,
          ", injective_length=", d.injective.resolution_length, ")")
end

function Base.show(io::IO, ::MIME"text/plain", res::IndicatorResolutionsResult)
    d = _indicator_resolution_describe(res)
    print(io, "IndicatorResolutionsResult",
          "\n  projective: ", repr(d.projective),
          "\n  injective: ", repr(d.injective))
end

function Base.show(io::IO, summary::IndicatorResolutionValidationSummary)
    report = summary.report
    kind = get(report, :kind, :indicator_resolution_validation)
    valid = get(report, :valid, false)
    issues = get(report, :issues, String[])
    print(io, "IndicatorResolutionValidationSummary(kind=", kind,
          ", valid=", valid,
          ", issues=", length(issues), ")")
end

function Base.show(io::IO, ::MIME"text/plain", summary::IndicatorResolutionValidationSummary)
    report = summary.report
    print(io, "IndicatorResolutionValidationSummary",
          "\n  kind: ", get(report, :kind, :indicator_resolution_validation),
          "\n  valid: ", get(report, :valid, false))
    for (key, value) in pairs(report)
        key === :kind && continue
        key === :valid && continue
        key === :issues && continue
        print(io, "\n  ", key, ": ", repr(value))
    end
    issues = get(report, :issues, String[])
    if isempty(issues)
        print(io, "\n  issues: none")
    else
        print(io, "\n  issues:")
        for issue in issues
            print(io, "\n    - ", issue)
        end
    end
end

@inline function _indicator_resolution_report(kind::Symbol, valid::Bool; kwargs...)
    return (; kind, valid, kwargs...)
end

function _throw_invalid_indicator_resolution(kind::Symbol, issues::Vector{String})
    Base.throw(ArgumentError(string(kind, ": ", isempty(issues) ? "invalid indicator-resolution object." : join(issues, " "))))
end

function check_projective_cover(res::ProjectiveCoverResult; throw::Bool=false)
    issues = String[]
    F0 = cover_module(res)
    pi0 = cover_map(res)
    modrep = check_module(F0)
    modrep.valid || append!(issues, "cover module: " .* modrep.issues)
    morrep = check_morphism(pi0)
    morrep.valid || append!(issues, "cover map: " .* morrep.issues)
    pi0.dom === F0 || push!(issues, "cover map domain must equal the returned cover module.")
    @inbounds for q in 1:nvertices(F0.Q)
        FieldLinAlg.rank(pi0.comps[q]) == pi0.cod.dims[q] ||
            push!(issues, "component at vertex $q is not surjective onto the source stalk.")
    end
    length(generator_blocks(res.generators)) == nvertices(F0.Q) ||
        push!(issues, "generator blocks must be indexed by ambient vertices.")
    report = _indicator_resolution_report(
        :projective_cover,
        isempty(issues);
        side=:projective,
        field=F0.field,
        nvertices=nvertices(F0.Q),
        generator_storage=_generator_storage(res.generators),
        issues=issues,
    )
    throw && !report.valid && _throw_invalid_indicator_resolution(:check_projective_cover, issues)
    return report
end

function check_projective_cover(F0::PModule, pi0::PMorphism, gens; throw::Bool=false)
    return check_projective_cover(ProjectiveCoverResult(F0, pi0, gens, false, false); throw=throw)
end

function check_injective_hull(res::InjectiveHullResult; throw::Bool=false)
    issues = String[]
    E0 = hull_module(res)
    iota = hull_map(res)
    modrep = check_module(E0)
    modrep.valid || append!(issues, "hull module: " .* modrep.issues)
    morrep = check_morphism(iota)
    morrep.valid || append!(issues, "hull map: " .* morrep.issues)
    iota.cod === E0 || push!(issues, "hull map codomain must equal the returned hull module.")
    @inbounds for q in 1:nvertices(E0.Q)
        FieldLinAlg.rank(iota.comps[q]) == iota.dom.dims[q] ||
            push!(issues, "component at vertex $q is not injective on the source stalk.")
    end
    length(generator_blocks(res.generators)) == nvertices(E0.Q) ||
        push!(issues, "generator blocks must be indexed by ambient vertices.")
    report = _indicator_resolution_report(
        :injective_hull,
        isempty(issues);
        side=:injective,
        field=E0.field,
        nvertices=nvertices(E0.Q),
        generator_storage=_generator_storage(res.generators),
        issues=issues,
    )
    throw && !report.valid && _throw_invalid_indicator_resolution(:check_injective_hull, issues)
    return report
end

function check_injective_hull(E0::PModule, iota::PMorphism, gens; throw::Bool=false)
    return check_injective_hull(InjectiveHullResult(E0, iota, gens, false, false); throw=throw)
end

function check_resolution(res::UpsetResolutionResult; throw::Bool=false)
    issues = String[]
    for (a, F) in enumerate(res.presentations)
        rep = check_upset_presentation(F)
        rep.valid || append!(issues, "degree $a presentation: " .* rep.issues)
    end
    try
        verify_upset_resolution(res.presentations, res.differentials)
    catch err
        push!(issues, sprint(showerror, err))
    end
    report = _indicator_resolution_report(
        :upset_resolution,
        isempty(issues);
        side=:upset,
        field=res.source_module.field,
        nvertices=nvertices(res.source_module.Q),
        resolution_length=length(res.differentials),
        generator_counts=Tuple(length(F.U0) for F in res.presentations),
        issues=issues,
    )
    throw && !report.valid && _throw_invalid_indicator_resolution(:check_resolution, issues)
    return report
end

function check_resolution(res::DownsetResolutionResult; throw::Bool=false)
    issues = String[]
    for (b, E) in enumerate(res.presentations)
        rep = check_downset_copresentation(E)
        rep.valid || append!(issues, "degree $b copresentation: " .* rep.issues)
    end
    try
        verify_downset_resolution(res.presentations, res.differentials)
    catch err
        push!(issues, sprint(showerror, err))
    end
    report = _indicator_resolution_report(
        :downset_resolution,
        isempty(issues);
        side=:downset,
        field=res.source_module.field,
        nvertices=nvertices(res.source_module.Q),
        resolution_length=length(res.differentials),
        generator_counts=Tuple(length(E.D0) for E in res.presentations),
        issues=issues,
    )
    throw && !report.valid && _throw_invalid_indicator_resolution(:check_resolution, issues)
    return report
end

function check_resolution(res::IndicatorResolutionsResult; throw::Bool=false)
    up = check_resolution(res.upset)
    down = check_resolution(res.downset)
    issues = String[]
    up.valid || append!(issues, "projective side: " .* up.issues)
    down.valid || append!(issues, "injective side: " .* down.issues)
    report = _indicator_resolution_report(
        :indicator_resolutions,
        isempty(issues);
        projective_valid=up.valid,
        injective_valid=down.valid,
        issues=issues,
    )
    throw && !report.valid && _throw_invalid_indicator_resolution(:check_resolution, issues)
    return report
end

function check_fringe_presentation(H::FiniteFringe.FringeModule; source::Union{Nothing,PModule}=nothing, throw::Bool=false)
    issues = String[]
    rep = FiniteFringe.check_fringe_module(H)
    rep.valid || append!(issues, rep.issues)
    if source !== nothing
        M = pmodule_from_fringe(H)
        M.dims == source.dims || push!(issues, "converted fringe presentation must match source module stalk dimensions.")
        M.edge_maps == source.edge_maps || push!(issues, "converted fringe presentation must match source module structure maps.")
    end
    report = _indicator_resolution_report(
        :fringe_presentation,
        isempty(issues);
        field=FiniteFringe.field(H),
        nvertices=nvertices(H.P),
        ngenerators=FiniteFringe.ngenerators(H),
        nrelations=FiniteFringe.nrelations(H),
        has_source_module=source !== nothing,
        issues=issues,
    )
    throw && !report.valid && _throw_invalid_indicator_resolution(:check_fringe_presentation, issues)
    return report
end

function check_fringe_presentation(M::PModule; throw::Bool=false)
    return check_fringe_presentation(fringe_presentation(M); source=M, throw=throw)
end

mutable struct _ResolutionWorkspace{K}
    I_chunks::Vector{Vector{Int}}
    J_chunks::Vector{Vector{Int}}
    V_chunks::Vector{Vector{K}}
    I::Vector{Int}
    J::Vector{Int}
    V::Vector{K}
    # SparseArrays.sparse! scratch storage.
    klasttouch::Vector{Int}
    csrrowptr::Vector{Int}
    csrcolval::Vector{Int}
    csrnzval::Vector{K}
    # A chunk owns the queries and values for one stalk at a time.
    pairs::Vector{Vector{Tuple{Int,Int}}}
    maps::Vector{Vector{Matrix{K}}}
    kernel_vertex_cache::Vector{_VertexIncrementalCacheEntry{K}}
end

@inline function _new_resolution_workspace(::Type{K}) where {K}
    nt = max(1, Threads.nthreads())
    return _ResolutionWorkspace{K}(
        [Int[] for _ in 1:nt],
        [Int[] for _ in 1:nt],
        [K[] for _ in 1:nt],
        Int[],
        Int[],
        K[],
        Int[],
        Int[],
        Int[],
        K[],
        [Tuple{Int,Int}[] for _ in 1:nt],
        [Matrix{K}[] for _ in 1:nt],
        _VertexIncrementalCacheEntry{K}[],
    )
end

function _workspace_prepare!(ws::_ResolutionWorkspace)
    empty!(ws.I)
    empty!(ws.J)
    empty!(ws.V)
    for t in 1:length(ws.I_chunks)
        empty!(ws.I_chunks[t])
        empty!(ws.J_chunks[t])
        empty!(ws.V_chunks[t])
    end
    foreach(empty!, ws.pairs)
    foreach(empty!, ws.maps)
    fill!(ws.kernel_vertex_cache, nothing)
    return ws
end

include("indicator_resolutions/resolution_steps.jl")
include("indicator_resolutions/generator_matrices.jl")

const _UpsetPrefixState{K} = _ResolutionState{K,_ProjectiveGeneratorPlan,SparseMatrixCSC{K,Int}}

mutable struct _IndicatorPrefixFamily{K}
    upset_locks::Vector{Base.ReentrantLock}
    upset_shards::Vector{IdDict{PModule{K},_UpsetPrefixState{K}}}
end

@inline function _new_indicator_prefix_family(::Type{K}) where {K}
    nshards = INDICATOR_PREFIX_CACHE_SHARDS[]
    return _IndicatorPrefixFamily{K}(
        [Base.ReentrantLock() for _ in 1:nshards],
        [IdDict{PModule{K},_UpsetPrefixState{K}}() for _ in 1:nshards],
    )
end

function _indicator_prefix_family(::Type{K}) where {K}
    Base.lock(_INDICATOR_PREFIX_FAMILY_LOCK)
    try
        fam = get(_INDICATOR_PREFIX_FAMILIES, K, nothing)
        if fam === nothing
            fam = _new_indicator_prefix_family(K)
            _INDICATOR_PREFIX_FAMILIES[K] = fam
        end
        return fam::_IndicatorPrefixFamily{K}
    finally
        Base.unlock(_INDICATOR_PREFIX_FAMILY_LOCK)
    end
end

function _clear_indicator_prefix_caches!()
    Base.lock(_INDICATOR_PREFIX_FAMILY_LOCK)
    try
        for fam_any in values(_INDICATOR_PREFIX_FAMILIES)
            fam = fam_any
            for i in eachindex(fam.upset_shards)
                Base.lock(fam.upset_locks[i])
                try
                    empty!(fam.upset_shards[i])
                finally
                    Base.unlock(fam.upset_locks[i])
                end
            end
        end
    finally
        Base.unlock(_INDICATOR_PREFIX_FAMILY_LOCK)
    end
    return nothing
end

@inline function _upset_prefix_steps(M::PModule{K}) where {K}
    fam = _indicator_prefix_family(K)
    idx = _indicator_shard_index(M, length(fam.upset_shards))
    Base.lock(fam.upset_locks[idx])
    try
        st = get(fam.upset_shards[idx], M, nothing)
        st === nothing && return 0
        return length(st.differentials)
    finally
        Base.unlock(fam.upset_locks[idx])
    end
end

id_morphism(H::FiniteFringe.FringeModule{K}) where {K} =
    id_morphism(pmodule_from_fringe(H))

@inline function _indicator_use_threads(
    requested::Bool,
    nverts::Int,
    total_dims::Int,
    expected_work::Int,
)
    requested || return false
    Threads.nthreads() > 1 || return false
    nverts >= INDICATOR_THREADS_MIN_VERTICES[] || return false
    total_dims >= INDICATOR_THREADS_MIN_TOTAL_DIMS[] || return false
    expected_work >= INDICATOR_THREADS_MIN_WORK[] || return false
    return true
end

@inline function _indicator_cache_admit_locked!(
    cache::ResolutionCache,
    key::ResolutionKey3,
    val,
)::Bool
    # Explicit resolution caches have strict reuse semantics: once the caller
    # asks for caching, indicator-resolution payloads are admitted immediately.
    _ = cache
    _ = key
    _ = val
    return true
end

@inline function _indicator_primary_dict(cache::ResolutionCache, ::Type{R}) where {R}
    cache.indicator_primary_type === R || return nothing
    return cache.indicator_primary::Dict{ResolutionKey3,R}
end

@inline function _ensure_indicator_primary_locked!(cache::ResolutionCache, ::Type{R}) where {R}
    if cache.indicator_primary_type === nothing && isempty(cache.indicator)
        cache.indicator_primary_type = R
        cache.indicator_primary = Dict{ResolutionKey3,R}()
    end
    return _indicator_primary_dict(cache, R)
end

@inline function _resolution_cache_indicator_get(cache::ResolutionCache, key::ResolutionKey3, ::Type{R}) where {R}
    Base.lock(cache.lock)
    try
        primary_type = cache.indicator_primary_type
        if primary_type !== nothing && primary_type <: R
            value = get(cache.indicator_primary, key, nothing)
            value === nothing || return value::R
        end
        value = get(cache.indicator, key, nothing)
        return value === nothing ? nothing : value.value::R
    finally
        Base.unlock(cache.lock)
    end
end

@inline function _resolution_cache_indicator_store!(cache::ResolutionCache, key::ResolutionKey3, val::R) where {R}
    Base.lock(cache.lock)
    try
        primary = _ensure_indicator_primary_locked!(cache, R)
        if primary !== nothing
            extant = get(primary, key, nothing)
            extant === nothing || return extant
            _indicator_cache_admit_locked!(cache, key, val) || return val
            primary[key] = val
            return val
        end
        extant = get(cache.indicator, key, nothing)
        extant === nothing || return extant.value::R
        _indicator_cache_admit_locked!(cache, key, val) || return val
        cache.indicator[key] = IndicatorResolutionPayload(val)
        return val
    finally
        Base.unlock(cache.lock)
    end
end

# ----------------------- from FringeModule to PModule ----------------------------

@inline function _active_summands_per_vertex(summands, n::Int)
    out = [Int[] for _ in 1:n]
    @inbounds for idx in eachindex(summands)
        mask = summands[idx].mask
        for q in 1:n
            mask[q] && push!(out[q], idx)
        end
    end
    return out
end

struct _FringeFiberImageDescriptor{K,F}
    rows::Vector{Int}
    basis::Matrix{K}
    rhs_rows::Vector{Int}
    factor::F
end

function _build_fringe_fiber_descriptor(rows, phi_q::AbstractMatrix{K}) where {K}
    image = isempty(phi_q) ? zeros(K, length(rows), 0) : FieldLinAlg.colspace(phi_q)
    basis = convert(Matrix{K}, image)
    use_factor = size(basis, 2) > 0 && _indicator_use_target_factor_plan(length(rows), size(basis, 2))
    factor = use_factor ? FieldLinAlg.native_factor(basis) : nothing
    rhs_rows = factor === nothing ? rows : rows[factor.rows]
    T = FieldLinAlg.native_factor_type(K)
    return _FringeFiberImageDescriptor{K,Union{Nothing,T}}(rows, basis, rhs_rows, factor)
end

@inline function _project_rows_to_vertex!(
    Im::Matrix{K},
    Bu::AbstractMatrix{K},
    rows_u::Vector{Int},
    rows_v::Vector{Int},
) where {K}
    rows_u === rows_v && return copyto!(Im, Bu)
    i = 1
    j = 1
    nv = length(rows_v)
    nu = length(rows_u)
    @inbounds while i <= nv && j <= nu
        rv = rows_v[i]
        ru = rows_u[j]
        if ru == rv
            copyto!(view(Im, i, :), view(Bu, j, :))
            i += 1
            j += 1
        elseif ru < rv
            j += 1
        else
            error("_project_rows_to_vertex!: projection rows mismatch")
        end
    end
    i > nv || error("_project_rows_to_vertex!: projection rows mismatch")
    return Im
end

@inline function _row_projection_slots(
    rows_src::Vector{Int},
    rows_tgt::Vector{Int},
)
    nt = length(rows_tgt)
    slots = Vector{Int}(undef, nt)
    nt <= 1 || issorted(rows_tgt) || return _row_projection_slots_unsorted(rows_src, rows_tgt, slots)
    i = 1
    j = 1
    ns = length(rows_src)
    @inbounds while i <= nt && j <= ns
        rt = rows_tgt[i]
        rs = rows_src[j]
        if rt == rs
            slots[i] = j
            i += 1
            j += 1
        elseif rs < rt
            j += 1
        else
            error("_row_projection_slots: target row missing from source row set")
        end
    end
    i > nt || error("_row_projection_slots: target row missing from source row set")
    return slots
end

@inline function _row_projection_slots_unsorted(
    rows_src::Vector{Int},
    rows_tgt::Vector{Int},
    slots::Vector{Int},
)
    @inbounds for i in eachindex(rows_tgt)
        rt = rows_tgt[i]
        j = searchsortedfirst(rows_src, rt)
        (j <= length(rows_src) && rows_src[j] == rt) ||
            error("_row_projection_slots: target row missing from source row set")
        slots[i] = j
    end
    return slots
end

@inline function _project_rows_by_slots!(
    Im::Matrix{K},
    Bu::AbstractMatrix{K},
    slots::Vector{Int},
) where {K}
    @inbounds for i in eachindex(slots)
        copyto!(view(Im, i, :), view(Bu, slots[i], :))
    end
    return Im
end

# A projection plan with a factor already selects exactly the rows of
# the inverse minor. Other plans retain all rows for a checked solve.
function _indicator_cover_map_from_basis(Bu, Bv, slots, factor)
    factor === nothing || return FieldLinAlg.apply_inverse_minor(factor, Bu, slots)
    rhs = Matrix{eltype(Bu)}(undef, length(slots), size(Bu, 2))
    _project_rows_by_slots!(rhs, Bu, slots)
    return FieldLinAlg.solve_fullcolumn(Bv, rhs)
end

function _restricted_diagram(H::FiniteFringe.FringeModule{K}, P, labels) where {K}
    U = [FiniteFringe.Upset(P, BitVector(u.mask[labels])) for u in H.U]
    D = [FiniteFringe.Downset(P, BitVector(d.mask[labels])) for d in H.D]
    restricted = FiniteFringe.FringeModule(P, U, D, H.phi)
    return pmodule_from_fringe(restricted)
end

"""
    pmodule_from_fringe(H::FiniteFringe.FringeModule{K})
Return an internal `PModule{K}` whose fibers and structure maps are induced by the
fringe presentation `phi : oplus k[U_i] to oplus k[D_j]` (Defs. 3.16-3.17).
Implementation: M_q = im(phi_q) inside E_q; along a cover u<v the map is the restriction
E_u to E_v followed by projection to M_v.
"""
pmodule_from_fringe(H::FiniteFringe.FringeModule) = _fringe_image(H)

function _fringe_image(H::FiniteFringe.FringeModule{K}; embeddings=nothing) where {K}
    Q = H.P
    n = nvertices(Q)
    build_cache!(Q; cover=true)
    cc = _get_cover_cache(Q)
    active_U = _active_summands_per_vertex(H.U, n)
    active_D = _active_summands_per_vertex(H.D, n)
    preds = [_preds(cc, v) for v in 1:n]
    succs = [_succs(cc, u) for u in 1:n]

    # Basis/factor descriptor for each fiber image M_q = im(phi_q) inside E_q.
    T = FieldLinAlg.native_factor_type(K)
    descs = Vector{_FringeFiberImageDescriptor{K,Union{Nothing,T}}}(undef, n)
    dims = zeros(Int, n)
    for q in 1:n
        cols = active_U[q]
        rows = active_D[q]
        desc = _build_fringe_fiber_descriptor(rows, view(H.phi, rows, cols))
        descs[q] = desc
        dims[q] = size(desc.basis, 2)
    end

    # The same image bases determine transport from a presented module.
    embeddings === nothing || append!(embeddings, (d.basis for d in descs))

    # Project onto the target rows once per edge, in cover order.
    maps = _outgoing_cover_maps(Matrix{K}, succs) do u, v, _
        (dims[u] == 0 || dims[v] == 0) && return zeros(K, dims[v], dims[u])
        src, dst = descs[u], descs[v]
        slots = _row_projection_slots(src.rows, dst.rhs_rows)
        return _indicator_cover_map_from_basis(src.basis, dst.basis, slots, dst.factor)
    end
    store = CoverEdgeMapStore{K,Matrix{K}}(cc, preds, succs, maps; outgoing=true)
    return PModule{K}(Q, dims, store)
end

include("indicator_resolutions/presentation_inspection.jl")

# -------------------------- projective cover (Def. 6.4.1) --------------------------

@inline function _colspace_union_incremental(
    nrows::Int,
    mats,
    ::Type{K},
) where {K}
    basis = zeros(K, nrows, 0)
    @inbounds for A in mats
        ncols = size(A, 2)
        ncols == 0 && continue
        if size(basis, 2) == 0
            basis = FieldLinAlg.colspace(A)
        else
            merged = Matrix{K}(undef, nrows, size(basis, 2) + ncols)
            @views merged[:, 1:size(basis, 2)] .= basis
            @views merged[:, size(basis, 2)+1:end] .= A
            basis = FieldLinAlg.colspace(merged)
        end
        size(basis, 2) == nrows && return basis
    end
    return basis
end

@inline function _colspace_union_dense(
    nrows::Int,
    total_cols::Int,
    mats,
    ::Type{K},
) where {K}
    total_cols == 0 && return zeros(K, nrows, 0)
    merged = Matrix{K}(undef, nrows, total_cols)
    offset = 0
    @inbounds for A in mats
        ncols = size(A, 2)
        ncols == 0 && continue
        @views merged[:, offset + 1:offset + ncols] .= A
        offset += ncols
    end
    offset == total_cols || error("_colspace_union_dense: total_cols mismatch")
    return FieldLinAlg.colspace(merged)
end

"Incoming image at v from immediate predecessors; basis matrix with K columns."
function _incoming_image_basis(M::PModule{K}, v::Int; cache::Union{Nothing,CoverCache}=nothing) where {K}
    field = M.field
    dv = M.dims[v]
    pv = M.edge_maps.preds[v]
    maps = M.edge_maps.maps_from_pred[v]

    if dv == 0 || isempty(pv)
        return zeros(K, dv, 0)
    end

    tot = 0
    @inbounds for u in pv
        tot += M.dims[u]
    end
    if tot == 0
        return zeros(K, dv, 0)
    end

    if length(pv) == 1
        return FieldLinAlg.colspace(maps[1])
    end

    if !_indicator_use_incremental_union(field, dv, tot, length(pv))
        return _colspace_union_dense(dv, tot, maps, K)
    end

    return _colspace_union_incremental(dv, maps, K)
end

"""
    projective_cover(M::PModule{K}; output=:full) -> ProjectiveCoverResult
    projective_cover(M::PModule{K}; output=:summary) -> NamedTuple

Build the one-step projective cover of `M`.

Mathematically, this constructs a projective module `F_0` together with an
augmentation `F_0 -> M` that presents the first stage of an upset/projective
resolution.

The returned [`ProjectiveCoverResult`](@ref) stores:
- the covering module `F_0`,
- the augmentation `F_0 -> M`,
- generator data, exposed lazily by default.

The result iterates as `(F0, pi0, gens_at)` for compatibility with tuple
destructuring. Internal callers may pass `materialize_gens=false` to receive the
packed `_ProjectiveGeneratorPlan` inside the result rather than the lazy public
wrapper.

Use `output=:summary` for the cheap/default inspection path when you only want:
- the side (`:projective`),
- field/poset metadata,
- generator counts,
- storage/laziness information.

Use `output=:full` when you actually need the cover module, augmentation map, or
generator wrapper for further computation. Full materialization is appropriate
for algebraic follow-up work; summary output is appropriate for notebook/REPL
exploration.
"""
function projective_cover(M::PModule{K};
                          cache::Union{Nothing,CoverCache}=nothing,
                          map_memo::Union{Nothing,AbstractVector{Union{Nothing,Matrix{K}}}}=nothing,
                          workspace::Union{Nothing,_ResolutionWorkspace{K}}=nothing,
                          materialize_gens::Bool=true,
                          output::Symbol=:full,
                          threads::Bool = (Threads.nthreads() > 1)) where {K}
    Q = M.Q
    n = nvertices(Q)
    build_cache!(Q; cover=true, updown=true)
    cc = cache === nothing ? _get_cover_cache(Q) : cache
    total_dims = sum(M.dims)
    expected_work = max(1, cc.nedges) * max(1, total_dims)
    threaded = _indicator_use_threads(threads, n, total_dims, expected_work)

    # Choose a basis modulo the incoming image at each vertex.
    chosen_at = Vector{Vector{Int}}(undef, n)
    _foreach_workchunk(n; threads=threaded) do indices, _
        for v in indices
            image = _incoming_image_basis(M, v; cache=cc)
            chosen_at[v] = FieldLinAlg.complement_indices(image)
        end
    end
    plan = _projective_plan(Q, chosen_at)
    F0 = _generator_module(M, plan, cc; threaded)
    comps = _generator_components(M, plan, chosen_at, cc, map_memo, workspace, threaded)
    pi0 = PMorphism(F0, M, comps)
    gens = materialize_gens ? ProjectiveGenerators(plan) : plan
    result = ProjectiveCoverResult(F0, pi0, gens, false, false)
    return _indicator_resolution_with_output(:projective_cover, result, cover_summary, output)
end

# Basis of the "socle" at vertex u: kernel of the stacked outgoing map
# M_u to oplus_{u<v} M_v along cover edges u < v.
# Columns of the returned matrix span soc(M)_u subseteq M_u.
function _socle_basis(M::PModule{K}, u::Int; cache::Union{Nothing,CoverCache}=nothing) where {K}
    field = M.field
    cc = (cache === nothing ? _get_cover_cache(M.Q) : cache)
    su = _succs(cc, u)
    du = M.dims[u]

    if isempty(su) || du == 0
        return eye(field, du)
    end

    # Build the stacked outgoing map A : M_u -> (direct sum over cover successors).
    # A has size (sum_v dim(M_v)) x dim(M_u).
    tot = 0
    @inbounds for j in eachindex(su)
        tot += M.dims[su[j]]
    end
    if tot == 0
        # No nonzero target fibers; outgoing map is zero, so socle is all of M_u.
        return eye(field, du)
    end
    S = _outgoing_span_basis(M, u; cache=cc)
    size(S, 1) == 0 && return eye(field, du)
    return FieldLinAlg.nullspace(S)  # columns span the socle at u
end

function _socle_coordinates(M::PModule{K}, u, cc, reuse) where {K}
    previous = reuse === nothing ? nothing : reuse.previous
    if previous !== nothing && previous.Q === M.Q && previous.dims[u] == M.dims[u] &&
       previous.edge_maps.maps_to_succ[u] == M.edge_maps.maps_to_succ[u]
        return reuse.coordinates[u]
    end
    S = _socle_basis(M, u; cache=cc)
    return size(S,2) == 0 ? zeros(K, 0, M.dims[u]) : FieldLinAlg.left_inverse(S)
end

# Build the injective (downset) hull:  iota : M into E  where
# E is a direct sum of principal downsets with multiplicities = socle dimensions.
# Also return the generator labels as (u, j) with u the vertex and j the column.
function _injective_hull(M::PModule{K};
                         cache::Union{Nothing,CoverCache}=nothing,
                         map_memo::Union{Nothing,AbstractVector{Union{Nothing,Matrix{K}}}}=nothing,
                         workspace::Union{Nothing,_ResolutionWorkspace{K}}=nothing,
                         support_vertices::Union{Nothing,Vector{Int}}=nothing,
                         reuse_cache::Union{Nothing,_InjectiveHullReuseCache{K}}=nothing,
                         materialize_gens::Bool=true,
                         threads::Bool = (Threads.nthreads() > 1)) where {K}
    Q = M.Q
    n = nvertices(Q)
    build_cache!(Q; cover=true, updown=true)
    cc = cache === nothing ? _get_cover_cache(Q) : cache
    total_dims = sum(M.dims)
    expected_work = max(1, cc.nedges) * max(1, total_dims)
    threaded = _indicator_use_threads(threads, n, total_dims, expected_work)

    support = support_vertices === nothing ? _nonzero_dim_vertices(M.dims) : support_vertices
    Linv = [zeros(K, 0, d) for d in M.dims]
    _foreach_workchunk(length(support); threads=threaded) do indices, _
        for i in indices
            u = support[i]
            Linv[u] = _socle_coordinates(M, u, cc, reuse_cache)
        end
    end
    if reuse_cache !== nothing
        reuse_cache.previous = M
        reuse_cache.coordinates = Linv
    end
    plan = _injective_plan(Q, [size(L, 1) for L in Linv])
    E = _generator_module(M, plan, cc; threaded)
    comps = _generator_components(M, plan, Linv, cc, map_memo, workspace, threaded)
    iota = PMorphism(M, E, comps)

    return E, iota, materialize_gens ? InjectiveGenerators(plan) : plan
end

"""
    injective_hull(M::PModule{K}; cache=nothing, output=:full, threads=(Threads.nthreads() > 1))
        -> InjectiveHullResult
    injective_hull(M::PModule{K}; cache=nothing, output=:summary, threads=(Threads.nthreads() > 1))
        -> NamedTuple

Build the one-step injective hull `M -> E`.

Mathematically, this constructs an injective module `E^0` together with a
coaugmentation `M -> E^0` that begins the downset/injective resolution of `M`.

The returned [`InjectiveHullResult`](@ref) stores:
- the hull module `E^0`,
- the coaugmentation `M -> E^0`,
- generator data, exposed lazily by default.

The result iterates as `(E, iota, gens_at_E)` for compatibility with tuple
destructuring. Internal callers that need the packed `_InjectiveGeneratorPlan`
should call [`_injective_hull`](@ref) directly with `materialize_gens=false`.

Use `output=:summary` for the cheap/default inspection path when you only want:
- the side (`:injective`),
- field/poset metadata,
- generator counts,
- storage/laziness information.

Use `output=:full` when you need the hull module, coaugmentation map, or lazy
generator wrapper for further algebraic work. Summary output is for inspection;
full output is for computation.
"""
function injective_hull(
    M::PModule{K};
    cache::Union{Nothing,CoverCache}=nothing,
    map_memo::Union{Nothing,AbstractVector{Union{Nothing,Matrix{K}}}}=nothing,
    workspace::Union{Nothing,_ResolutionWorkspace{K}}=nothing,
    output::Symbol=:full,
    threads::Bool=(Threads.nthreads() > 1),
) where {K}
    E, iota, gens = _injective_hull(M; cache=cache, map_memo=map_memo, workspace=workspace, threads=threads)
    result = InjectiveHullResult(E, iota, gens, false, false)
    return _indicator_resolution_with_output(:injective_hull, result, hull_summary, output)
end

"""
    upset_presentation_one_step(Hfringe::FringeModule)
Compute the one-step upset presentation (Def. 6.4.1):
    F1 --d1--> F0 --pi0-->> M,
and return the lightweight wrapper `UpsetPresentation{K}(P, U0, U1, delta, H)`.
"""
function upset_presentation_one_step(H::FiniteFringe.FringeModule{K}) where {K}
    F = first(upset_resolution(H; maxlen=1).presentations)
    return UpsetPresentation{K}(F.P, F.U0, F.U1, F.delta, H)
end

"Outgoing coimage at u to immediate successors; basis for the span of maps M_u to oplus_{u<v} M_v."
function _outgoing_span_basis(M::PModule{K}, u::Int; cache::Union{Nothing,CoverCache}=nothing) where {K}
    field = M.field
    cc = (cache === nothing ? _get_cover_cache(M.Q) : cache)
    su = _succs(cc, u)
    du = M.dims[u]

    if isempty(su) || du == 0
        return zeros(K, 0, du)
    end

    # Stack outgoing maps B : M_u -> (direct sum over cover successors).
    tot = 0
    @inbounds for j in eachindex(su)
        tot += M.dims[su[j]]
    end
    if tot == 0
        return zeros(K, 0, du)
    end
    maps_u = M.edge_maps.maps_to_succ[u]
    if length(su) == 1
        A = maps_u[1]
        return size(A, 1) == 0 ? zeros(K, 0, du) :
               transpose(FieldLinAlg.colspace(transpose(A)))
    end
    cols = (transpose(A) for A in maps_u)
    if !_indicator_use_incremental_union(field, du, tot, length(su), Val(:downset))
        return transpose(_colspace_union_dense(du, tot, cols, K))
    end
    return transpose(_colspace_union_incremental(du, cols, K))
end

"""
    downset_copresentation_one_step(H::FringeModule)

Return the first downset copresentation of H, retaining H as its source.
The differential goes from the injective hull to the hull of its cokernel.
"""
function downset_copresentation_one_step(H::FiniteFringe.FringeModule{K}) where {K}
    E = first(downset_resolution(H; maxlen=1).presentations)
    return DownsetCopresentation{K}(E.P, E.D0, E.D1, E.rho, H)
end

"""
    prune_zero_relations(F::UpsetPresentation{K}) -> UpsetPresentation{K}

Remove rows of `delta` that are identically zero (redundant relations) and drop the
corresponding entries of `U1`. The cokernel is unchanged.
"""
function prune_zero_relations(F::UpsetPresentation{K}) where {K}
    m1, m0 = size(F.delta)
    keep = trues(m1)
    # mark zero rows
    rows, _, _ = findnz(F.delta)
    seen = falses(m1); @inbounds for r in rows; seen[r] = true; end
    @inbounds for r in 1:m1
        if !seen[r]; keep[r] = false; end
    end
    new_U1 = [F.U1[i] for i in 1:m1 if keep[i]]
    new_delta = F.delta[keep, :]
    UpsetPresentation{K}(F.P, F.U0, new_U1, new_delta, F.H)
end

"""
    cancel_isolated_unit_pairs(F::UpsetPresentation{K}) -> UpsetPresentation{K}

Iteratively cancels isolated nonzero entries `delta[theta,lambda]` for which:
  * the theta-th row has exactly that one nonzero,
  * the lambda-th column has exactly that one nonzero, and
  * U1[theta] == U0[lambda] as Upsets (principal upsets match).

Each cancellation removes one generator in U0 and one relation in U1 without
changing the cokernel.
"""
function cancel_isolated_unit_pairs(F::UpsetPresentation{K}) where {K}
    P, U0, U1, Delta = F.P, F.U0, F.U1, F.delta
    while true
        m1, m0 = size(Delta)
        rows, cols, _ = findnz(Delta)
        # count nonzeros per row/col
        rcount = zeros(Int, m1)
        ccount = zeros(Int, m0)
        @inbounds for k in eachindex(rows)
            rcount[rows[k]] += 1; ccount[cols[k]] += 1
        end
        # search an isolated pair with matching principal upsets
        found = false
        theta = 0; lambda = 0
        @inbounds for k in eachindex(rows)
            r = rows[k]; c = cols[k]
            if rcount[r] == 1 && ccount[c] == 1
                # require identical principal upsets
                if U1[r].P === U0[c].P && U1[r].mask == U0[c].mask
                    theta, lambda = r, c; found = true; break
                end
            end
        end
        if !found; break; end
        # remove row theta and column lambda
        keep_rows = trues(m1); keep_rows[theta] = false
        keep_cols = trues(m0); keep_cols[lambda] = false
        U1 = [U1[i] for i in 1:m1 if keep_rows[i]]
        U0 = [U0[j] for j in 1:m0 if keep_cols[j]]
        Delta = Delta[keep_rows, keep_cols]
    end
    UpsetPresentation{K}(P, U0, U1, Delta, F.H)
end

"""
    minimal_upset_presentation_one_step(H::FiniteFringe.FringeModule)
        -> UpsetPresentation{K}

Build a one-step upset presentation and apply safe minimality passes:
1) drop zero relations; 2) cancel isolated isomorphism pairs.
"""
function minimal_upset_presentation_one_step(H::FiniteFringe.FringeModule{K}) where {K}
    F = upset_presentation_one_step(H)
    F = prune_zero_relations(F)
    F = cancel_isolated_unit_pairs(F)
    return F
end

"""
    prune_unused_targets(E::DownsetCopresentation{K}) -> DownsetCopresentation{K}

Drop rows of `rho` that are identically zero (unused target summands in E^1). The kernel is unchanged.
"""
function prune_unused_targets(E::DownsetCopresentation{K}) where {K}
    m1, m0 = size(E.rho)
    keep = trues(m1)
    rows, _, _ = findnz(E.rho)
    seen = falses(m1); @inbounds for r in rows; seen[r] = true; end
    @inbounds for r in 1:m1
        if !seen[r]; keep[r] = false; end
    end
    new_D1 = [E.D1[i] for i in 1:m1 if keep[i]]
    new_rho = E.rho[keep, :]
    DownsetCopresentation{K}(E.P, E.D0, new_D1, new_rho, E.H)
end

"""
    cancel_isolated_unit_pairs(E::DownsetCopresentation{K}) -> DownsetCopresentation{K}

Iteratively cancels isolated nonzero entries `rho[theta,lambda]` with matching principal downsets
(D1[theta] == D0[lambda]) and unique in their row/column.
"""
function cancel_isolated_unit_pairs(E::DownsetCopresentation{K}) where {K}
    P, D0, D1, R = E.P, E.D0, E.D1, E.rho
    while true
        m1, m0 = size(R)
        rows, cols, _ = findnz(R)
        rcount = zeros(Int, m1)
        ccount = zeros(Int, m0)
        @inbounds for k in eachindex(rows)
            rcount[rows[k]] += 1; ccount[cols[k]] += 1
        end
        found = false; theta = 0; lambda = 0
        @inbounds for k in eachindex(rows)
            r = rows[k]; c = cols[k]
            if rcount[r] == 1 && ccount[c] == 1
                if D1[r].P === D0[c].P && D1[r].mask == D0[c].mask
                    theta, lambda = r, c; found = true; break
                end
            end
        end
        if !found; break; end
        keep_rows = trues(m1); keep_rows[theta] = false
        keep_cols = trues(m0); keep_cols[lambda] = false
        D1 = [D1[i] for i in 1:m1 if keep_rows[i]]
        D0 = [D0[j] for j in 1:m0 if keep_cols[j]]
        R = R[keep_rows, keep_cols]
    end
    DownsetCopresentation{K}(P, D0, D1, R, E.H)
end

"""
    minimal_downset_copresentation_one_step(H::FiniteFringe.FringeModule)
        -> DownsetCopresentation{K}

Build a one-step downset copresentation and apply safe minimality passes:
1) drop zero target rows; 2) cancel isolated isomorphism pairs.
"""
function minimal_downset_copresentation_one_step(H::FiniteFringe.FringeModule)
    E = downset_copresentation_one_step(H)
    E = prune_unused_targets(E)
    E = cancel_isolated_unit_pairs(E)
    return E
end

# The matrix of a fringe or flange is the composite of the projective
# cover and the injective hull. Read each column at its generator vertex.
function _fringe_coordinates(M::PModule{K}) where {K}
    workspace = _new_resolution_workspace(K)
    _, cover, sources = projective_cover(M; workspace, materialize_gens=false)
    _, hull, targets = _injective_hull(M; workspace, materialize_gens=false)
    phi = _generator_matrix(sources, targets, (hull, cover), workspace; transpose_result=true)
    return (; sources, targets, phi, embedding=hull.comps)
end

function _fringe_presentation_scalar(M::PModule; with_embedding::Bool=false)
    c = _fringe_coordinates(M)
    U = _principal_upsets_from_plan(M.Q, c.sources)
    D = _principal_downsets_from_plan(M.Q, c.targets)
    H = FiniteFringe.FringeModule(M.Q, U, D, c.phi)
    return with_embedding ? (H, c.embedding) : H
end

# The old and new stalks embed into the same active injective summands.
# Solve in those coordinates while the image bases are available.
function _coarsened_image(H::FiniteFringe.FringeModule{K},g,embedding) where {K}
    embedding === nothing && return pmodule_from_fringe(H), (labels=copy(g),)
    images = Matrix{K}[]
    M = _fringe_image(H;embeddings=images)
    bases = Matrix{K}[]
    for (i,j) in enumerate(g)
        X,Y = images[j],embedding[i]
        size(X) == size(Y) || throw(DimensionMismatch("coarsening changed the image at $i"))
        push!(bases, size(X,2)==0 ? zeros(K,0,0) :
              FieldLinAlg.solve_fullcolumn(X,Y;cache=false))
    end
    return M,(labels=copy(g),bases=bases)
end

"""
    fringe_presentation(M::PModule)

Construct a canonical fringe presentation whose image recovers `M`.
"""
function fringe_presentation(M::PModule{K}) where {K}
    return _fringe_presentation_scalar(M)
end

include("indicator_resolutions/indicator_results.jl")

"""
    upset_resolution(M; maxlen=nothing, output=:full)

Compute the projective indicator resolution of a poset module or fringe
presentation. With `maxlen=0` the result contains the initial term and
augmentation. A positive limit counts differentials. With `nothing` the
resolution continues until the next term vanishes. There is no zero padding.

The returned [`UpsetResolutionResult`](@ref) stores presentations, generator
labels and differentials in degree order. Pass `output=:summary` to return
only metadata, including the generator counts.
"""
function upset_resolution(M::PModule{K};
                          maxlen::Union{Int,Nothing}=nothing,
                          output::Symbol=:full,
                          cache::Union{Nothing,CoverCache}=nothing,
                          map_memo::Union{Nothing,AbstractVector{Union{Nothing,Matrix{K}}}}=nothing,
                          map_memo_pool::Union{Nothing,IdDict{Any,Vector{Union{Nothing,Matrix{K}}}}}=nothing,
                          workspace::Union{Nothing,_ResolutionWorkspace{K}}=nothing,
                          threads::Bool = (Threads.nthreads() > 1)) where {K}
    result = _indicator_resolution(Val(:upset), M, maxlen, threads;
                                   cache, map_memo, map_memo_pool, workspace)
    return _indicator_resolution_with_output(:upset_resolution, result, resolution_summary, output)
end

upset_resolution(H::FiniteFringe.FringeModule; kwargs...) =
    upset_resolution(pmodule_from_fringe(H); kwargs...)

# ---------------------------- downset resolution ------------------------------

"""
    downset_resolution(M; maxlen=nothing, output=:full)

Compute the injective indicator resolution of a poset module or fringe
presentation. With `maxlen=0` the result contains the initial term and
coaugmentation. A positive limit counts differentials. With `nothing` the
resolution continues until the next term vanishes. There is no zero padding.

The returned [`DownsetResolutionResult`](@ref) stores copresentations, generator
labels and differentials in degree order. Pass `output=:summary` to return
only metadata, including the generator counts.
"""
function downset_resolution(M::PModule{K};
                            maxlen::Union{Int,Nothing}=nothing,
                            output::Symbol=:full,
                            cache::Union{Nothing,CoverCache}=nothing,
                            map_memo::Union{Nothing,AbstractVector{Union{Nothing,Matrix{K}}}}=nothing,
                            map_memo_pool::Union{Nothing,IdDict{Any,Vector{Union{Nothing,Matrix{K}}}}}=nothing,
                            workspace::Union{Nothing,_ResolutionWorkspace{K}}=nothing,
                            threads::Bool = (Threads.nthreads() > 1)) where {K}
    result = _indicator_resolution(Val(:downset), M, maxlen, threads;
                                   cache, map_memo, map_memo_pool, workspace)
    return _indicator_resolution_with_output(:downset_resolution, result, resolution_summary, output)
end

downset_resolution(H::FiniteFringe.FringeModule; kwargs...) =
    downset_resolution(pmodule_from_fringe(H); kwargs...)

function _indicator_resolutions_from_pmodules(
    M::PModule{K}, N::PModule{K};
    maxlen::Union{Int,Nothing}=nothing,
    threads::Bool = (Threads.nthreads() > 1),
) where {K}
    workspace = _new_resolution_workspace(K)
    upset = upset_resolution(M; maxlen, workspace, threads)
    downset = downset_resolution(N; maxlen, workspace, threads)
    return IndicatorResolutionsResult(upset, downset)
end

"""
    indicator_resolutions(HM, HN; maxlen=nothing, output=:full)

Construct the upset resolution of `HM` and the downset resolution of `HN`.
A nonnegative `maxlen` limits the number of differentials on each side.
With `nothing`, each construction stops when the kernel or cokernel vanishes.
Use `output=:summary` for the lengths, fields and generator counts.
"""
function indicator_resolutions(HM::FiniteFringe.FringeModule{K},
                               HN::FiniteFringe.FringeModule{K};
                               maxlen::Union{Int,Nothing}=nothing,
                               output::Symbol=:full,
                               threads::Bool = (Threads.nthreads() > 1),
                               cache::Union{Nothing,ResolutionCache}=nothing) where {K}
    _check_resolution_length(maxlen)
    key = cache === nothing ? nothing : _resolution_key3(HM, HN, something(maxlen, -1))

    if cache !== nothing
        cached = _resolution_cache_indicator_get(cache, key, IndicatorResolutionsResult)
        cached === nothing || return _indicator_resolution_with_output(
            :indicator_resolutions, cached, resolution_summary, output)
    end

    MM = pmodule_from_fringe(HM)
    NN = HM === HN ? MM : pmodule_from_fringe(HN)
    out = _indicator_resolutions_from_pmodules(
        MM,
        NN;
        maxlen=maxlen,
        threads=threads,
    )

    if cache !== nothing
        out = _resolution_cache_indicator_store!(cache, key::ResolutionKey3, out)
    end
    return _indicator_resolution_with_output(:indicator_resolutions, out, resolution_summary, output)
end

# --------------------- resolution verification (structural checks) ---------------------

"""
    verify_upset_resolution(F, dF; vertices=:all,
                            check_d2=true,
                            check_exactness=true,
                            check_connected=true)

Structural checks for an upset (projective) indicator resolution:
  * d^2 = 0 (as coefficient matrices),
  * exactness at intermediate stages (vertexwise),
  * each nonzero entry corresponds to a connected homomorphism in the principal-upset case,
    i.e. support inclusion U_{a+1} subseteq U_a.

Throws an error if a check fails; returns true otherwise.
"""
function verify_upset_resolution(F::AbstractVector{<:UpsetPresentation{K}},
                                dF::Vector{SparseMatrixCSC{K,Int}};
                                vertices = :all,
                                check_d2::Bool = true,
                                check_exactness::Bool = true,
                                check_connected::Bool = true) where {K}

    @assert length(dF) == length(F) - 1 "verify_upset_resolution: expected length(dF) == length(F)-1"
    P = F[1].P
    for f in F
        @assert f.P === P "verify_upset_resolution: all presentations must use the same poset"
    end

    U_by_a = [f.U0 for f in F]  # U_0,...,U_A
    vs = (vertices === :all) ? (1:nvertices(P)) : vertices

    # Connectedness / valid monomial support (principal-upset case):
    # a nonzero entry for k[Udom] -> k[Ucod] is only allowed when Udom subseteq Ucod.
    if check_connected
        for a in 1:length(dF)
            delta = dF[a]                 # rows: U_{a+1}, cols: U_a
            Udom  = U_by_a[a+1]
            Ucod  = U_by_a[a]
            for col in 1:size(delta,2)
                for ptr in delta.colptr[col]:(delta.colptr[col+1]-1)
                    row = delta.rowval[ptr]
                    val = delta.nzval[ptr]
                    if !iszero(val) && !FiniteFringe.is_subset(Udom[row], Ucod[col])
                        error("Upset resolution: nonzero delta at (row=$row,col=$col) but U_{a+1}[row] not subset of U_a[col] (a=$(a-1))")
                    end
                end
            end
        end
    end

    # d^2 = 0
    if check_d2 && length(dF) >= 2
        for a in 1:(length(dF)-1)
            C = dF[a+1] * dF[a]
            dropzeros!(C)
            if !iszero(C)
                error("Upset resolution: dF[$(a+1)]*dF[$a] != 0 (nnz=$(nnz(C)))")
            end
        end
    end

    # Vertexwise exactness at intermediate stages:
    # For each q, check rank(d_{a}) + rank(d_{a+1}) = dim(F_a(q)).
    if check_exactness && length(dF) >= 2
        for q in vs
            for k in 2:(length(U_by_a)-1)  # check exactness at U_k (k=1..A-1)
                active_k   = findall(u -> u.mask[q], U_by_a[k])
                dim_mid = length(active_k)
                if dim_mid == 0
                    continue
                end
                active_km1 = findall(u -> u.mask[q], U_by_a[k-1])
                active_kp1 = findall(u -> u.mask[q], U_by_a[k+1])

                delta_prev = dF[k-1]  # U_k -> U_{k-1}
                delta_next = dF[k]    # U_{k+1} -> U_k

                r_prev = isempty(active_km1) ? 0 : FieldLinAlg.rank_restricted(delta_prev, active_k, active_km1)
                r_next = isempty(active_kp1) ? 0 : FieldLinAlg.rank_restricted(delta_next, active_kp1, active_k)

                if r_prev + r_next != dim_mid
                    error("Upset resolution: vertex q=$q fails exactness at degree k=$(k-1): rank(prev)=$r_prev, rank(next)=$r_next, dim=$dim_mid")
                end
            end
        end
    end

    return true
end

"""
    verify_downset_resolution(E, dE; vertices=:all,
                              check_d2=true,
                              check_exactness=true,
                              check_connected=true)

Structural checks for a downset (injective) indicator resolution:
  * d^2 = 0,
  * exactness at intermediate stages (vertexwise),
  * valid monomial support (principal-downset case): nonzero entry implies D_b subseteq D_{b+1}.

Throws an error if a check fails; returns true otherwise.
"""
function verify_downset_resolution(E::AbstractVector{<:DownsetCopresentation{K}},
                                  dE::Vector{SparseMatrixCSC{K,Int}};
                                  vertices = :all,
                                  check_d2::Bool = true,
                                  check_exactness::Bool = true,
                                  check_connected::Bool = true) where {K}

    @assert length(dE) == length(E) - 1 "verify_downset_resolution: expected length(dE) == length(E)-1"
    P = E[1].P
    for e in E
        @assert e.P === P "verify_downset_resolution: all copresentations must use the same poset"
    end

    D_by_b = [e.D0 for e in E]  # D_0,...,D_B
    vs = (vertices === :all) ? (1:nvertices(P)) : vertices

    # Valid monomial support (principal-downset case):
    # rho has rows in D_{b+1} and cols in D_b, so nonzero implies D_b subseteq D_{b+1}.
    if check_connected
        for b in 1:length(dE)
            rho = dE[b]                 # rows: D_{b+1}, cols: D_b
            Ddom = D_by_b[b]
            Dcod = D_by_b[b+1]
            for col in 1:size(rho,2)
                for ptr in rho.colptr[col]:(rho.colptr[col+1]-1)
                    row = rho.rowval[ptr]
                    val = rho.nzval[ptr]
                    if !iszero(val) && !FiniteFringe.is_subset(Dcod[row], Ddom[col])
                        error("Downset resolution: nonzero rho at (row=$row,col=$col) but D_{b+1}[row] not subset of D_b[col] (b=$(b-1))")
                    end
                end
            end
        end
    end

    # d^2 = 0
    if check_d2 && length(dE) >= 2
        for b in 1:(length(dE)-1)
            C = dE[b+1] * dE[b]
            dropzeros!(C)
            if !iszero(C)
                error("Downset resolution: dE[$(b+1)]*dE[$b] != 0 (nnz=$(nnz(C)))")
            end
        end
    end

    # Vertexwise exactness at intermediate stages:
    if check_exactness && length(dE) >= 2
        for q in vs
            for k in 2:(length(D_by_b)-1)  # check exactness at D_k (k=1..B-1)
                active_k   = findall(d -> d.mask[q], D_by_b[k])
                dim_mid = length(active_k)
                if dim_mid == 0
                    continue
                end
                active_km1 = findall(d -> d.mask[q], D_by_b[k-1])
                active_kp1 = findall(d -> d.mask[q], D_by_b[k+1])

                rho_prev = dE[k-1]  # D_{k-1} -> D_k
                rho_next = dE[k]    # D_k -> D_{k+1}

                r_prev = isempty(active_km1) ? 0 : FieldLinAlg.rank_restricted(rho_prev, active_k, active_km1)
                r_next = isempty(active_kp1) ? 0 : FieldLinAlg.rank_restricted(rho_next, active_kp1, active_k)

                if r_prev + r_next != dim_mid
                    error("Downset resolution: vertex q=$q fails exactness at degree k=$(k-1): rank(prev)=$r_prev, rank(next)=$r_next, dim=$dim_mid")
                end
            end
        end
    end

    return true
end

import ..CoreModules: _register_runtime_cache!

_register_runtime_cache!(:indicator_prefixes; retention=:until_reset,
    count=() -> lock(_INDICATOR_PREFIX_FAMILY_LOCK) do
        sum(sum(length, family.upset_shards) for family in values(_INDICATOR_PREFIX_FAMILIES); init=0)
    end,
    clear=_clear_indicator_prefix_caches!,
    roots=() -> (_INDICATOR_PREFIX_FAMILIES,))

end # module
