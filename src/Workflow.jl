"""
    Workflow

Build a finite encoding and use it for subsequent mathematical questions.

Start from a presentation, or from data with a chosen filtration. The completed
encoding relates the original parameter domain to a finite module whose vector
spaces and maps can be inspected and used for algebra, invariants, and figures.
The functions here connect these steps through task-oriented calls.

Canonical workflow policy
- prefer task-oriented entrypoints:
  `encode`, `common_refinement`, `restriction`, `pushforward_left`,
  `pushforward_right`, `resolve`, `betti_table`, `bass_table`,
  `invariant`, `invariants`, `hom_dimension`, `hom`, `ext`, `tor`, and
  `matching_distance_exact_2d`,
- prefer typed result wrappers such as [`EncodingResult`](@ref),
  [`EncodedComplexResult`](@ref), [`ResolutionResult`](@ref), and
  [`InvariantResult`](@ref),
- treat raw tuples as explicit opt-in only, e.g. `encode(...; output=:raw)`,
- use the top-level cache contract `cache=:auto` for one-shot calls or
  `cache=sc::SessionCache` for explicit cross-call reuse.

Workflow output policy
- `encode`, `resolve`, and `invariant` return typed result wrappers by
  default,
- `restriction`, `pushforward_left`, and `pushforward_right` on `EncodingResult` inputs return
  [`ModuleTranslationResult`](@ref) wrappers that preserve workflow
  provenance,
- `hom`, `ext`, `tor`, `rhom`, `hyperext`, and `hypertor` return algebraic
  objects directly,
- convenience wrappers such as `rank_invariant(enc)`, `betti_table(enc)`,
  `bass_table(enc)`, `matching_distance_exact_2d(encA, encB)`, or
  `mpp_image(enc)` return bare values,
- raw tuples and intermediate ingestion stages remain explicit opt-in only.

For native `PModule` and `PMorphism` inputs, the change-of-poset task names
preserve the `ChangeOfPosets` methods, their return types and their keywords.

Hom, Ext, resolutions, and hyper-derived computations belong to the reported
finite representation category; Tor pairs modules over its incidence algebra.
An encoding classifier alone does not identify them with ambient derived
functors. `provenance(result)` exposes the actual category and field of a
derived result. Use `describe(enc)` and `encoding_map(enc)` to inspect its
input. Keep the construction and sampling choices separately when they are
needed to interpret the encoding.

Ownership map
- `encode`, `coarsen`, `common_refinement`, `restriction`,
  `pushforward_left`, and `pushforward_right` own workflow-facing
  encoding/change-of-poset orchestration,
- `resolve`, `hom_dimension`, `hom`, `ext`, `tor`, and `ext_algebra` own the
  high-level algebraic workflow wrappers,
- `invariant`, `invariants`, `slice_barcodes`, `mp_landscape`, and the
  value-returning invariant shims own the high-level invariant workflow
  surface,
- the private cache helpers in this file translate the single workflow cache
  contract into owner-specific caches.

What this module does not own
- encoding backends and compiled encoding internals; those belong to
  `EncodingCore`, `Encoding`, `ZnEncoding`, `PLBackend`, and `PLPolyhedra`,
- module algebra, resolutions, and derived functors; those belong to
  `Modules`, `IndicatorResolutions`, `DerivedFunctors`, and
  `ModuleComplexes`,
- invariant kernels; those belong to `Invariants`, `SignedMeasures`,
  `SliceInvariants`, `Fibered2D`, and `MultiparameterImages`.

Contributor note
- keep this file thin and task-oriented,
- add logic here only when it standardizes the public workflow contract or
  unifies cache/output behavior across owners,
- push owner-specific algorithms, planners, and heavy kernels back into the
  subsystem that actually owns them.

Canonical workflows

```jldoctest
julia> using TamerOp

julia> const PLB = TamerOp.PLBackend;

julia> enc = TamerOp.encode([PLB.BoxUpset([0.0])], [PLB.BoxDownset([2.0])];
                                 backend=:pl_backend);

julia> TamerOp.result_summary(enc).kind
:encoding_result

julia> res = TamerOp.resolve(enc);

julia> TamerOp.describe(res).kind
:resolution_result
```

```jldoctest
julia> using TamerOp

julia> const FZ = TamerOp.FlangeZn;

julia> tau = FZ.face(2, []);

julia> FM = FZ.Flange(2,
                      [FZ.IndFlat(tau, [0, 0]; id=:F_M)],
                      [FZ.IndInj(tau, [2, 2]; id=:E_M)],
                      reshape([TamerOp.QQ(1)], 1, 1));

julia> FN = FZ.Flange(2,
                      [FZ.IndFlat(tau, [1, 1]; id=:F_N)],
                      [FZ.IndInj(tau, [3, 3]; id=:E_N)],
                      reshape([TamerOp.QQ(1)], 1, 1));

julia> encM, encN = TamerOp.encode((FM, FN); backend=:zn);

julia> TamerOp.hom_dimension(encM, encN)
0

julia> TamerOp.Advanced.dim(TamerOp.ext(encM, encN; maxdeg=0), 0)
0
```

```jldoctest
julia> using TamerOp

julia> const PLB = TamerOp.PLBackend;

julia> enc = TamerOp.encode([PLB.BoxUpset([0.0])], [PLB.BoxDownset([2.0])];
                                 backend=:pl_backend);

julia> inv = TamerOp.invariant(enc; which=:restricted_hilbert);

julia> length(TamerOp.invariants(enc; which=[:restricted_hilbert, :rank_invariant]))
2
```

```jldoctest
julia> using TamerOp

julia> const PLB = TamerOp.PLBackend;

julia> enc = TamerOp.encode([PLB.BoxUpset([0.0])], [PLB.BoxDownset([2.0])];
                                 backend=:pl_backend);

julia> opts = TamerOp.Advanced.InvariantOptions(threads=false);

julia> bars = TamerOp.slice_barcodes(enc; opts, directions=[[1.0]], offsets=[[0.0]]);

julia> TamerOp.describe(bars).slice_count
1

julia> TamerOp.describe(TamerOp.mp_landscape(enc; opts)).kind
:mp_landscape
```

```jldoctest
julia> using TamerOp

julia> const PLB = TamerOp.PLBackend;

julia> enc_auto = TamerOp.encode([PLB.BoxUpset([0.0])], [PLB.BoxDownset([2.0])];
                                      backend=:pl_backend);

julia> sc = TamerOp.SessionCache();

julia> enc_cached = TamerOp.encode([PLB.BoxUpset([0.0])], [PLB.BoxDownset([2.0])];
                                        backend=:pl_backend, cache=sc);

julia> TamerOp.describe(TamerOp.invariant(enc_cached; which=:restricted_hilbert, cache=sc)).kind
:invariant_result

julia> typeof(enc_auto) == typeof(enc_cached)
true
```
"""

module Workflow

using LinearAlgebra  # UniformScaling I / transpose
using SparseArrays
using JSON3
using Dates

# Keep this file self-contained: import the handful of names it mentions
# in type annotations or uses unqualified.
using ..ExactReals: AlgebraicReal
using ..CoreModules: QQ, QQField, AbstractCoeffField, coeff_type, coerce,
                    ResolutionCache, SessionCache, EncodingCache,
                    _encoding_cache!, _session_resolution_cache, _session_hom_cache, _set_session_hom_cache!,
                    _session_slice_plan_cache, _set_session_slice_plan_cache!,
                    _field_cache_key,
                    _resolve_workflow_session_cache, _resolve_workflow_specialized_cache,
                    _workflow_encoding_cache,
                    _session_get_zn_pushforward_fringe, _session_set_zn_pushforward_fringe!,
                    _session_get_zn_pushforward_module, _session_set_zn_pushforward_module!,
                    _resolution_cache_from_session, _slot_cache_from_session,
                    GeometryCachePayload
using ..Options: EncodingOptions, ResolutionOptions, DerivedFunctorOptions, InvariantOptions,
                 ConstructionBudget, ConstructionOptions, PipelineOptions
using ..DataTypes: PointCloud, ImageNd, GraphData, EmbeddedPlanarGraph2D,
                   GradedComplex, MultiCriticalGradedComplex,
                   SimplexTreeMulti, simplex_count, max_simplex_dim, simplex_vertices, simplex_grades
import ..EncodingCore
using ..EncodingCore: AbstractPLikeEncodingMap, CompiledEncoding, GridEncodingMap,
                      _compile_encoding_cached
using ..Results: EncodingResult, EncodedComplexResult, CohomologyDimsResult, ModuleTranslationResult, ResolutionResult, InvariantResult,
                 _encoding_with_session_cache, materialize_module, module_dims, encoding_complex, _materialize_complex,
                 _coefficient_field, provenance
import ..EncodingCore: _grid_classifier, _source_precedes, _ordered_labels, _rank_labels,
                      check_encoding_map, check_query_point, locate, dimension, representatives, axes_from_encoding, _grid_strides,
                      GridEncodingMap
import ..Serialization
import ..Serialization: TAMER_FEATURE_SCHEMA_VERSION, feature_schema_header, validate_feature_metadata_schema

import ..AbelianCategories
import ..IndicatorResolutions
import ..ZnEncoding
import ..FiniteFringe
using ..IndicatorResolutions: pmodule_from_fringe
import ..IndicatorResolutions: fringe_presentation
using ..PLPolyhedra
using ..PLBackend: BoxUpset, BoxDownset, encode_fringe_boxes
using ..Encoding: build_uptight_encoding_from_fringe,
                 pushforward_fringe_along_encoding,
                 PostcomposedEncodingMap, EncodingMap
using ..Modules: PModule, PMorphism, cover_edges, dim_at, _query_diagram
using ..FiniteFringe: AbstractPoset, FinitePoset, GridPoset, ProductOfChainsPoset, FringeModule,
                     Upset, Downset, principal_upset, principal_downset, leq, nvertices,
                     poset_equal_opposite
using ..DerivedFunctors
using ..Invariants
import ..IntervalDecompositions
import ..IndecomposableDecompositions
import ..H0Presentations
import ..InvariantCore: _exact_slice_barcodes, _exact_euler_signed_measure,
                        _exact_restricted_hilbert,
                        _exact_rectangle_signed_barcode, _exact_rank_signed_measure
using ..SignedMeasures
import ..JordanInvariants
import ..Interleavings
import ..Stability
import ..PersistenceContours
using ..SliceInvariants: CompiledSlicePlan, SlicePlanCache, _diagram_slice_barcodes
import ..MultiparameterImages: _mp_landscape_slice_request, _mp_landscape_from_slice_barcodes
import ..Fibered2D
import ..ChangeOfPosets
import ..Modules
import ..ModuleComplexes
using ..ModuleComplexes: ModuleCochainComplex


import ..FlangeZn
using ..FlangeZn: Face, IndFlat, IndInj, Flange, change_field

@inline function _hom_cache_from_session(cache::Union{Nothing,DerivedFunctors.HomSystemCache},
                                         session_cache::Union{Nothing,SessionCache},
                                         ::Type{K}) where {K}
    return _slot_cache_from_session(
        cache,
        session_cache,
        _session_hom_cache,
        _set_session_hom_cache!,
        DerivedFunctors.HomSystemCache{DerivedFunctors.HomSpace{K},SparseMatrixCSC{K,Int},SparseMatrixCSC{K,Int}},
        () -> DerivedFunctors.HomSystemCache{K}(),
    )
end

@inline function _slice_plan_cache_from_session(cache::Union{Nothing,SlicePlanCache},
                                                session_cache::Union{Nothing,SessionCache})
    return _slot_cache_from_session(
        cache,
        session_cache,
        _session_slice_plan_cache,
        _set_session_slice_plan_cache!,
        SlicePlanCache,
        SlicePlanCache,
    )
end

@inline function _workflow_zn_pushforward_module(P,
                                                 pi,
                                                 FG::Flange,
                                                 session_cache::Union{Nothing,SessionCache},
                                                 poset_kind::Symbol)
    flange_fp = ZnEncoding._flange_presentation_fingerprint(FG)
    field_key = _field_cache_key(FG.field)
    if session_cache !== nothing
        cached = _session_get_zn_pushforward_module(session_cache, pi.encoding_fingerprint, poset_kind, flange_fp, field_key)
        if cached !== nothing
            item = cached::NamedTuple
            return item.H, item.M
        end
    end

    plan, flat_masks, inj_masks = ZnEncoding._strict_pushforward_plan_and_masks(pi, FG; session_cache=session_cache)
    M = ZnEncoding._pmodule_from_pushforward_plan(P, FG, plan, flat_masks, inj_masks)
    H = if session_cache === nothing
        ZnEncoding._strict_pushforward_fringe_from_plan(P, FG, plan, flat_masks, inj_masks)
    else
        cached_H = _session_get_zn_pushforward_fringe(session_cache, pi.encoding_fingerprint, poset_kind, flange_fp, field_key)
        if cached_H !== nothing
            cached_H
        else
            Hnew = ZnEncoding._strict_pushforward_fringe_from_plan(P, FG, plan, flat_masks, inj_masks)
            _session_set_zn_pushforward_fringe!(session_cache, pi.encoding_fingerprint, poset_kind, flange_fp, field_key, Hnew)
        end
    end

    session_cache === nothing || _session_set_zn_pushforward_module!(session_cache, pi.encoding_fingerprint, poset_kind, flange_fp, field_key, (H=H, M=M))
    return H, M
end

# -----------------------------------------------------------------------------
# Backend selection for R^n encoding (PLBackend vs PLPolyhedra)

# Workflow entrypoints designed to:
# - accept input presentations,
# - call lower-level encoding / resolution / derived-functor / invariant routines,
# - return small results objects with provenance:
#
#   presentation -> encode(...)    -> EncodingResult
#               -> resolve(...)   -> ResolutionResult
#               -> invariant(...) -> InvariantResult
#
# Derived-functor entrypoints (`hom`, `ext`, `tor`) return graded objects
# queried via the GradedSpaces interface (degree_range, dim, basis, coordinates, representative).
#
# A future goal is that these are essentially the only names exported by default.

"""
    available_pl_backends()::Vector{Symbol}

Return the supported R^n encoding backends: `:pl_backend` for axis-aligned
partitions and `:pl` for general polyhedra. Their dependencies are mandatory.
"""
available_pl_backends()::Vector{Symbol} = Symbol[:pl_backend, :pl]

# Internal: normalize user backend selectors for R^n
# Canonical symbols:
#   :pl_backend  (PLBackend, axis-aligned box partition)
#   :pl          (PLPolyhedra / Polyhedra backend)
function _normalize_pl_backend(b::Symbol)::Symbol
    b == :auto && return :auto
    b == :pl && return :pl
    (b == :pl_backend || b == :pl_backend_boxes || b == :boxes || b == :axis) && return :pl_backend
    error("Unknown R^n encoding backend symbol: $(b). Try :auto, :pl_backend, or :pl.")
end

# Internal: infer ambient dimension from box generators.
function _infer_box_dim(Ups::Vector{BoxUpset}, Downs::Vector{BoxDownset})
    if !isempty(Ups)
        return length(Ups[1].ell)
    elseif !isempty(Downs)
        return length(Downs[1].u)
    else
        error("Cannot infer dimension: both Ups and Downs are empty.")
    end
end

"""
    supports_pl_backend(Ups::Vector{BoxUpset}, Downs::Vector{BoxDownset}; opts=EncodingOptions())::Bool

Return true iff PLBackend can encode this box presentation under the given options.
This checks:
- axis-aligned boxes with finite coordinates,
- the cell count, including singleton cells at shared birth/death thresholds,
  does not exceed opts.max_regions if set.

Coincident birth/death thresholds retain their boundary classes in the native
box encoder; the canonical `:auto` route can therefore select it as well.
"""
function supports_pl_backend(Ups::Vector{BoxUpset}, Downs::Vector{BoxDownset};
                             opts::EncodingOptions=EncodingOptions())::Bool
    opts = opts
    max_regions = opts.max_regions
    # PLBackend can only handle finite, axis-aligned boxes (encoded as BoxUpset/BoxDownset).
    # If any generator has +/-Inf bounds, or other invalid bounds, reject here.
    for U in Ups
        for a in U.ell
            isfinite(a) || return false
        end
    end
    for D in Downs
        for b in D.u
            isfinite(b) || return false
        end
    end

    isempty(Ups) && isempty(Downs) && return false
    n = _infer_box_dim(Ups, Downs)
    all(U -> length(U.ell) == n, Ups) || return false
    all(D -> length(D.u) == n, Downs) || return false

    # If max_regions is set, do a cheap upper bound check on the grid size.
    # PLBackend partitions via coordinate grid from generator endpoints.
    if max_regions !== nothing
        # A shared wall contributes two events and the singleton between them.
        # Include both unbounded cells; check before multiplication.
        cells = 1
        for i in 1:n
            width = length(Set(U.ell[i] for U in Ups)) + length(Set(D.u[i] for D in Downs)) + 1
            cells <= div(max_regions, width) || return false
            cells *= width
        end
        cells <= max_regions || return false
    end

    return true
end

"""
    supports_pl_backend(F::PLPolyhedra.PLFringe; opts=EncodingOptions())::Bool

Return true iff the PLFringe can be converted to a box presentation and encoded by PLBackend
under the given options.
"""
function supports_pl_backend(F::PLPolyhedra.PLFringe; opts::EncodingOptions=EncodingOptions())::Bool
    opts = opts
    try
        Ups, Downs = boxes_from_pl_fringe(F)
        return supports_pl_backend(Ups, Downs; opts=opts)
    catch
        return false
    end
end

# -----------------------------------------------------------------------------
# Conversions between PLFringe and box generators for PLBackend

function _box_orthant_bounds(shape, n::Int, lower::Bool)
    parts = PLPolyhedra.polyhedra(shape)
    length(parts) == 1 || throw(ArgumentError("Box conversion requires one convex orthant per generator."))
    hp = only(parts)
    hp.n == n || throw(ArgumentError("PL fringe generator has inconsistent dimension."))
    any(hp.strict_mask) && throw(ArgumentError("Box conversion requires closed generator boundaries."))
    bounds = Vector{QQ}(undef, n)
    seen = falses(n)
    for row in axes(hp.A, 1)
        nonzero = findall(!iszero, view(hp.A, row, :))
        if isempty(nonzero)
            hp.b[row] >= 0 || throw(ArgumentError("An empty generator is not a principal orthant."))
            continue
        end
        length(nonzero) == 1 || throw(ArgumentError("Box conversion requires axis-aligned inequalities."))
        axis = only(nonzero)
        coefficient = hp.A[row, axis]
        (lower ? coefficient < 0 : coefficient > 0) ||
            throw(ArgumentError("Generator inequality has the wrong direction for its orthant."))
        bound = hp.b[row] / coefficient
        if !seen[axis] || (lower ? bound > bounds[axis] : bound < bounds[axis])
            bounds[axis] = bound
            seen[axis] = true
        end
    end
    all(seen) || throw(ArgumentError("Box conversion requires a finite bound on every axis."))
    result = Float64.(bounds)
    all(isfinite, result) && all(i -> QQ(result[i]) == bounds[i], eachindex(bounds)) ||
        throw(ArgumentError("Box conversion would round an exact generator boundary; use backend=:pl."))
    return result
end

"""
    boxes_from_pl_fringe(F::PLPolyhedra.PLFringe) -> (Ups::Vector{BoxUpset}, Downs::Vector{BoxDownset})

Convert an axis-aligned PLFringe (as used by PLPolyhedra) into box generators for PLBackend.

Throws if the fringe contains non-axis-aligned generators or is otherwise incompatible.
"""
function boxes_from_pl_fringe(F::PLPolyhedra.PLFringe)
    Ups = BoxUpset[BoxUpset(_box_orthant_bounds(U, F.n, true)) for U in F.Ups]
    Downs = BoxDownset[BoxDownset(_box_orthant_bounds(D, F.n, false)) for D in F.Downs]
    return Ups, Downs
end

# Convert only the geometry; coefficient matrices retain their selected field.
function _pl_generators_from_boxes(Ups::Vector{BoxUpset}, Downs::Vector{BoxDownset})
    n = _infer_box_dim(Ups, Downs)
    PUps = Vector{PLPolyhedra.PLUpset}(undef, length(Ups))
    for i in eachindex(Ups)
        length(Ups[i].ell) == n || throw(DimensionMismatch("Box upset has inconsistent dimension."))
        A = -Matrix{QQ}(I, n, n)
        b = -QQ.(Ups[i].ell)
        PUps[i] = PLPolyhedra.PLUpset(PLPolyhedra.PolyUnion(n, [PLPolyhedra.make_hpoly(A, b)]))
    end
    PDowns = Vector{PLPolyhedra.PLDownset}(undef, length(Downs))
    for i in eachindex(Downs)
        length(Downs[i].u) == n || throw(DimensionMismatch("Box downset has inconsistent dimension."))
        A = Matrix{QQ}(I, n, n)
        b = QQ.(Downs[i].u)
        PDowns[i] = PLPolyhedra.PLDownset(PLPolyhedra.PolyUnion(n, [PLPolyhedra.make_hpoly(A, b)]))
    end
    return PUps, PDowns
end

# -----------------------------------------------------------------------------
# Backend chooser and encoding wrappers for R^n

"""
    choose_pl_backend(...; opts=EncodingOptions())::Symbol

Choose which R^n encoding backend to use.
Returns :pl_backend or :pl.

Rules:
- If opts.backend is explicitly set (e.g. :pl_backend or :pl), try to honor it.
- If opts.backend=:auto, prefer :pl_backend when supported; otherwise fall back to :pl.
"""
function choose_pl_backend(Ups::Vector{BoxUpset}, Downs::Vector{BoxDownset};
                           opts::EncodingOptions=EncodingOptions())::Symbol
    opts = opts
    b = _normalize_pl_backend(opts.backend)
    if b == :pl_backend
        supports_pl_backend(Ups, Downs; opts=opts) || error("PLBackend requested, but the bounds or cell budget are unsupported. Use backend=:auto to select a suitable encoder.")
        return :pl_backend
    elseif b == :pl
        return :pl
    elseif b == :auto
        if supports_pl_backend(Ups, Downs; opts=opts)
            return :pl_backend
        else
            return :pl
        end
    else
        error("Internal error: unexpected normalized backend $(b).")
    end
end

function choose_pl_backend(F::PLPolyhedra.PLFringe; opts::EncodingOptions=EncodingOptions())::Symbol
    opts = opts
    b = _normalize_pl_backend(opts.backend)
    if b == :pl_backend
        supports_pl_backend(F; opts=opts) || error("PLBackend requested, but this PLFringe is not supported by PLBackend.")
        return :pl_backend
    elseif b == :pl
        return :pl
    elseif b == :auto
        if supports_pl_backend(F; opts=opts)
            return :pl_backend
        else
            return :pl
        end
    else
        error("Internal error: unexpected normalized backend $(b).")
    end
end

"""
    encode_from_fringe(...)

Unified R^n encoder:
- If :pl_backend is chosen, uses PLBackend.encode_fringe_boxes(...)
- If :pl is chosen, uses PLPolyhedra.encode_from_PL_fringe(...)
"""
function encode_from_fringe(Ups::Vector{BoxUpset}, Downs::Vector{BoxDownset}, Phi::AbstractMatrix,
                            opts::EncodingOptions=EncodingOptions())
    opts = opts
    b = choose_pl_backend(Ups, Downs; opts=opts)
    if b == :pl_backend
        P, H, pi = encode_fringe_boxes(Ups, Downs, Phi, opts; poset_kind=opts.poset_kind)
    else
        PUps, PDowns = _pl_generators_from_boxes(Ups, Downs)
        P, H, pi = PLPolyhedra.encode_from_PL_fringe(PUps, PDowns, Phi, opts; poset_kind=opts.poset_kind)
    end
    return P, H, pi
end

function encode_from_fringe(F::PLPolyhedra.PLFringe, opts::EncodingOptions=EncodingOptions())
    opts = opts
    b = choose_pl_backend(F; opts=opts)
    if b == :pl_backend
        Ups, Downs = boxes_from_pl_fringe(F)
        P, H, pi = encode_fringe_boxes(Ups, Downs, PLPolyhedra.coefficient_matrix(F), opts;
                                      poset_kind=opts.poset_kind)
    else
        P, H, pi = PLPolyhedra.encode_from_PL_fringe(F, opts; poset_kind=opts.poset_kind)
    end
    return P, H, pi
end

# -----------------------------------------------------------------------------
# Presentation conversions (module <-> fringe/flange)
# -----------------------------------------------------------------------------

"""
    flange_presentation(M::PModule{K}, pi::GridEncodingMap) -> Flange{K}

Construct a Z^n flange presentation for an integer-valued grid encoding.
"""
function _workflow_grid_tuples(sizes::NTuple{N,Int}) where {N}
    total = 1
    for i in 1:N
        total *= sizes[i]
    end
    out = Vector{NTuple{N,Int}}(undef, total)
    cur = ones(Int, N)
    for lin in 1:total
        out[lin] = ntuple(i -> cur[i], N)
        for i in 1:N
            cur[i] += 1
            if cur[i] <= sizes[i]
                break
            else
                cur[i] = 1
            end
        end
    end
    return out
end

function _workflow_poset_vertex_coords(axes::NTuple{N,Vector{T}}) where {N,T}
    sizes = ntuple(i -> length(axes[i]), N)
    idxs = _workflow_grid_tuples(sizes)
    coords = Vector{Vector{Int}}(undef, length(idxs))
    for i in eachindex(idxs)
        coords[i] = [Int(axes[j][idxs[i][j]]) for j in 1:N]
    end
    return coords
end

function flange_presentation(M::PModule{K}, pi::GridEncodingMap) where {K}
    P = M.Q
    field = M.field
    n = length(pi.coords)
    for ax in pi.coords
        all(x -> x isa Integer || (x isa Real && isinteger(x)), ax) ||
            error("flange_presentation: axes must be integer-valued.")
    end
    F0, pi0, gens_at_F0 = IndicatorResolutions.projective_cover(M)
    E0, iota0, gens_at_E0 = IndicatorResolutions._injective_hull(M)

    comps = Vector{Matrix{K}}(undef, nvertices(P))
    for i in 1:nvertices(P)
        comps[i] = iota0.comps[i] * pi0.comps[i]
    end
    f = PMorphism{K}(F0, E0, comps)

    tau = Face(n, falses(n))
    coords = _workflow_poset_vertex_coords(pi.coords)

    flats = IndFlat{n}[]
    for p in 1:nvertices(P)
        for _ in gens_at_F0[p]
            push!(flats, IndFlat(tau, coords[p]; id=:F))
        end
    end

    injectives = IndInj{n}[]
    for u in 1:nvertices(P)
        for _ in gens_at_E0[u]
            push!(injectives, IndInj(tau, coords[u]; id=:E))
        end
    end

    L0 = IndicatorResolutions._local_index_list_up(P, gens_at_F0)
    L1 = IndicatorResolutions._local_index_list_down(P, gens_at_E0)

    globalU = Tuple{Int,Int}[]
    for p in 1:nvertices(P)
        append!(globalU, gens_at_F0[p])
    end
    globalD = Tuple{Int,Int}[]
    for u in 1:nvertices(P)
        append!(globalD, gens_at_E0[u])
    end

    function local_pos(L, g::Tuple{Int,Int}, i::Int)
        for (j, gg) in enumerate(L[i])
            if gg == g
                return j
            end
        end
        return 0
    end

    Phi = spzeros(K, length(injectives), length(flats))
    for (lambda, (plambda, jlambda)) in enumerate(globalU)
        for (theta, (ptheta, jtheta)) in enumerate(globalD)
            if leq(P, plambda, ptheta)
                i = plambda
                col = local_pos(L0, (plambda, jlambda), i)
                row = local_pos(L1, (ptheta, jtheta), i)
                if col > 0 && row > 0
                    val = f.comps[i][row, col]
                    if val != 0
                        Phi[theta, lambda] = val
                    end
                end
            end
        end
    end

    return Flange{K}(n, flats, injectives, Matrix{K}(Phi); field=field)
end

@inline function _normalize_encoding_output(output::Symbol)
    if output === :result || output === :encoding_result
        return :result
    elseif output === :raw
        return :raw
    end
    error("output must be :result, :encoding_result, or :raw (got $output)")
end

@inline function _return_encoding(res::EncodingResult, output::Symbol)
    normalized = _normalize_encoding_output(output)
    return normalized === :result ? res : (res.P, res.H, res.pi)
end

# -----------------------------------------------------------------------------
# Workflow entrypoints (narrative API)

@doc raw"""
    encode(...)

Construct a finite model of a persistence module from a presentation or
filtered data.

A completed encoding consists of a finite poset, the module's vector spaces
and maps on that poset, and a map relating the original parameters to the
finite model. It lets later operations use the same represented module for
different questions. Recovery of the original module refers to the domain
and mathematical assumptions of the selected construction.

Inspect an encoding with `describe(enc)`. Use
`encoding_poset(enc)` and `encoding_map(enc)` for its finite labels and
assignment map. `encoding_module(enc)` provides the module, explicitly
computing its spaces and structure maps if they were stored lazily;
`dimensions(enc)` computes only dimensions.

The two input families below differ in how they reach this object. Data
ingestion can also stop at an intermediate stage, before a module is built.

Presentation encoding
- `encode(read_fenc(path))` loads the stored classifier and diagram. Use
  `write_fenc(path, enc)` to save a supported finite encoding.
- `encode(read_fringe(path))` takes the image of a PolynomialQQ, Finite or
  Flange presentation. Use `write_fringe(path, H)` to save a presentation
  obtained with `stage=:fringe` or `stage=:flange`.
- `encode(read_scc(path))` takes the cokernel of an SCC2020 presentation.
  Use `encode(read_scc(path); degree=k)` for homology of a graded chain
  complex. The final block has degree zero. Query individual ranks with
  `rank_map(enc, x, y)` before materializing the full grid.
- `encode(x; backend=:auto, output=:result, cache=:auto)` takes a mathematical
  presentation object such as a `Flange`, `PLFringe`, box-generator
  presentation, or `SyntheticBoxFringe`.
- The canonical simple-user result is `EncodingResult`;
  `output=:encoding_result` also selects this typed result.
- `output=:raw` is advanced opt-in and returns the storage-shaped tuple
  `(P, H, pi)` for the same encoding task.

Data-ingestion execution
- `encode(data, filtration; stage=:auto, cache=:auto, ...)` runs the graded
  ingestion pipeline from typed data plus a filtration/specification.
- `encode(plan::IngestionPlan; degree=0)` is the canonical final-stage entry
  when you already prepared a plan with `plan_ingestion(...)`.
- `stage` selects where the ingestion pipeline stops; `stage=:encoding_result`
  is the canonical simple-user final stage.

`output` vs `stage`
- `output` belongs to the presentation-encoding family and chooses between a
  typed wrapper and an explicit raw payload for one encoding task.
- `stage` belongs to the ingestion family and chooses which intermediate or
  final pipeline object to return.

Workflow output policy
- `encode`, `resolve`, and `invariant` return typed wrappers by default,
- `hom`, `ext`, `tor`, `rhom`, `hyperext`, and `hypertor` return algebraic
  objects directly,
- convenience invariant wrappers such as `rank_invariant(enc)` return bare
  values,
- raw tuples and intermediate pipeline stages are explicit opt-in only.

Use `describe(...)` or owner-local helpers such as `result_summary(...)` before
materializing heavier downstream objects.
""" encode

"""
    encode(x; backend=:auto, max_regions=nothing, strict_eps=nothing, poset_kind=:signature,
           output=:result, cache=:auto) -> EncodingResult
    encode(xs::AbstractVector/tuple; backend=:auto, ...) -> Vector{EncodingResult}

Canonical high-level entrypoint that turns a presentation object into a finite
encoding-poset model.

- Z^n inputs (Flange{K}) use the Zn encoder (backend=:auto or :zn).
- R^n inputs (`PLFringe`, box generators, or `SyntheticBoxFringe`) use:
    * PLBackend when possible (axis-aligned, finite bounds, and not too many regions),
    * otherwise PLPolyhedra (if Polyhedra/CDDLib are available).

The returned EncodingResult stores:
- P : the finite encoding poset
- H : the pushed-down fringe module on P (optional but populated here)
- M : the finite-poset module pmodule_from_fringe(H)
- pi: the classifier map from the original domain to P
- optional presentation, runtime options and user metadata

Cache contract
- `cache=:auto` allocates a one-shot workflow cache for the call,
- `cache=sc::SessionCache` reuses encoding, translation, and downstream algebra
  caches across calls,
- do not pass `session_cache=...` here; the canonical workflow surface is
  `cache=...`.

Output policy
- `output=:result` is the canonical default and returns an
  [`EncodingResult`](@ref),
- `output=:encoding_result` is also accepted when you want terminology aligned
  with ingestion stage names,
- `output=:raw` is explicit opt-in and returns `(P, H, pi)` for advanced code
  that truly needs the storage-shaped payload.

Cheap-first workflow
- start with `describe(enc)` or `result_summary(enc)`,
- inspect `dimensions(enc)` / `encoding_poset(enc)` / `encoding_map(enc)`,
- only then ask for `resolve`, `invariant`, `hom`, `ext`, or `tor`.

Notes
-----
* For multiple PL fringes, only the PLPolyhedra backend currently supports common-encoding.
  If you need common-encoding and you asked for PLBackend explicitly, we throw an error.

# Examples

```jldoctest
julia> using TamerOp

julia> const PLB = TamerOp.PLBackend;

julia> enc = TamerOp.encode([PLB.BoxUpset([0.0])], [PLB.BoxDownset([2.0])];
                                 backend=:pl_backend);

julia> TamerOp.describe(enc).kind
:encoding_result
```
"""
# -----------------------------------------------------------------------------
# Section 1: Workflow orchestration + public entrypoints
# -----------------------------------------------------------------------------

function encode(x; backend::Symbol=:auto, max_regions=nothing, strict_eps=nothing,
                poset_kind::Symbol=:signature, field::AbstractCoeffField=QQField(),
                output::Symbol=:result,
                cache=:auto)
    session_cache = _resolve_workflow_session_cache(cache)
    enc = EncodingOptions(; backend=backend, max_regions=max_regions,
                          strict_eps=strict_eps, poset_kind=poset_kind, field=field)
    return encode(x, enc; output=output, cache=session_cache)
end

# -----------------------
# Z^n presentations

function encode(FG::Flange{K}, enc::EncodingOptions;
                output::Symbol=:result,
                cache=:auto) where {K}
    session_cache = _resolve_workflow_session_cache(cache)
    if enc.backend != :auto && enc.backend != :zn
        error("encode(Flange): EncodingOptions.backend must be :auto or :zn (got $(enc.backend))")
    end
    FG2 = (FG.field == enc.field) ? FG : change_field(FG, enc.field)
    P, pi = ZnEncoding.encode_poset_from_flanges((FG2,), enc;
                                                 poset_kind=enc.poset_kind,
                                                 session_cache=session_cache)
    H, M = _workflow_zn_pushforward_module(P, pi, FG2, session_cache, enc.poset_kind)
    pi2 = _compile_encoding_cached(P, pi, session_cache)
    res = EncodingResult(P, M, pi2; H=H, presentation=FG2, opts=enc, backend=:zn)
    return _return_encoding(res, output)
end

function encode(FG::Flange{K};
                backend::Symbol=:auto,
                max_regions=nothing,
                strict_eps=nothing,
                poset_kind::Symbol=:signature,
                field::Union{AbstractCoeffField,Nothing}=nothing,
                output::Symbol=:result,
                cache=:auto) where {K}
    session_cache = _resolve_workflow_session_cache(cache)
    field === nothing && (field = FG.field)
    enc2 = EncodingOptions(; backend=backend, max_regions=max_regions,
                           strict_eps=strict_eps, poset_kind=poset_kind, field=field)
    return encode(FG, enc2; output=output, cache=session_cache)
end

function encode(FGs::Union{AbstractVector{<:Flange}, Tuple{Vararg{Flange}}},
                enc::EncodingOptions;
                output::Symbol=:result,
                cache=:auto)
    session_cache = _resolve_workflow_session_cache(cache)
    if enc.backend != :auto && enc.backend != :zn
        error("encode(Vector{Flange}): EncodingOptions.backend must be :auto or :zn (got $(enc.backend))")
    end
    K2 = coeff_type(enc.field)
    FGs2 = Vector{Flange{K2}}(undef, length(FGs))
    @inbounds for i in eachindex(FGs)
        FGi = FGs[i]
        FGs2[i] = (FGi.field == enc.field) ? FGi : change_field(FGi, enc.field)
    end
    P, pi = ZnEncoding.encode_poset_from_flanges(FGs2, enc;
                                                 poset_kind=enc.poset_kind,
                                                 session_cache=session_cache)
    Hs = Vector{FiniteFringe.FringeModule{K2}}(undef, length(FGs2))
    Ms = Vector{PModule{K2}}(undef, length(FGs2))
    @inbounds for i in eachindex(FGs2)
        Hs[i], Ms[i] = _workflow_zn_pushforward_module(P, pi, FGs2[i], session_cache, enc.poset_kind)
    end
    out = Vector{EncodingResult}(undef, length(FGs))
    pi2 = _compile_encoding_cached(P, pi, session_cache)
    for i in eachindex(FGs2)
        H = Hs[i]
        out[i] = EncodingResult(P, Ms[i], pi2;
                                H=H, presentation=FGs2[i], opts=enc, backend=:zn)
    end
    return output === :result ? out : [_return_encoding(enc_i, output) for enc_i in out]
end

function encode(FGs::Union{AbstractVector{<:Flange}, Tuple{Vararg{Flange}}};
                backend::Symbol=:auto,
                max_regions=nothing,
                strict_eps=nothing,
                poset_kind::Symbol=:signature,
                field::Union{AbstractCoeffField,Nothing}=nothing,
                output::Symbol=:result,
                cache=:auto)
    session_cache = _resolve_workflow_session_cache(cache)
    field === nothing && (field = FGs[1].field)
    enc2 = EncodingOptions(; backend=backend, max_regions=max_regions,
                           strict_eps=strict_eps, poset_kind=poset_kind, field=field)
    return encode(FGs, enc2; output=output, cache=session_cache)
end

# -----------------------
# Map the declared grades to the vertices of the computed module.
"""
    encode(doc::FencDocument; max_regions=10_000, output=:result, cache=:auto)

Use the classifier and diagram recorded in a Fenc file. Individual queries
with `Advanced.dim_at`, `Advanced.structure_map` and `rank_map` leave the
diagram implicit. `max_regions` limits requests for all dimensions,
the full module, the order matrix or the cover graph. Set it to `nothing`
to remove the limit.
"""
function encode(d::Serialization.FencDocument; max_regions=10_000, output::Symbol=:result, cache=:auto)
    sc = _resolve_workflow_session_cache(cache)
    normalized = _normalize_encoding_output(output)
    enc = Serialization._fenc_result(d; max_regions, compile=(P,pi) -> _compile_encoding_cached(P,pi,sc))
    return normalized === :raw ? (enc.P, fringe_presentation(enc), enc.pi) : enc
end

"""Rank at two source grades or between two Fenc target labels."""
function rank_map(d::Serialization.FencDocument,x,y)
    return Serialization._fenc_call(() -> Serialization._fenc_source_rank(d,x,y))
end
function rank_map(d::Serialization.FencDocument;source,target)
    return Serialization._fenc_call(() -> Serialization._fenc_target_rank(
        Serialization._fenc_ready(d), Serialization._fenc_label(d,source), Serialization._fenc_label(d,target)))
end

struct _FiniteFringeMap
    order::Serialization._FiniteGrades
end
dimension(::_FiniteFringeMap) = nothing
EncodingCore._classifier_size(pi::_FiniteFringeMap) = pi.order.n
EncodingCore._supports_representatives(::_FiniteFringeMap) = true
Serialization._finite_identity_order(pi::_FiniteFringeMap) = pi.order
representatives(pi::_FiniteFringeMap) = Serialization._fenc_finite_grades(pi.order,1:pi.order.n)
Serialization._single_representative(pi::_FiniteFringeMap,v) =
    Serialization._finite_representative(pi.order,v)
axes_from_encoding(::_FiniteFringeMap) = nothing
locate(pi::_FiniteFringeMap, x) = Serialization._fringe_grade(pi.order, x)
_source_precedes(pi::_FiniteFringeMap, x, y) =
    Serialization._fringe_leq(pi.order, locate(pi, x), locate(pi, y))

function check_encoding_map(pi::_FiniteFringeMap; throw::Bool=false)
    P = pi.order
    issues = String[]
    if P.labels !== nothing && sort!(collect(values(P.labels))) != (1:P.n)
        push!(issues, "vertex names must correspond bijectively to the finite grades")
    end
    throw && !isempty(issues) && Base.throw(ArgumentError(first(issues)))
    return (; kind=:encoding_map, valid=isempty(issues), issues, parameter_dim=nothing,
            map_type=typeof(pi), vertices=P.n)
end
function check_query_point(pi::_FiniteFringeMap, x; throw::Bool=false)
    issues = String[]
    try
        locate(pi, x)
    catch err
        (throw || !(err isa ArgumentError)) && rethrow()
        push!(issues, sprint(showerror, err))
    end
    return (; kind=:encoding_query_point, valid=isempty(issues), issues, parameter_dim=nothing,
            map_type=typeof(pi))
end

"""
    rank_map(doc::FringeDocument, p, q)

Compute the map rank at `p <= q` directly from the presentation. Set `q = p`
for the dimension at `p`. Use a coordinate tuple for real or integer grades,
a string for a named vertex, and an integer for a numbered vertex.
"""
rank_map(d::Serialization.FringeDocument, p, q) = Serialization._fringe_rank(d, p, q)

struct _FringeEncodingMap <: AbstractPLikeEncodingMap
    n::Int
    exprs::Vector{Serialization._FringeExpr}
    labels::Dict{BitVector,Int}
end

dimension(pi::_FringeEncodingMap) = pi.n
Serialization._single_representative(::_FringeEncodingMap,v) = nothing
EncodingCore._sample_type(::_FringeEncodingMap) = QQ
EncodingCore._classifier_size(pi::_FringeEncodingMap) = length(pi.labels)

function Serialization._fenc_other_classifier(io, F, pi::_FiniteFringeMap, pres, order,
                                               stages, header, target, finish)
    header(:finite)
    Serialization._fenc_write_finite_source(io,pi.order)
    target()
    println(io, "classifier table")
    finish(1:pi.order.n)
end

function Serialization._fenc_other_classifier(io, F, pi::_FringeEncodingMap, pres, order,
                                               stages, header, target, finish)
    pres isa Serialization.FringeDocument ||
        Serialization._fenc_limit("the polynomial definitions are missing")
    header(:real)
    println(io, "parameters ", join(pres.parameters, ' '))
    target()
    spec = Serialization._fringe_prepare(pres, :syntax)
    defs = Dict(pres.regions)
    formulas = Vector{String}(undef, length(pi.labels))
    for (bits, id) in pi.labels
        terms = [(bits[i] ? "(" : "not (") * defs[name] * ")"
                 for (i, name) in enumerate(spec.names)]
        formulas[id] = isempty(terms) ? "true" : join(terms, " and ")
    end
    Serialization._fenc_write_cases(io, enumerate(formulas), stages)
end

function _locate_fringe(pi, x)
    grade = Serialization._fringe_coordinates(pi.n, x, false)
    bits = BitVector(Serialization._fringe_eval(e, grade) for e in pi.exprs)
    return pi.labels[bits]
end

locate(pi::_FringeEncodingMap, x::AbstractVector{<:Real}) = _locate_fringe(pi, x)
locate(pi::_FringeEncodingMap, x::NTuple{N,<:Real}) where {N} = _locate_fringe(pi, x)
locate(pi::_FringeEncodingMap, x::Tuple{Vararg{Real}}) = _locate_fringe(pi, x)

"""
    encode(document::FringeDocument; max_regions, output=:result, cache=:auto)

Compute the module of a PolynomialQQ, Flange or Finite presentation over
its declared field. For real grades the default limit is 10,000 membership
patterns. The integer lattice backend defaults to 200,000. A positive
`max_regions` sets the limit on patterns or, for a finite order, vertices.
Passing `nothing` removes the limit for real and finite grades and selects
the native default for integer grades. Reading and direct `rank_map` queries
do not enumerate the encoding.
"""
function encode(d::Serialization.FringeDocument;
                max_regions::Union{Nothing,Int}=d.domain === :real ? 10_000 : nothing,
                output::Symbol=:result, cache=:auto)
    normalized = _normalize_encoding_output(output)
    max_regions === nothing || max_regions > 0 ||
        throw(ArgumentError("max_regions must be positive or nothing"))
    session_cache = _resolve_workflow_session_cache(cache)
    if d.domain === :lattice
        spec = Serialization._fringe_checked(d)
        fg = Serialization._fringe_flange(d, spec)
        native = encode(fg; max_regions, cache=session_cache)
        res = EncodingResult(native.P, native.M, native.pi; H=native.H,
            presentation=d, opts=native.opts, backend=native.backend, meta=native.meta)
        return _return_encoding(res, normalized)
    elseif d.domain === :finite
        spec = Serialization._fringe_checked(d)
        max_regions !== nothing && spec.order.n > max_regions &&
            Serialization._fringe_unsupported("encoding exceeds max_regions=$max_regions")
        P = Serialization._fringe_poset(spec.order)
        pi = _compile_encoding_cached(P, _FiniteFringeMap(spec.order), session_cache)
        if normalized === :result && spec.order.n > 0 && length(spec.order.sizes) == 1 &&
           d.matrix isa Serialization._FringeMatrix
            H = nothing
            M = Serialization._fringe_intervals(d, spec, P)
        else
            H = Serialization._fringe_native(d, spec, P)
            normalized === :raw && return (P, H, pi)
            M = pmodule_from_fringe(H)
        end
        opts = EncodingOptions(; field=d.field, max_regions)
        res = EncodingResult(P, M, pi; H, presentation=d, opts, backend=:finite)
        return _return_encoding(res, normalized)
    end
    spec = Serialization._fringe_prepare(d, :strict)
    limit = something(max_regions, typemax(Int))
    patterns = Serialization._fringe_geometry(d, spec; max_regions=limit)
    # A larger grade can add columns and remove rows. Both sets of bits
    # must increase in the signature order, so the row bits mark absence.
    births = BitVector[b[spec.cols] for b in patterns]
    deaths = BitVector[.!b[spec.rows] for b in patterns]
    P = ZnEncoding.SignaturePoset(births, deaths)
    U, D = PLPolyhedra._images_on_P(P, births, deaths, eachindex(d.columns), eachindex(d.rows))
    H = FringeModule{eltype(d.matrix)}(P, U, D, Serialization._fringe_native_matrix(d.matrix); field=d.field)
    M = pmodule_from_fringe(H)
    pi = _FringeEncodingMap(length(d.parameters), spec.exprs, Dict(b=>i for (i,b) in enumerate(patterns)))
    compiled = _compile_encoding_cached(P, pi, session_cache)
    opts = EncodingOptions(; field=d.field, max_regions)
    res = EncodingResult(P, M, compiled; H, presentation=d, opts, backend=:fringe)
    return _return_encoding(res, normalized)
end

function encode(F::PLPolyhedra.PLFringe, enc::EncodingOptions=EncodingOptions();
                output::Symbol=:result,
                cache=:auto)
    session_cache = _resolve_workflow_session_cache(cache)
    P, H, pi = encode_from_fringe(F, enc)
    M = pmodule_from_fringe(H)
    b = choose_pl_backend(F; opts=enc)
    pi2 = _compile_encoding_cached(P, pi, session_cache)
    res = EncodingResult(P, M, pi2; H=H, presentation=F, opts=enc, backend=b)
    return _return_encoding(res, output)
end

function encode(Ups::Vector{BoxUpset}, Downs::Vector{BoxDownset}, Phi::AbstractMatrix,
                enc::EncodingOptions=EncodingOptions();
                output::Symbol=:result,
                cache=:auto)
    session_cache = _resolve_workflow_session_cache(cache)
    P, H, pi = encode_from_fringe(Ups, Downs, Phi, enc)
    M = pmodule_from_fringe(H)
    b = choose_pl_backend(Ups, Downs; opts=enc)
    pi2 = _compile_encoding_cached(P, pi, session_cache)
    res = EncodingResult(P, M, pi2;
                         H=H, presentation=(Ups=Ups, Downs=Downs, Phi=Phi),
                         opts=enc, backend=b)
    return _return_encoding(res, output)
end

# Convenience overloads for common BoxFringe encodings
encode(Ups::Vector{BoxUpset}, Downs::Vector{BoxDownset}, enc::EncodingOptions;
       output::Symbol=:result,
       cache=:auto) =
    encode(Ups, Downs,
           reshape(ones(QQ, length(Downs) * length(Ups)), length(Downs), length(Ups)),
           enc; output=output, cache=cache)

function encode(Ups::Vector{BoxUpset}, Downs::Vector{BoxDownset};
                backend::Symbol=:auto, max_regions=nothing, strict_eps=nothing,
                poset_kind::Symbol=:signature, field::AbstractCoeffField=QQField(),
                output::Symbol=:result,
                cache=:auto)
    enc = EncodingOptions(; backend=backend, max_regions=max_regions,
                          strict_eps=strict_eps, poset_kind=poset_kind, field=field)
    return encode(Ups, Downs, enc; output=output, cache=cache)
end

function encode(Ups::Vector{BoxUpset}, Downs::Vector{BoxDownset}, Phi_vec::AbstractVector,
                enc::EncodingOptions=EncodingOptions();
                output::Symbol=:result,
                cache=:auto)
    Phi = reshape(Phi_vec, length(Downs), length(Ups))
    return encode(Ups, Downs, Phi, enc; output=output, cache=cache)
end

function _encode_synthetic_box_fringe(B,
                                      enc::EncodingOptions=EncodingOptions();
                                      output::Symbol=:encoding_result,
                                      cache=:auto)
    session_cache = _resolve_workflow_session_cache(cache)
    Ups = FiniteFringe.birth_upsets(B)
    Downs = FiniteFringe.death_downsets(B)
    Phi = FlangeZn.coefficient_matrix(B)
    P, H, pi = encode_from_fringe(Ups, Downs, Phi, enc)
    M = pmodule_from_fringe(H)
    b = choose_pl_backend(Ups, Downs; opts=enc)
    pi2 = _compile_encoding_cached(P, pi, session_cache)
    res = EncodingResult(P, M, pi2;
                         H=H, presentation=B,
                         opts=enc, backend=b)
    return _return_encoding(res, output)
end

function encode(Fs::AbstractVector{<:PLPolyhedra.PLFringe}, enc::EncodingOptions;
                output::Symbol=:result,
                cache=:auto)
    session_cache = _resolve_workflow_session_cache(cache)
    # Today, only the PLPolyhedra backend supports common-encoding multiple PL fringes.
    if _normalize_pl_backend(enc.backend) == :pl_backend
        error("encode(Vector{PLFringe}): common encoding for PLBackend is not implemented; use backend=:pl or backend=:auto.")
    end
    if enc.backend != :auto && enc.backend != :pl
        error("encode(Vector{PLFringe}): EncodingOptions.backend must be :auto or :pl (got $(enc.backend))")
    end
    P, Hs, pi = PLPolyhedra.encode_from_PL_fringes(Fs, enc; poset_kind=enc.poset_kind)
    out = Vector{EncodingResult}(undef, length(Fs))
    pi2 = _compile_encoding_cached(P, pi, session_cache)
    for i in eachindex(Fs)
        H = Hs[i]
        out[i] = EncodingResult(P, pmodule_from_fringe(H), pi2;
                                H=H, presentation=Fs[i], opts=enc, backend=:pl)
    end
    return output === :result ? out : [_return_encoding(enc_i, output) for enc_i in out]
end

function encode(Fs::Tuple{Vararg{PLPolyhedra.PLFringe}}, enc::EncodingOptions;
                output::Symbol=:result,
                cache=:auto)
    return encode(PLPolyhedra.PLFringe[Fs...], enc; output=output, cache=cache)
end

encode(Fs::AbstractVector{<:PLPolyhedra.PLFringe};
       enc::EncodingOptions=EncodingOptions(),
       output::Symbol=:result,
       cache=:auto) =
    encode(Fs, enc;
           output=output,
           cache=cache)

function encode(Fs::Tuple{Vararg{PLPolyhedra.PLFringe}};
                enc::EncodingOptions=EncodingOptions(),
                output::Symbol=:result,
                cache=:auto)
    return encode(PLPolyhedra.PLFringe[Fs...];
                  enc=enc,
                  output=output,
                  cache=cache)
end

# -----------------------------------------------------------------------------
# Coarsening / compression of finite encodings

"""
    coarsen(enc::EncodingResult; method=:auto, max_cells=250_000, cache=:auto) -> EncodingResult

Use a fringe presentation to build an uptight encoding. Push the presentation
along the resulting assignment `g` and rebuild the diagram on the new poset.
Fenc diagrams with a constant dimension and identity cover maps reduce
to one label when this follows from the records. With `method=:auto`,
a Fringe diagram on a product of chains uses intervals along each axis
with fixed active rows and columns. A cell classifier keeps only the
required cuts. For an explicit table, `max_cells` limits new runs in
the assignment. Use `nothing` to allow a larger table.
A planar quotient on cells uses the joins of generator and relation
grades. Otherwise the fringe construction may require the full diagram.
Use `Advanced.encoding_requirements(enc; method)` to inspect this choice.

If `enc` has a classifier `pi`, the result assigns grade `x` to
`g(locate(pi, x))`. Membership and order still refer to the original
grades. No representative grades are required. Use `write_fenc` to save
the composed classifier with the new diagram.

Cache contract
- `cache=:auto` uses a one-shot workflow cache,
- `cache=sc::SessionCache` reuses the postcomposition/compiled-encoding
  wrapper across repeated coarsening workflows.

Cheap-first workflow
- compare `describe(enc)` and `describe(coarsen(enc))`,
- inspect the resulting `EncodingResult` before unwrapping raw pieces.

```jldoctest
julia> using TamerOp

julia> const PLB = TamerOp.PLBackend;

julia> enc = TamerOp.encode([PLB.BoxUpset([0.0])], [PLB.BoxDownset([2.0])];
                                 backend=:pl_backend);

julia> TamerOp.describe(TamerOp.coarsen(enc)).kind
:encoding_result
```
"""
function coarsen(enc::EncodingResult;
                 method::Symbol = :auto,
                 max_cells=Serialization._FENC_MAX_CELLS,
                 cache=:auto)
    Serialization._fenc_cell_budget(max_cells)
    session_cache = _resolve_workflow_session_cache(cache)
    method in (:auto,:uptight) || error("coarsen: unsupported method=$method")
    plan = Serialization._coarsening_plan(enc,method)
    if plan.route in (:constant,:constant_grid,:chain,:grid)
        return Serialization._reduce_diagram(enc,plan;max_cells)
    elseif plan.route === :joins
        return Serialization.reclassify(enc;classifier=:joins)
    end
    H = plan.route === :fringe ? enc.H : nothing
    embedding = nothing
    if H === nothing
        H,embedding = IndicatorResolutions._fringe_presentation_scalar(
            materialize_module(enc.M);with_embedding=true)
    end

    # 1) Compute coarsening map pi : (old P) -> (new P2)
    upt = build_uptight_encoding_from_fringe(H)
    pi = upt.pi

    # 2) Push fringe module forward along pi
    H2 = pushforward_fringe_along_encoding(H, pi)

    # 3) Rebuild pmodule on the coarsened region poset
    M2,witness = IndicatorResolutions._coarsened_image(H2,pi.pi_of_q,embedding)

    # 4) Postcompose old ambient classifier with the coarsening map
    pi2c = _workflow_postcomposed_classifier(enc, pi, session_cache)

    return EncodingResult(pi.P, M2, pi2c;
        H = H2,
        link = Serialization._EncodingStep(enc,:coarsening,witness),
        presentation = enc.presentation,
        opts = enc.opts,
        backend = enc.backend,
        meta = enc.meta,
    )
end

@inline function _workflow_postcomposed_classifier(enc::EncodingResult, pi, session_cache)
    raw_pi = enc.pi
    raw_pi === nothing && return nothing
    raw_pi isa AbstractPLikeEncodingMap || throw(ArgumentError("cannot compose classifier $(typeof(raw_pi))"))
    pi2 = PostcomposedEncodingMap(raw_pi, pi)
    return _compile_encoding_cached(pi.P, pi2, session_cache)
end

@inline function _workflow_translation_meta(enc::EncodingResult, kind::Symbol; kwargs...)
    extra = NamedTuple(kwargs)
    if enc.meta isa NamedTuple
        return merge(enc.meta, (translation_kind=kind,), extra)
    elseif enc.meta isa AbstractDict
        d = copy(enc.meta)
        d[:translation_kind] = kind
        for (k, v) in pairs(extra)
            d[k] = v
        end
        return d
    end
    return merge((translation_kind=kind, source_meta=enc.meta), extra)
end

@inline function _workflow_translation_result(kind::Symbol,
                                              M::PModule,
                                              pi,
                                              enc::EncodingResult;
                                              classifier=nothing,
                                              meta=NamedTuple())
    return ModuleTranslationResult(kind, M, pi;
                                   classifier=classifier,
                                   source=enc,
                                   meta=meta)
end

# -----------------------------------------------------------------------------
# Accessors (avoid field spelunking in user code / docs)
# -----------------------------------------------------------------------------

"""
    poset(enc::EncodingResult)

Return the finite encoding poset used by `enc`.
"""
poset(enc::EncodingResult) = enc.P

"""
    pmodule(enc::EncodingResult)

Return the encoded module stored inside `enc`.

For a lazy encoding this explicitly computes and caches the full module,
including structure maps. Use `describe(enc)` to inspect stored information
without computation, or `dimensions(enc)` for dimensions without full maps.
"""
pmodule(enc::EncodingResult) = materialize_module(enc.M)

"""
    fringe_presentation(enc::EncodingResult)

Compute a fringe presentation on the finite poset of `enc`, materializing
the module if needed. The ambient classifier remains available through
`encoding_map(enc)`. To inspect an already retained presentation without
computing one, use `encoding_presentation(enc)`.
"""
fringe_presentation(enc::EncodingResult) = fringe_presentation(pmodule(enc))

"""
    classifier(enc::EncodingResult)

Return the classifier / encoding map `pi` stored inside `enc`.
"""
classifier(enc::EncodingResult) = enc.pi

"""
    backend(enc::EncodingResult)

Return the backend symbol used during encoding.
"""
backend(enc::EncodingResult) = enc.backend

FiniteFringe.field(enc::EncodingResult) = _coefficient_field(enc)

"""
    presentation(enc::EncodingResult)

Return the retained presentation or Fenc document, or `nothing` if absent.
"""
presentation(enc::EncodingResult) = enc.presentation


# -----------------------------------------------------------------------------
# Change-of-poset orchestration on workflow results
# -----------------------------------------------------------------------------

"""
    common_refinement(A::EncodingResult, B::EncodingResult; realized=false,
                      max_regions=10_000, max_cells=250_000, cache=:auto, kwargs...)

Translate two encoded modules to a common refinement poset and return the typed
change-of-poset result from `ChangeOfPosets`.

The default uses an abstract Cartesian product or the shared finite poset
when already equal. Use `realized=true` for encodings on a common source
to restrict both diagrams to the label pairs attained at some grade.
`max_regions` bounds these pairs and `max_cells` limits refinement work.
Use `encoding_map(result)` and `TamerOp.Advanced.translated_encodings(result)`
to retain the common classifier. With `realized=true, lazy=true`, query pairs
at individual grades without listing the joint image. The induced product order can
add comparisons. This operation gives no invariance claim for Ext or Tor.

This is the workflow entrypoint for "put these two encoded objects on one
finite poset so I can inspect the translated pair". The returned
`CommonRefinementTranslationResult` is already a semantic owner-level result
object, so the workflow layer forwards it directly instead of repackaging it.

Cheap-first workflow
- inspect `describe(out)` first,
- then use `common_poset(out)` and `translated_modules(out)`,
- only then feed the translated modules into heavier Hom or derived-functor
  calculations.

Cache contract
- `cache=:auto` is the canonical one-shot path,
- `cache=sc::SessionCache` reuses common-refinement translation plans across
  repeated calls.
"""
function common_refinement(A::EncodingResult, B::EncodingResult; cache=:auto,
                           realized::Bool=false, lazy::Bool=false, max_regions=10_000,
                           max_cells=250_000, kwargs...)
    lazy && !realized && throw(ArgumentError("lazy refinement requires realized=true"))
    if realized
        joint = ChangeOfPosets.joint_encoding(A,B;max_regions,max_cells,lazy)
        if lazy
            isempty(kwargs) || throw(ArgumentError("unexpected options for lazy refinement"))
            return joint
        end
        return _translate_joint(A,B,joint,cache;kwargs...)
    end
    session_cache = _resolve_workflow_session_cache(cache)
    return ChangeOfPosets.encode_pmodules_to_common_poset(
        pmodule(A),
        pmodule(B);
        session_cache=session_cache, kwargs...,
    )
end

function common_refinement(A::EncodingResult, B::EncodingResult,
                           joint::ChangeOfPosets.JointEncodingResult;
                           cache=:auto, check::Bool=true, max_regions=10_000, max_cells=250_000)
    check && ChangeOfPosets.check_joint_encoding(joint,A,B;throw=true,max_regions,max_cells)
    return _translate_joint(A,B,joint,cache;check=false)
end

function _translate_joint(A,B,joint,cache;check::Bool=true)
    session_cache = _resolve_workflow_session_cache(cache)
    r = ChangeOfPosets.encode_pmodules_to_common_poset(
        _query_diagram(A), _query_diagram(B), joint; session_cache, check)
    translated(enc,M) = EncodingResult(r.P,M,joint.pi; opts=enc.opts,backend=enc.backend,
        link=Serialization._EncodingStep(enc,:pullback,(;)))
    encodings = (left=translated(A,r.Ms[1]),right=translated(B,r.Ms[2]))
    return ChangeOfPosets.CommonRefinementTranslationResult(r.P,r.Ms,r.pi1,r.pi2,
                                                            r.refinement,encodings)
end

# Workflow owns these root bindings. Preserve the owner-native module and
# morphism methods alongside the EncodingResult orchestration below.
restriction(pi::EncodingMap, object::Union{PModule,PMorphism}; kwargs...) =
    ChangeOfPosets.restriction(pi, object; kwargs...)

pushforward_left(pi::EncodingMap, object::Union{PModule,PMorphism}; kwargs...) =
    ChangeOfPosets.pushforward_left(pi, object; kwargs...)

pushforward_right(pi::EncodingMap, object::Union{PModule,PMorphism}; kwargs...) =
    ChangeOfPosets.pushforward_right(pi, object; kwargs...)

derived_pushforward_left(pi::EncodingMap, object::Union{PModule,PMorphism},
                         opts::DerivedFunctorOptions; kwargs...) =
    ChangeOfPosets.derived_pushforward_left(pi, object, opts; kwargs...)

derived_pushforward_left(pi::EncodingMap, object::Union{PModule,PMorphism}; kwargs...) =
    ChangeOfPosets.derived_pushforward_left(pi, object; kwargs...)

derived_pushforward_right(pi::EncodingMap, object::Union{PModule,PMorphism},
                          opts::DerivedFunctorOptions; kwargs...) =
    ChangeOfPosets.derived_pushforward_right(pi, object, opts; kwargs...)

derived_pushforward_right(pi::EncodingMap, object::Union{PModule,PMorphism}; kwargs...) =
    ChangeOfPosets.derived_pushforward_right(pi, object; kwargs...)

"""
    restriction(pi, enc::EncodingResult; cache=:auto) -> ModuleTranslationResult

Canonical workflow wrapper for change-of-poset restriction on an encoded module.

For a finite map, restriction requests only the spaces and maps on its image.
The result retains the input through [`source_result`](@ref).

Because restriction along `pi : Q -> P` does not generally determine an ambient
classifier into `Q`, the returned [`ModuleTranslationResult`](@ref) typically
has no ambient encoding map.

Cache contract
- `cache=:auto` is the canonical one-shot path,
- `cache=sc::SessionCache` can reuse translation plans for explicit modules.
"""
function restriction(pi, enc::EncodingResult; cache=:auto, kwargs...)
    session_cache = _resolve_workflow_session_cache(cache)
    diagram = pi isa EncodingMap ? _query_diagram(enc) : pmodule(enc)
    M = ChangeOfPosets.restriction(pi, diagram; session_cache=session_cache, kwargs...)
    meta = _workflow_translation_meta(enc, :restriction)
    return _workflow_translation_result(:restriction, M, pi, enc; classifier=nothing, meta=meta)
end

"""
    pushforward_left(pi, enc::EncodingResult; cache=:auto) -> ModuleTranslationResult

Canonical workflow wrapper for left pushforward along a finite monotone map.

This delegates to `ChangeOfPosets.pushforward_left(pi, pmodule(enc); ...)`,
postcomposes the ambient classifier when available, and returns a typed
[`ModuleTranslationResult`](@ref) that keeps `enc` as its source.
"""
function pushforward_left(pi, enc::EncodingResult; cache=:auto, kwargs...)
    session_cache = _resolve_workflow_session_cache(cache)
    M = ChangeOfPosets.pushforward_left(pi, pmodule(enc); session_cache=session_cache, kwargs...)
    cls = _workflow_postcomposed_classifier(enc, pi, session_cache)
    meta = _workflow_translation_meta(enc, :pushforward_left)
    return _workflow_translation_result(:pushforward_left, M, pi, enc; classifier=cls, meta=meta)
end

"""
    pushforward_right(pi, enc::EncodingResult; cache=:auto) -> ModuleTranslationResult

Canonical workflow wrapper for right pushforward along a finite monotone map.

This delegates to `ChangeOfPosets.pushforward_right(pi, pmodule(enc); ...)`,
postcomposes the ambient classifier when available, and returns a typed
[`ModuleTranslationResult`](@ref) with preserved provenance.
"""
function pushforward_right(pi, enc::EncodingResult; cache=:auto, kwargs...)
    session_cache = _resolve_workflow_session_cache(cache)
    M = ChangeOfPosets.pushforward_right(pi, pmodule(enc); session_cache=session_cache, kwargs...)
    cls = _workflow_postcomposed_classifier(enc, pi, session_cache)
    meta = _workflow_translation_meta(enc, :pushforward_right)
    return _workflow_translation_result(:pushforward_right, M, pi, enc; classifier=cls, meta=meta)
end

"""
    derived_pushforward_left(pi, enc::EncodingResult; opts=DerivedFunctorOptions(), cache=:auto) -> Vector{ModuleTranslationResult}

Canonical workflow wrapper for the left-derived pushforward of an encoded module.

The returned vector stores one [`ModuleTranslationResult`](@ref) per derived
degree, with degree `i` recorded in `result.meta.derived_degree`.
"""
function derived_pushforward_left(pi, enc::EncodingResult;
                                  opts::DerivedFunctorOptions=DerivedFunctorOptions(),
                                  cache=:auto,
                                  kwargs...)
    session_cache = _resolve_workflow_session_cache(cache)
    Ms = ChangeOfPosets.derived_pushforward_left(pi, pmodule(enc), opts; session_cache=session_cache, kwargs...)
    cls = _workflow_postcomposed_classifier(enc, pi, session_cache)
    out = Vector{ModuleTranslationResult}(undef, length(Ms))
    @inbounds for i in eachindex(Ms)
        meta = _workflow_translation_meta(enc, :derived_pushforward_left;
                                          derived_degree=i - 1,
                                          derived_opts=opts)
        out[i] = _workflow_translation_result(:derived_pushforward_left, Ms[i], pi, enc;
                                              classifier=cls, meta=meta)
    end
    return out
end

"""
    derived_pushforward_right(pi, enc::EncodingResult; opts=DerivedFunctorOptions(), cache=:auto) -> Vector{ModuleTranslationResult}

Canonical workflow wrapper for the right-derived pushforward of an encoded module.

The returned vector stores one [`ModuleTranslationResult`](@ref) per derived
degree, with degree `i` recorded in `result.meta.derived_degree`.
"""
function derived_pushforward_right(pi, enc::EncodingResult;
                                   opts::DerivedFunctorOptions=DerivedFunctorOptions(),
                                   cache=:auto,
                                   kwargs...)
    session_cache = _resolve_workflow_session_cache(cache)
    Ms = ChangeOfPosets.derived_pushforward_right(pi, pmodule(enc), opts; session_cache=session_cache, kwargs...)
    cls = _workflow_postcomposed_classifier(enc, pi, session_cache)
    out = Vector{ModuleTranslationResult}(undef, length(Ms))
    @inbounds for i in eachindex(Ms)
        meta = _workflow_translation_meta(enc, :derived_pushforward_right;
                                          derived_degree=i - 1,
                                          derived_opts=opts)
        out[i] = _workflow_translation_result(:derived_pushforward_right, Ms[i], pi, enc;
                                              classifier=cls, meta=meta)
    end
    return out
end

# -----------------------------------------------------------------------------
# Homological algebra helpers for ResolutionResult
# -----------------------------------------------------------------------------

"""
    resolution(res::ResolutionResult)

Return the underlying resolution object stored inside `res`.
"""
resolution(res::ResolutionResult) = res.res

"""
    betti(res::ResolutionResult)

Return the Betti table stored inside `res` (may be `nothing`).
"""
betti(res::ResolutionResult) = res.betti

"""
    minimality_report(res::ResolutionResult)

Return the minimality report stored inside `res` (may be `nothing`).
"""
minimality_report(res::ResolutionResult) = res.minimality

# Forward minimality helpers for explicit resolution objects.
minimality_report(res::DerivedFunctors.Resolutions.ProjectiveResolution{K};
                  check_cover::Bool=true) where {K} =
    DerivedFunctors.minimality_report(res; check_cover=check_cover)
minimality_report(res::DerivedFunctors.Resolutions.InjectiveResolution{K};
                  check_hull::Bool=true) where {K} =
    DerivedFunctors.minimality_report(res; check_hull=check_hull)

"""
    is_minimal(res::ResolutionResult) -> Bool

Return whether the resolution stored in `res` was proven minimal by the chosen backend.
"""
is_minimal(res::ResolutionResult) = res.minimality !== nothing

is_minimal(res::DerivedFunctors.Resolutions.ProjectiveResolution{K};
           check_cover::Bool=true) where {K} =
    DerivedFunctors.is_minimal(res; check_cover=check_cover)
is_minimal(res::DerivedFunctors.Resolutions.InjectiveResolution{K};
           check_hull::Bool=true) where {K} =
    DerivedFunctors.is_minimal(res; check_hull=check_hull)

assert_minimal(res::DerivedFunctors.Resolutions.ProjectiveResolution{K};
               check_cover::Bool=true) where {K} =
    DerivedFunctors.assert_minimal(res; check_cover=check_cover)
assert_minimal(res::DerivedFunctors.Resolutions.InjectiveResolution{K};
               check_hull::Bool=true) where {K} =
    DerivedFunctors.assert_minimal(res; check_hull=check_hull)

"""
    betti_table(enc::EncodingResult; opts=ResolutionOptions(), cache=:auto, pad_to=nothing, vertices=nothing) -> Matrix{Int}
    betti_table(res::ResolutionResult; pad_to=nothing) -> Matrix{Int}

Cheap workflow wrapper returning a dense Betti table.

This is the canonical notebook-facing path when you want multiplicity data from
a projective resolution without inspecting resolution internals directly.

Workflow policy
- `vertices=[v1, v2, ...]` selects columns in the supplied order. With
  `cache=:auto` or an implicit diagram, grids use local Koszul queries
  when supported. Other posets use a full resolution. Unpadded selected tables
  trim their own trailing zero rows,
- on `EncodingResult`, this builds or reuses a projective resolution through
  [`resolve`](@ref) when a specialized query is unavailable,
- on `ResolutionResult`, this formats the stored projective resolution directly,
- use [`resolve`](@ref) when you want the full typed wrapper and provenance.

Cache contract
- `cache=:auto` is the canonical one-shot path,
- `cache=sc::SessionCache` reuses the same workflow resolution cache across
  repeated Betti, Ext, and resolution calls.

```jldoctest
julia> using TamerOp

julia> const PLB = TamerOp.PLBackend;

julia> enc = TamerOp.encode([PLB.BoxUpset([0.0])], [PLB.BoxDownset([2.0])];
                                 backend=:pl_backend);

julia> TamerOp.betti_table(enc) isa Matrix{Int}
true
```
"""
betti_table(res::DerivedFunctors.Resolutions.ProjectiveResolution{K};
            pad_to::Union{Nothing,Int}=nothing) where {K} =
    DerivedFunctors.betti_table(res; pad_to=pad_to)

function betti_table(res::ResolutionResult; pad_to::Union{Nothing,Int}=nothing)
    resobj = resolution(res)
    resobj isa DerivedFunctors.Resolutions.ProjectiveResolution ||
        error("betti_table: expected a projective ResolutionResult; use bass_table for injective results.")
    return DerivedFunctors.betti_table(resobj; pad_to=pad_to)
end

_specialized_betti_table(enc,opts,pad_to) = nothing

betti_table(p::H0Presentations.H0Presentation; kwargs...) = H0Presentations.betti_table(p; kwargs...)

betti_table(M::Union{PModule,FringeModule}; kwargs...) = DerivedFunctors.betti_table(M; kwargs...)

function betti_table(enc::EncodingResult;
                     opts::ResolutionOptions=ResolutionOptions(),
                     cache=:auto,
                     pad_to::Union{Nothing,Int}=nothing,
                     vertices=nothing)
    if vertices !== nothing
        ids = DerivedFunctors._betti_vertices(enc.P, vertices)
        pad_to === nothing || pad_to >= 0 || throw(ArgumentError("betti_table: pad_to must be nonnegative"))
        if cache === :auto || enc.M isa Modules._ImplicitDiagram
            _resolve_workflow_session_cache(cache)
            return DerivedFunctors.betti_table(enc.M; vertices=ids, opts, pad_to)
        end
        # An explicit session retains the full resolution for subsequent Ext
        # and resolution tasks, as for the existing unselected workflow.
        res = resolve(enc; kind=:projective, opts, cache)
        return DerivedFunctors._selected_betti_columns(betti_table(res; pad_to), ids, pad_to)
    end
    if cache === :auto
        specialized = _specialized_betti_table(enc,opts,pad_to)
        specialized === nothing || return specialized
    end
    res = resolve(enc; kind=:projective, opts=opts, cache=cache)
    return betti_table(res; pad_to=pad_to)
end

"""
    bass_table(enc::EncodingResult; opts=ResolutionOptions(), cache=:auto, pad_to=nothing) -> Matrix{Int}
    bass_table(res::ResolutionResult; pad_to=nothing) -> Matrix{Int}

Cheap workflow wrapper returning a dense Bass table.

This is the canonical notebook-facing path when you want multiplicity data from
an injective resolution without inspecting resolution internals directly.

Workflow policy
- on `EncodingResult`, this builds or reuses an injective resolution through
  [`resolve`](@ref) and returns the bare dense matrix,
- on `ResolutionResult`, this formats the stored injective resolution directly,
- use [`resolve`](@ref) when you want the full typed wrapper and provenance.

Cache contract
- `cache=:auto` is the canonical one-shot path,
- `cache=sc::SessionCache` reuses the same workflow resolution cache across
  repeated Bass, Ext, and resolution calls.

```jldoctest
julia> using TamerOp

julia> const PLB = TamerOp.PLBackend;

julia> enc = TamerOp.encode([PLB.BoxUpset([0.0])], [PLB.BoxDownset([2.0])];
                                 backend=:pl_backend);

julia> TamerOp.bass_table(enc) isa Matrix{Int}
true
```
"""
bass_table(res::DerivedFunctors.Resolutions.InjectiveResolution{K};
           pad_to::Union{Nothing,Int}=nothing) where {K} =
    DerivedFunctors.bass_table(res; pad_to=pad_to)

function bass_table(res::ResolutionResult; pad_to::Union{Nothing,Int}=nothing)
    resobj = resolution(res)
    resobj isa DerivedFunctors.Resolutions.InjectiveResolution ||
        error("bass_table: expected an injective ResolutionResult; use betti_table for projective results.")
    return DerivedFunctors.bass_table(resobj; pad_to=pad_to)
end

function bass_table(enc::EncodingResult;
                    opts::ResolutionOptions=ResolutionOptions(),
                    cache=:auto,
                    pad_to::Union{Nothing,Int}=nothing)
    res = resolve(enc; kind=:injective, opts=opts, cache=cache)
    return bass_table(res; pad_to=pad_to)
end

@inline function _workflow_geometry_get(cache::Union{Nothing,EncodingCache}, key)
    cache === nothing && return nothing
    Base.lock(cache.lock)
    try
        entry = get(cache.geometry, key, nothing)
        return entry === nothing ? nothing : entry.value
    finally
        Base.unlock(cache.lock)
    end
end

@inline function _workflow_geometry_set!(cache::Union{Nothing,EncodingCache}, key, value)
    cache === nothing && return value
    Base.lock(cache.lock)
    try
        cache.geometry[key] = GeometryCachePayload(value)
    finally
        Base.unlock(cache.lock)
    end
    return value
end

@inline function _workflow_fibered2d_box_key(box)
    box === nothing && return nothing
    box === :auto && return :auto
    return (Tuple(box[1]), Tuple(box[2]))
end

@inline function _workflow_fibered2d_arrangement_key(pi,
                                                   opts::InvariantOptions;
                                                   normalize_dirs=:L1,
                                                   include_axes::Bool=false,
                                                   atol::Real=1e-12,
                                                   max_combinations::Int=200_000,
                                                   max_vertices::Int=20_000,
                                                   max_cells::Int=5_000_000,
                                                   precompute::Symbol=:cells_barcodes)
    arr_precompute = precompute in (:cells, :cells_barcodes) ? :cells : :none
    # Session wrapping may recreate optional representatives on every call.
    # The arrangement belongs to the underlying classifier, not that wrapper.
    pi0 = pi isa CompiledEncoding ? pi.pi : pi
    return (
        :workflow_fibered2d_arrangement,
        UInt(objectid(pi0)),
        _workflow_fibered2d_box_key(opts.box),
        opts.strict,
        normalize_dirs,
        include_axes,
        Float64(atol),
        max_combinations,
        max_vertices,
        max_cells,
        arr_precompute,
    )
end

@inline function _workflow_fibered2d_family_key(arr;
                                              weight::Symbol=:lesnick_l1,
                                              store_values::Bool=true)
    return (
        :workflow_fibered2d_family,
        UInt(objectid(arr)),
        weight,
        store_values,
    )
end

function _workflow_fibered2d_arrangement(pi,
                                       opts::InvariantOptions,
                                       cache::Union{Nothing,EncodingCache};
                                       normalize_dirs=:L1,
                                       include_axes::Bool=false,
                                       atol::Real=1e-12,
                                       max_combinations::Int=200_000,
                                       max_vertices::Int=20_000,
                                       max_cells::Int=5_000_000,
                                       precompute::Symbol=:cells_barcodes)
    key = _workflow_fibered2d_arrangement_key(
        pi,
        opts;
        normalize_dirs=normalize_dirs,
        include_axes=include_axes,
        atol=atol,
        max_combinations=max_combinations,
        max_vertices=max_vertices,
        max_cells=max_cells,
        precompute=precompute,
    )
    cached = _workflow_geometry_get(cache, key)
    cached === nothing || return cached
    arr_precompute = precompute in (:cells, :cells_barcodes) ? :cells : :none
    arr = Fibered2D.fibered_arrangement_2d(
        pi,
        opts;
        normalize_dirs=normalize_dirs,
        include_axes=include_axes,
        atol=atol,
        max_combinations=max_combinations,
        max_vertices=max_vertices,
        max_cells=max_cells,
        precompute=arr_precompute,
    )
    return _workflow_geometry_set!(cache, key, arr)
end

function _workflow_fibered2d_family(arr,
                                  cache::Union{Nothing,EncodingCache};
                                  weight::Symbol=:lesnick_l1,
                                  store_values::Bool=true)
    key = _workflow_fibered2d_family_key(arr; weight=weight, store_values=store_values)
    cached = _workflow_geometry_get(cache, key)
    cached === nothing || return cached
    fam = Fibered2D.fibered_slice_family_2d(
        arr;
        direction_weight=weight,
        store_values=store_values,
    )
    return _workflow_geometry_set!(cache, key, fam)
end

function _workflow_fibered2d_barcode_cache(M, arr, cache::Union{Nothing,EncodingCache})
    key = (:workflow_fibered2d_barcode, UInt(objectid(M)), UInt(objectid(arr)))
    cached = _workflow_geometry_get(cache, key)
    cached === nothing || return cached
    result = Fibered2D.fibered_barcode_cache_2d(M, arr; precompute=:none)
    return _workflow_geometry_set!(cache, key, result)
end

# A saved view may retain independent rows and columns for inspection.
# Equal dimensions and cover ranks do not certify a module isomorphism.
# Use the Fenc diagram for computations even if those tests agree.
_workflow_computational_fringe(enc) = enc.M isa Serialization._FencModule ? nothing : enc.H

@inline function _workflow_fringe_cache_key(enc::EncodingResult)
    return (
        :workflow_fringe_from_encoding,
        UInt(objectid(enc.P)),
        UInt(objectid(enc.M)),
    )
end

@inline function _workflow_fringe_for_hom_dimension(enc::EncodingResult,
                                                    cache::Union{Nothing,EncodingCache})
    H = _workflow_computational_fringe(enc)
    H === nothing || return H

    key = _workflow_fringe_cache_key(enc)
    cached = _workflow_geometry_get(cache, key)
    cached === nothing || return cached

    Hnew = fringe_presentation(pmodule(enc))
    return _workflow_geometry_set!(cache, key, Hnew)
end

@inline function _workflow_hom_transport(transport::Symbol)
    transport in (:shared, :common_refinement) ||
        throw(ArgumentError("transport must be :shared or :common_refinement, got $(repr(transport))."))
    return transport
end


# -----------------------------------------------------------------------------
# Derived functors and invariants from workflow objects

"""
    hom_dimension(A::EncodingResult, B::EncodingResult; cache=:auto,
                  transport=:shared) -> Int

Return the dimension of `Hom(A,B)` using the cheapest workflow path.

This is a dimension-only workflow fast path:
- Native presentations are used directly.
- For Fenc diagrams, a presentation is computed from the diagram and can be
  reused through the workflow cache. A saved view may retain independent
  supports for inspection.

Contract
- with `transport=:shared` (the default), `A` and `B` must be encoded on the
  same finite poset object,
- with `transport=:common_refinement`, `A` and `B` may live on different
  finite posets and are compared through
  `ChangeOfPosets.hom_dim_common_refinement(...)`,
- use `encode(x, y; ...)` first when you want a shared encoding, or choose
  `transport=:common_refinement` when separate encodings should be translated
  automatically.

Cache contract
- `cache=:auto` is the canonical one-shot path,
- `cache=sc::SessionCache` reuses fringe materializations and workflow caches,
- with `transport=:common_refinement`, the same session cache is threaded into
  `ChangeOfPosets` translation plans.

Prefer this over [`hom`](@ref) when you only need the dimension.

```jldoctest
julia> using TamerOp

julia> const PLB = TamerOp.PLBackend;

julia> enc = TamerOp.encode([PLB.BoxUpset([0.0])], [PLB.BoxDownset([2.0])];
                                 backend=:pl_backend);

julia> TamerOp.hom_dimension(enc, enc) >= 1
true
```
"""
function hom_dimension(A::EncodingResult, B::EncodingResult;
                       cache=:auto,
                       transport::Symbol=:shared)
    transport = _workflow_hom_transport(transport)
    session_cache = _resolve_workflow_session_cache(cache)
    if transport === :common_refinement
        return ChangeOfPosets.hom_dim_common_refinement(pmodule(A), pmodule(B);
                                                        session_cache=session_cache)
    end
    (A.P === B.P) || error("hom_dimension: encodings are on different posets; use encode(x, y; ...) to common-encode first, or pass transport=:common_refinement.")
    enc_cache = _workflow_encoding_cache(session_cache)
    HA = _workflow_fringe_for_hom_dimension(A, enc_cache)
    HB = _workflow_fringe_for_hom_dimension(B, enc_cache)
    return FiniteFringe.hom_dimension(HA, HB)
end

"""
    hom(A::EncodingResult, B::EncodingResult; cache=:auto,
        transport=:shared)

Compute the full `Hom(A, B)` object for two encoded modules on the same finite
poset, or transport them through a common refinement when requested.

Use [`hom_dimension`](@ref) first when you only need the dimension. Choose
`hom(...)` when you explicitly want the heavier graded/basis-bearing Hom
object.

Transport policy
- `transport=:shared` is the canonical default and requires `A.P === B.P`,
- `transport=:common_refinement` delegates to
  `ChangeOfPosets.hom_common_refinement(...)` and may return a lazy
  common-refinement Hom object.

Cache contract
- `cache=:auto` creates a one-shot Hom-system cache,
- `cache=sc::SessionCache` reuses the same workflow cache across repeated Hom
  queries,
- with `transport=:common_refinement`, the session cache is threaded into
  change-of-poset translation planning instead of the Hom-system cache.
"""
function hom(A::EncodingResult, B::EncodingResult;
             cache=:auto,
             transport::Symbol=:shared)
    transport = _workflow_hom_transport(transport)
    if transport === :common_refinement
        session_cache = _resolve_workflow_session_cache(cache)
        return ChangeOfPosets.hom_common_refinement(pmodule(A), pmodule(B);
                                                    session_cache=session_cache)
    end
    (A.P === B.P) || error("hom: encodings are on different posets; use encode(x, y; ...) to common-encode first, or pass transport=:common_refinement.")
    MA = pmodule(A)
    MB = pmodule(B)
    K = coeff_type(MA.field)
    cache_hom, session_cache = _resolve_workflow_specialized_cache(cache, DerivedFunctors.HomSystemCache)
    cache2 = _hom_cache_from_session(cache_hom, session_cache, K)
    return _run_workflow_operation(DerivedFunctors.Hom, MA, MB; cache=cache2)
end

# Dispatch a chosen operation before inferring its numerical implementation.
# The callee still specializes on its actual modules and coefficient field.
Base.@constprop :none Base.@noinline Base.@nospecializeinfer function _run_workflow_operation(
    Base.@nospecialize(operation), args...; kwargs...,
)
    return operation(args...; kwargs...)
end

function hom(A::Modules.PModule{K}, B::Modules.PModule{K};
             cache=:auto) where {K}
    (A.Q === B.Q) || error("hom: posets mismatch.")
    cache_hom, session_cache = _resolve_workflow_specialized_cache(cache, DerivedFunctors.HomSystemCache)
    cache2 = _hom_cache_from_session(cache_hom, session_cache, K)
    return _run_workflow_operation(DerivedFunctors.Hom, A, B; cache=cache2)
end

"""
    matching_distance_exact_2d(encA::EncodingResult, encB::EncodingResult;
        opts=InvariantOptions(), cache=:auto, max_candidates=200_000, ...) -> Float64

Exact supremum of weighted bottleneck distances over all positive-slope slices
clipped to the finite working window. Both encodings must share a poset and an
axis-aligned coordinate-cell classifier. Polyhedral and rounded Zn classifiers
are unsupported; use `matching_distance_sampled_2d` for representative queries.

The default normalization/weight pair is `:L1`/`:lesnick_l1`; `:Linf` with
`:lesnick_linf` gives the same quantity. Exact rational or real algebraic
switching geometry and bottleneck comparisons precede final `Float64`
conversion. Coefficient-field rank computations retain their usual exact or
numerical contract.

Set `opts.box` explicitly to choose the mathematical window. Intervals are
truncated at its boundary, including globally essential intervals. It agrees
with the unrestricted matching distance when the window contains both modules'
support; otherwise this API promises only the clipped-window quantity. `max_candidates` caps combinatorial work and raises an error
if exhausted. The optimizer is intended for modest coordinate grids.

`cache=sc::SessionCache` reuses arrangements and module barcode caches.
`opts.threads` controls parallel optimization after sequential cache population.

Set `witness=true` to return a `MatchingDistanceResult2D` retaining the exact
scalar, chosen line, its weight and the actual bottleneck assignment. The default
remains a `Float64`. `slice_query(result)` uses `basepoint + t*direction`;
`matching_witness(result)` uses the same normalized parameter `t`, without a
rounded boundary re-query. Positive-area windows have an attained optimum;
zero-area windows return `:degenerate_window` with no asserted slice. The
assignment is one deterministic choice, not a uniqueness certificate.
"""
matching_distance_exact_2d(M::PModule{K}, N::PModule{K}, pi,
                           opts::InvariantOptions; kwargs...) where {K} =
    Fibered2D.matching_distance_exact_2d(M, N, pi, opts; kwargs...)

matching_distance_exact_2d(M::PModule{K}, N::PModule{K}, pi;
                           opts::InvariantOptions=InvariantOptions(), kwargs...) where {K} =
    matching_distance_exact_2d(M, N, pi, opts; kwargs...)

matching_distance_exact_2d(cacheM::Fibered2D.FiberedBarcodeCache2D,
                           cacheN::Fibered2D.FiberedBarcodeCache2D; kwargs...) =
    Fibered2D.matching_distance_exact_2d(cacheM, cacheN; kwargs...)

function matching_distance_exact_2d(encA::EncodingResult, encB::EncodingResult;
                                    opts::InvariantOptions=InvariantOptions(),
                                    cache=:auto,
                                    weight::Symbol=:lesnick_l1,
                                    normalize_dirs::Symbol=:L1,
                                    max_candidates::Int=200_000,
                                    max_cells::Int=5_000_000,
                                    arrangement=nothing,
                                    witness::Bool=false)
    encA.P === encB.P ||
        error("matching_distance_exact_2d: encodings are on different posets; common-encode first.")
    encA.pi === encB.pi ||
        error("matching_distance_exact_2d: encodings do not share a common classifier map pi; common-encode first.")
    dimension(encA.pi) == 2 ||
        error("matching_distance_exact_2d: exact 2D distance requires a 2-dimensional classifier map.")
    session_cache = _resolve_workflow_session_cache(cache)
    encA2 = _encoding_with_session_cache(encA, session_cache)
    encB2 = _encoding_with_session_cache(encB, session_cache)
    pi = encA2.pi
    enc_cache = _workflow_encoding_cache(session_cache)
    arr = arrangement === nothing ? _workflow_fibered2d_arrangement(
        pi, opts, enc_cache; normalize_dirs=normalize_dirs,
        max_cells=max_cells, precompute=:none) : arrangement
    # An explicit arrangement must represent this encoding and window.
    pi0 = pi isa CompiledEncoding ? pi.pi : pi
    arr.pi === pi0 || throw(ArgumentError("matching_distance_exact_2d: provided arrangement uses a different classifier"))
    arr.normalize_dirs === normalize_dirs || throw(ArgumentError("matching_distance_exact_2d: provided arrangement uses a different direction normalization"))
    if opts.box !== nothing
        bx = opts.box === :auto ? Invariants.encoding_box(pi, opts) : opts.box
        (arr.input_box[1] == bx[1] && arr.input_box[2] == bx[2]) ||
            throw(ArgumentError("matching_distance_exact_2d: provided arrangement uses a different window"))
    end
    cacheM = _workflow_fibered2d_barcode_cache(pmodule(encA2), arr, enc_cache)
    cacheN = _workflow_fibered2d_barcode_cache(pmodule(encB2), arr, enc_cache)
    threads0 = opts.threads === nothing ? (Threads.nthreads() > 1) : opts.threads
    return Fibered2D.matching_distance_exact_2d(cacheM, cacheN;
        weight=weight, max_candidates=max_candidates, threads=threads0, witness=witness)
end

"""
    matching_distance_sampled_2d(encA, encB;
        opts=InvariantOptions(), cache=:auto, kwargs...) -> Float64

Maximum weighted bottleneck distance on a deterministic finite family of
window-clipped representative slices. It is a lower bound for the corresponding
supremum when extraction faithfully restricts the classifier. For rounded
`ZnEncodingMap` classifiers, the integer coordinate walls used by extraction
differ from the locator's half-integer walls, so this is only a representative
estimate, not a certified bound. No approximation error is certified.
Both encodings must share a two-dimensional classifier and poset.
`cache=sc::SessionCache` reuses the arrangement and family.
Use `matching_distance_exact_2d` for exact optimization on modest axis-aligned grids.
"""
matching_distance_sampled_2d(M::PModule{K},
                           N::PModule{K},
                           pi,
                           opts::InvariantOptions;
                           kwargs...) where {K} =
    Fibered2D.matching_distance_sampled_2d(M, N, pi, opts; kwargs...)

matching_distance_sampled_2d(M::PModule{K},
                           N::PModule{K},
                           pi;
                           opts::InvariantOptions=InvariantOptions(),
                           kwargs...) where {K} =
    matching_distance_sampled_2d(M, N, pi, opts; kwargs...)

matching_distance_sampled_2d(cacheM::Fibered2D.FiberedBarcodeCache2D,
                           cacheN::Fibered2D.FiberedBarcodeCache2D;
                           kwargs...) =
    Fibered2D.matching_distance_sampled_2d(cacheM, cacheN; kwargs...)

function matching_distance_sampled_2d(encA::EncodingResult,
                                    encB::EncodingResult;
                                    opts::InvariantOptions=InvariantOptions(),
                                    cache=:auto,
                                    weight::Symbol=:lesnick_l1,
                                    normalize_dirs=:L1,
                                    include_axes::Bool=false,
                                    atol::Real=1e-12,
                                    max_combinations::Int=200_000,
                                    max_vertices::Int=20_000,
                                    max_cells::Int=5_000_000,
                                    precompute::Symbol=:cells_barcodes,
                                    arrangement=nothing,
                                    store_values::Bool=true,
                                    family=nothing)
    (encA.P === encB.P) ||
        error("matching_distance_sampled_2d: encodings are on different posets; common-encode first.")
    (encA.pi === encB.pi) ||
        error("matching_distance_sampled_2d: encodings do not share a common classifier map pi; common-encode first.")
    dimension(encA.pi) == 2 ||
        error("matching_distance_sampled_2d: sampled 2D distance requires a 2-dimensional classifier map.")

    session_cache = _resolve_workflow_session_cache(cache)
    encA2 = _encoding_with_session_cache(encA, session_cache)
    encB2 = _encoding_with_session_cache(encB, session_cache)
    pi = encA2.pi
    enc_cache = _workflow_encoding_cache(session_cache)

    arr = arrangement === nothing ? _workflow_fibered2d_arrangement(
        pi,
        opts,
        enc_cache;
        normalize_dirs=normalize_dirs,
        include_axes=include_axes,
        atol=atol,
        max_combinations=max_combinations,
        max_vertices=max_vertices,
        max_cells=max_cells,
        precompute=precompute,
    ) : arrangement

    fam = family === nothing ? _workflow_fibered2d_family(
        arr,
        enc_cache;
        weight=weight,
        store_values=store_values,
    ) : family

    return Fibered2D.matching_distance_sampled_2d(
        pmodule(encA2),
        pmodule(encB2),
        pi,
        opts;
        weight=weight,
        normalize_dirs=normalize_dirs,
        include_axes=include_axes,
        atol=atol,
        max_combinations=max_combinations,
        max_vertices=max_vertices,
        max_cells=max_cells,
        precompute=precompute,
        arrangement=arr,
        store_values=store_values,
        family=fam,
    )
end

"""
    tor(Rop, L; maxdeg=3, model=:auto, cache=:auto)

Compute Tor_t(Rop, L), where `Rop` is a right-module represented as a module on
the opposite poset P^op, and `L` is a left-module on P.
This is Tor over the incidence algebra of that finite P, not automatically
Tor in the original ambient persistence category. Changing the encoding may
change the answer, even when its pullback represents the same ambient module.
Inspect `provenance(result)` for the actual finite base and coefficient field.
The result stores degrees `0:maxdeg`; the resolution includes the next boundary.
Querying `dim` above this range throws `ArgumentError`.

For EncodingResult inputs, the underlying posets must be opposite:
    poset_equal_opposite(L.P, Rop.P)

Workflow policy
- prefer `cache=:auto` for one-shot calls,
- pass `cache=sc::SessionCache` to reuse resolution work across repeated Tor
  calls,
- keep `model=:auto` unless you have a reason to force a specific derived
  resolution model.
"""
function tor(Rop::EncodingResult, L::EncodingResult;
             maxdeg::Int=3, model::Symbol=:auto,
             cache=:auto)
    poset_equal_opposite(L.P, Rop.P) || error("tor: expected first argument on opposite poset of the second.")
    Rm = pmodule(Rop)
    Lm = pmodule(L)
    df = DerivedFunctorOptions(; maxdeg=maxdeg, model=model, canon=:none)
    model_eff = model == :auto ? :first : model
    cache_target = model_eff == :second ? Lm : Rm
    cache_res, session_cache = _resolve_workflow_specialized_cache(cache, ResolutionCache)
    cache2 = _resolution_cache_from_session(cache_res, session_cache, cache_target)
    return DerivedFunctors.Tor(Rm, Lm, df; cache=cache2)
end

function tor(Rop::Modules.PModule{K}, L::Modules.PModule{K};
             maxdeg::Int=3, model::Symbol=:auto,
             cache=:auto) where {K}
    poset_equal_opposite(L.Q, Rop.Q) || error("tor: expected first argument on opposite poset of the second.")
    df = DerivedFunctorOptions(; maxdeg=maxdeg, model=model, canon=:none)
    model_eff = model == :auto ? :first : model
    cache_target = model_eff == :second ? L : Rop
    cache_res, session_cache = _resolve_workflow_specialized_cache(cache, ResolutionCache)
    cache2 = _resolution_cache_from_session(cache_res, session_cache, cache_target)
    return DerivedFunctors.Tor(Rop, L, df; cache=cache2)
end

"""
    ext_algebra(enc; maxdeg=3, model=:auto, canon=:auto)

Compute the Ext-algebra `Ext^*(M, M)` with Yoneda product for the module stored
in `enc`.

This is the canonical workflow entrypoint when you want the algebra object
rather than a single Ext space.

Cheap-first workflow
- inspect `nonzero_degrees(ext_algebra(enc; maxdeg=...))` or
  `algebra_summary(...)` before materializing many element-level objects.
"""
function ext_algebra(enc::EncodingResult; maxdeg::Int=3, model::Symbol=:auto, canon::Symbol=:auto)
    df = DerivedFunctorOptions(; maxdeg=maxdeg, model=model, canon=canon)
    return DerivedFunctors.ExtAlgebra(pmodule(enc), df)
end

"""
    ext(A::EncodingResult, B::EncodingResult; maxdeg=3, model=:auto, canon=:auto, cache=:auto)

Compute Ext^t(A, B) using the finite-poset modules stored in EncodingResult.
The category is `Rep_k(P)` for that finite P. Independence of the resolution
model does not imply independence of the encoding or equality with ambient
persistence Ext; those comparisons require additional hypotheses.
Inspect `provenance(result)` for the actual finite base and coefficient field.
The result stores degrees `0:maxdeg`; the resolution includes the next differential.
Querying `dim` above this range throws `ArgumentError`.

If `A` and `B` are not encoded on the same poset object, you must common-encode first:
    encs = encode(x, y; backend=...)
    E = ext(encs[1], encs[2])

Workflow policy
- prefer `cache=:auto` for one-shot calls,
- pass `cache=sc::SessionCache` to reuse resolution work across repeated Ext
  calls,
- keep `model=:auto` unless you intentionally want the injective or projective
  route.
"""
function ext(A::EncodingResult, B::EncodingResult;
             maxdeg::Int=3, model::Symbol=:auto, canon::Symbol=:auto,
             cache=:auto)
    (A.P === B.P) || error("ext: encodings are on different posets; use encode(x, y; ...) to common-encode first.")
    MA = pmodule(A)
    MB = pmodule(B)
    df = DerivedFunctorOptions(; maxdeg=maxdeg, model=model, canon=canon)
    model_eff = model == :auto ? :projective : model
    cache_target = model_eff == :injective ? MB :
                   model_eff == :projective ? MA : nothing
    cache_res, session_cache = _resolve_workflow_specialized_cache(cache, ResolutionCache)
    cache2 = _resolution_cache_from_session(cache_res, session_cache, cache_target)
    return DerivedFunctors.Ext(MA, MB, df; cache=cache2)
end

function ext(A::Modules.PModule{K}, B::Modules.PModule{K};
             maxdeg::Int=3, model::Symbol=:auto, canon::Symbol=:auto,
             cache=:auto) where {K}
    (A.Q === B.Q) || error("ext: modules live on different posets.")
    df = DerivedFunctorOptions(; maxdeg=maxdeg, model=model, canon=canon)
    model_eff = model == :auto ? :projective : model
    cache_target = model_eff == :injective ? B :
                   model_eff == :projective ? A : nothing
    cache_res, session_cache = _resolve_workflow_specialized_cache(cache, ResolutionCache)
    cache2 = _resolution_cache_from_session(cache_res, session_cache, cache_target)
    return DerivedFunctors.Ext(A, B, df; cache=cache2)
end

"""
    resolve(enc::EncodingResult; kind=:projective, opts=ResolutionOptions(),
            minimality=false, cache=:auto)

Compute a projective or injective resolution starting from an EncodingResult.
Returns a ResolutionResult that stores the resolution plus provenance.

- kind=:projective (default) computes a ProjectiveResolution and stores its Betti table.
- kind=:injective computes an InjectiveResolution and stores its Bass table in `meta`.

Minimality checks can be expensive; enable with `minimality=true`.

If `cache` is `:auto` (default), a temporary session cache is used for the call.
Pass a shared `SessionCache()` via `cache=...` to reuse resolutions across calls.

Cheap-first workflow
- call `describe(res)` or `result_summary(res)` first,
- inspect `resolution_object(res)` and any stored Betti/Bass summary before
  moving on to `ext`, `tor`, or derived maps.

```jldoctest
julia> using TamerOp

julia> const PLB = TamerOp.PLBackend;

julia> enc = TamerOp.encode([PLB.BoxUpset([0.0])], [PLB.BoxDownset([2.0])];
                                 backend=:pl_backend);

julia> res = TamerOp.resolve(enc);

julia> TamerOp.describe(res).kind
:resolution_result
```
"""
function resolve(enc::EncodingResult;
                 kind::Symbol=:projective,
                 opts::ResolutionOptions=ResolutionOptions(),
                 minimality::Bool=false,
                 check_hull::Bool=true,
                 cache=:auto)
    opts = opts
    M = pmodule(enc)
    cache_res, session_cache = _resolve_workflow_specialized_cache(cache, ResolutionCache)
    cache2 = _resolution_cache_from_session(cache_res, session_cache, M)
    kind in (:projective, :injective) ||
        error("resolve: kind must be :projective or :injective (got $(kind))")

    if kind == :projective
        res = DerivedFunctors.projective_resolution(M, opts; cache=cache2)
        b = DerivedFunctors.betti(res)
        mrep = minimality ? DerivedFunctors.minimality_report(res) : nothing
        return ResolutionResult(res; enc=enc, betti=b, minimality=mrep, opts=opts, meta=(kind=:projective,))
    else
        res = DerivedFunctors.injective_resolution(M, opts; cache=cache2)
        bass = DerivedFunctors.bass(res)
        mrep = minimality ? DerivedFunctors.minimality_report(res; check_hull=check_hull) : nothing
        return ResolutionResult(res; enc=enc, betti=nothing, minimality=mrep, opts=opts,
                                meta=(kind=:injective, bass=bass))
    end
end

function resolve(p::H0Presentations.H0Presentation; opts::ResolutionOptions=ResolutionOptions(), minimality::Bool=false)
    res = H0Presentations.projective_resolution(p,opts)
    report = minimality ? DerivedFunctors.minimality_report(res) : nothing
    return ResolutionResult(res; betti=DerivedFunctors.betti(res), minimality=report, opts=opts, meta=(kind=:projective,))
end

# -----------------------------------------------------------------------------
# Complex-level homological algebra
# -----------------------------------------------------------------------------

"""
    rhom(C, N; kwargs...)
    rhom(enc::EncodedComplexResult, N; kwargs...)

Compute `RHom(C, N)` where `C` is a module cochain complex and `N` is a module.

Source/target convention
- `C` is the first argument in the derived Hom bifunctor,
- `N` is the coefficient module in the second argument.

Workflow policy
- `cache=:auto` is the canonical one-shot path,
- `cache=sc::SessionCache` reuses the Hom-system cache across repeated RHom and
  HyperExt queries,
- prefer `hom_dimension(...)`, `hom(...)`, or `ext(...)` first when you only
  need a cheaper summary or a single Ext space rather than the full RHom
  complex.

Return contract
- returns the algebraic RHom object directly, not a workflow result wrapper.
"""
function rhom(C::ModuleComplexes.ModuleCochainComplex{K}, N::Modules.PModule{K};
              cache=:auto,
              kwargs...) where {K}
    cache_hom, session_cache = _resolve_workflow_specialized_cache(cache, DerivedFunctors.HomSystemCache)
    cache2 = _hom_cache_from_session(cache_hom, session_cache, K)
    return ModuleComplexes.RHom(C, N; cache=cache2, kwargs...)
end

rhom(enc::EncodedComplexResult, N::Modules.PModule{K}; cache=:auto, kwargs...) where {K} =
    rhom(_materialize_complex(encoding_complex(enc)), N; cache=cache, kwargs...)

"""
    derived_tensor(Rop, C; kwargs...)
    derived_tensor(Rop, enc::EncodedComplexResult; kwargs...)

Compute derived tensor Rop \\otimes^L C, where Rop is on P^op and C is on P.
"""
derived_tensor(Rop::Modules.PModule{K}, C::ModuleComplexes.ModuleCochainComplex{K}; kwargs...) where {K} =
    ModuleComplexes.DerivedTensor(Rop, C; kwargs...)

derived_tensor(Rop::EncodingResult, C::ModuleComplexes.ModuleCochainComplex; kwargs...) =
    derived_tensor(pmodule(Rop), C; kwargs...)

derived_tensor(Rop::Modules.PModule{K}, enc::EncodedComplexResult; kwargs...) where {K} =
    derived_tensor(Rop, _materialize_complex(encoding_complex(enc)); kwargs...)

derived_tensor(Rop::EncodingResult, enc::EncodedComplexResult; kwargs...) =
    derived_tensor(pmodule(Rop), _materialize_complex(encoding_complex(enc)); kwargs...)


"""
    hyperext(C, N; maxlen=3, kwargs...)
    hyperext(enc::EncodedComplexResult, N; maxlen=3, kwargs...)

Compute `HyperExt^t(C, N)` for a module cochain complex `C` and a module `N`.

An ingested `EncodedComplexResult` uses `C^{-k}=C_k`. HyperExt retains this
cohomological grading; its degree labels are derived-functor degrees, not the
nonnegative `degree=k` homology selector of data ingestion.

Source/target convention
- `C` is the first derived argument,
- `N` is the coefficient module in the second argument.

Workflow policy
- `cache=:auto` is the canonical one-shot path,
- `cache=sc::SessionCache` reuses the same Hom-system cache as `rhom(...)`,
- `maxlen` is the injective-resolution budget, not an output-degree cutoff,
- `describe(result).degree_range` reports the certified degrees; increase `maxlen` to extend an
  unfinished resolution. For a complex supported through degree `p`, a budget
  `L` certifies hyper-Ext through degree `L-p-1` before termination.

Cheap-first workflow
- prefer `ext(...)` when you want ordinary Ext for encoded modules,
- use `hyperext(...)` when the first argument is already a cochain complex.

Return contract
- returns the algebraic HyperExt object directly, not an `InvariantResult` or
  `ResolutionResult`.
"""
function hyperext(C::ModuleComplexes.ModuleCochainComplex{K}, N::Modules.PModule{K};
                  maxlen::Int=3,
                  cache=:auto,
                  resN=nothing,
                  threads::Bool=(Threads.nthreads() > 1)) where {K}
    cache_hom, session_cache = _resolve_workflow_specialized_cache(cache, DerivedFunctors.HomSystemCache)
    cache2 = _hom_cache_from_session(cache_hom, session_cache, K)
    return ModuleComplexes.hyperExt(C, N; maxlen=maxlen, cache=cache2, resN=resN, threads=threads)
end

hyperext(enc::EncodedComplexResult, N::Modules.PModule{K};
         maxlen::Int=3,
         cache=:auto,
         kwargs...) where {K} =
    hyperext(_materialize_complex(encoding_complex(enc)), N; maxlen=maxlen, cache=cache, kwargs...)

"""
    hypertor(Rop, C; maxlen=3, kwargs...)
    hypertor(Rop, enc::EncodedComplexResult; maxlen=3, kwargs...)

Compute `HyperTor_t(Rop, C)` for a right-module `Rop` on `P^op` and a module
complex `C` on `P`.

An ingested `EncodedComplexResult` uses the cochain grading `C^{-k}=C_k`.
This grading passes through to the derived tensor complex without changing
the meaning of HyperTor's homological degree labels.

Source/target convention
- `Rop` is the right-module argument on the opposite poset,
- `C` is the left-module complex argument on `P`.

Workflow policy
- `maxlen` is the projective-resolution budget, not an output-degree cutoff,
- `describe(result).degree_range` reports the certified degrees, including negative degrees for
  shifted cochain complexes. If the resolution is unfinished and `C` ends in
  degree `p`, a budget `L` certifies hyper-Tor through degree `L-p-1`,
- prefer `tor(...)` first when the second argument is an ordinary module rather
  than a module complex.

Return contract
- returns the algebraic HyperTor object directly.
"""
function hypertor(Rop::Modules.PModule{K}, C::ModuleComplexes.ModuleCochainComplex{K};
                  maxlen::Int=3,
                  threads::Bool=(Threads.nthreads() > 1),
                  check::Bool=false) where {K}
    return ModuleComplexes.hyperTor(Rop, C; maxlen=maxlen, threads=threads, check=check)
end

hypertor(Rop::EncodingResult, C::ModuleComplexes.ModuleCochainComplex; kwargs...) =
    hypertor(pmodule(Rop), C; kwargs...)

hypertor(Rop::Modules.PModule{K}, enc::EncodedComplexResult; maxlen::Int=3, kwargs...) where {K} =
    hypertor(Rop, _materialize_complex(encoding_complex(enc)); maxlen=maxlen, kwargs...)

hypertor(Rop::EncodingResult, enc::EncodedComplexResult; maxlen::Int=3, kwargs...) =
    hypertor(pmodule(Rop), _materialize_complex(encoding_complex(enc)); maxlen=maxlen, kwargs...)



Base.@constprop :none Base.@noinline Base.@nospecializeinfer function _try_invariant_call(Base.@nospecialize(f), args...; kwargs...)
    # Inspect the callable's outer signature before invoking it. A MethodError
    # from inside an applicable invariant is a user computation failure, not a
    # request to try another signature and possibly produce a different value.
    _accepts_invariant_call(f, Tuple{map(typeof, args)...}, kwargs) || return false, nothing
    return true, f(args...; kwargs...)
end

# hasmethod checks the supplied names. For omitted names Julia puts a
# Core.UndefKeywordError in the positional wrapper for each required keyword.
# Inspect only that wrapper. Running the callback to probe applicability could
# swallow an error from the body or evaluate a default twice.
function _missing_invariant_keyword(method, kwargs)
    all(k -> haskey(kwargs, k) || endswith(String(k), "..."), Base.kwarg_decl(method)) && return false
    for step in Base.uncompressed_ast(method).code
        Meta.isexpr(step, :call, 2) && step.args[1] === GlobalRef(Core, :UndefKeywordError) || continue
        name = step.args[2]
        name isa QuoteNode && !haskey(kwargs, name.value) && return true
    end
    return false
end

function _accepts_invariant_call(f, signature, kwargs)
    hasmethod(f, signature, keys(kwargs)) || return false
    return !_missing_invariant_keyword(which(f, signature), kwargs)
end

# Leave generic callbacks to the usual dimensions-first dispatch.
function _direct_invariant_call(f, enc, args...; kwargs...)
    signature = Tuple{typeof(enc),map(typeof,args)...}
    hasmethod(f, signature, keys(kwargs)) || return false, nothing
    method = which(f, signature)
    generic = Tuple{Any,map(typeof,args)...}
    hasmethod(f, generic) && which(f, generic) === method && return false, nothing
    _missing_invariant_keyword(method, kwargs) && return false, nothing
    return true, f(enc, args...; kwargs...)
end

function _call_invariant(f, enc::EncodingResult, opts::InvariantOptions; kwargs...)
    ok, v = _direct_invariant_call(f, enc, opts; kwargs...)
    ok && return v
    ok, v = _direct_invariant_call(f, enc; kwargs...)
    ok && return v
    with_map = Tuple{Vector{Int},typeof(enc.pi)}
    if _accepts_invariant_call(f, with_map, (; opts, kwargs...))
        return f(module_dims(enc.M), enc.pi; opts, kwargs...)
    elseif _accepts_invariant_call(f, with_map, kwargs)
        return f(module_dims(enc.M), enc.pi; kwargs...)
    elseif _accepts_invariant_call(f, Tuple{Vector{Int},typeof(opts)}, kwargs)
        return f(module_dims(enc.M), opts; kwargs...)
    elseif _accepts_invariant_call(f, Tuple{Vector{Int}}, kwargs)
        return f(module_dims(enc.M); kwargs...)
    end
    ok, v = _try_invariant_call(f, enc, opts; kwargs...)
    ok && return v
    ok, v = _try_invariant_call(f, enc; kwargs...)
    ok && return v

    return _run_workflow_operation(_call_module_invariant, f, enc, opts; kwargs...)
end

# Dimension-compatible queries finish above. Only requests needing a module
# reach this materialization stage, including during compiler inference.
function _call_module_invariant(f, enc::EncodingResult, opts::InvariantOptions; kwargs...)
    M = pmodule(enc)
    ok, v = _try_invariant_call(f, M, enc.pi; opts=opts, kwargs...)
    ok && return v
    ok, v = _try_invariant_call(f, M, enc.pi; kwargs...)
    ok && return v
    ok, v = _try_invariant_call(f, M, opts; kwargs...)
    ok && return v
    ok, v = _try_invariant_call(f, M; kwargs...)
    ok && return v
    error("invariant: no method found for invariant function $(f). Expected f(M), f(M,pi), f(M,opts), or f(M,pi; opts=...).")
end

# Internal helper for dims-only cohomology outputs.
function _call_invariant(f, enc::CohomologyDimsResult, opts::InvariantOptions; kwargs...)
    ok, v = _try_invariant_call(f, enc.dims, enc.pi; opts=opts, kwargs...)
    ok && return v
    ok, v = _try_invariant_call(f, enc.dims, enc.pi; kwargs...)
    ok && return v
    ok, v = _try_invariant_call(f, enc.dims, opts; kwargs...)
    ok && return v
    ok, v = _try_invariant_call(f, enc.dims; kwargs...)
    ok && return v
    ok, v = _try_invariant_call(f, enc, opts; kwargs...)
    ok && return v
    ok, v = _try_invariant_call(f, enc; kwargs...)
    ok && return v
    error("invariant: no method found for invariant function $(f). Expected dims-compatible signatures.")
end

function _call_invariant(f, enc::EncodedComplexResult, opts::InvariantOptions; kwargs...)
    C = encoding_complex(enc)
    ok, v = _try_invariant_call(f, C, enc.pi; opts=opts, kwargs...)
    ok && return v
    ok, v = _try_invariant_call(f, C, enc.pi; kwargs...)
    ok && return v
    ok, v = _try_invariant_call(f, C, opts; kwargs...)
    ok && return v
    ok, v = _try_invariant_call(f, C; kwargs...)
    ok && return v
    Cmat = _materialize_complex(C)
    ok, v = _try_invariant_call(f, Cmat, enc.pi; opts=opts, kwargs...)
    ok && return v
    ok, v = _try_invariant_call(f, Cmat, enc.pi; kwargs...)
    ok && return v
    ok, v = _try_invariant_call(f, Cmat, opts; kwargs...)
    ok && return v
    ok, v = _try_invariant_call(f, Cmat; kwargs...)
    ok && return v
    ok, v = _try_invariant_call(f, enc, opts; kwargs...)
    ok && return v
    ok, v = _try_invariant_call(f, enc; kwargs...)
    ok && return v
    error("invariant: no method found for invariant function $(f). Expected whole-complex-compatible signatures.")
end

@inline function _resolve_invariant_function(which::Symbol)
    if isdefined(Invariants, which)
        return getfield(Invariants, which)
    elseif isdefined(SignedMeasures, which)
        return getfield(SignedMeasures, which)
    elseif which in (:jordan_type, :multirank)
        return getfield(JordanInvariants, which)
    end
    error("invariant: unknown invariant symbol $(which). Expected a supported invariant in Invariants, SignedMeasures or JordanInvariants.")
end

@inline function _workflow_invariant_value(enc::EncodingResult,
                                           which::Symbol,
                                           opts::InvariantOptions,
                                           session_cache,
                                           kwargs...)
    if which === :rank_invariant
        return true, Invariants.rank_invariant(_query_diagram(enc), opts; kwargs...)
    elseif which === :euler_signed_measure
        return true, euler_signed_measure(enc; opts=opts, cache=session_cache, kwargs...)
    elseif which === :point_signed_measure
        return true, point_signed_measure(enc; opts=opts, cache=session_cache, kwargs...)
    elseif which === :restricted_hilbert
        return true, restricted_hilbert(enc; opts=opts, cache=session_cache, kwargs...)
    elseif which === :rank_signed_measure
        return true, rank_signed_measure(enc; opts=opts, cache=session_cache, kwargs...)
    elseif which === :slice_barcode
        return true, slice_barcode(enc; opts, cache=session_cache, kwargs...)
    elseif which === :slice_barcodes
        return true, slice_barcodes(enc; opts=opts, cache=session_cache, kwargs...)
    elseif which === :mp_landscape
        return true, mp_landscape(enc; opts=opts, cache=session_cache, kwargs...)
    elseif which === :generalized_rank
        return true, generalized_rank(enc; cache=session_cache, kwargs...)
    elseif which === :jordan_type
        return true, jordan_type(enc; cache=session_cache, kwargs...)
    elseif which === :interval_rank_summary
        return true, interval_rank_summary(enc; cache=session_cache, kwargs...)
    elseif which === :gril
        return true, gril(enc; cache=session_cache, kwargs...)
    elseif which === :multirank
        return true, multirank(enc; cache=session_cache, kwargs...)
    elseif which === :jordan_filtered_rank
        return true, jordan_filtered_rank(enc; cache=session_cache, kwargs...)
    end
    return false, nothing
end


"""
    invariant(enc::EncodingResult; which=:rank_invariant, opts=InvariantOptions(), kwargs...) -> InvariantResult
    invariant(enc::EncodedComplexResult; which=:euler_signed_measure, opts=InvariantOptions(), kwargs...) -> InvariantResult

Compute one invariant from the invariant-family owners and wrap it in an
[`InvariantResult`](@ref).

`which` may be:
- a Symbol naming a function in `Invariants` (e.g. `:rank_invariant`)
- a callable itself

Generic callbacks receive a vector of dimensions first. A method specific
to the encoding takes precedence when you supply all its required keywords.
Use `f(enc::EncodingResult; vertex)` to query a selected space without
requesting all dimensions. Errors inside the chosen method propagate directly.

Cache contract
- `cache=:auto` is the canonical one-shot path,
- `cache=sc::SessionCache` reuses the compiled encoding/result wrapper across
  repeated invariant calls.

Cheap-first workflow
- start with one invariant via `invariant(...)`,
- inspect `describe(inv)` / `result_summary(inv)`,
- only then batch with [`invariants`](@ref) if needed.

```jldoctest
julia> using TamerOp

julia> const PLB = TamerOp.PLBackend;

julia> enc = TamerOp.encode([PLB.BoxUpset([0.0])], [PLB.BoxDownset([2.0])];
                                 backend=:pl_backend);

julia> inv = TamerOp.invariant(enc; which=:restricted_hilbert);

julia> TamerOp.describe(inv).kind
:invariant_result
```
"""
function invariant(enc::EncodingResult;
                   which=:rank_invariant,
                   opts::InvariantOptions=InvariantOptions(),
                   cache=:auto,
                   kwargs...)
    opts = opts
    session_cache = _resolve_workflow_session_cache(cache)
    enc2 = _encoding_with_session_cache(enc, session_cache)
    if which isa Symbol
        handled, val = _workflow_invariant_value(enc2, which, opts, session_cache, kwargs...)
        handled && return InvariantResult(enc2, which, val; opts=opts, meta=(parameters=(; kwargs...),))
    end
    f = which isa Symbol ? _resolve_invariant_function(which) : which
    val = _call_invariant(f, enc2, opts; kwargs...)
    return InvariantResult(enc2, which, val; opts=opts, meta=(parameters=(; kwargs...),))
end

"""
    invariant(enc::CohomologyDimsResult; which=:restricted_hilbert, opts=InvariantOptions(), kwargs...) -> InvariantResult

Compute a single dims-compatible invariant and wrap it in an `InvariantResult`.

`which` may be:
- a Symbol naming a function in `Invariants` (e.g. `:restricted_hilbert`)
- a callable itself

This is the canonical cheap-first workflow surface once you already have a
[`CohomologyDimsResult`](@ref).
"""
function invariant(enc::CohomologyDimsResult;
                   which=:restricted_hilbert,
                   opts::InvariantOptions=InvariantOptions(),
                   cache=:auto,
                   kwargs...)
    opts = opts
    session_cache = _resolve_workflow_session_cache(cache)
    enc2 = _encoding_with_session_cache(enc, session_cache)
    f = which isa Symbol ? _resolve_invariant_function(which) : which
    val = _call_invariant(f, enc2, opts; kwargs...)
    return InvariantResult(enc2, which, val; opts=opts, meta=(parameters=(; kwargs...),))
end

"""
    invariant(enc::EncodedComplexResult; which=:euler_signed_measure,
              opts=InvariantOptions(), kwargs...) -> InvariantResult

Compute one whole-complex invariant from an encoded cochain-complex workflow
result and wrap it in an [`InvariantResult`](@ref).

This is the canonical workflow surface for exact invariants whose mathematical
source is the full encoded cochain complex rather than one chosen cohomology
module.
"""
function invariant(enc::EncodedComplexResult;
                   which=:euler_signed_measure,
                   opts::InvariantOptions=InvariantOptions(),
                   cache=:auto,
                   kwargs...)
    opts = opts
    session_cache = _resolve_workflow_session_cache(cache)
    enc2 = _encoding_with_session_cache(enc, session_cache)
    f = which isa Symbol ? _resolve_invariant_function(which) : which
    val = _call_invariant(f, enc2, opts; kwargs...)
    return InvariantResult(enc2, which, val; opts=opts, meta=(parameters=(; kwargs...),))
end


"""
    invariants(enc::EncodingResult; which=..., opts=InvariantOptions(), kwargs...) -> Vector{InvariantResult}

Batch convenience wrapper around `invariant`.

`which` may be:
- a Symbol or callable (compute one)
- a vector of Symbols / callables (compute many)

Prefer [`invariant`](@ref) first when you only need one invariant; use this
wrapper when batching is the actual goal.
"""
function invariants(enc::EncodingResult;
                    which=[:rank_invariant],
                    opts::InvariantOptions=InvariantOptions(),
                    cache=:auto,
                    kwargs...)
    opts = opts
    if which isa AbstractVector
        return [invariant(enc; which=w, opts=opts, cache=cache, kwargs...) for w in which]
    else
        return [invariant(enc; which=which, opts=opts, cache=cache, kwargs...)]
    end
end

function invariants(enc::CohomologyDimsResult;
                    which=[:restricted_hilbert],
                    opts::InvariantOptions=InvariantOptions(),
                    cache=:auto,
                    kwargs...)
    opts = opts
    if which isa AbstractVector
        return [invariant(enc; which=w, opts=opts, cache=cache, kwargs...) for w in which]
    else
        return [invariant(enc; which=which, opts=opts, cache=cache, kwargs...)]
    end
end

function invariants(enc::EncodedComplexResult;
                    which=[:euler_signed_measure],
                    opts::InvariantOptions=InvariantOptions(),
                    cache=:auto,
                    kwargs...)
    opts = opts
    if which isa AbstractVector
        return [invariant(enc; which=w, opts=opts, cache=cache, kwargs...) for w in which]
    else
        return [invariant(enc; which=which, opts=opts, cache=cache, kwargs...)]
    end
end


# -----------------------------------------------------------------------------
# Curated invariant entrypoints (stable value-returning wrappers)
# -----------------------------------------------------------------------------

@doc raw"""
    rank_invariant(M::PModule; opts=InvariantOptions(), kwargs...)
    rank_invariant(enc::EncodingResult; opts=InvariantOptions(), kwargs...)

Workflow convenience wrapper returning the bare rank-invariant value.

- On `PModule` or `FringeModule`, this forwards to the owner-level invariant
  kernel directly. Both keyword and positional `InvariantOptions` are accepted.
- On `EncodingResult`, this routes through `invariant(enc; which=:rank_invariant)`
  and then unwraps `.value`.

Prefer `invariant(...)` when you want provenance, `describe(...)`, or
`result_summary(...)` on the result wrapper.
""" rank_invariant
rank_invariant(M::Union{PModule{K},FringeModule{K}}, opts::InvariantOptions; kwargs...) where {K} =
    Invariants.rank_invariant(M, opts; kwargs...)
rank_invariant(M::Union{PModule{K},FringeModule{K}};
               opts::InvariantOptions=InvariantOptions(), kwargs...) where {K} =
    rank_invariant(M, opts; kwargs...)

rank_map(M::Union{PModule{K},FringeModule{K}}, pi, x, y; opts::InvariantOptions=InvariantOptions(), kwargs...) where {K} =
    rank_map(M, pi, x, y, opts; kwargs...)
rank_map(M::Union{PModule{K},FringeModule{K}}, pi, x, y, opts::InvariantOptions; kwargs...) where {K} =
    Invariants.rank_map(M, pi, x, y, opts; kwargs...)
rank_map(M::Union{PModule{K},FringeModule{K}}, a::Int, b::Int; kwargs...) where {K} = Invariants.rank_map(M, a, b; kwargs...)

function _encoding_grade(enc, x)
    enc.pi === nothing && throw(ArgumentError("no source classifier is available. Use target vertex numbers"))
    d = enc.presentation
    if d isa Serialization.FringeDocument && d.domain !== :finite
        return Serialization._fringe_coordinates(length(d.parameters), x, d.domain === :lattice)
    end
    return EncodingCore._rank_grade(enc.pi, x)
end

"""
    dim_at(enc::EncodingResult, x)
    dim_at(enc::EncodingResult; vertex)

Return the dimension at source grade `x` or at the numbered target `vertex`.
An integer supplied as a grade belongs to the source, even when the target
also uses integers. A grade outside the source has no assigned space.
"""
function Modules.dim_at(enc::EncodingResult, x)
    original = Serialization._original_fenc(enc)
    original === nothing || return Serialization._fenc_grade_dimension(original, x)
    v = locate(enc.pi, _encoding_grade(enc, x))
    v == 0 && throw(ArgumentError("dim_at: grade lies outside the encoding"))
    return dim_at(enc.M, v)
end
Modules.dim_at(enc::EncodingResult; vertex) = dim_at(enc.M, Modules._diagram_vertex(enc.P, vertex))

"""
    structure_map(enc::EncodingResult, x, y)
    structure_map(enc::EncodingResult; source, target)

Return the matrix from grade `x` to grade `y`, or between numbered target
vertices. The positional form requires ordered grades in the source. The
keyword form checks the target order. Columns refer to the space at the
first endpoint and rows to the space at the second.

Each vertex uses the same basis across queries. Treat the matrix as read-only.
Use `rank_map` when only the rank is needed.
"""
function Modules.structure_map(enc::EncodingResult, x, y)
    original = Serialization._original_fenc(enc)
    original === nothing || return Modules.structure_map(original, x, y)
    labels = _ordered_labels(enc.pi, _encoding_grade(enc, x), _encoding_grade(enc, y))
    labels === nothing && throw(ArgumentError("structure_map: a grade lies outside the encoding"))
    return Modules.structure_map(enc.M; source=first(labels), target=last(labels))
end
function Modules.structure_map(enc::EncodingResult; source, target)
    a = Modules._diagram_vertex(enc.P, source)
    b = Modules._diagram_vertex(enc.P, target)
    return Modules.structure_map(enc.M; source=a, target=b)
end

"""
    rank_map(enc::EncodingResult; source, target)
    rank_map(enc::EncodingResult, x, y; opts=InvariantOptions())

Query a comparable pair of finite vertex IDs, or locate two parameter points.
Lazy homology encodings compute only these stalks and their inclusion map.
The grades must be ordered in the source, even if their labels coincide.
With `opts.strict=false`, a query outside a native grid or a Fenc product
window returns zero, including after composition. A direct query on a
Fenc document always requires grades in its source. Lattice rank queries
require integer coordinates.
"""
function rank_map(enc::EncodingResult; source::Int, target::Int)
    return Invariants.rank_map(enc.M, source, target)
end

function rank_map(enc::EncodingResult, x, y; opts::InvariantOptions=InvariantOptions())
    # Query implicit diagrams directly to avoid numbering both labels. A native
    # grid can also return zero for a grade outside its window.
    original = Serialization._original_fenc(enc)
    if original !== nothing
        if opts.strict === false && original.domain === :product
            # Validate both grades before either can short-circuit the query.
            EncodingCore._rank_grade(enc.pi, x)
            EncodingCore._rank_grade(enc.pi, y)
            (EncodingCore._outside_window(enc.pi,x) || EncodingCore._outside_window(enc.pi,y)) && return 0
        end
        if opts.strict !== false || _grid_classifier(enc.pi) === nothing
            return rank_map(original, x, y)
        end
    end
    labels = _rank_labels(enc.pi, _encoding_grade(enc, x), _encoding_grade(enc, y), opts.strict !== false)
    labels === nothing && return 0
    return rank_map(enc; source=first(labels), target=last(labels))
end

restricted_hilbert(M::PModule{K}) where {K} = Invariants.restricted_hilbert(M)

@doc raw"""
    restricted_hilbert(M::PModule)
    restricted_hilbert(M::PModule, pi, x; opts=InvariantOptions())
    restricted_hilbert(enc::EncodingResult; opts=InvariantOptions(), cache=:auto, kwargs...)
    restricted_hilbert(enc::CohomologyDimsResult; opts=InvariantOptions(), kwargs...)

Workflow convenience wrapper returning the bare restricted-Hilbert value.

- On lazy ingestion-backed `EncodingResult`s in supported `H0` regimes, this
  uses the owner-native exact backend instead of first building cohomology
  dimensions through the generic lazy-module path.
- `CohomologyDimsResult` inputs unwrap the value through the cheap dims-first
  workflow route.
- Use `invariant(...; which=:restricted_hilbert)` when you want a typed wrapper
  with provenance instead of just the value.
""" restricted_hilbert
restricted_hilbert(M::PModule{K}, pi, x; opts::InvariantOptions=InvariantOptions(), kwargs...) where {K} =
    restricted_hilbert(M, pi, x, opts; kwargs...)
restricted_hilbert(M::PModule{K}, pi, x, opts::InvariantOptions; kwargs...) where {K} =
    Invariants.restricted_hilbert(M, pi, x, opts; kwargs...)

@doc raw"""
    point_signed_measure(enc::EncodingResult; opts=InvariantOptions(), cache=:auto, kwargs...)
    point_signed_measure(enc::EncodedComplexResult; opts=InvariantOptions(), cache=:auto, kwargs...)

Workflow convenience wrapper returning a point-signed measure from an encoded
workflow object.

For `EncodingResult` inputs this means: compute the Euler surface on the chosen
grid and return its Mobius inversion as a `PointSignedMeasure`. This is the
same mathematical object returned by [`euler_signed_measure`](@ref); prefer the
more specific name when you want to emphasize the Euler interpretation.
""" point_signed_measure
function point_signed_measure(enc::EncodingResult;
                              opts::InvariantOptions=InvariantOptions(),
                              cache=:auto,
                              kwargs...)
    return euler_signed_measure(enc; opts=opts, cache=cache, kwargs...)
end

function point_signed_measure(enc::EncodedComplexResult;
                              opts::InvariantOptions=InvariantOptions(),
                              cache=:auto,
                              kwargs...)
    return euler_signed_measure(enc; opts=opts, cache=cache, kwargs...)
end

@inline _rank_signed_measure_from_exact_payload(exact) =
    SignedMeasures.PointSignedMeasure(exact.axes, exact.inds, exact.wts)

function _rank_signed_measure_from_rectangle_signed_barcode(sb::SignedMeasures.RectSignedBarcode{N},
                                                            pi,
                                                            opts::InvariantOptions;
                                                            keep_endpoints::Bool=true) where {N}
    raw_pi = _grid_classifier(pi)
    raw_pi isa GridEncodingMap{N} ||
        throw(ArgumentError("rank_signed_measure: fallback path requires a GridEncodingMap encoding."))
    birth_axes, death_axes = SignedMeasures._rectangle_signed_barcode_grid_semantic_axes(
        raw_pi,
        opts;
        keep_endpoints=keep_endpoints,
    )
    axis_pos = ntuple(i -> Dict{Int,Int}(sb.axes[i][j] => j for j in eachindex(sb.axes[i])), N)
    inds = map(sb.rects) do rect
        ntuple(k -> k <= N ? axis_pos[k][rect.lo[k]] : axis_pos[k - N][rect.hi[k - N]], 2 * N)
    end
    return SignedMeasures.PointSignedMeasure((birth_axes..., death_axes...), inds, copy(sb.weights))
end

@doc raw"""
    rank_signed_measure(enc::EncodingResult; opts=InvariantOptions(), cache=:auto, kwargs...)

Workflow convenience wrapper returning the bare rank signed measure.

- On lazy ingestion-backed `EncodingResult`s, this uses the owner-native exact
  sparse rank backend when available.
- Otherwise it falls back to the generic rank rectangle decomposition and
  converts that result into the canonical `PointSignedMeasure` representation.
""" rank_signed_measure
function rank_signed_measure(enc::EncodingResult;
                             opts::InvariantOptions=InvariantOptions(),
                             cache=:auto,
                             kwargs...)
    session_cache = _resolve_workflow_session_cache(cache)
    enc2 = _encoding_with_session_cache(enc, session_cache)
    exact = _exact_rank_signed_measure(enc2; opts=opts, kwargs...)
    exact === nothing || return _rank_signed_measure_from_exact_payload(exact)
    kwargs_nt = NamedTuple(kwargs)
    sb = rectangle_signed_barcode(enc2; opts=opts, cache=session_cache, kwargs...)
    return _rank_signed_measure_from_rectangle_signed_barcode(
        sb,
        enc2.pi,
        opts;
        keep_endpoints=get(kwargs_nt, :keep_endpoints, true),
    )
end

@doc raw"""
    euler_signed_measure(enc::EncodingResult; opts=InvariantOptions(), cache=:auto, kwargs...)
    euler_signed_measure(enc::EncodedComplexResult; opts=InvariantOptions(), cache=:auto, kwargs...)

Workflow convenience wrapper returning the bare Euler signed measure.

An `EncodingResult` denotes one chosen homology module, so its Euler surface
is that module's dimension function. An `EncodedComplexResult` instead uses
the alternating dimensions of the entire complex.

- `cache=:auto` is the canonical one-shot path,
- `cache=sc::SessionCache` reuses the same workflow/session cache across
  repeated Euler and signed-measure calls.

Prefer `invariant(...; which=:euler_signed_measure)` when you want provenance
packaged in an `InvariantResult` instead of the bare point measure.
""" euler_signed_measure
function euler_signed_measure(enc::EncodingResult;
                              opts::InvariantOptions=InvariantOptions(),
                              cache=:auto,
                              kwargs...)
    session_cache = _resolve_workflow_session_cache(cache)
    enc2 = _encoding_with_session_cache(enc, session_cache)
    exact = _exact_euler_signed_measure(enc2; opts=opts, kwargs...)
    exact === nothing || return exact
    data = enc2.M isa Modules._ImplicitDiagram ? module_dims(enc2.M) : pmodule(enc2)
    return SignedMeasures.euler_signed_measure(data, enc2.pi, opts;
                                               cache=session_cache,
                                               kwargs...)
end

function euler_signed_measure(enc::EncodedComplexResult;
                              opts::InvariantOptions=InvariantOptions(),
                              cache=:auto,
                              kwargs...)
    session_cache = _resolve_workflow_session_cache(cache)
    enc2 = _encoding_with_session_cache(enc, session_cache)
    return SignedMeasures.euler_signed_measure(encoding_complex(enc2), enc2.pi, opts;
                                               cache=session_cache,
                                               kwargs...)
end

@doc raw"""
    rectangle_signed_barcode(enc::EncodingResult; opts=InvariantOptions(), cache=:auto, kwargs...)

Workflow convenience wrapper returning the bare rectangle signed barcode.

This supports Zn-style finite encodings and finite axis-grid encodings such as
`GridEncodingMap`. For grid encodings with noninteger semantic coordinates, the
returned barcode lives on the selected encoding-index grid; use
`encoding_axes(enc)` to map rectangle endpoints back to semantic coordinates.
Lazy ingestion-backed H0 grid encodings use a direct filtration-aware path when
that contract is available.
""" rectangle_signed_barcode
function rectangle_signed_barcode(enc::EncodingResult;
                                  opts::InvariantOptions=InvariantOptions(),
                                  cache=:auto,
                                  kwargs...)
    session_cache = _resolve_workflow_session_cache(cache)
    enc2 = _encoding_with_session_cache(enc, session_cache)
    exact = _exact_rectangle_signed_barcode(enc2; opts=opts, kwargs...)
    exact === nothing || return exact
    return SignedMeasures.rectangle_signed_barcode(pmodule(enc2), enc2.pi, opts;
                                                   cache=session_cache,
                                                   kwargs...)
end

@doc raw"""
    rectangle_signed_barcode_image(enc::EncodingResult;
                                   opts=InvariantOptions(),
                                   cache=:auto,
                                   rect_kwargs=NamedTuple(),
                                   kwargs...)

Workflow convenience wrapper returning a lightweight image of the rectangle
signed barcode of `enc`.

- barcode-construction keywords belong in `rect_kwargs`,
- image keywords such as `xs`, `ys`, `sigma`, `mode`, and `cutoff_tol` are
  passed directly as `kwargs...`,
- `cache` only affects the barcode-construction phase.
""" rectangle_signed_barcode_image
function rectangle_signed_barcode_image(enc::EncodingResult;
                                        opts::InvariantOptions=InvariantOptions(),
                                        cache=:auto,
                                        rect_kwargs=NamedTuple(),
                                        kwargs...)
    rect_kwargs isa NamedTuple ||
        throw(ArgumentError("rectangle_signed_barcode_image: rect_kwargs must be a NamedTuple."))
    sb = rectangle_signed_barcode(enc; opts=opts, cache=cache, rect_kwargs...)
    return SignedMeasures.rectangle_signed_barcode_image(sb; kwargs...)
end

@doc raw"""
    euler_surface(M, pi; opts=InvariantOptions(), kwargs...)
    euler_surface(enc::EncodingResult; opts=InvariantOptions(), kwargs...)
    euler_surface(enc::EncodedComplexResult; opts=InvariantOptions(), kwargs...)
    euler_surface(enc::CohomologyDimsResult; opts=InvariantOptions(), kwargs...)

Workflow convenience wrapper returning the bare Euler-surface value.

- For encoded workflow objects, this is the cheap owner-local shorthand for
  `invariant(...; which=:euler_surface).value`.
- Prefer the typed `InvariantResult` route when you want provenance or notebook
  inspection before using the surface data.
""" euler_surface
function euler_surface(M::PModule{K}, pi, opts::InvariantOptions; kwargs...) where {K}
    opts = opts
    if any(haskey(kwargs, k) for k in (:axes, :axes_policy, :max_axis_len, :box, :threads, :strict))
        opts = InvariantOptions(
            axes = get(kwargs, :axes, opts.axes),
            axes_policy = get(kwargs, :axes_policy, opts.axes_policy),
            max_axis_len = get(kwargs, :max_axis_len, opts.max_axis_len),
            box = get(kwargs, :box, opts.box),
            threads = get(kwargs, :threads, opts.threads),
            strict = get(kwargs, :strict, opts.strict),
            pl_mode = get(kwargs, :pl_mode, opts.pl_mode),
        )
        kw_nt = NamedTuple(kwargs)
        kwargs = Base.structdiff(kw_nt, (; axes=nothing, axes_policy=nothing, max_axis_len=nothing, box=nothing, threads=nothing, strict=nothing, pl_mode=nothing))
    end
    return SignedMeasures.euler_surface(M, pi, opts; kwargs...)
end

euler_surface(C::ModuleCochainComplex{K}, pi, opts::InvariantOptions; kwargs...) where {K} =
    SignedMeasures.euler_surface(C, pi, opts; kwargs...)

euler_surface(M::PModule{K}, pi; opts::InvariantOptions=InvariantOptions(), kwargs...) where {K} =
    euler_surface(M, pi, opts; kwargs...)

euler_surface(C::ModuleCochainComplex{K}, pi; opts::InvariantOptions=InvariantOptions(), kwargs...) where {K} =
    euler_surface(C, pi, opts; kwargs...)

@doc raw"""
    slice_barcode(M::PModule, chain; opts=InvariantOptions(), kwargs...)
    slice_barcode(enc::EncodingResult, chain; values=nothing, check_chain=true)
    slice_barcode(enc::EncodingResult; opts=InvariantOptions(), kwargs...)

Workflow convenience wrapper returning one slice-barcode value directly.

- On an encoding, supply finite labels in `chain` or one direction and one
  offset in `directions` and `offsets`. Repeated labels retain their positions.
- For an explicit chain, sampling options do not change the supplied vertices;
  use `values` for endpoints and `check_chain` for chain validation.
- Use `slice_barcodes(...)` when you want a family of slices or cached plan
  reuse across repeated calls.
""" slice_barcode
slice_barcode(M::PModule{K}, chain::AbstractVector{Int}; opts::InvariantOptions=InvariantOptions(), kwargs...) where {K} =
    slice_barcode(M, chain, opts; kwargs...)
slice_barcode(M::PModule{K}, chain::AbstractVector{Int}, opts::InvariantOptions; kwargs...) where {K} =
    Invariants.slice_barcode(M, chain; kwargs...)

slice_barcodes(M::PModule{K}, chains::AbstractVector, opts::InvariantOptions;
               threads::Bool=(opts.threads === nothing ? Threads.nthreads() > 1 : opts.threads),
               kwargs...) where {K} =
    Invariants.slice_barcodes(M, chains; threads=threads, kwargs...)

function slice_barcodes(M::PModule{K}, plan::CompiledSlicePlan, opts::InvariantOptions; kwargs...) where {K}
    opts0 = opts
    kwargs_nt = NamedTuple(kwargs)
    for k in keys(kwargs_nt)
        (k == :threads || k == :packed) && continue
        throw(ArgumentError("slice_barcodes(plan): unsupported keyword :$k"))
    end
    return Invariants.slice_barcodes(M, plan;
        packed = get(kwargs_nt, :packed, false),
        threads = get(kwargs_nt, :threads, opts0.threads === nothing ? Threads.nthreads() > 1 : opts0.threads))
end

function slice_barcodes(M::PModule{K}, pi, opts::InvariantOptions;
                        cache=:auto,
                        kwargs...) where {K}
    opts0 = opts
    kwargs_nt = NamedTuple(kwargs)
    haskey(kwargs_nt, :box) &&
        throw(ArgumentError("slice_barcodes: pass box via opts::InvariantOptions, not keyword :box"))
    haskey(kwargs_nt, :strict) &&
        throw(ArgumentError("slice_barcodes: pass strict via opts::InvariantOptions, not keyword :strict"))
    kwargs2 = (; (k => v for (k, v) in pairs(kwargs_nt) if k != :threads)...)
    cache_slice, session_cache = _resolve_workflow_specialized_cache(cache, SlicePlanCache)
    cache2 = _slice_plan_cache_from_session(cache_slice, session_cache)
    return Invariants.slice_barcodes(M, pi;
        opts = opts0,
        threads = get(kwargs_nt, :threads, opts0.threads === nothing ? Threads.nthreads() > 1 : opts0.threads),
        cache = cache2,
        kwargs2...)
end

slice_barcodes(M::PModule{K}, slices;
               opts::InvariantOptions=InvariantOptions(), kwargs...) where {K} =
    slice_barcodes(M, slices, opts; kwargs...)

"""
    indecomposable_decomposition(M_or_encoding; witnesses=false, backend=:native, kwargs...)

Certified individual indecomposables on the represented finite poset. Encoding
inputs use `cache=:auto` or a SessionCache. Loading Hecke and selecting
`backend=:hecke` enables noncommutative rational division-quotient certificates.
See the owning solver for exact-field scope and explicit search-budget failures.
"""
indecomposable_decomposition(M::PModule;kwargs...) = IndecomposableDecompositions.indecomposable_decomposition(M;kwargs...)
function indecomposable_decomposition(enc::EncodingResult;cache=:auto,kwargs...)
    enc2 = _encoding_with_session_cache(enc,_resolve_workflow_session_cache(cache))
    return IndecomposableDecompositions.indecomposable_decomposition(pmodule(enc2);kwargs...)
end

"""
    bipath_decomposition(M_or_encoding; witnesses=false, kwargs...)

Validate the two-chain finite base and split the full module into thin intervals,
retaining gluing through actual module maps. Encoding inputs accept `cache`.
"""
bipath_decomposition(M::PModule;kwargs...) = IndecomposableDecompositions.bipath_decomposition(M;kwargs...)
function bipath_decomposition(enc::EncodingResult;cache=:auto,kwargs...)
    enc2 = _encoding_with_session_cache(enc,_resolve_workflow_session_cache(cache))
    return IndecomposableDecompositions.bipath_decomposition(pmodule(enc2);kwargs...)
end

"""
    is_indecomposable(result_or_module; kwargs...)

Check a certified result cheaply, or compute an exact decomposition first.
Zero is not indecomposable. Budget exhaustion throws rather than returning false.
"""
is_indecomposable(r::IndecomposableDecompositions.IndecomposableDecompositionResult) =
    IndecomposableDecompositions.is_indecomposable(r)
is_indecomposable(M::Union{PModule,EncodingResult};kwargs...) =
    is_indecomposable(indecomposable_decomposition(M;kwargs...))

"""
    interval_multiplicity(M; vertices, budget=Advanced.IntervalDecompositionBudget())
    interval_multiplicity(enc::EncodingResult; vertices, cache=:auto, kwargs...)

Actual thin-interval summand multiplicity on the represented finite base.
Encoding inputs use the cached finite module; no ambient decomposition or
encoding-independence claim is made. See `IntervalDecompositions.interval_multiplicity`.
"""
interval_multiplicity(M::PModule; kwargs...) = IntervalDecompositions.interval_multiplicity(M;kwargs...)
function interval_multiplicity(enc::EncodingResult; cache=:auto, kwargs...)
    enc2 = _encoding_with_session_cache(enc, _resolve_workflow_session_cache(cache))
    return IntervalDecompositions.interval_multiplicity(pmodule(enc2);kwargs...)
end

"""
    interval_decomposition(M; family=:all, witnesses=false, budget=Advanced.IntervalDecompositionBudget())
    interval_decomposition(enc::EncodingResult; cache=:auto, kwargs...)

Exact interval part and residual dimensions on a finite base. A supplied family
restricts the claim; `witnesses=true` retains simultaneous splitting maps.
See `IntervalDecompositions.interval_decomposition` for budgets and completeness.
"""
interval_decomposition(M::PModule; kwargs...) = IntervalDecompositions.interval_decomposition(M;kwargs...)
function interval_decomposition(enc::EncodingResult; cache=:auto, kwargs...)
    enc2 = _encoding_with_session_cache(enc, _resolve_workflow_session_cache(cache))
    return IntervalDecompositions.interval_decomposition(pmodule(enc2);kwargs...)
end

"""
    is_interval_decomposable(M_or_encoding; kwargs...)
    is_interval_decomposable(result)

Return true, false or missing according to the complete/selected-family
contract of `IntervalDecompositions.is_interval_decomposable`. Exhausted search
budgets throw and are never reported as a negative answer.
"""
is_interval_decomposable(r::IntervalDecompositions.IntervalDecompositionResult) =
    IntervalDecompositions.is_interval_decomposable(r)
is_interval_decomposable(M::Union{PModule,EncodingResult};kwargs...) =
    is_interval_decomposable(interval_decomposition(M;kwargs...))

"""
    jordan_type(M; slices, witness=false, check=true, budget=Advanced.JordanBudget())
    jordan_type(enc::EncodingResult; slices, cache=:auto, kwargs...)

Compute Jordan multiplicities on selected disjoint subsets of the finite base.
Encoding input retains the same finite-poset interpretation as module input.
"""
jordan_type(M::PModule;kwargs...) = JordanInvariants.jordan_type(M;kwargs...)
function jordan_type(enc::EncodingResult;cache=:auto,kwargs...)
    enc2=_encoding_with_session_cache(enc,_resolve_workflow_session_cache(cache))
    return JordanInvariants.jordan_type(_query_diagram(enc2);kwargs...)
end
"""Build the translated Jordan image family from an exact ambient module or
an encoding with explicit continuation. Slices contain geometric points.
"""
jordan_filtration(M::Union{PModule,Interleavings.RectilinearModule};kwargs...) = JordanInvariants.jordan_filtration(M;kwargs...)
function jordan_filtration(enc::EncodingResult;cache=:auto,kwargs...)
    enc2=_encoding_with_session_cache(enc,_resolve_workflow_session_cache(cache))
    return JordanInvariants.jordan_filtration(enc2;kwargs...)
end

"""Compute translated Jordan ranks from a prepared family, or directly from
an encoding with geometric slices and an explicit continuation declaration.
"""
jordan_filtered_rank(f::JordanInvariants.JordanFiltration;kwargs...) = JordanInvariants.jordan_filtered_rank(f;kwargs...)
function jordan_filtered_rank(enc::EncodingResult;slices,extension=:none,cache=:auto,
        budget=JordanInvariants.JordanBudget(),kwargs...)
    f=jordan_filtration(enc;slices,extension,cache,budget)
    return JordanInvariants.jordan_filtered_rank(f;budget,kwargs...)
end

"""
    multirank(M; sources, targets, kwargs...)
    multirank(enc::EncodingResult; sources, targets, cache=:auto, kwargs...)

Rank of the actual block map between two disjoint collections of stalks.
"""
multirank(M::PModule;kwargs...) = JordanInvariants.multirank(M;kwargs...)
function multirank(enc::EncodingResult;cache=:auto,kwargs...)
    enc2=_encoding_with_session_cache(enc,_resolve_workflow_session_cache(cache))
    return JordanInvariants.multirank(_query_diagram(enc2);kwargs...)
end

"""Compute exact HN data on the finite base for explicit stability weights.
Encoding inputs materialize their finite module. Arbitrary finite stalk
dimensions over QQ and prime fields use certified exact optimization. See
`Stability.hn_filtration` for witnesses, splitting reuse and resource limits.
"""
hn_filtration(M::Union{PModule,IndecomposableDecompositions.IndecomposableDecompositionResult},z::Stability.StabilityWeights;kwargs...) =
    Stability.hn_filtration(M,z;kwargs...)
function hn_filtration(enc::EncodingResult,z::Stability.StabilityWeights;cache=:auto,kwargs...)
    enc2=_encoding_with_session_cache(enc,_resolve_workflow_session_cache(cache))
    Stability.hn_filtration(pmodule(enc2),z;kwargs...)
end
"""Compute a selected-anchor skyscraper filtration. Finite modules and encoding
results use declared stalk weights; `SkyscraperGrid` uses explicit geometric
cell volumes. Supply `box` and optional positive `density` for geometric queries
on a box or rational polyhedral encoding. See `Stability.skyscraper` for the supported exact routes.
"""
skyscraper(M::Union{PModule,Stability.SkyscraperGrid,Stability.SkyscraperEncoding,IndecomposableDecompositions.IndecomposableDecompositionResult};kwargs...) =
    Stability.skyscraper(M;kwargs...)
function skyscraper(enc::EncodingResult;cache=:auto,box=nothing,density=1,
        budget::Stability.HNBudget=Stability.HNBudget(),kwargs...)
    enc2=_encoding_with_session_cache(enc,_resolve_workflow_session_cache(cache))
    if box===nothing
        density==1 || throw(ArgumentError("geometric density requires an explicit observation box"))
        return Stability.skyscraper(pmodule(enc2);budget,kwargs...)
    end
    g=Stability.SkyscraperEncoding(enc2;box,density,budget)
    Stability.skyscraper(g;budget,kwargs...)
end
"""Compute an exact linear-contour stable-rank curve for one bivariate interval.
Finite modules and encodings require explicit half-open cell `axes`. General
direct sums are unsupported because stable rank is not additive.
"""
stable_rank(I::Union{PersistenceContours.BivariateInterval,PModule,AbstractVector};kwargs...)=PersistenceContours.stable_rank(I;kwargs...)
"""Compute the minimum generator number containing a prescribed shifted image
of one bivariate interval. Finite modules and encodings require explicit cell
`axes`; request `witnesses=true` for a minimal cover and a lower certificate.
"""
shift_dimension(I::Union{PersistenceContours.BivariateInterval,PModule};kwargs...)=PersistenceContours.shift_dimension(I;kwargs...)
function stable_rank(enc::EncodingResult;axes,cache=:auto,budget=PersistenceContours.ContourBudget(),kwargs...)
    enc2=_encoding_with_session_cache(enc,_resolve_workflow_session_cache(cache))
    I=PersistenceContours.BivariateInterval(pmodule(enc2);axes,budget)
    PersistenceContours.stable_rank(I;budget,kwargs...)
end
function shift_dimension(enc::EncodingResult;axes,cache=:auto,budget=PersistenceContours.ContourBudget(),kwargs...)
    enc2=_encoding_with_session_cache(enc,_resolve_workflow_session_cache(cache))
    I=PersistenceContours.BivariateInterval(pmodule(enc2);axes,budget)
    PersistenceContours.shift_dimension(I;budget,kwargs...)
end

"""
    generalized_rank(M; vertices, witnesses=false, budget=Advanced.GeneralizedRankBudget())
    generalized_rank(enc::EncodingResult; vertices, cache=:auto, kwargs...)

Exact limit-to-colimit rank on selected connected convex finite labels. Encoding
queries use the encoding's finite base, not an implicit ambient geometric region.
See `Invariants.generalized_rank` for witness and resource contracts.
"""
generalized_rank(M::PModule; kwargs...) = Invariants.generalized_rank(M; kwargs...)
generalized_rank(r::Union{Invariants.GeneralizedRankResult,Invariants.BoundaryZigzagResult}) = Invariants.generalized_rank(r)
function generalized_rank(enc::EncodingResult; cache=:auto, kwargs...)
    enc2 = _encoding_with_session_cache(enc, _resolve_workflow_session_cache(cache))
    return Invariants.generalized_rank(_query_diagram(enc2); kwargs...)
end

"""
    interval_rank_summary(M; family, compression=:total, budget=Advanced.GeneralizedRankBudget())
    interval_rank_summary(enc::EncodingResult; family, cache=:auto, kwargs...)

Signed Mobius summary on a declared finite family of connected convex label
sets. Reconstruction is certified on that family, with the total-diagram
compression contract. See `Invariants.interval_rank_summary`.
"""
interval_rank_summary(M::PModule; kwargs...) = Invariants.interval_rank_summary(M; kwargs...)
function interval_rank_summary(enc::EncodingResult; cache=:auto, kwargs...)
    enc2 = _encoding_with_session_cache(enc, _resolve_workflow_session_cache(cache))
    return Invariants.interval_rank_summary(_query_diagram(enc2); kwargs...)
end

"""
    gril(M, grid; centers, levels=(1,), lengths=(1,), budget=Advanced.GeneralizedRankBudget())
    gril(enc::EncodingResult; centers, cache=:auto, kwargs...)

Exact continuous-worm GRIL on positively oriented 2D grid encodings, at fixed
user-chosen probes. The represented ambient module is right-continuous, zero
below the first axes, and constant in the upper tails. See `Invariants.gril`.
"""
gril(M::PModule, pi; kwargs...) = Invariants.gril(M, pi; kwargs...)
function gril(enc::EncodingResult; cache=:auto, kwargs...)
    enc2 = _encoding_with_session_cache(enc, _resolve_workflow_session_cache(cache))
    return Invariants.gril(_query_diagram(enc2), enc2.pi; kwargs...)
end

rank_invariant(enc::EncodingResult; opts::InvariantOptions=InvariantOptions(), kwargs...) =
    invariant(enc; which=:rank_invariant, opts=opts, kwargs...).value

function restricted_hilbert(enc::EncodingResult;
                            opts::InvariantOptions=InvariantOptions(),
                            cache=:auto,
                            kwargs...)
    session_cache = _resolve_workflow_session_cache(cache)
    enc2 = _encoding_with_session_cache(enc, session_cache)
    exact = _exact_restricted_hilbert(enc2; opts=opts, kwargs...)
    exact === nothing || return exact
    return _run_workflow_operation(_call_invariant, Invariants.restricted_hilbert,
                                   enc2, opts; kwargs...)
end

restricted_hilbert(enc::CohomologyDimsResult; opts::InvariantOptions=InvariantOptions(), kwargs...) =
    invariant(enc; which=:restricted_hilbert, opts=opts, kwargs...).value

euler_surface(enc::EncodingResult; opts::InvariantOptions=InvariantOptions(), kwargs...) =
    invariant(enc; which=:euler_surface, opts=opts, kwargs...).value

euler_surface(enc::EncodedComplexResult; opts::InvariantOptions=InvariantOptions(), kwargs...) =
    invariant(enc; which=:euler_surface, opts=opts, kwargs...).value

euler_surface(enc::CohomologyDimsResult; opts::InvariantOptions=InvariantOptions(), kwargs...) =
    invariant(enc; which=:euler_surface, opts=opts, kwargs...).value

function slice_barcode(enc::EncodingResult, chain::AbstractVector{Int};
                       opts::InvariantOptions=InvariantOptions(), cache=:auto, kwargs...)
    sc = _resolve_workflow_session_cache(cache)
    source = _encoding_with_session_cache(enc, sc)
    return Invariants.slice_barcode(_query_diagram(source), chain; kwargs...)
end

function slice_barcode(enc::EncodingResult; opts::InvariantOptions=InvariantOptions(),
                       cache=:auto, chain=nothing, kwargs...)
    if chain !== nothing
        return slice_barcode(enc, chain; opts, cache, kwargs...)
    end
    directions = get(kwargs, :directions, nothing)
    offsets = get(kwargs, :offsets, nothing)
    directions isa AbstractVector && offsets isa AbstractVector &&
        length(directions) == length(offsets) == 1 ||
        throw(ArgumentError("supply a finite chain or exactly one direction and one offset"))
    return only(slice_barcodes(enc; opts, cache, kwargs...).barcodes)
end

"""
    slice_barcodes(enc::EncodingResult; opts=InvariantOptions(), cache=:auto, kwargs...)

Compute slice barcodes from an [`EncodingResult`](@ref) using the workflow
cache contract.

Cache contract
- `cache=:auto` uses a one-shot slice-plan cache,
- `cache=sc::SessionCache` reuses compiled slice plans across calls.

Query/options contract
- pass finite-box and strictness choices via `opts::InvariantOptions`,
- keep ad hoc thread overrides in `kwargs...`,
- do not pass `session_cache=...` here.

Encoding-first exact path
- On lazy ingestion-backed `EncodingResult`s, `degree=0` slice barcodes may be
  computed directly from the encoded filtration events instead of first
  materializing a `PModule`.
- This exact line-persistence route preserves zero-length bars when the query
  is given by explicit `directions` and basepoint `offsets`. Direction normalization
  rescales the line parameter before computing events. Strictness alone does
  not request a sampled barcode.
- Sample times, time bounds, a step count or a clipping box request sampled
  persistence on the encoded grid. In particular, `box=:auto` and its
  inferred window give the same sampled result. Omit these arguments for
  continuous H0. Sampled H0 uses the usual endpoint and deduplication
  conventions without materializing the full module.
- For implicit diagrams, sampled barcodes use ranks between the selected
  labels. Repeated labels can be dropped without changing the final endpoint.
  Sample times must be nondecreasing and directions must follow the source
  order. Exact Fenc grades are classified before any conversion for display.
"""
function slice_barcodes(enc::EncodingResult;
                        opts::InvariantOptions=InvariantOptions(),
                        cache=:auto,
                        kwargs...)
    session_cache = _resolve_workflow_session_cache(cache)
    enc2 = _encoding_with_session_cache(enc, session_cache)
    plan_cache = _slice_plan_cache_from_session(nothing, session_cache)
    exact = _exact_slice_barcodes(enc2; opts=opts, plan_cache=plan_cache, kwargs...)
    exact === nothing || return exact
    if enc2.M isa Modules._ImplicitDiagram && enc2.pi isa AbstractPLikeEncodingMap
        return _diagram_slice_barcodes(enc2.M, enc2.pi, opts; cache=plan_cache, kwargs...)
    end
    return slice_barcodes(pmodule(enc2), enc2.pi, opts;
                          cache=session_cache,
                          kwargs...)
end

function _mp_landscape_workflow_options(opts::InvariantOptions, kwargs::NamedTuple)
    opt_keys = (:box, :strict, :threads, :axes, :axes_policy, :max_axis_len, :pl_mode)
    any(k -> haskey(kwargs, k), opt_keys) || return opts, kwargs
    opts2 = InvariantOptions(
        box=get(kwargs, :box, opts.box),
        strict=get(kwargs, :strict, opts.strict),
        threads=get(kwargs, :threads, opts.threads),
        axes=get(kwargs, :axes, opts.axes),
        axes_policy=get(kwargs, :axes_policy, opts.axes_policy),
        max_axis_len=get(kwargs, :max_axis_len, opts.max_axis_len),
        pl_mode=get(kwargs, :pl_mode, opts.pl_mode),
    )
    return opts2, (; (k => v for (k, v) in pairs(kwargs) if !(k in opt_keys))...)
end

"""
    mp_landscape(enc::EncodingResult; opts=InvariantOptions(), cache=:auto, kwargs...)

Compute the multiparameter landscape of an [`EncodingResult`](@ref).
Use `ts` for persistence samples and `tgrid` for evaluating the landscape.
The default evaluation grid spans `ts`. With neither grid supplied, it spans
the intersections of the lines with the source window in line time.
An explicit `opts.box` clips the samples. Directions on integer axes retain
their supplied step. Directions on a real domain have unit L1 norm.

Cache contract
- `cache=:auto` uses a one-shot slice-plan cache,
- `cache=sc::SessionCache` reuses compiled slice plans across calls.

Cheap-first workflow
- inspect `describe(enc)` first,
- then call `mp_landscape(...)` only when you actually want the heavier
  image/landscape object rather than a cheaper invariant summary.
"""
function mp_landscape(enc::EncodingResult;
                      opts::InvariantOptions=InvariantOptions(),
                      cache=:auto,
                      kwargs...)
    session_cache = _resolve_workflow_session_cache(cache)
    enc2 = _encoding_with_session_cache(enc, session_cache)
    opts2, kwargs2 = _mp_landscape_workflow_options(opts, NamedTuple(kwargs))
    req = _mp_landscape_slice_request(enc2.pi, opts2; kwargs2...)
    bars = slice_barcodes(
        enc2;
        opts=req.opts_chain,
        cache=session_cache,
        directions=req.directions,
        offsets=req.offsets,
        normalize_dirs=req.normalize_dirs,
        direction_weight=req.direction_weight,
        offset_weights=nothing,
        normalize_weights=req.normalize_weights,
        drop_unknown=req.drop_unknown,
        dedup=req.dedup,
        threads=req.threads,
        ts=req.ts,
        req.forward...,
    )
    return _mp_landscape_from_slice_barcodes(
        bars;
        kmax=req.kmax,
        tgrid=req.tgrid,
        normalize_weights=false,
        threads=req.threads,
    )
end
mp_landscape(M::PModule{K}, slices::AbstractVector; kwargs...) where {K} =
    Invariants.mp_landscape(M, slices; kwargs...)
function mp_landscape(M::PModule{K}, pi;
                      opts::InvariantOptions=InvariantOptions(),
                      cache=:auto,
                      kwargs...) where {K}
    cache_slice, session_cache = _resolve_workflow_specialized_cache(cache, SlicePlanCache)
    cache2 = _slice_plan_cache_from_session(cache_slice, session_cache)
    opts2, kwargs2 = _mp_landscape_workflow_options(opts, NamedTuple(kwargs))
    return Invariants.mp_landscape(M, pi, opts2; cache=cache2, kwargs2...)
end

@doc raw"""
    mpp_decomposition(enc::EncodingResult; opts=InvariantOptions(), kwargs...)
    mpp_decomposition(M, pi; opts=InvariantOptions(), kwargs...)

Return the sampled barcode tracks used by multiparameter persistence images.
These tracks are not a certified direct-sum decomposition of the module.

This is the lightest owner-local way to obtain the decomposition data from an
encoded workflow object. Use `invariant(...; which=:mpp_decomposition)` when you
want a typed `InvariantResult` wrapper instead of the raw value.
""" mpp_decomposition
mpp_decomposition(enc::EncodingResult; opts::InvariantOptions=InvariantOptions(), kwargs...) =
    invariant(enc; which=:mpp_decomposition, opts=opts, kwargs...).value
function mpp_decomposition(M::PModule{K}, pi;
                           opts::InvariantOptions=InvariantOptions(),
                           kwargs...) where {K}
    return Invariants.mpp_decomposition(M, pi, opts; kwargs...)
end

@doc raw"""
    mpp_image(enc::EncodingResult; opts=InvariantOptions(), kwargs...)
    mpp_image(M, pi; opts=InvariantOptions(), kwargs...)

Workflow convenience wrapper returning the bare multiparameter image.

This is the value-returning shorthand for
`invariant(...; which=:mpp_image).value`. Prefer the typed wrapper when you want
provenance, validation, or `describe(...)` before materializing the image.
""" mpp_image
mpp_image(enc::EncodingResult; opts::InvariantOptions=InvariantOptions(), kwargs...) =
    invariant(enc; which=:mpp_image, opts=opts, kwargs...).value
function mpp_image(M::PModule{K}, pi;
                   opts::InvariantOptions=InvariantOptions(),
                   kwargs...) where {K}
    return Invariants.mpp_image(M, pi, opts; kwargs...)
end


"""
    propagate(enc::EncodingResult; source, vectors)
    propagate(M::PModule; source, vectors)

Follow selected stalk coordinates on the finite module. `source` is a finite
vertex ID, not an ambient point. An encoding input retains its classifier and
materializes its module if lazy. Use `propagation_summary` for support/ranks and
`generated_submodule` for optional inclusion and quotient operations. A finite
upper ideal is not an ambient lifetime from an arbitrary point in a fiber.
"""
propagate(M::PModule; kwargs...) = AbelianCategories.propagate(M; kwargs...)
function propagate(enc::EncodingResult; source, vectors)
    r = AbelianCategories.propagate(materialize_module(enc.M); source, vectors)
    return AbelianCategories.VectorPropagation(r.ambient,r.source,r.vectors,r.images,
        r.image_dimensions,(;encoding=enc,basis_convention=:ambient_stalk_coordinates))
end

end # module Workflow
