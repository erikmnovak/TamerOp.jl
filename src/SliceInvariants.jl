module SliceInvariants
using ..ExactReals: AlgebraicReal, _binary_rational

# -----------------------------------------------------------------------------
# SliceInvariants.jl
#
# SliceInvariants owner module extracted from Invariants.jl.
# -----------------------------------------------------------------------------

"""
    SliceInvariants

Owner module for slice restrictions, 1-parameter barcode-based distances,
compiled slice plans, slice vectorizations, and related sliced invariant APIs.
"""

using LinearAlgebra
using Random: Xoshiro
using JSON3
using ..CoreModules: _foreach_workchunk, EncodingCache, AbstractCoeffField, RegionPosetCachePayload,
                     AbstractSlicePlanCache, _StructuralCacheKey, _structural_cache_key
using ..Options: InvariantOptions
using ..EncodingCore: _source_directions, _sample_type, _sampling_bounds, _grade_axes, _outside_window
using ..EncodingCore: PLikeEncodingMap, CompiledEncoding, GridEncodingMap, locate, locate_many!, axes_from_encoding, dimension, representatives
using Statistics: mean
using ..Stats: _wilson_interval
using ..Encoding: EncodingMap
using ..PLPolyhedra
using ..RegionGeometry: region_weights, region_volume, region_bbox, region_widths,
                        region_centroid, region_aspect_ratio, region_diameter,
                        region_adjacency, region_facet_count, region_vertex_count,
                        region_boundary_measure, region_boundary_measure_breakdown,
                        region_perimeter, region_surface_area,
                        region_principal_directions,
                        region_chebyshev_ball, region_chebyshev_center, region_inradius,
                        region_circumradius,
                        region_boundary_to_volume_ratio, region_isoperimetric_ratio,
                        region_mean_width, region_minkowski_functionals,
                        region_covariance_anisotropy, region_covariance_eccentricity, region_anisotropy_scores
using ..FieldLinAlg
using ..InvariantCore: SliceSpec, RankQueryCache,
                       chain, values, weight,
                       check_slice_spec,
                       _unwrap_compiled,
                       _default_threads,
                       orthant_directions, _normalize_dir,
                       _selection_kwargs_from_opts, _axes_kwargs_from_opts,
                       _eye, rank_map,
                       FloatBarcode, IndexBarcode,
                       EndpointPair, PackedBarcode, PackedBarcodeGrid, PackedIndexBarcode, PackedFloatBarcode,
                       _empty_index_barcode,
                       _empty_packed_index_barcode, _empty_packed_float_barcode,
                       _packed_grid_undef, _packed_grid_from_matrix,
                       _packed_total_multiplicity,
                       _packed_barcode_from_rank,
                       _barcode_from_packed, _pack_float_barcode,
                       _float_dict_matrix_from_packed_grid,
                       _points_from_packed!,
                       RANK_INVARIANT_MEMO_THRESHOLD, RECTANGLE_LOC_LINEAR_CACHE_THRESHOLD,
                       _use_array_memo, _new_array_memo, _grid_cache_index,
                       _memo_get, _memo_set!, _map_leq_cached,
                       _rank_cache_get!, _resolve_rank_query_cache,
                       _rank_query_point_tuple, _rank_query_locate!
import ..FiniteFringe: AbstractPoset, FinitePoset, FringeModule, Upset, Downset, fiber_dimension,
                       leq, leq_matrix, upset_indices, downset_indices, leq_col, nvertices, build_cache!,
                       _preds
import ..ZnEncoding
import ..IndicatorTypes: UpsetPresentation, DownsetCopresentation
import ..ModuleComplexes: ModuleCochainComplex
import ..ChangeOfPosets: pushforward_left, pushforward_right
import ..PLBackend
import ..ChainComplexes: describe
import ..DerivedFunctors: source_module
import Base.Threads
import ..Serialization: save_mpp_decomposition_json, load_mpp_decomposition_json,
                        save_mpp_image_json, load_mpp_image_json
import ..Serialization
import ..Modules: PModule, map_leq, CoverCache, _get_cover_cache, _ImplicitDiagram, _QueryDiagram, _query_poset
import ..IndicatorResolutions: pmodule_from_fringe
import ..ZnEncoding: ZnEncodingMap

# =============================================================================
# (4) Slice restrictions and 1-parameter barcodes
#     + (5) Approximate matching distance via bottleneck distances
# =============================================================================

# ----- Slice restrictions and 1-parameter barcodes ----------------------------

const _SLICE_CHAIN_USE_BATCHED_LOCATE = Ref(true)
const _SLICE_CHAIN_BATCHED_LOCATE_MIN_SAMPLES = Ref(128)
const _SLICE_USE_LANDSCAPE_FEATURE_CACHE = Ref(true)
const _SLICE_USE_PACKED_DISTANCE_FASTPATH = Ref(true)

@inline _slice_chain_supports_batched_locate(::GridEncodingMap) = true
@inline _slice_chain_supports_batched_locate(::PLPolyhedra.PLEncodingMap) = true
@inline _slice_chain_supports_batched_locate(::PLBackend.PLEncodingMapBoxes) = false
@inline _slice_chain_supports_batched_locate(pi::CompiledEncoding) = _slice_chain_supports_batched_locate(pi.pi)
@inline _slice_chain_supports_batched_locate(::Any) = false

@inline function _slice_chain_use_batched_locate(pi, nsamples::Int)
    _SLICE_CHAIN_USE_BATCHED_LOCATE[] || return false
    nsamples >= _SLICE_CHAIN_BATCHED_LOCATE_MIN_SAMPLES[] || return false
    return _slice_chain_supports_batched_locate(pi)
end

@inline function _tgrid_cache_hash(tgrid::AbstractVector{<:Real})
    h = hash(length(tgrid))
    @inbounds for t in tgrid
        h = hash(float(t), h)
    end
    return UInt(h)
end

# Internal: normalize an axis-aligned box argument.
# We accept boxes as (lo, hi), where lo and hi are vectors of the same length.
# Returns Float64 vectors for robust numeric clipping.
function _normalize_axis_aligned_box(box)
    (box isa Tuple && length(box) == 2) || error("expected box=(lo, hi)")
    lo, hi = box
    T = any(x -> x isa AlgebraicReal, lo) || any(x -> x isa AlgebraicReal, hi) ? AlgebraicReal : Float64
    lo_v = T[x for x in lo]
    hi_v = T[x for x in hi]
    length(lo_v) == length(hi_v) || error("box endpoints must have the same length")
    @inbounds for i in 1:length(lo_v)
        lo_v[i] <= hi_v[i] || error("box must satisfy lo[i] <= hi[i] for all i")
    end
    return lo_v, hi_v
end

@inline _resolve_box(pi, box) = (box === :auto ? (pi isa PLikeEncodingMap ? window_box(pi) : nothing) : box)

@inline function _values_are_int_vector(v)
    v isa AbstractVector || return false
    @inbounds for x in v
        x isa Integer || return false
    end
    return true
end

mutable struct _SliceKernelScratch
    points_a::Vector{Tuple{Float64,Float64}}
    points_b::Vector{Tuple{Float64,Float64}}
end

_SliceKernelScratch() = _SliceKernelScratch(Tuple{Float64,Float64}[], Tuple{Float64,Float64}[])


# Internal: intersect two axis-aligned boxes (either may be `nothing`).
# If both are provided, we use their intersection.
function _intersect_axis_aligned_boxes(box, box2)
    if box === nothing
        return _normalize_axis_aligned_box(box2)
    elseif box2 === nothing
        return _normalize_axis_aligned_box(box)
    end
    lo1, hi1 = _normalize_axis_aligned_box(box)
    lo2, hi2 = _normalize_axis_aligned_box(box2)
    length(lo1) == length(lo2) || error("box and box2 must have the same dimension")

    lo = similar(lo1)
    hi = similar(hi1)
    @inbounds for i in 1:length(lo)
        lo[i] = max(lo1[i], lo2[i])
        hi[i] = min(hi1[i], hi2[i])
    end
    return lo, hi
end

# Internal: parameter interval [tlo, thi] for which x(t)=x0+t*dir lies in an axis-aligned box.
# Returns (Inf, -Inf) if the line misses the box.
function _line_param_range_in_box_nd(
    x0::AbstractVector,
    dir::AbstractVector,
    box::Tuple{AbstractVector,AbstractVector}
)
    lo, hi = box
    d = length(lo)
    length(hi) == d || error("_line_param_range_in_box_nd: box endpoint length mismatch")
    length(x0) == d || error("_line_param_range_in_box_nd: x0 length mismatch")
    length(dir) == d || error("_line_param_range_in_box_nd: dir length mismatch")

    tlo = -Inf
    thi =  Inf

    @inbounds for i in 1:d
        a = lo[i]
        b = hi[i]
        a <= b || return (Inf, -Inf)

        xi = x0[i]
        di = dir[i]

        if iszero(di)
            # Coordinate is constant along the line; must already lie in [a,b].
            (xi < a || xi > b) && return (Inf, -Inf)
            continue
        end

        t1 = (a - xi) / di
        t2 = (b - xi) / di
        lo_i = min(t1, t2)
        hi_i = max(t1, t2)

        lo_i > tlo && (tlo = lo_i)
        hi_i < thi && (thi = hi_i)

        (tlo <= thi) || return (Inf, -Inf)
    end

    return (tlo, thi)
end

"""
    slice_chain(pi, x0, dir, opts::InvariantOptions;
        ts=nothing,
        tmin=nothing,
        tmax=nothing,
        nsteps=1001,
        box2=nothing,
        drop_unknown=true,
        dedup=true,
        check_chain=false)
    ) -> (chain::Vector{Int}, tvals::Vector)

Sample the encoding map `pi` along the affine line x(t) = x0 + t*dir and return
the sequence of region indices visited by the samples, together with the
parameter values at which those regions were recorded.

The direction must be nonzero and point forward in every coordinate that
changes. On a descending axis its component is nonpositive. This condition
applies even when two different grades have the same label.

Supply finite, nondecreasing sample times in `ts` or specify `tmin`, `tmax`
and a positive `nsteps`. The latter choice gives equally spaced samples on
real axes, including both endpoints when there are at least two samples.
On a Fenc lattice, automatic sampling chooses up to `nsteps` distinct integer
times. Each sampled grade must have integral coordinates on the integer axes.
Rational and algebraic Fenc samples retain their exact values.

`opts.box` and `box2` clip the line to their intersection. A box can supply
missing bounds. Use `opts.box=:auto` to infer a window from the classifier.
If the intersection is empty, both returned vectors are empty.

`drop_unknown=true` omits samples with classifier label zero. To keep
them, set `drop_unknown=false` and `opts.strict=false`. Retaining zero
labels in strict mode raises an error. A barcode requires a space at
every retained sample and rejects chains containing label zero.
`check_chain=true` also checks the resulting labels against the target order
when it is available.

The returned pair `(chain, tvals)` has one time per recorded label. With
`dedup=true`, consecutive equal labels keep their first time. Barcode
calculations preserve the terminal endpoint from the uncompressed samples.
"""
slice_chain(pi, x0::AbstractVector, dir::AbstractVector, opts::InvariantOptions; kwargs...) =
    _sampled_chain(pi, x0, dir, opts, false; kwargs...)

function _sampled_chain(pi, x0, dir, opts, endpoints;
    ts = nothing,
    tmin = nothing,
    tmax = nothing,
    nsteps::Int = 1001,
    box2 = nothing,
    drop_unknown::Bool = true,
    dedup::Bool = true,
    check_chain::Bool = false)
    T = _slice_scalar(pi, ts, x0, dir, tmin, tmax, opts.box, box2)
    if T !== nothing
        return _exact_sampled_chain(T, pi, x0, dir, opts;
            ts=ts, tmin=tmin, tmax=tmax, nsteps=nsteps, box2=box2,
            drop_unknown=drop_unknown, dedup=dedup, check_chain=check_chain, endpoints=endpoints)
    end
    return _slice_chain_collect(
        pi,
        Float64[float(x) for x in x0],
        Float64[float(x) for x in dir],
        opts;
        ts=ts,
        tmin=tmin,
        tmax=tmax,
        nsteps=nsteps,
        box2=box2,
        drop_unknown=drop_unknown,
        dedup=dedup,
        check_chain=check_chain,
        endpoints=endpoints,
    )
end

# When adjacent labels coincide the corresponding map is an identity. We
# can skip the second label, but the final interval uses the original times.
mutable struct _SampleTail{T}
    previous::T
    last::T
    started::Bool
    removed::Bool
end
_SampleTail(::Type{T}) where T = _SampleTail(zero(T),zero(T),false,false)
@inline function _record_time!(tail, t, removed)
    tail.started && t < tail.last && throw(ArgumentError("sample times must be nondecreasing"))
    tail.previous = tail.last
    tail.last = t
    tail.started = true
    tail.removed |= removed
end
function _next_sample(a, b)
    step = b - a
    t = b + (iszero(step) ? one(step) : step)
    isfinite(t) && t > b || throw(ArgumentError("supply a finite final endpoint after the last sample"))
    return t
end
_sample_endpoint(tail) = _next_sample(tail.previous, tail.last)
_slice_endpoints(chain, values) = length(values) == length(chain) ? _extended_values_view(values) : values

function _slice_chain_collect(
    pi,
    x0f::Vector{Float64},
    dirf::Vector{Float64},
    opts::InvariantOptions;
    ts = nothing,
    tmin = nothing,
    tmax = nothing,
    nsteps::Int = 1001,
    box2 = nothing,
    drop_unknown::Bool = true,
    dedup::Bool = true,
    check_chain::Bool = false,
    locate_ws = nothing,
    endpoints::Bool = false,
)
    chain = Int[]
    tvals = Float64[]
    sizehint!(chain, clamp(nsteps, 0, 256))
    sizehint!(tvals, clamp(nsteps, 0, 256))
    tail = _slice_chain_visit(
        pi,
        x0f,
        dirf,
        opts,
        (rid, t) -> begin
            push!(chain, rid)
            push!(tvals, t)
            return nothing
        end;
        ts=ts,
        tmin=tmin,
        tmax=tmax,
        nsteps=nsteps,
        box2=box2,
        drop_unknown=drop_unknown,
        dedup=dedup,
        locate_ws=locate_ws,
    )
    isempty(tvals) && return chain, tvals
    endpoints && !drop_unknown && 0 in chain && _unknown_barcode_sample()
    if check_chain
        _check_chain_monotone(pi, x0f, dirf, chain, tvals; strict=(opts.strict === nothing ? true : opts.strict))
    end
    endpoints && tail.removed && push!(tvals,_sample_endpoint(tail))
    return chain, tvals
end

@inline function _slice_chain_collect(
    pi,
    x0::Union{AbstractVector,Tuple},
    dir::Union{AbstractVector,Tuple},
    opts::InvariantOptions;
    kwargs...,
)
    return _slice_chain_collect(pi, Float64[x for x in x0], Float64[d for d in dir], opts; kwargs...)
end

@inline function _slice_chain_emit!(
    pi,
    x::Vector{Float64},
    t::Float64,
    strict0::Bool,
    drop_unknown::Bool,
    dedup::Bool,
    last_rid::Int,
    visitor,
)
    rid = locate(pi, x)
    return _slice_chain_emit_rid!(rid, t, strict0, drop_unknown, dedup, last_rid, visitor)
end

@inline function _slice_chain_emit_rid!(
    rid::Int,
    t::Float64,
    strict0::Bool,
    drop_unknown::Bool,
    dedup::Bool,
    last_rid::Int,
    visitor,
)
    if rid == 0
        if drop_unknown
            return last_rid
        end
        if strict0
            error("slice_chain: locate(pi, x) returned 0 (unknown region). Set opts.strict=false to allow unknown samples.")
        end
    end
    repeated = dedup && rid == last_rid
    _record_time!(visitor.tail, t, repeated)
    repeated || visitor.emit(rid, t)
    return rid
end

@inline function _slice_chain_locate_many!(
    dest::Vector{Int},
    pi,
    X::Matrix{Float64},
    opts::InvariantOptions,
)
    threaded = opts.threads === nothing ? false : opts.threads
    return locate_many!(dest, pi, X; threaded=threaded)
end

mutable struct _SliceLocateBatchWorkspace
    X::Matrix{Float64}
    rids::Vector{Int}
end

@inline _SliceLocateBatchWorkspace() = _SliceLocateBatchWorkspace(Matrix{Float64}(undef, 0, 0), Int[])

@inline function _slice_chain_locate_buffers!(
    ws::_SliceLocateBatchWorkspace,
    d::Int,
    nsteps::Int,
)
    if size(ws.X, 1) != d || size(ws.X, 2) != nsteps
        ws.X = Matrix{Float64}(undef, d, nsteps)
    end
    length(ws.rids) == nsteps || resize!(ws.rids, nsteps)
    return ws.X, ws.rids
end

# Keep ordinary floating evaluations unchanged. If the product overflows
# before cancellation with the offset, round the whole expression once.
@inline function _sample_coordinate(x::Float64, t::Float64, d::Float64)
    y = x + t*d
    isfinite(y) && return y
    y = fma(t,d,x)
    isfinite(y) || throw(ArgumentError("slice grade exceeds Float64 range"))
    return y
end

function _slice_chain_visit_range_batched(
    pi,
    x0f::Vector{Float64},
    dirf::Vector{Float64},
    opts::InvariantOptions,
    visitor,
    times,
    strict0::Bool,
    drop_unknown::Bool,
    dedup::Bool,
    locate_ws = nothing,
)
    d = length(x0f)
    nsteps = length(times)
    X, rids = locate_ws === nothing ?
        (Matrix{Float64}(undef, d, nsteps), Vector{Int}(undef, nsteps)) :
        _slice_chain_locate_buffers!(locate_ws, d, nsteps)
    @inbounds for j in 1:nsteps
        t = times[j]
        for k in 1:d
            X[k, j] = _sample_coordinate(x0f[k],t,dirf[k])
        end
    end
    _slice_chain_locate_many!(rids, pi, X, opts)
    last_rid = typemin(Int)
    @inbounds for j in 1:nsteps
        last_rid = _slice_chain_emit_rid!(rids[j], times[j], strict0, drop_unknown, dedup, last_rid, visitor)
    end
    return nothing
end

function _slice_chain_visit(pi, x, dir, opts, emit; kwargs...)
    _oriented_slice_direction(pi,dir)
    length(x) == length(dir) || throw(ArgumentError("slice offset dimension mismatch"))
    all(isfinite,x) || throw(ArgumentError("slice offsets must be finite"))
    tail = _SampleTail(Float64)
    _visit_slice_samples(pi,x,dir,opts,(; emit, tail); kwargs...)
    return tail
end

function _visit_slice_samples(
    pi,
    x0f::Vector{Float64},
    dirf::Vector{Float64},
    opts::InvariantOptions,
    visitor;
    ts = nothing,
    tmin = nothing,
    tmax = nothing,
    nsteps::Int = 1001,
    box2 = nothing,
    drop_unknown::Bool = true,
    dedup::Bool = true,
    locate_ws = nothing,
)
    strict0 = opts.strict === nothing ? true : opts.strict
    _check_sample_bounds(nsteps, tmin, tmax)
    tlo = tmin === nothing ? -Inf : Float64(tmin)
    thi = tmax === nothing ? Inf : Float64(tmax)
    b1 = _resolve_box(pi, opts.box)
    b2 = _resolve_box(pi, box2)
    box = b1 === nothing && b2 === nothing ? nothing : _intersect_axis_aligned_boxes(b1,b2)
    if box !== nothing
        length(first(box)) == length(x0f) || throw(ArgumentError("slice window dimension mismatch"))
        if ts === nothing
            a, b = _line_param_range_in_box_nd(x0f, dirf, box)
            tlo, thi = max(tlo, a), min(thi, b)
        end
    end

    # Both loops evaluate x(t) independently at each knot. Accumulating either
    # t or x can put the last sample on the wrong side of a cut.
    times = if ts === nothing
        tlo <= thi || return nothing
        isfinite(tlo) && isfinite(thi) ||
            throw(ArgumentError("slice_chain needs finite tmin/tmax or a clipping box"))
        nsteps == 1 ? (tlo,) : range(tlo, thi; length=nsteps)
    else
        ts
    end
    if ts === nothing && _slice_chain_use_batched_locate(pi, nsteps)
        return _slice_chain_visit_range_batched(pi, x0f, dirf, opts, visitor,
            times, strict0, drop_unknown, dedup, locate_ws)
    end

    x = similar(x0f)
    last_rid = typemin(Int)
    previous = -Inf
    for raw in times
        t = Float64(raw)
        isfinite(t) && previous <= t ||
            throw(ArgumentError("sample times must be finite and nondecreasing"))
        previous = t
        tlo <= t <= thi || continue
        @inbounds for k in eachindex(x)
            x[k] = _sample_coordinate(x0f[k],t,dirf[k])
        end
        # Inverting a face of the box can round its time past a supplied knot.
        if ts !== nothing && box !== nothing
            lo, hi = box
            all(k -> lo[k] <= x[k] <= hi[k], eachindex(x)) || continue
        end
        last_rid = _slice_chain_emit!(pi, x, t, strict0, drop_unknown, dedup, last_rid, visitor)
    end
    return nothing
end

# Tuple adapters keep the compute path vector-specialized while accepting tuple inputs.
@inline function slice_chain(pi, x0::AbstractVector, dir::NTuple{N,<:Real},
                             opts::InvariantOptions; kwargs...) where {N}
    return slice_chain(pi, x0, collect(dir), opts; kwargs...)
end

@inline function slice_chain(pi, x0::NTuple{N,<:Real}, dir::AbstractVector,
                             opts::InvariantOptions; kwargs...) where {N}
    return slice_chain(pi, collect(x0), dir, opts; kwargs...)
end

@inline function slice_chain(pi, x0::NTuple{N,<:Real}, dir::NTuple{N,<:Real},
                             opts::InvariantOptions; kwargs...) where {N}
    return slice_chain(pi,
        collect(x0),
        collect(dir),
        opts; kwargs...)
end

"""
    slice_chain(pi::ZnEncodingMap, x0, dir, opts::InvariantOptions; kmin=0, kmax=100, kwargs...)

Convenience wrapper for Zn encodings: samples integer parameters `kmin:kmax`.
"""
function slice_chain(pi::ZnEncodingMap, x0::AbstractVector{<:Integer}, dir::AbstractVector{<:Integer},
                     opts::InvariantOptions; kwargs...)
    return _sampled_chain(pi, x0, dir, opts, false; kwargs...)
end

function _sampled_chain(pi::Union{ZnEncodingMap,CompiledEncoding{<:ZnEncodingMap}},
        x0::AbstractVector{<:Integer}, dir::AbstractVector{<:Integer}, opts, endpoints;
        kmin=nothing, kmax=nothing, kwargs...)
    default_range = _needs_slice_window(kwargs) && opts.box === nothing &&
                    get(kwargs,:box2,nothing) === nothing
    params = _slice_parameters((; kwargs..., kmin=default_range ? something(kmin,0) : kmin,
                                kmax_param=kmax))
    return invoke(_sampled_chain, Tuple{Any,Any,Any,Any,Any},
                  _unwrap_compiled(pi), x0, dir, opts, endpoints; params...)
end

# A raw chain can report an unclassified sample. No stalk is defined there.
_unknown_barcode_sample() = throw(ArgumentError(
    "a barcode requires a label at every retained sample. Set drop_unknown=true to skip unknown samples."))

# Helper: assert that `chain` is a chain in the poset Q (consecutive comparability suffices).
function _assert_chain(Q, chain::AbstractVector{Int})
    m = length(chain)
    m >= 1 || error("expected a nonempty chain")
    for q in chain
        q == 0 && _unknown_barcode_sample()
        (1 <= q <= nvertices(Q)) || error("chain vertex out of range: $q")
    end
    for i in 1:m-1
        leq(Q, chain[i], chain[i+1]) || error("not a chain: chain[$i]=$(chain[i]) is not <= chain[$(i+1)]=$(chain[i+1])")
    end
    return nothing
end

# Helper: sanity-check monotonicity of a sampled chain along a line.
function _check_chain_monotone(pi, x0, dir, chain::AbstractVector{Int}, tvals::AbstractVector;
    strict::Bool=true)
    length(chain) == length(tvals) || error("slice_chain: chain/tvals length mismatch")
    # tvals should be nondecreasing.
    for i in 1:(length(tvals)-1)
        tvals[i] <= tvals[i+1] || error("slice_chain: tvals are not nondecreasing")
    end

    # If the encoding map exposes a poset, ensure the labels form a chain.
    Q = if hasproperty(pi, :P)
        getproperty(pi, :P)
    elseif hasproperty(pi, :Q)
        getproperty(pi, :Q)
    else
        nothing
    end
    if strict
        if Q !== nothing
            _assert_chain(Q, chain)
        else
            # In strict mode, require no unknown region labels.
            any(q -> q == 0, chain) && error("slice_chain: encountered unknown region label 0 in strict mode")
        end
    end
    return nothing
end

# Extend a length-m vector of parameter values to length m+1 by adding one extra endpoint.
# This lets us encode half-open intervals [birth, death) with death == m+1.
function _checked_slice_values(values; extend=true)
    values isa AbstractVector{<:Real} && all(isfinite, values) && issorted(values) ||
        throw(ArgumentError("slice values must be a nondecreasing vector of finite real numbers"))
    # Widen before both the subtraction and the addition. Keep the
    # original type if it can represent the result.
    if extend && !isempty(values) && eltype(values) <: Base.BitInteger
        b = widen(values[end])
        a = length(values) == 1 ? b : widen(values[end-1])
        _next_sample(a,b) > typemax(eltype(values)) && return big.(values)
    elseif extend && !isempty(values) && eltype(values) <: Rational{<:Base.BitInteger}
        # The numerator of the difference can overflow even when the reduced
        # endpoint fits. Compute both operations before choosing storage.
        b = big(values[end])
        a = length(values) == 1 ? b : big(values[end-1])
        tail = _next_sample(a,b)
        I = typeof(numerator(values[end]))
        if !(typemin(I) <= numerator(tail) <= typemax(I) && denominator(tail) <= typemax(I))
            return big.(values)
        end
    end
    return values
end
_extend_values(values::AbstractVector) = collect(_extended_values_view(_checked_slice_values(values)))

struct _ExtendedValueView{T,V<:AbstractVector{T}} <: AbstractVector{T}
    values::V
    tail::T
end

@inline Base.size(v::_ExtendedValueView) = (length(v.values) + 1,)
@inline Base.length(v::_ExtendedValueView) = length(v.values) + 1
@inline Base.IndexStyle(::Type{<: _ExtendedValueView}) = IndexLinear()
@inline function Base.getindex(v::_ExtendedValueView{T}, i::Int) where {T}
    1 <= i <= length(v) || throw(BoundsError(v, i))
    return i <= length(v.values) ? v.values[i] : v.tail
end

@inline function _extended_values_view(values::AbstractVector{T}) where {T}
    m = length(values)
    m >= 1 || error("values must be nonempty")
    b = values[end]
    a = m == 1 ? b : values[end-1]
    tail = if T <: Base.BitInteger
        _next_sample(widen(a),widen(b))
    elseif T <: Rational{<:Base.BitInteger}
        _next_sample(big(a),big(b))
    else
        _next_sample(a,b)
    end
    return _ExtendedValueView{T,typeof(values)}(values, tail)
end

"""
    restrict_to_chain(M, chain) -> PModule{K}

Restrict a finite-poset module `M` to a chain of vertices.

The returned module lives on the chain poset {1,...,m} with arrows i -> i+1,
where m = length(chain). Its vector spaces are `M_{chain[i]}` and its structure
maps are the corresponding maps in `M`.

This is useful if you want to inspect the actual matrices along the slice.
For interval decomposition / barcodes, `slice_barcode` is usually the better entry point.
"""
function restrict_to_chain(M::PModule{K}, chain::AbstractVector{Int})::PModule{K} where {K}
    _assert_chain(M.Q, chain)
    m = length(chain)

    # Chain poset: i <= j iff i <= j.
    leq = falses(m, m)
    for i in 1:m
        for j in i:m
            leq[i, j] = true
        end
    end
    Qc = FinitePoset(leq; check=false)

    dims = [M.dims[chain[i]] for i in 1:m]

    # Only need cover edges (i,i+1).
    edge_maps = Dict{Tuple{Int,Int}, Matrix{K}}()
    cc = _get_cover_cache(M.Q)
    nQ = nvertices(M.Q)
    memo = _use_array_memo(nQ) ? _new_array_memo(K, nQ) : Dict{Tuple{Int,Int}, AbstractMatrix{K}}()
    for i in 1:m-1
        edge_maps[(i, i+1)] = Matrix(_map_leq_cached(M, chain[i], chain[i+1], cc, memo))
    end
    return PModule{K}(Qc, dims, edge_maps)
end

"""
    slice_barcode(M, chain; values=nothing, check_chain=true) -> Dict{Tuple{T,T},Int}

Compute the interval decomposition (1-parameter barcode) of the restriction of `M`
to a chain `chain = [q1, ..., qm]` with q1 <= ... <= qm.

The result is returned as a sparse dictionary encoding a multiset of half-open intervals:
    (birth, death) => multiplicity

Conventions:
- Births are indexed by chain position 1..m.
- Deaths are indexed by 2..m+1, where death == m+1 means "persists to the end".
- Intervals are half-open: [birth, death).

When supplied, `values` must contain finite real endpoints in nondecreasing order.
Integer and rational endpoints use arbitrary precision when the extra step would overflow.
Acceptable lengths:
- length(values) == m: we extend by one extra endpoint to represent death == m+1.
- length(values) == m+1: used as-is.

Implementation note:
We compute the A_m-interval multiplicities by inclusion-exclusion on the 1D rank invariant
along the chain:
  mult(b,d) = r[b, d-1] - r[b-1, d-1] - r[b, d] + r[b-1, d]
where r[i,j] = rank(M(q_i -> q_j)) and out-of-range r is treated as 0.
"""
function slice_barcode(M::_QueryDiagram, chain::AbstractVector{Int};
    values=nothing,
    check_chain::Bool=true
)
    return _barcode_from_packed(
        _slice_barcode_packed(M, chain; values=values, check_chain=check_chain)
    )
end

function _slice_barcode_packed(
    M::_QueryDiagram,
    chain::AbstractVector{Int};
    values=nothing,
    check_chain::Bool=true
)
    check_chain && _assert_chain(_query_poset(M), chain)
    m = length(chain)

    endpoints = if values === nothing
        1:(m + 1)
    else
        length(values) == m || length(values) == m + 1 ||
            error("slice_barcode: values must have length m or m+1")
        _slice_endpoints(chain, _checked_slice_values(values; extend=length(values)==m))
    end
    return _chain_barcode(M, chain, endpoints)
end

function _chain_barcode(M::_ImplicitDiagram, chain, endpoints)
    m = length(chain)
    R = zeros(Int,m,m)
    for j in 1:m, i in 1:j
        R[i,j] = rank_map(M,chain[i],chain[j])
    end
    return _packed_barcode_from_rank(R,endpoints)
end

function _chain_barcode(M::PModule{K}, chain, endpoints) where {K}
    m = length(chain)
    cc = _get_cover_cache(M.Q)
    nQ = nvertices(M.Q)
    memo = _use_array_memo(nQ) ? _new_array_memo(K, nQ) : Dict{Tuple{Int,Int}, AbstractMatrix{K}}()
    R = zeros(Int, m, m)
    @inbounds for i in 1:m
        for j in i:m
            R[i, j] = rank_map(M, chain[i], chain[j]; cache=cc, memo=memo)
        end
    end

    return _packed_barcode_from_rank(R, endpoints)
end

@inline function _slice_barcode_packed_with_workspace(
    M::PModule{K},
    chain::AbstractVector{Int},
    endpoints,
    cc,
    memo,
    Rwork::Matrix{Int},
) where {K}
    m = length(chain)
    m == 0 && return _empty_packed_float_barcode()
    @views R = Rwork[1:m, 1:m]
    @inbounds for i in 1:m
        for j in i:m
            R[i, j] = rank_map(M, chain[i], chain[j]; cache=cc, memo=memo)
        end
    end
    return _packed_barcode_from_rank(R, endpoints)
end

# Convenience wrapper: build the chain from a slice in the original domain first.
function slice_barcode(M::_QueryDiagram, pi, x0::AbstractVector, dir::AbstractVector,
                       opts::InvariantOptions=InvariantOptions(); kwargs...)
    chain, tvals = _sampled_chain(pi, x0, dir, opts, true; kwargs...)
    return slice_barcode(M, chain; values=tvals)
end


# ----- Bottleneck distance on 1D barcodes -------------------------------------

# Expand a sparse barcode dictionary to a multiset of diagram points.
@inline _barcode_points(bar::Vector{Tuple{Float64,Float64}})::Vector{Tuple{Float64,Float64}} = bar
@inline _barcode_points(bar::PackedFloatBarcode)::Vector{Tuple{Float64,Float64}} =
    _points_from_packed!(Tuple{Float64,Float64}[], bar)

@inline function _barcode_points!(out::Vector{Tuple{Float64,Float64}},
                                  bar::PackedFloatBarcode)
    return _points_from_packed!(out, bar)
end

# Packed exact intervals retain their coordinate type until costs are formed.
# In particular, distinct algebraic endpoints can round to the same Float64.
_metric_coordinate(::Type{T}, x) where T = isfinite(x) ? T(x) : Float64(x)
_metric_coordinate(::Type{Rational{BigInt}}, x::BigFloat) =
    isfinite(x) ? _binary_rational(x) : Float64(x)

function _barcode_points(bar::PackedBarcode{T}) where {T<:Real}
    if T === BigFloat
        finite = all(p -> isfinite(p.b) && isfinite(p.d), bar.pairs)
        return _expand_metric_points(bar, Rational{BigInt}, finite)
    end
    E = T <: Union{Integer,Rational} ? Rational{BigInt} : T
    out = Tuple{E,E}[]
    sizehint!(out, _packed_total_multiplicity(bar))
    @inbounds for i in eachindex(bar.pairs)
        pair = bar.pairs[i]
        for _ in 1:bar.mults[i]
            push!(out, (pair.b, pair.d))
        end
    end
    return out
end

function _expand_metric_points(entries, ::Type{E}, finite) where E
    T = finite ? E : Union{E,Float64}
    pts = Tuple{T,T}[]
    for ((b,d), count) in entries
        pt = (_metric_coordinate(E,b), _metric_coordinate(E,d))
        for _ in 1:Int(count)
            push!(pts,pt)
        end
    end
    return pts
end

function _barcode_points(bar)
    intervals = bar isa AbstractDict ? keys(bar) : bar
    if (bar isa AbstractDict || bar isa AbstractVector) &&
       !(bar isa AbstractDict{Tuple{Float64,Float64}}) &&
       any(interval -> any(x -> x isa Union{AlgebraicReal,Rational,Integer,BigFloat}, interval), intervals)
        E = any(interval -> any(x -> x isa AlgebraicReal, interval), intervals) ?
            AlgebraicReal : Rational{BigInt}
        all_finite = all(interval -> all(isfinite, interval), intervals)
        entries = bar isa AbstractDict ? pairs(bar) : ((interval, 1) for interval in bar)
        return _expand_metric_points(entries,E,all_finite)
    end
    if bar isa AbstractVector
        pts = Tuple{Float64,Float64}[]
        for I in bar
            b, d = I
            push!(pts, (float(b), float(d)))
        end
        return pts
    elseif bar isa AbstractDict
        pts = Tuple{Float64,Float64}[]
        for (I, mult) in bar
            b, d = I
            for _ in 1:Int(mult)
                push!(pts, (float(b), float(d)))
            end
        end
        return pts
    else
        error("barcode_points: expected a vector of intervals or a dictionary")
    end
end

function _barcode_points!(out::Vector{Tuple{Float64,Float64}},
                          bar::AbstractDict{Tuple{Float64,Float64}})
    empty!(out)
    sizehint!(out, sum(values(bar); init=0))
    for (point, mult) in bar, _ in 1:mult
        push!(out, point)
    end
    return out
end

#--------------------------------------------------------------------
# Wasserstein distance and kernels for 1-parameter barcodes.
#--------------------------------------------------------------------

# Keep exact endpoint differences until conversion; numerical assignment cannot
# distinguish a cost rounded to zero or infinity from the corresponding limit.
function _wasserstein_float_cost(x)
    y = Float64(x)
    isfinite(y) && (iszero(x) || y > 0) ||
        throw(ArgumentError("Wasserstein costs exceed Float64 range; rescale coordinates"))
    return y
end
function _wasserstein_power(x,p)
    # Both assignment algorithms store Float64 costs, even for a BigFloat p.
    y = Float64(x^p)
    isfinite(y) && (iszero(x) || y > 0) ||
        throw(ArgumentError("powered Wasserstein costs exceed Float64 range; rescale coordinates"))
    return y
end

# Julia promotes rational and floating operands to a floating type before
# subtraction. Convert the finite float to its exact binary fraction instead.
@inline _endpoint_difference(a, b) = a - b
@inline _endpoint_difference(a::Rational, b::AbstractFloat) =
    isfinite(b) ? a - _binary_rational(b) : -b
@inline _endpoint_difference(a::AbstractFloat, b::Rational) = -_endpoint_difference(b, a)

function _point_distance(a::Tuple{<:Real,<:Real}, b::Tuple{<:Real,<:Real}, q::Real)
    dx = _wasserstein_float_cost(abs(_endpoint_difference(a[1], b[1])))
    dy = _wasserstein_float_cost(abs(_endpoint_difference(a[2], b[2])))
    if q == Inf
        return max(dx, dy)
    elseif q == 2
        return hypot(dx, dy)
    elseif q == 1
        return dx + dy
    else
        error("_point_distance: supported q are 1, 2, Inf")
    end
end

function _diag_distance(a::Tuple{<:Real,<:Real}, q::Real)
    d = _wasserstein_float_cost(abs(_endpoint_difference(a[2], a[1])))
    if q == Inf
        value = d / 2
        iszero(d) || value > 0 || throw(ArgumentError("diagonal cost underflows Float64; rescale coordinates"))
        return value
    elseif q == 2
        value = d / sqrt(2)
        iszero(d) || value > 0 || throw(ArgumentError("diagonal cost underflows Float64; rescale coordinates"))
        return value
    elseif q == 1
        return d
    else
        error("_diag_distance: supported q are 1, 2, Inf")
    end
end

function _hungarian(cost::Matrix{Float64})
    n, m = size(cost)
    n == m || error("_hungarian: cost matrix must be square")
    return _hungarian((i,j) -> cost[i,j], n)
end

# The auction fallback supplies costs on demand to keep the workspace linear.
function _hungarian(cost, n::Int)
    m = n

    u = zeros(Float64, n + 1)
    v = zeros(Float64, m + 1)
    p = zeros(Int, m + 1)
    way = zeros(Int, m + 1)

    for i in 1:n
        p[1] = i
        j0 = 1
        minv = fill(Inf, m + 1)
        used = fill(false, m + 1)
        way .= 0

        while true
            used[j0] = true
            i0 = p[j0]
            delta = Inf
            j1 = 1

            for j in 2:m+1
                if !used[j]
                    cur = cost(i0, j - 1) - u[i0 + 1] - v[j]
                    if cur < minv[j]
                        minv[j] = cur
                        way[j] = j0
                    end
                    if minv[j] < delta
                        delta = minv[j]
                        j1 = j
                    end
                end
            end

            for j in 1:m+1
                if used[j]
                    u[p[j] + 1] += delta
                    v[j] -= delta
                else
                    minv[j] -= delta
                end
            end

            j0 = j1
            if p[j0] == 0
                break
            end
        end

        while true
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 1
                break
            end
        end
    end

    assignment = zeros(Int, n)
    for j in 2:m+1
        i = p[j]
        if i != 0
            assignment[i] = j - 1
        end
    end

    total = 0.0
    for i in 1:n
        total += cost(i, assignment[i])
    end
    return assignment, total
end

"""
    wasserstein_distance(bar1, bar2; p=2, q=Inf)

Compute the p-Wasserstein distance between two 1-parameter barcodes (persistence diagrams).

Barcodes use the same representation as `slice_barcode`, namely a dictionary
`Dict{Tuple{T,T},Int}` mapping (birth, death) to multiplicity.

Parameters:
- `p >= 1` is the Wasserstein exponent.
- `q` selects the ground metric on points in the plane: `q=Inf` (default) is L_infty,
  `q=2` is Euclidean, and `q=1` is L1.

Diagonal matching is included in the standard way. The return value is a Float64.
"""
@inline function _wasserstein_cost(i::Int, j::Int,
                                   P::AbstractVector{<:Tuple},
                                   Q::AbstractVector{<:Tuple},
                                   m::Int, n::Int,
                                   diagP::Vector{Float64},
                                   diagQ::Vector{Float64},
                                   q::Real, p::Real)
    if i <= m
        if j <= n
            return _point_distance(P[i], Q[j], q)^p
        else
            return diagP[i]^p
        end
    else
        if j <= n
            return diagQ[j]^p
        else
            return 0.0
        end
    end
end

function _auction_assignment(P::AbstractVector{<:Tuple},
                             Q::AbstractVector{<:Tuple};
                             p::Real=2, q::Real=Inf,
                             eps_factor::Real=5.0,
                             eps_min::Real=1e-12,
                             max_iters::Int=0)
    m = length(P)
    n = length(Q)
    N = m + n
    N == 0 && return Int[], 0.0

    diagP = Vector{Float64}(undef, m)
    for i in 1:m
        diagP[i] = _diag_distance(P[i], q)
    end
    diagQ = Vector{Float64}(undef, n)
    for j in 1:n
        diagQ[j] = _diag_distance(Q[j], q)
    end

    cost(i,j) = Float64(_wasserstein_cost(i,j,P,Q,m,n,diagP,diagQ,q,p))

    # Rough max cost for epsilon scaling.
    max_cost = 0.0
    for i in 1:m
        max_cost = max(max_cost, diagP[i]^p)
        for j in 1:n
            max_cost = max(max_cost, _point_distance(P[i], Q[j], q)^p)
        end
    end
    for j in 1:n
        max_cost = max(max_cost, diagQ[j]^p)
    end
    max_cost = Float64(max_cost)
    max_cost == 0.0 && return zeros(Int, N), 0.0

    # Scale powered costs to avoid overflow in prices; eps_min is relative to
    # the largest cost. Every phase must reconsider ALL bidders, retaining only
    # prices. Keeping the previous complete assignment skips epsilon refinement.
    epsilon = 0.25
    eps_min = max(Float64(eps_min),eps(Float64))
    prices = zeros(Float64,N)
    owner = zeros(Int,N)
    assign = zeros(Int,N)
    max_iters == 0 && (max_iters = max(100,50*N*N))
    while true
        fill!(owner,0)
        fill!(assign,0)
        prices .-= minimum(prices)
        unassigned = collect(1:N)

        iters = 0
        while !isempty(unassigned)
            iters += 1
            iters > max_iters && return _hungarian(cost,N)

            i = pop!(unassigned)
            best = 0
            min1 = Inf
            min2 = Inf

            @inbounds for j in 1:N
                c = cost(i,j)/max_cost + prices[j]
                if c < min1
                    min2 = min1
                    min1 = c
                    best = j
                elseif c < min2
                    min2 = c
                end
            end

            min2 == Inf && (min2 = min1 + epsilon)
            bid = (min2 - min1) + epsilon
            prices[best] += bid

            prev = owner[best]
            owner[best] = i
            assign[i] = best
            if prev != 0
                assign[prev] = 0
                push!(unassigned, prev)
            end
        end

        epsilon <= eps_min && break
        epsilon = max(eps_min,epsilon/eps_factor)
    end

    total = sum(i -> cost(i,assign[i]), 1:N)
    iszero(total) && return assign, total
    isfinite(total) || return _hungarian(cost,N)

    # For any prices, sum_i min_j (cost(i,j) + price[j]) - sum(prices)
    # is a lower bound. Bound the gap row by row to avoid subtracting
    # large nearly equal totals. Round the differences and sum upwards.
    gap = 0.0
    for i in 1:N
        k = assign[i]
        paid = cost(i,k)
        loss = 0.0
        for j in 1:N
            j == k && continue
            delta = nextfloat(prices[k] - prices[j])
            excess = fma(max_cost, delta, nextfloat(paid - cost(i,j)))
            loss = max(loss, nextfloat(excess))
        end
        gap = nextfloat(gap + loss)
        gap <= eps_min * (total - gap) || return _hungarian(cost,N)
    end
    return assign, total
end

"""
    wasserstein_distance(bar1, bar2; p=2, q=Inf, backend=:auto)

Compute the p-Wasserstein distance between two 1-parameter barcodes (persistence diagrams).

`backend` options:
- `:auto`     (default): Hungarian for small diagrams, auction for larger ones
- `:hungarian`: always use Hungarian assignment
- `:auction`  : use an auction with decreasing bid increments. If the price
  bound cannot certify relative error at most 1e-12 in the sum of powered
  costs, finish with Hungarian assignment using the same cost function.

Dictionary multiplicities must be nonnegative integers. Essential intervals
must have finite births and death `Inf`. Equal essential
counts are matched by sorted births; unequal counts give `Inf`. `p=Inf`
selects bottleneck and requires `q=Inf`. Finite powered costs that overflow or
underflow Float64 are rejected rather than mistaken for infinite/zero costs.
"""
function _wasserstein_distance_points(
    P::AbstractVector{<:Tuple},
    Q::AbstractVector{<:Tuple};
    p::Real=2, q::Real=Inf, backend::Symbol=:auto,
)
    p >= 1 && !isnan(p) || throw(ArgumentError("wasserstein_distance: expected p >= 1"))
    q in (1,2,Inf) || throw(ArgumentError("wasserstein_distance: q must be 1, 2, or Inf"))
    backend in (:auto,:hungarian,:auction) || throw(ArgumentError("invalid Wasserstein backend"))
    for (b,d) in Iterators.flatten((P,Q))
        isfinite(b) && !isnan(d) && b <= d || throw(ArgumentError("Wasserstein intervals need finite births and ordered, non-NaN deaths"))
    end
    if isinf(p)
        q == Inf || throw(ArgumentError("p=Inf requires q=Inf"))
        return bottleneck_distance(P,Q)
    end
    ep = sort!([x[1] for x in P if !isfinite(x[2])])
    eq = sort!([x[1] for x in Q if !isfinite(x[2])])
    if !isempty(ep) || !isempty(eq)
        length(ep) == length(eq) || return Inf
        # Monotone matching minimizes convex p-costs between essential births.
        ecost = sum(zip(ep,eq); init=0.0) do (a,b)
            cost = _wasserstein_float_cost(abs(_endpoint_difference(a,b)))
            _wasserstein_power(cost,p)
        end
        finite = _wasserstein_distance_points(filter(x->isfinite(x[2]),P),filter(x->isfinite(x[2]),Q);p,q,backend)
        total = _wasserstein_power(finite,p)+ecost
        isfinite(total) || throw(ArgumentError("Wasserstein sum exceeds Float64 range; rescale coordinates"))
        return total^(1/p)
    end
    # Validate powered costs for both solvers, including the auction route.
    for x in P, y in Q; _wasserstein_power(_point_distance(x,y,q),p); end
    for x in Iterators.flatten((P,Q)); _wasserstein_power(_diag_distance(x,q),p); end

    m = length(P)
    n = length(Q)
    N = m + n

    N == 0 && return 0.0

    use_hungarian = backend == :hungarian ||
                    (backend == :auto && N <= 30)
    if use_hungarian
        C = zeros(Float64, N, N)

        for i in 1:m
            for j in 1:n
                C[i, j] = _point_distance(P[i], Q[j], q)^p
            end
            for j in (n+1):N
                C[i, j] = _diag_distance(P[i], q)^p
            end
        end

        for i in (m+1):N
            for j in 1:n
                C[i, j] = _diag_distance(Q[j], q)^p
            end
        end

        _, cost = _hungarian(C)
        isfinite(cost) || throw(ArgumentError("Wasserstein sum exceeds Float64 range; rescale coordinates"))
        return cost^(1 / p)
    elseif backend == :auction || backend == :auto
        _, cost = _auction_assignment(P, Q; p=p, q=q)
        isfinite(cost) || throw(ArgumentError("Wasserstein sum exceeds Float64 range; rescale coordinates"))
        return cost^(1 / p)
    else
        error("wasserstein_distance: unknown backend=$(backend)")
    end
end

function wasserstein_distance(bar1, bar2; p::Real=2, q::Real=Inf, backend::Symbol=:auto)
    P = _checked_barcode_points(bar1)
    Q = _checked_barcode_points(bar2)
    return _wasserstein_distance_points(P, Q; p=p, q=q, backend=backend)
end

function wasserstein_distance(
    P::Vector{Tuple{Float64,Float64}},
    Q::Vector{Tuple{Float64,Float64}};
    p::Real=2, q::Real=Inf, backend::Symbol=:auto,
)
    return _wasserstein_distance_points(P, Q; p=p, q=q, backend=backend)
end

"""
    wasserstein_kernel(bar1, bar2; p=2, q=Inf, sigma=1.0, kind=:gaussian)

Kernels derived from the Wasserstein distance:

- `kind=:gaussian`  -> exp(-d^2/(2*sigma^2))
- `kind=:laplacian` -> exp(-d/sigma)
"""
function wasserstein_kernel(bar1, bar2; p::Real=2, q::Real=Inf, sigma::Real=1.0, kind::Symbol=:gaussian)
    sigma > 0 || error("wasserstein_kernel: sigma must be > 0")
    d = wasserstein_distance(bar1, bar2; p=p, q=q)
    if kind == :gaussian
        return exp(-(d * d) / (2 * float(sigma)^2))
    elseif kind == :laplacian
        return exp(-d / float(sigma))
    else
        error("wasserstein_kernel: unknown kind $(kind)")
    end
end

"""
    sliced_wasserstein_kernel(M, N, pi, opts::InvariantOptions; ...)

Compute a slice-averaged Wasserstein *kernel* between modules by:
1) building 1D barcodes on a family of slices, then
2) combining per-slice Wasserstein kernels (Gaussian by default).

This is an opts-primary API:
- `opts.box` is forwarded to slicing via the slice keywords (clipping the sampled line).
- `opts.strict` is forwarded to `locate` during slicing (defaults to `true`).

Notes:
- This wrapper uses `slice_kernel(...; kind=:wasserstein_gaussian, ...)`.
- `p` and `q` are forwarded to the underlying Wasserstein kernel on barcodes.
"""
function sliced_wasserstein_kernel(M::PModule{K}, N::PModule{K}, pi::PLikeEncodingMap, opts::InvariantOptions;
    directions = :auto,
    offsets = :auto,
    n_dirs::Integer = 100,
    n_offsets::Integer = 50,
    max_den::Integer = 8,
    include_axes::Bool = false,
    normalize_dirs::Symbol = :L1,

    # Weighting of directions/offsets in the final average.
    weight::Union{Symbol,Function,Real} = :lesnick_l1,
    offset_weights = nothing,
    normalize_weights::Bool = false,

    # Wasserstein kernel parameters.
    p::Real = 2,
    q = 1,
    sigma::Real = 1.0,
    lengthscale = nothing,

    # Optional second clipping box (intersected with opts.box).
    box2 = nothing,

    # Any extra slice-chain kwargs (tmin/tmax/nsteps, drop_unknown, dedup, etc.).
    slice_kwargs...) where {K}

    strict0 = opts.strict === nothing ? true : opts.strict

    # `slice_kernel` accepts `box`/`box2` via `slice_kwargs...` and forwards them to slicing.
    # We also pass `strict` explicitly (it is a real keyword on slice_kernel).
    return slice_kernel(M, N, pi;
        kind = :wasserstein_gaussian,
        directions = directions,
        offsets = offsets,
        n_dirs = n_dirs,
        n_offsets = n_offsets,
        max_den = max_den,
        include_axes = include_axes,
        normalize_dirs = normalize_dirs,

        # p/q are used by the Wasserstein kernels inside `_barcode_kernel`.
        p = p,
        q = q,

        sigma = sigma,
        lengthscale = lengthscale,

        direction_weight = weight,
        offset_weights = offset_weights,
        normalize_weights = normalize_weights,

        strict = strict0,

        # Forward clipping.
        box = opts.box,
        box2 = box2,

        slice_kwargs...)
end


# ---------------------------------------------------------------------------
# Internal helper: unify all slice-based distances in one implementation.
#
# There are two distinct ways "weights" are used in the literature/code:
#
#   (A) weight_mode = :integrate
#       W is treated as an integration weight matrix. Then:
#         agg = mean   -> sum(W .* d)   (a weighted mean if normalize_weights=true)
#         agg = :pmean -> (sum(W .* d.^p))^(1/p)   (Lp-type aggregate, if weights are normalized)
#
#   (B) weight_mode = :scale
#       W is treated as a multiplicative scaling matrix (matching-distance style).
#       In this mode the natural reduction is agg = maximum, giving max(W .* d).
#
# This helper is intentionally internal (leading underscore) to keep the public API
# small while avoiding code duplication across sliced and matching-style distances.
# ---------------------------------------------------------------------------
function _slice_based_barcode_distance(
    bcs1::AbstractMatrix,
    bcs2::AbstractMatrix;
    weights1 = uniform2d,
    weights2 = uniform2d,
    weight = (d, o) -> weights1(d) * weights2(o),
    dirs::AbstractVector{Tuple{Float64, Float64}},
    offs::AbstractVector{Tuple{Float64, Float64}},
    dist = :bottleneck,
    agg = :mean,
    agg_p = 1.0,
    agg_norm::Real = 1.0,
    threads::Bool = (Threads.nthreads() > 1),
)
    # Build separable weights and outer product.
    wdir = [direction_weight(d, weights1) for d in dirs]
    woff = [offset_weight(o, weights2) for o in offs]
    W = _slice_weight_matrix(wdir,woff,false)

    dist_fn = dist == :bottleneck ? bottleneck_distance :
              dist == :wasserstein ? wasserstein_distance :
              throw(ArgumentError("Unknown dist=$dist"))

    agg_mode = agg
    if !(agg_mode in (:mean, :pmean, :max)) && !(agg_mode isa Function)
        throw(ArgumentError("Unknown agg=$agg"))
    end

    nslices = length(bcs1)

    if threads && Threads.nthreads() > 1
        nT = Threads.nthreads()

        if agg_mode == :max
            best_by_slot = fill(0.0, nT)
            Threads.@threads for slot in 1:nT
                local best, w, d
                best = 0.0
                for idx in slot:nT:nslices
                    w = W[idx]
                    if w > 0
                        d = w * dist_fn(bcs1[idx], bcs2[idx])
                        if d > best
                            best = d
                        end
                    end
                end
                best_by_slot[slot] = best
            end
            return maximum(best_by_slot)
        end

        if agg_mode == :mean
            acc_by_slot = fill(0.0, nT)
            sumw_by_slot = fill(0.0, nT)
            Threads.@threads for slot in 1:nT
                local acc, sumw, w
                acc = 0.0
                sumw = 0.0
                for idx in slot:nT:nslices
                    w = W[idx]
                    if w > 0
                        acc += w * dist_fn(bcs1[idx], bcs2[idx])
                        sumw += w
                    end
                end
                acc_by_slot[slot] = acc
                sumw_by_slot[slot] = sumw
            end
            acc = sum(acc_by_slot)
            sumw = sum(sumw_by_slot)
            return (sumw == 0.0) ? 0.0 : acc / sumw / float(agg_norm)
        end

        if agg_mode == :pmean
            p = float(agg_p)
            acc_by_slot = fill(0.0, nT)
            sumw_by_slot = fill(0.0, nT)
            Threads.@threads for slot in 1:nT
                local acc, sumw, w, d
                acc = 0.0
                sumw = 0.0
                for idx in slot:nT:nslices
                    w = W[idx]
                    if w > 0
                        d = dist_fn(bcs1[idx], bcs2[idx])
                        acc += w * d^p
                        sumw += w
                    end
                end
                acc_by_slot[slot] = acc
                sumw_by_slot[slot] = sumw
            end
            acc = sum(acc_by_slot)
            sumw = sum(sumw_by_slot)
            if sumw == 0.0
                return 0.0
            end
            return (acc / sumw)^(1 / p) / float(agg_norm)
        end

        # Custom aggregator: compute all scaled distances in parallel, then call `agg`.
        vals = Vector{Float64}(undef, nslices)
        Threads.@threads for idx in 1:nslices
            vals[idx] = W[idx] * dist_fn(bcs1[idx], bcs2[idx])
        end
        return agg_mode(vals)
    end

    # Serial implementation (existing behavior).
    if agg_mode == :max
        best = 0.0
        for i in eachindex(bcs1)
            w = W[i]
            if w > 0
                best = max(best, w * dist_fn(bcs1[i], bcs2[i]))
            end
        end
        return best
    end

    if agg_mode == :mean
        acc = 0.0
        sumw = 0.0
        for i in eachindex(bcs1)
            w = W[i]
            if w > 0
                acc += w * dist_fn(bcs1[i], bcs2[i])
                sumw += w
            end
        end
        return (sumw == 0.0) ? 0.0 : acc / sumw / float(agg_norm)
    end

    if agg_mode == :pmean
        p = float(agg_p)
        acc = 0.0
        sumw = 0.0
        for i in eachindex(bcs1)
            w = W[i]
            if w > 0
                d = dist_fn(bcs1[i], bcs2[i])
                acc += w * d^p
                sumw += w
            end
        end
        return (sumw == 0.0) ? 0.0 : (acc / sumw)^(1 / p) / float(agg_norm)
    end

    vals = Float64[]
    for i in eachindex(bcs1)
        w = W[i]
        if w > 0
            push!(vals, w * dist_fn(bcs1[i], bcs2[i]))
        end
    end
    return agg_mode(vals)
end



# Internal helper: slice-based distance between two modules via an encoding map.
# This version builds slice barcodes (and weights) using `slice_barcodes`, then
# combines per-slice distances using either an integration-style aggregate
# (weight_mode = :integrate) or a matching-style scale-and-max (weight_mode = :scale).
function _slice_based_barcode_distance(
    M::PModule{K},
    N::PModule{K},
    pi::PLikeEncodingMap;
    dist_fn::Function = bottleneck_distance,
    dist_kwargs = NamedTuple(),
    weight_mode::Symbol = :integrate,
    dirs = :auto,
    offs = :auto,
    ndirs::Int = 16,
    noff::Int = 9,
    max_den::Integer = 8,
    include_axes::Bool = false,
    normalize_dirs::Symbol = :L1,
    weight::Union{Symbol,Function,Real} = :none,
    offset_weights = nothing,
    normalize_weights::Bool = (weight_mode == :integrate),
    agg = :mean,
    agg_p::Real = 2.0,
    agg_norm::Real = 1.0,
    threads::Bool = (Threads.nthreads() > 1),
    cache = nothing,
    slice_kwargs...
)::Float64 where {K}
    task = SliceDistanceTask(;
        dist_fn = dist_fn,
        dist_kwargs = dist_kwargs,
        weight_mode = weight_mode,
        agg = agg,
        agg_p = float(agg_p),
        agg_norm = float(agg_norm),
        threads = threads,
    )
    box0 = get(slice_kwargs, :box, nothing)
    strict0 = get(slice_kwargs, :strict, nothing)
    slice_kwargs0 = _slice_parameters(Base.structdiff(NamedTuple(slice_kwargs), (;box=nothing, strict=nothing)))
    opts_compile = InvariantOptions(box = box0, strict = strict0, threads = threads)
    if cache === nothing && _slice_arithmetic(pi, dirs, offs, box0, slice_kwargs0) === nothing
        prep = _prepare_geometric_slice_query(
            pi,
            opts_compile;
            directions = dirs,
            offsets = offs,
            n_dirs = ndirs,
            n_offsets = noff,
            max_den = max_den,
            include_axes = include_axes,
            normalize_dirs = normalize_dirs,
            direction_weight = weight,
            offset_weights = offset_weights,
            normalize_weights = normalize_weights,
            slice_kwargs0...,
        )
        isempty(prep.dirs_in) && return 0.0
        return _slice_pair_distance_geometric(
            M,
            N,
            prep.dirs_in,
            prep.offs,
            prep.weights,
            pi,
            prep.opts_chain,
            prep.filtered,
            task;
            drop_unknown = get(slice_kwargs, :drop_unknown, true),
        )
    end
    plan = compile_slices(
        pi,
        opts_compile;
        directions = dirs,
        offsets = offs,
        n_dirs = ndirs,
        n_offsets = noff,
        max_den = max_den,
        include_axes = include_axes,
        normalize_dirs = normalize_dirs,
        direction_weight = weight,
        offset_weights = offset_weights,
        normalize_weights = normalize_weights,
        threads = threads,
        cache = cache,
        slice_kwargs0...
    )
    return run_invariants(plan, module_cache(M, N), task)
end

"""
        sliced_wasserstein_distance(M, N, pi, opts::InvariantOptions; ...)

A slice-based distance computed from 1D barcodes of line restrictions.

Approximate a sliced Wasserstein distance by:
- sampling directions/offsets,
- computing 1D Wasserstein distances on each slice barcode pair,
- combining via `agg` (mean/max/agg_p) and weighting.

Opts usage:
- `opts.strict` controls `locate` strictness (defaults to `true`).
- `opts.box` controls clipping of each slice chain.
- `opts.threads` controls parallel barcode computation (defaults to Threads.nthreads()>1).

Per-slice metric:
- Uses `wasserstein_distance` on the barcode for each slice.

Aggregation (key point for "Lp generalizations"):
- `agg = mean` or `agg = :mean` returns `sum(W .* d)` where `W` is the weight matrix from
  `slice_barcodes`. If `normalize_weights=true` (default), `sum(W) == 1`, so this is a
  genuine weighted mean.
- `agg = :pmean` returns `(sum(W .* d.^agg_p))^(1/agg_p)` (with `agg_p=Inf` giving a max).
  This is the clean "Lp-family" slice aggregate, matching the intention in your screenshot.
- `agg = maximum` or `agg = :maximum` returns `maximum(d)` across slices (unweighted).
- Any other callable `agg` is applied to the unweighted vector of per-slice distances.

Keywords `dirs`, `offsets`, `n_dirs`, `n_offsets`, `max_den`, `include_axes`,
`normalize_dirs`, `offset_weights`, `normalize_weights`, `offset_margin`, `weight`,
and `strict/box/box2` mirror the slicing machinery.

Wasserstein parameters:
- `p` is the Wasserstein exponent (p >= 1).
- `q` selects the ground metric on points (q=Inf is L_infty; q=2 Euclidean; q=1 L1).
"""
function sliced_wasserstein_distance(M::PModule{K}, N::PModule{K}, pi::PLikeEncodingMap, opts::InvariantOptions;
    directions = :auto,
    offsets = :auto,
    n_dirs::Integer = 16,
    n_offsets::Integer = 16,
    max_den::Integer = 8,
    include_axes::Bool = false,
    normalize_dirs::Symbol = :L1,
    offset_margin::Real = 0.05,

    # Wasserstein distance params.
    p = 2,
    q = 1,

    # Aggregation over slices.
    agg::Symbol = :mean,
    agg_p::Real = 2.0,
    agg_norm::Real = 1.0,

    # Weighting.
    weight::Union{Symbol,Function,Real} = :lesnick_l1,
    offset_weights = :cosine,
    normalize_weights::Bool = true,

    # Optional second clipping box.
    box2 = nothing,
    cache = nothing,

    slice_kwargs...)::Float64 where {K}

    strict0 = opts.strict === nothing ? true : opts.strict
    threads0 = opts.threads === nothing ? (Threads.nthreads() > 1) : opts.threads

    return _slice_based_barcode_distance(M, N, pi;
        dirs = directions,
        offs = offsets,
        ndirs = n_dirs,
        noff = n_offsets,
        max_den = max_den,
        include_axes = include_axes,
        normalize_dirs = normalize_dirs,
        offset_margin = offset_margin,

        # Slice distance definition.
        dist_fn = wasserstein_distance,
        dist_kwargs = (p=p, q=q),

        # Combining / weighting.
        agg = agg,
        agg_p = agg_p,
        agg_norm = agg_norm,
        weight_mode = :integrate,
        weight = weight,
        offset_weights = offset_weights,
        normalize_weights = normalize_weights,

        threads = threads0,
        cache = cache,

        # Windowing / strictness now come from opts.
        strict = strict0,
        box = opts.box,
        box2 = box2,

        slice_kwargs...)
end


"""
    sliced_bottleneck_distance(M, N, pi, opts::InvariantOptions; ...)

Exactly like `sliced_wasserstein_distance`, but the per-slice metric is
`bottleneck_distance` instead of `wasserstein_distance`.

This is the "sliced bottleneck" member of the same slice-based family.

Aggregation:
- `agg = mean` or `agg = :mean` returns `sum(W .* d)` (weighted mean if weights are normalized).
- `agg = :pmean` returns `(sum(W .* d.^agg_p))^(1/agg_p)` with `agg_p=Inf` giving a max.
- `agg = maximum` or `agg = :maximum` returns `maximum(d)` across slices (unweighted).
- Any other callable `agg` is applied to the unweighted vector of per-slice distances.

Approximate a sliced bottleneck distance by:
- sampling directions/offsets,
- computing 1D bottleneck distances on each slice barcode pair,
- combining via `agg` and weighting.

Opts usage:
- `opts.strict` controls `locate` strictness (defaults to `true`).
- `opts.box` controls clipping of each slice chain.
- `opts.threads` controls parallel barcode computation.
"""
function sliced_bottleneck_distance(M::PModule{K}, N::PModule{K}, pi::PLikeEncodingMap, opts::InvariantOptions;
    directions = :auto,
    offsets = :auto,
    n_dirs::Integer = 16,
    n_offsets::Integer = 16,
    max_den::Integer = 8,
    include_axes::Bool = false,
    normalize_dirs::Symbol = :L1,
    offset_margin::Real = 0.05,

    agg::Symbol = :mean,
    agg_p::Real = 2.0,
    agg_norm::Real = 1.0,

    weight::Union{Symbol,Function,Real} = :lesnick_l1,
    offset_weights = :cosine,
    normalize_weights::Bool = true,

    box2 = nothing,
    cache = nothing,

    slice_kwargs...)::Float64 where {K}

    strict0 = opts.strict === nothing ? true : opts.strict
    threads0 = opts.threads === nothing ? (Threads.nthreads() > 1) : opts.threads

    return _slice_based_barcode_distance(M, N, pi;
        dirs = directions,
        offs = offsets,
        ndirs = n_dirs,
        noff = n_offsets,
        max_den = max_den,
        include_axes = include_axes,
        normalize_dirs = normalize_dirs,
        offset_margin = offset_margin,

        dist_fn = bottleneck_distance,
        dist_kwargs = NamedTuple(),

        agg = agg,
        agg_p = agg_p,
        agg_norm = agg_norm,
        weight_mode = :integrate,
        weight = weight,
        offset_weights = offset_weights,
        normalize_weights = normalize_weights,

        threads = threads0,
        cache = cache,

        strict = strict0,
        box = opts.box,
        box2 = box2,

        slice_kwargs...)
end



# A finite interval on the diagonal contributes zero. Nonempty intervals with
# an infinite endpoint have infinite deletion cost. Splitting opposite signs
# before subtraction avoids overflowing a representable floating-point radius.
@inline function _diag_cost(p::Tuple{<:Real,<:Real})
    b, d = p
    (!isfinite(b) || !isfinite(d)) && return Inf
    width = d - b
    return !isfinite(width) && isfinite(b) && isfinite(d) ? d / 2 - b / 2 : width / 2
end

# Equal infinite endpoints have zero coordinate distance. In particular,
# two essential bars match at the difference of their finite birth times.
@inline function _linf_dist(p::Tuple{<:Real,<:Real}, q::Tuple{<:Real,<:Real})
    z = zero(p[1])
    dx = p[1] == q[1] ? z : (!isfinite(p[1]) || !isfinite(q[1])) ? Inf : abs(p[1] - q[1])
    dy = p[2] == q[2] ? z : (!isfinite(p[2]) || !isfinite(q[2])) ? Inf : abs(p[2] - q[2])
    # max(QQ, Inf) promotes to BigFloat; retain the exact/sentinel union.
    return dx >= dy ? dx : dy
end

@inline _bottleneck_cost_endpoint(::Type{T}, x::Real) where {T<:Real} = T(x)
@inline _bottleneck_cost_endpoint(::Type{Union{AlgebraicReal,Float64}}, x::Real) =
    isfinite(x) ? AlgebraicReal(x) : Float64(x)
@inline _bottleneck_cost_endpoint(::Type{Union{Rational{BigInt},Float64}}, x::Real) =
    isfinite(x) ? Rational{BigInt}(x) : Float64(x)

@inline function _check_metric_interval(interval)
    ((interval isa Tuple || interval isa AbstractVector) && length(interval) == 2) ||
        throw(ArgumentError("barcode: each interval must contain exactly two real endpoints"))
    b, d = interval
    (b isa Real && d isa Real) ||
        throw(ArgumentError("barcode: interval endpoints must be real"))
    (!isnan(b) && !isnan(d) && b <= d) ||
        throw(ArgumentError("barcode: interval endpoints must satisfy birth <= death and cannot be NaN"))
    (b == d && !isfinite(b)) &&
        throw(ArgumentError("barcode: a zero-length interval must have finite endpoints"))
    return nothing
end

@inline function _barcode_multiplicity(m)
    m isa Integer && 0 <= m <= typemax(Int) ||
        throw(ArgumentError("barcode multiplicities must be nonnegative integers representable as Int"))
    return Int(m)
end

# Validate before expanding multiplicities: invalid zero-multiplicity entries
# must not disappear, and negative/nonintegral multiplicities are never ignored.
function _check_barcode(bar)
    if bar isa AbstractVector
        for interval in bar
            _check_metric_interval(interval)
        end
    elseif bar isa AbstractDict
        for (interval, multiplicity) in bar
            _check_metric_interval(interval)
            _barcode_multiplicity(multiplicity)
        end
    elseif bar isa PackedBarcode
        length(bar.pairs) == length(bar.mults) ||
            throw(ArgumentError("barcode: packed intervals and multiplicities must have equal lengths"))
        for i in eachindex(bar.pairs)
            p = bar.pairs[i]
            _check_metric_interval((p.b, p.d))
            _barcode_multiplicity(bar.mults[i])
        end
    else
        throw(ArgumentError("barcode: expected a vector of intervals or a barcode dictionary"))
    end
    return nothing
end

function _checked_barcode_points(bar, scratch=nothing)
    # The metric engines check already expanded Float64 points directly.
    bar isa Vector{Tuple{Float64,Float64}} && return bar
    _check_barcode(bar)
    # Keep exact endpoints until the cost or tent height has been computed.
    if scratch !== nothing && bar isa Union{PackedFloatBarcode,AbstractDict{Tuple{Float64,Float64}}}
        return _barcode_points!(scratch, bar)
    end
    return _barcode_points(bar)
end

# Hopcroft-Karp maximum matching. The integer workspaces are reused across
# thresholds; pairU and pairV contain the witness when the search finishes.
function _hopcroft_karp!(pairU::Vector{Int}, pairV::Vector{Int},
                         dist::Vector{Int}, queue::Vector{Int},
                         adj::Vector{Vector{Int}})::Int
    fill!(pairU, 0)
    fill!(pairV, 0)
    n_left = length(pairU)
    infdist = typemax(Int)

    function bfs()::Bool
        nq = 0
        for u in 1:n_left
            if pairU[u] == 0
                dist[u] = 0
                nq += 1
                queue[nq] = u
            else
                dist[u] = infdist
            end
        end
        found = false
        qi = 1
        while qi <= nq
            u = queue[qi]
            qi += 1
            for v in adj[u]
                u2 = pairV[v]
                if u2 == 0
                    found = true
                elseif dist[u2] == infdist
                    dist[u2] = dist[u] + 1
                    nq += 1
                    queue[nq] = u2
                end
            end
        end
        return found
    end

    function dfs(u::Int)::Bool
        for v in adj[u]
            u2 = pairV[v]
            if u2 == 0 || (dist[u2] == dist[u] + 1 && dfs(u2))
                pairU[u] = v
                pairV[v] = u
                return true
            end
        end
        dist[u] = infdist
        return false
    end

    matching = 0
    while bfs()
        for u in 1:n_left
            if pairU[u] == 0 && dfs(u)
                matching += 1
            end
        end
    end
    return matching
end

function _bottleneck_threshold_matching!(adj, pairU, pairV, dist, queue,
                                         costs, da, db, threshold)
    m, n = length(da), length(db)
    for row in adj
        empty!(row)
    end
    for i in 1:m
        row = adj[i]
        for j in 1:n
            costs[i, j] <= threshold && push!(row, j)
        end
        # Each real point needs only its own diagonal copy. The full
        # diagonal-to-diagonal block supplies arbitrary deletion capacity.
        da[i] <= threshold && push!(row, n + i)
    end
    for j in 1:n
        row = adj[m + j]
        db[j] <= threshold && push!(row, j)
        append!(row, n+1:n+m)
    end
    return _hopcroft_karp!(pairU, pairV, dist, queue, adj) == m + n
end

# One threshold search owns both scalar distances and matching witnesses.
# Keeping the cost type generic is essential for exact finite-window matching.
function _bottleneck_points(A::AbstractVector{Tuple{T,T}},
                            B::AbstractVector{Tuple{S,S}},
                            ::Val{witness}; backend::Symbol=:auto) where {T<:Real,S<:Real,witness}
    backend in (:auto, :hk) ||
        throw(ArgumentError("bottleneck: unknown backend=$backend; expected :auto or :hk"))
    Base.require_one_based_indexing(A, B)
    for p in A
        _check_metric_interval(p)
    end
    for p in B
        _check_metric_interval(p)
    end
    algebraic = T <: AlgebraicReal || S <: AlgebraicReal ||
                T === Union{AlgebraicReal,Float64} || S === Union{AlgebraicReal,Float64}
    rational = T <: Rational || S <: Rational ||
               T === Union{Rational{BigInt},Float64} || S === Union{Rational{BigInt},Float64}
    E = algebraic ? AlgebraicReal : Rational{BigInt}
    C = if algebraic || rational
        all(p -> all(isfinite, p), A) && all(p -> all(isfinite, p), B) ?
            E : Union{E,Float64}
    else
        promote_type(typeof(zero(T) / 2), typeof(zero(S) / 2))
    end
    z = algebraic || rational ? zero(E) : zero(C)
    m, n = length(A), length(B)
    da = C[_diag_cost((_bottleneck_cost_endpoint(C, p[1]), _bottleneck_cost_endpoint(C, p[2]))) for p in A]
    db = C[_diag_cost((_bottleneck_cost_endpoint(C, p[1]), _bottleneck_cost_endpoint(C, p[2]))) for p in B]
    if m == 0 || n == 0
        distance = max(maximum(da; init=z), maximum(db; init=z))
        return witness ? (distance=distance, a_to_b=zeros(Int, m), b_to_a=zeros(Int, n)) : distance
    end

    costs = Matrix{C}(undef, m, n)
    thresholds = C[z]
    sizehint!(thresholds, 1 + m + n + m*n)
    append!(thresholds, da)
    append!(thresholds, db)
    for j in 1:n, i in 1:m
        p, q = A[i], B[j]
        cost = _linf_dist((_bottleneck_cost_endpoint(C, p[1]), _bottleneck_cost_endpoint(C, p[2])),
                          (_bottleneck_cost_endpoint(C, q[1]), _bottleneck_cost_endpoint(C, q[2])))
        costs[i, j] = cost
        push!(thresholds, cost)
    end
    sort!(thresholds)
    unique!(thresholds)

    adj = [Int[] for _ in 1:m+n]
    pairU, pairV = zeros(Int, m+n), zeros(Int, m+n)
    dist, queue = zeros(Int, m+n), zeros(Int, m+n)
    lo = 1
    # Deleting every bar is always a feasible upper bound (possibly infinite).
    hi = searchsortedfirst(thresholds, max(maximum(da), maximum(db)))
    while lo < hi
        mid = (lo + hi) >>> 1
        if _bottleneck_threshold_matching!(adj, pairU, pairV, dist, queue,
                                           costs, da, db, thresholds[mid])
            hi = mid
        else
            lo = mid + 1
        end
    end
    distance = thresholds[lo]
    if witness
        _bottleneck_threshold_matching!(adj, pairU, pairV, dist, queue,
                                        costs, da, db, distance)
        a_to_b = [pairU[i] <= n ? pairU[i] : 0 for i in 1:m]
        b_to_a = [pairV[j] <= m ? pairV[j] : 0 for j in 1:n]
        return (distance=distance, a_to_b=a_to_b, b_to_a=b_to_a)
    end
    return distance
end

@inline _bottleneck_distance_points(A::AbstractVector{<:Tuple}, B::AbstractVector{<:Tuple}; backend::Symbol=:auto) =
    _bottleneck_points(A, B, Val(false); backend=backend)

@inline _bottleneck_matching_points(A::AbstractVector{<:Tuple}, B::AbstractVector{<:Tuple}; backend::Symbol=:auto) =
    _bottleneck_points(A, B, Val(true); backend=backend)

"""
    bottleneck_distance(barA, barB; backend=:auto) -> Float64

Compute the bottleneck distance between two 1D barcode multisets using
Hopcroft-Karp matching (`backend=:auto` or `:hk`). Inputs are dictionaries
`(birth, death) => multiplicity` or vectors of intervals, with multiplicity
represented by repetition. Dictionary multiplicities must be nonnegative integers.

The persistence-diagram metric uses the L_infinity distance between endpoints
and half the interval length for a match to the diagonal. Equal infinite
endpoints have zero coordinate distance: essential bars `(b, Inf)` and
`(b', Inf)` match at cost `abs(b-b')`. An essential bar cannot match the diagonal
at finite cost. Unmatched essential bars can therefore give distance `Inf`.

Endpoints must be real, non-NaN, and satisfy `birth <= death`; equal infinite
endpoints are invalid. Finite zero-length intervals are allowed and have zero
diagonal cost. Integer, rational and algebraic endpoints retain exact cost comparisons. Ordinary
floating endpoints use floating-point arithmetic. The reported distance is
converted to `Float64` only after optimization. Use
[`bottleneck_matching`](@ref) when the optimal correspondence is also needed.
"""
function bottleneck_distance(barA, barB; backend::Symbol=:auto)::Float64
    A = _checked_barcode_points(barA)
    B = _checked_barcode_points(barB)
    return _bottleneck_distance_points(A, B; backend=backend)
end

"""
    bottleneck_matching(barA, barB; backend=:auto)

Return an optimal bottleneck correspondence as a named tuple with fields
`distance`, `a_to_b`, `b_to_a`, `points_a`, and `points_b`. The distance and input
contracts are the same as for [`bottleneck_distance`](@ref).

`a_to_b[i] == j` matches `points_a[i]` to `points_b[j]`; a zero entry means a
match to the diagonal. `b_to_a` gives the inverse correspondence, including bars
of the second barcode that match the diagonal. The returned point vectors
expand multiplicities, preserve vector input order, and sort dictionary inputs
lexicographically by `(birth, death)`. They are independent of the input storage.

An optimal matching need not be unique. Ties are resolved deterministically for
these ordered point vectors; the result makes no uniqueness claim. When the
distance is infinite, the correspondence is an extended-cost witness, not a
finite-cost matching.
"""
function bottleneck_matching(barA, barB; backend::Symbol=:auto)
    A = _checked_barcode_points(barA)
    B = _checked_barcode_points(barB)
    A === barA && (A = copy(A))
    B === barB && (B = copy(B))
    barA isa AbstractDict && sort!(A)
    barB isa AbstractDict && sort!(B)
    result = _bottleneck_matching_points(A, B; backend=backend)
    return (; result..., distance=Float64(result.distance), points_a=A, points_b=B)
end

# Convenience: bottleneck distance between slice barcodes of two modules on the same chain.
function bottleneck_distance(M::PModule{K}, N::PModule{K}, chain::AbstractVector{Int};
                             backend::Symbol=:auto, kwargs...)::Float64 where {K}
    bM = slice_barcode(M, chain; kwargs...)
    bN = slice_barcode(N, chain; kwargs...)
    return bottleneck_distance(bM, bN; backend=backend)
end

# Aliases used by slice-based distance wrappers preserve the metric's keywords.
matching_distance(barA, barB; kwargs...)::Float64 = bottleneck_distance(barA, barB; kwargs...)
matching_wasserstein_distance(barA, barB; p::Real=2, q::Real=1, kwargs...)::Float64 =
    wasserstein_distance(barA, barB; p=p, q=q, kwargs...)

# ----- Approximate matching distance ------------------------------------------

function _direction_weight(dir::Union{AbstractVector,NTuple{N,<:Real}}; scheme::Symbol=:lesnick_l1)::Float64 where {N}
    if scheme == :none
        return 1.0
    elseif scheme == :lesnick_l1
        # Normalize to L1 = 1 and take min coordinate.
        s = 0.0
        for x in dir
            x < 0 && error("direction_weight: expected nonnegative direction entries")
            s += float(x)
        end
        s == 0.0 && error("direction_weight: zero direction vector")
        mn = Inf
        for x in dir
            mn = min(mn, float(x) / s)
        end
        return float(mn)
    elseif scheme == :lesnick_linf
        # Normalize so max = 1 and take min coordinate.
        mx = 0.0
        for x in dir
            x < 0 && error("direction_weight: expected nonnegative direction entries")
            mx = max(mx, float(x))
        end
        mx == 0.0 && error("direction_weight: zero direction vector")
        mn = Inf
        for x in dir
            mn = min(mn, float(x) / mx)
        end
        return float(mn)
    else
        error("direction_weight: unknown scheme $scheme")
    end
end

# --------------------------------------------------------------------------
# Lightweight weight helpers used by slice-based invariants.
# These are tiny and allocation-free for inner loops.
# --------------------------------------------------------------------------

"""
    uniform2d(::Any) -> Float64

Trivial weight function returning 1.0. Used as the default for unweighted
direction/offset sampling.
"""
@inline uniform2d(::Any)::Float64 = 1.0

"""
    direction_weight(dir, spec) -> Float64

Evaluate a direction weight.

`spec` can be:
- a `Symbol` (e.g. `:lesnick_l1`, `:lesnick_linf`, `:none`)
- a function `w(dir)::Real`
- a real scalar (constant weight)
"""
@inline function direction_weight(dir::Union{AbstractVector{<:Real},NTuple{N,<:Real}}, spec)::Float64 where {N}
    if spec === :none || spec === :uniform
        return 1.0
    elseif spec isa Symbol
        return _direction_weight(dir; scheme=spec)
    elseif spec isa Function
        return Float64(spec(dir))
    elseif spec isa Real
        return Float64(spec)
    else
        throw(ArgumentError("direction_weight: unsupported spec type $(typeof(spec))"))
    end
end

@inline function _encoding_direction_weight(pi, direction, spec)
    oriented = _oriented_slice_direction(pi, direction)
    return direction_weight(oriented, spec)
end

"""
    offset_weight((c0,c1), spec) -> Float64

Weight for an *interval* of offsets (used for arrangement-cell weighting).

`spec` can be:
- `:uniform` / `:none`  -> 1.0
- `:length`             -> c1 - c0
- a function `w((c0,c1))::Real`
- a real scalar
"""
@inline function offset_weight(interval::Tuple{<:Real,<:Real}, spec)::Float64
    if spec === :none || spec === :uniform
        return 1.0
    elseif spec === :length
        return Float64(interval[2] - interval[1])
    elseif spec isa Function
        return Float64(spec(interval))
    elseif spec isa Real
        return Float64(spec)
    else
        throw(ArgumentError("offset_weight: unsupported spec $(spec)"))
    end
end

function _check_slice_weights(weights)
    all(w -> isfinite(w) && w >= 0, weights) ||
        throw(ArgumentError("slice weights must be finite and nonnegative"))
    return weights
end

function _prepare_slice_weights!(weights, normalize::Bool)
    _check_slice_weights(weights)
    if normalize
        scale = maximum(weights; init=0.0)
        scale > 0 || throw(ArgumentError("total slice weight must be positive"))
        weights ./= scale
        weights ./= sum(weights)
    end
    return weights
end

# For separable weights the total is the product of the two sums.
# Normalize each factor before multiplying to avoid overflow in either step.
function _slice_weight_matrix(wdir, woff, normalize::Bool)
    _prepare_slice_weights!(wdir, normalize)
    _prepare_slice_weights!(woff, normalize)
    return _check_slice_weights(wdir * woff')
end

# For finite sampled offsets (slice_barcodes sampling). Distinct from interval weights.
function _offset_sample_weights(offs::AbstractVector, spec)
    n = length(offs)
    w = ones(Float64, n)
    if spec === nothing || spec === :none || spec === :uniform
        return w
    elseif spec === :cosine
        # Smooth window; normalize afterwards if requested.
        for i in 1:n
            t = (i - 0.5) / n
            w[i] = sin(pi * t)
        end
        return w
    elseif spec isa AbstractVector
        length(spec) == n || throw(ArgumentError("_offset_sample_weights: expected length(offset_weights)==length(offsets)"))
        for i in 1:n
            w[i] = Float64(spec[i])
        end
        return w
    elseif spec isa Function
        for i in 1:n
            w[i] = Float64(spec(offs[i]))
        end
        return w
    else
        throw(ArgumentError("_offset_sample_weights: unsupported offset_weights $(spec)"))
    end
end

"""
    sample_directions_2d(; max_den=8, include_axes=false, normalize=:L1) -> Vector{NTuple{2}}

Return a deterministic list of "standard" direction vectors in 2D.

This helper is intended for slice-based workflows such as:
* approximating the matching distance via `matching_distance_approx`,
* sampling fibered barcodes (RIVET-style) by sweeping a set of slopes.

Directions are generated from primitive integer pairs `(a,b)` with
`0 <= a,b <= max_den`, `gcd(a,b)=1`, and `(a,b) != (0,0)`.

By default we *exclude* the coordinate axes (require `a>0` and `b>0`), because
matching-distance slices typically assume strictly positive directions.
Set `include_axes=true` to also include axis directions.

The list is sorted by increasing slope `b/a` (with slope = +Inf when `a==0`).

Normalization:
* `normalize=:L1` (default): return Float64 directions with `d[1]+d[2]==1`.
* `normalize=:Linf`: return Float64 directions with `max(d)==1`.
* `normalize=:none`: return integer directions as 2-tuples (useful for Z^2).

Examples
--------

R^2 / PL encodings:

    dirs = sample_directions_2d(max_den=5)
    d = matching_distance_approx(M, N, pi; directions=dirs, offsets=[x0], tmin=0, tmax=1)

Z^2 encodings (integer directions and integer steps):

    dirsZ = sample_directions_2d(max_den=5; normalize=:none)
    d = matching_distance_approx(M, N, pi; directions=dirsZ, offsets=[g0], kmin=0, kmax=50)
"""
function sample_directions_2d(; max_den::Int=8, include_axes::Bool=false, normalize::Symbol=:L1)
    max_den >= 1 || error("sample_directions_2d: max_den must be >= 1")

    pairs = Tuple{Int,Int}[]
    for a in 0:max_den, b in 0:max_den
        (a == 0 && b == 0) && continue
        if !include_axes && (a == 0 || b == 0)
            continue
        end
        gcd(a, b) == 1 || continue
        push!(pairs, (a, b))
    end

    # Sort by slope b/a (a==0 treated as +Inf).
    slope(p::Tuple{Int,Int}) = p[1] == 0 ? Inf : (float(p[2]) / float(p[1]))
    sort!(pairs; by=slope)

    if normalize == :none
        return [(p[1], p[2]) for p in pairs]
    elseif normalize == :L1
        return [begin
            s = float(p[1] + p[2])
            (float(p[1]) / s, float(p[2]) / s)
        end for p in pairs]
    elseif normalize == :Linf
        return [begin
            s = float(max(p[1], p[2]))
            (float(p[1]) / s, float(p[2]) / s)
        end for p in pairs]
    else
        error("sample_directions_2d: normalize must be :L1, :Linf, or :none")
    end
end


# ----- Defaults for sliced invariants ------------------------------------------

"""
    encoding_box(pi::PLikeEncodingMap, opts::InvariantOptions; margin=0.05) -> (lo, hi)
    encoding_box(axes::Tuple{Vararg{<:AbstractVector}}, opts::InvariantOptions; margin=0.05) -> (lo, hi)
Return an axis-aligned bounding box for an encoding.

Opt override rules:

- If `opts.box` is a concrete box `(lo, hi)`, exact endpoints stay exact.
  The supplied box already includes any desired margin.
- If `opts.box === :auto`, we use `window_box(pi)` as the base box and then expand
  it by `margin`.
- If `opts.box === nothing`, we infer the box from representative points (and for
  an explicit axis tuple, from axis extents) and expand by `margin`.

Algebraic grid bounds remain algebraic, including arbitrarily small positive spans.
"""
function encoding_box(pi::PLikeEncodingMap, opts::InvariantOptions; margin::Real = 0.05)
    # Explicit concrete override: return it as-is (normalized), ignore margin.
    if opts.box !== nothing && opts.box !== :auto
        return _normalize_box(opts.box)
    end

    # Special override: :auto means "use window_box(pi)" as the base.
    if opts.box === :auto
        lo, hi = _normalize_box(window_box(pi))
        _apply_margin!(lo, hi, margin)
        return (lo, hi)
    end

    bounds = _sampling_bounds(pi)
    if bounds !== nothing
        T = something(_sample_type(pi), Float64)
        lo, hi = T[first(pair) for pair in bounds], T[last(pair) for pair in bounds]
        return _apply_margin!(lo, hi, margin)
    end
    pi0 = _unwrap_compiled(pi)
    if hasproperty(pi0, :coords) && (hasproperty(pi0, :orientation) ||
       any(a -> eltype(a) <: AlgebraicReal, pi0.coords))
        orient = hasproperty(pi0, :orientation) ? pi0.orientation : ntuple(_ -> 1, length(pi0.coords))
        T = any(a -> eltype(a) <: AlgebraicReal, pi0.coords) ? AlgebraicReal : Float64
        lo = T[min(orient[i]*first(a), orient[i]*last(a)) for (i,a) in enumerate(pi0.coords)]
        hi = T[max(orient[i]*first(a), orient[i]*last(a)) for (i,a) in enumerate(pi0.coords)]
        _apply_margin!(lo, hi, margin)
        return lo, hi
    end

    # Inference from representatives (default behavior).
    reps = representatives(pi)
    (reps === nothing || isempty(reps)) && throw(ArgumentError(
        "cannot infer a slice window without representative grades. Supply an explicit box or sample times."))
    n = length(first(reps))

    lo = fill(Inf, n)
    hi = fill(-Inf, n)

    for r in reps
        for i in 1:n
            x = float(r[i])
            if x < lo[i]
                lo[i] = x
            end
            if x > hi[i]
                hi[i] = x
            end
        end
    end

    _apply_margin!(lo, hi, margin)
    return (lo, hi)
end

function encoding_box(axes::Tuple{Vararg{<:AbstractVector}}, opts::InvariantOptions; margin::Real = 0.05)
    # For an explicit axis tuple, :auto is treated the same as "infer" (default).
    if opts.box !== nothing && opts.box !== :auto
        return _normalize_box(opts.box)
    end

    T = any(a -> eltype(a) <: AlgebraicReal, axes) ? AlgebraicReal : Float64
    lo = T[]
    hi = T[]
    for a in axes
        push!(lo, float(a[1]))
        push!(hi, float(a[end]))
    end

    _apply_margin!(lo, hi, margin)
    return (lo, hi)
end


function _normalize_box(box)
    lo, hi = box
    T = something(_exact_box_scalar(box), Float64)
    lo_v = T[x for x in lo]
    hi_v = T[x for x in hi]
    length(lo_v) == length(hi_v) || error("encoding_box: box endpoints must have same dimension")
    for i in 1:length(lo_v)
        lo_v[i] <= hi_v[i] || error("encoding_box: expected lo[i] <= hi[i] for all i")
    end
    return lo_v, hi_v
end

function _apply_margin!(lo::AbstractVector{<:Real}, hi::AbstractVector{<:Real}, margin::Real)
    @inbounds for i in 1:length(lo)
        m = (hi[i] - lo[i]) * convert(eltype(lo),margin)
        lo[i] -= m
        hi[i] += m
    end
    return lo, hi
end


"""
    window_box(pi::PLikeEncodingMap; padding=0.0, margin=0.05, integerize=:auto, method::Symbol=:reps)

Return a finite axis-aligned window `(ell, u)` in the parameter space of `pi`.

For grids and Fenc cuts, use the first and last cells along each source
axis. Otherwise infer the box from representative grades and use the
available coordinates to avoid degenerate axes.

Parameters:
- `padding`: absolute padding added to each side.
- `margin`: relative padding (fraction of side-length).
- `integerize`: `:auto`, `:always`, or `:never`.
- `method`: `:reps`, `:coords` (uses `axes_from_encoding`), or `:mix`.

If any axis is still degenerate after inference, we expand it by a minimal
width (1 for lattice encodings, 1.0 otherwise) before applying margin/padding.
"""
function window_box(pi::PLikeEncodingMap; padding=0.0, margin=0.05, integerize=:auto, method::Symbol=:reps)
    padding < 0 && error("window_box: padding must be nonnegative")
    margin < 0 && error("window_box: margin must be nonnegative")

    # window_box is a *pure inference* routine; do not respect user opts here.
    empty_opts = InvariantOptions()

    # bounding box from representatives, no padding
    reps_box = encoding_box(pi, empty_opts; margin=0.0)

    coords_box = _sampling_bounds(pi) === nothing ? nothing : map(copy, reps_box)
    try
        ax = coords_box === nothing ? axes_from_encoding(pi) : nothing
        if ax !== nothing && all(!isempty, ax)
            coords_box = encoding_box(ax, empty_opts; margin=0.0)
            signs = _source_directions(pi)
            for i in eachindex(coords_box[1])
                if signs[i] == -1
                    coords_box[1][i], coords_box[2][i] = -coords_box[2][i], -coords_box[1][i]
                end
            end
        end
    catch e
        if !(e isa MethodError)
            rethrow()
        end
    end

    ell, u = if method === :reps
        reps_box
    elseif method === :coords
        coords_box === nothing && error("window_box(method=:coords) requires axes_from_encoding(pi) for $(typeof(pi)).")
        coords_box
    elseif method === :mix
        if coords_box === nothing
            reps_box
        else
            (min.(reps_box[1], coords_box[1]), max.(reps_box[2], coords_box[2]))
        end
    else
        error("window_box: unknown method=$method (expected :reps, :coords, or :mix)")
    end

    if method === :reps && coords_box !== nothing
        ell2, u2 = coords_box
        @inbounds for i in 1:length(ell)
            width = u[i] - ell[i]
            if width isa Union{AlgebraicReal,Rational} ? iszero(width) : abs(width) < 1e-12
                ell[i] = ell2[i]
                u[i] = u2[i]
            end
        end
    end

    is_lattice = _is_lattice_encoding(pi)
    @inbounds for i in 1:length(ell)
        width = u[i] - ell[i]
        if width isa Union{AlgebraicReal,Rational} ? iszero(width) : abs(width) < 1e-12
            # Avoid degenerate axes in inferred windows (e.g., free lattice directions).
            ell[i] -= one(width)
            u[i] += one(width)
        end
    end

    @inbounds for i in 1:length(ell)
        w = u[i] - ell[i]
        delta = w * convert(eltype(ell), margin) + convert(eltype(ell), padding)
        ell[i] -= delta
        u[i] += delta
    end

    do_int = if integerize === :always
        true
    elseif integerize === :never
        false
    elseif integerize === :auto
        is_lattice
    else
        error("window_box: integerize must be :auto, :always, or :never")
    end

    do_int || return ell, u
    # Reversing typemin(Int), or adding a margin, can exceed machine range.
    lo, hi = floor.(BigInt, ell), ceil.(BigInt, u)
    if all(>=(typemin(Int)), lo) && all(<=(typemax(Int)), hi)
        return Int.(lo), Int.(hi)
    end
    return lo, hi
end

# Decide whether to default to integer directions/offsets (lattice-style slicing).
_is_lattice_encoding(pi::PLikeEncodingMap) = begin
    axes = _grade_axes(pi)
    axes === nothing || return any(a -> a.integer, axes)
    pts = representatives(pi)
    (pts === nothing || isempty(pts)) && return false
    p1 = first(pts)
    return eltype(p1) <: Integer
end



# Internal helper: choose a finite set of points that represent the parameter space.
function _encoding_points(pi)
    if hasproperty(pi, :reps)
        reps = getproperty(pi, :reps)
        if reps !== nothing && !isempty(reps)
            return reps
        end
    end
    if hasproperty(pi, :witnesses)
        w = getproperty(pi, :witnesses)
        if w !== nothing && !isempty(w)
            return w
        end
    end
    if hasproperty(pi, :coords)
        c = getproperty(pi, :coords)
        # Heuristic: treat `coords` as a point cloud only when it is "tall".
        # This avoids misclassifying PL grid coordinate arrays as a point cloud.
        if c !== nothing && !isempty(c) && c[1] isa AbstractVector{<:Real} &&
           length(c) > length(c[1])
            return c
        end
    end
    error("cannot infer defaults: encoding map has no non-empty `reps`, `witnesses`, or point-like `coords` field")
end

# Subsample a vector deterministically by taking approximately evenly spaced indices.
function _subsample_evenly(v::AbstractVector, n::Integer)
    n <= 0 && error("expected n >= 1")
    m = length(v)
    if m <= n
        return collect(v)
    end
    n == 1 && return [v[cld(m,2)]]
    idxs = round.(Int, range(1, m, length=n))
    idxs = unique(idxs)
    return [v[i] for i in idxs]
end

"""
    default_directions(pi; n_dirs=16, max_den=8, include_axes=false, normalize=:L1)

Return a deterministic list of slice directions suitable for `pi`.

- For 2-parameter encodings, directions are generated from primitive integer
  pairs `(a,b)` with `1 <= a,b <= max_den` (and optionally axis directions).
- In higher dimensions, small grids are enumerated in full. For a grid
  of more than `max(4096, 4*n_dirs)` candidates, a local generator with
  a fixed seed selects distinct primitive directions within the same bounds.
  This keeps storage proportional to the request and leaves the caller's
  random stream unchanged.

If the encoding points of `pi` are integer-valued (lattice encodings), the
returned directions are integer tuples. Otherwise, directions are returned as
`Float64` tuples, normalized according to `normalize` (one of `:L1`, `:Linf`,
or `:none`).

For oriented grid classifiers the signs follow the classifier's coordinate
orientation, so the resulting physical lines are monotone in the encoding poset.
Explicitly supplied directions are never reoriented.

This function is intended to provide sensible defaults; it is not a substitute
for problem-specific direction sampling.
"""
function default_directions(pi; n_dirs::Integer=16, max_den::Integer=8,
                           include_axes::Bool=false, normalize::Symbol=:L1)
    d = dimension(pi)
    integer_dirs = _is_lattice_encoding(pi)
    dirs = default_directions(d; n_dirs=n_dirs, max_den=max_den,
                              include_axes=include_axes, normalize=normalize, integer=integer_dirs)
    orientation = _source_directions(pi)
    return [ntuple(i -> orientation[i]*dir[i], d) for dir in dirs]
end

"""
    default_directions(d::Integer; n_dirs=16, max_den=8, include_axes=false,
                       normalize=:L1, integer=false)

Low-level direction generator used by `default_directions(pi)`.
"""
function default_directions(d::Integer; n_dirs::Integer=16, max_den::Integer=8,
                           include_axes::Bool=false, normalize::Symbol=:L1,
                           integer::Bool=false)
    d <= 0 && error("default_directions: dimension must be positive")
    max_den <= 0 && error("default_directions: max_den must be positive")
    n_dirs <= 0 && error("default_directions: n_dirs must be positive")

    if d == 1
        return integer ? [(1,)] : [(1.0,)]
    elseif d == 2
        dirs_all = sample_directions_2d(max_den=max_den, include_axes=include_axes,
                                        normalize=(integer ? :none : normalize))
        return _subsample_evenly(dirs_all, n_dirs)
    end

    lo = include_axes ? 0 : 1
    dirs_int = Vector{NTuple{d,Int}}()
    side = big(max_den) - lo + 1
    if side^d <= max(4096, 4*big(n_dirs))
        ranges = ntuple(_ -> lo:max_den, d)
        for tup in Iterators.product(ranges...)
            foldl(gcd,tup) == 1 && push!(dirs_int, tup)
        end
    else
        # Keep a bounded candidate bank. In particular, never allocate a
        # Cartesian product just to select a handful of lines.
        rng = Xoshiro(0)
        seen = Set{NTuple{d,Int}}()
        if include_axes
            for j in 1:min(d,n_dirs)
                push!(dirs_int, ntuple(i -> Int(i == j), d))
            end
        else
            push!(dirs_int, ntuple(_ -> 1, d))
        end
        union!(seen, dirs_int)
        for _ in 1:Base.checked_mul(8, Int(n_dirs))
            length(dirs_int) >= n_dirs && break
            v = ntuple(_ -> rand(rng, lo:max_den), d)
            foldl(gcd,v) == 1 && !(v in seen) || continue
            push!(seen, v)
            push!(dirs_int, v)
        end
    end

    sort!(dirs_int; by=v -> begin
        s = sum(Float64,v)
        return Tuple(float(x) / s for x in v)
    end)

    dirs_int = _subsample_evenly(dirs_int, n_dirs)

    if integer || normalize == :none
        return dirs_int
    elseif normalize == :L1
        return [begin
            s = sum(Float64,v)
            ntuple(i -> float(v[i]) / s, d)
        end for v in dirs_int]
    elseif normalize == :Linf
        return [begin
            s = float(maximum(v))
            ntuple(i -> float(v[i]) / s, d)
        end for v in dirs_int]
    else
        error("default_directions: normalize must be :L1, :Linf, or :none")
    end
end

"""
    default_offsets(pi::PLikeEncodingMap, opts::InvariantOptions;
        n_offsets=9,
        margin=0.05)

Pick a default set of "offset" points used when building many slices.

This is an opts-primary API:
- The working box is derived from `opts.box`:
  * `opts.box === nothing`  -> infer from representatives via `encoding_box(pi, opts)`
  * `opts.box === :auto`    -> start from `window_box(pi)` (handled by encoding_box)
  * concrete `(lo, hi)`     -> use it verbatim
- `margin` expands the inferred box (ignored for a concrete box override).

Returns offset tuples, preserving algebraic coordinates. A single offset is
the box center. Integer axes use the nearest integer at each offset.
"""
function default_offsets(pi::PLikeEncodingMap, opts::InvariantOptions;
    n_offsets::Int = 9,
    margin::Real = 0.05)

    n_offsets >= 1 || throw(ArgumentError("default_offsets: n_offsets must be positive"))
    lo, hi = encoding_box(pi, opts; margin=margin)
    n = length(lo)
    offs = Vector{Tuple}(undef, n_offsets)
    axes = _grade_axes(pi)
    ts = n_offsets == 1 ? (1//2,) :
         eltype(lo) <: Union{AlgebraicReal,Rational} ? ((i-1)//(n_offsets-1) for i in 1:n_offsets) :
         range(0.0, 1.0, length=n_offsets)
    for (i, t) in enumerate(ts)
        offs[i] = ntuple(n) do k
            x = lo[k] + t * (hi[k] - lo[k])
            axes !== nothing && axes[k].integer ? round(BigInt,x) : x
        end
    end
    return offs
end

"""
    default_offsets(pi::PLikeEncodingMap, dir::AbstractVector{<:Real}, opts::InvariantOptions;
        n_offsets=9,
        margin=0.05)

Direction-aware default offsets: choose `n_offsets` points along a line orthogonal
to `dir`, spanning the projection of the working box along that normal.

In two dimensions the normal is `(-dir[2], dir[1])`. In higher dimensions this
samples one deterministic transverse line, obtained by projecting the least
aligned coordinate vector orthogonally to `dir`; it does not cover the entire
transverse hyperplane. In one dimension the sole offset is the box center.
Integer axes use the nearest integer, with ties rounded to even.

The working box is derived from `opts.box` (see the 1-argument method).
"""
function _default_offsets_dir(pi::PLikeEncodingMap, dir::NTuple{N,<:Real}, opts::InvariantOptions;
    n_offsets::Int = 9,
    margin::Real = 0.05) where {N}

    n_offsets >= 1 || throw(ArgumentError("default_offsets: n_offsets must be positive"))
    lo, hi = encoding_box(pi, opts; margin=margin)
    N == length(lo) || throw(ArgumentError("default_offsets: direction dimension must match the encoding"))
    axes = _grade_axes(pi)
    T = if eltype(lo) <: AlgebraicReal || any(x -> x isa AlgebraicReal, dir)
        AlgebraicReal
    elseif eltype(lo) <: Rational || any(x -> x isa Rational, dir)
        Rational{BigInt}
    else
        Float64
    end
    offset(x) = ntuple(i -> axes !== nothing && axes[i].integer ? round(BigInt,x[i]) : x[i], N)
    d = T[dir...]
    squared_norm = sum(abs2, d)
    iszero(squared_norm) && throw(ArgumentError("default_offsets: dir must be nonzero"))
    ctr = ntuple(i -> (T(lo[i]) + T(hi[i])) / 2, N)
    N == 1 && return [offset(ctr)]

    normal = if N == 2
        T[-d[2], d[1]]
    else
        axis = argmin(abs.(d))
        v = -(d[axis]/squared_norm) .* d
        v[axis] += one(T)
        v
    end
    # Project with an unnormalized normal so rational coordinates stay rational.
    norm2 = sum(abs2, normal)
    # Extremal projections of a box are coordinatewise; no corner enumeration.
    smin = sum(normal[i] * T(normal[i] >= 0 ? lo[i] : hi[i]) for i in 1:N)
    smax = sum(normal[i] * T(normal[i] >= 0 ? hi[i] : lo[i]) for i in 1:N)
    cproj = sum(normal[i]*ctr[i] for i in 1:N)
    fractions = n_offsets == 1 ? (1//2,) : ((i-1)//(n_offsets-1) for i in 1:n_offsets)
    return [offset(ntuple(i -> ctr[i] + (smin+(smax-smin)*t-cproj)*normal[i]/norm2, N)) for t in fractions]
end

function default_offsets(pi::PLikeEncodingMap, dir::AbstractVector{<:Real}, opts::InvariantOptions;
    n_offsets::Int = 9,
    margin::Real = 0.05)
    return _default_offsets_dir(pi, Tuple(dir), opts; n_offsets=n_offsets, margin=margin)
end

function default_offsets(pi::PLikeEncodingMap, dir::NTuple{N,<:Real}, opts::InvariantOptions;
    n_offsets::Int = 9,
    margin::Real = 0.05) where {N}
    return _default_offsets_dir(pi, dir, opts; n_offsets=n_offsets, margin=margin)
end


"""
    matching_distance_approx(M, N, slices; default_weight=1.0) -> Float64
    matching_distance_approx(M, N, pi; directions, offsets, weight=:lesnick_l1, ...) -> Float64

Approximate the (2D/ND) matching distance by taking a maximum of bottleneck
distances over a finite family of 1D slices.

Two ways to call this:

1) Provide slices explicitly:
    slices = [
        [q1,q2,...,qm],                                # a chain in M.Q
        (chain=[...], values=[...], weight=1.0),       # richer spec (NamedTuple)
        (chain, values, weight)                        # tuple form
    ]

2) Provide an encoding map and sample geometric slices:
    matching_distance_approx(M, N, pi;
        directions=[v1,v2,...],
        offsets=[x01,x02,...],
        tmin=..., tmax=..., nsteps=..., strict=true,
        weight=:lesnick_l1
    )

For each slice we:
- build a chain in the finite encoding (via `slice_chain` if using (2)),
- compute slice barcodes for M and N,
- compute bottleneck distance between those barcodes,
- multiply by a slice weight,
- take the maximum.

Notes:
- This is an approximation: increasing the number of sampled slices improves it.
- The default `weight=:lesnick_l1` matches the common Lesnick-Wright style scaling
  in 2D after L1 normalization; set `weight=:none` to disable weighting.
"""
function matching_distance_approx(
    M::PModule{K},
    N::PModule{K},
    slices::AbstractVector;
    default_weight=1.0
)::Float64 where {K}
    specs = collect_slices(slices; default_weight=default_weight)
    return _matching_distance_approx_specs(M, N, specs)
end

function matching_distance_approx(
    M::PModule{K},
    N::PModule{K},
    chain::AbstractVector{Int};
    default_weight=1.0
) where {K}
    return matching_distance_approx(M, N, [chain]; default_weight=default_weight)
end

"""
    matching_distance_approx(M, N, pi, opts::InvariantOptions; ...)

Approximate the matching distance by sampling slices and taking the max of
(per-slice) 1D matching distances.

Opts usage:
- `opts.strict` controls locate strictness (defaults to true).
- `opts.box` controls slice clipping.
- `opts.threads` controls parallel barcode computation.
"""
function matching_distance_approx(
    M::PModule{K},
    N::PModule{K},
    pi::PLikeEncodingMap,
    opts::InvariantOptions;
    directions = :auto,
    offsets = :auto,
    n_dirs::Integer = 100,
    n_offsets::Integer = 50,
    max_den::Integer = 8,
    include_axes::Bool = false,
    normalize_dirs::Symbol = :L1,
    weight::Union{Symbol,Function,Real} = :lesnick_l1,
    offset_weights = nothing,
    box2 = nothing,
    cache = nothing,
    slice_kwargs...
)::Float64 where {K}

    strict0 = opts.strict === nothing ? true : opts.strict
    threads0 = opts.threads === nothing ? (Threads.nthreads() > 1) : opts.threads

    return _slice_based_barcode_distance(
        M, N, pi;
        dirs = directions,
        offs = offsets,
        ndirs = n_dirs,
        noff = n_offsets,
        max_den = max_den,
        include_axes = include_axes,
        normalize_dirs = normalize_dirs,
        dist_fn = matching_distance,
        dist_kwargs = NamedTuple(),
        weight_mode = :scale,
        weight = weight,
        offset_weights = offset_weights,
        threads = threads0,
        cache = cache,
        strict = strict0,
        box = opts.box,
        box2 = box2,
        slice_kwargs...
    )
end

"""
    matching_wasserstein_distance_approx(M, N, pi, opts::InvariantOptions; ...)

Approximate the matching distance by taking the max of per-slice 1D Wasserstein
distances.

Opts usage:
- `opts.strict` controls locate strictness (defaults to true).
- `opts.box` controls slice clipping.
- `opts.threads` controls parallel barcode computation.

This is not the classical matching distance (which uses bottleneck), but it is exactly
the "matching_wasserstein_distance_approx" slice-based family member requested in your
screenshot: same structure, Wasserstein per slice, supremum reduction.
"""
function matching_wasserstein_distance_approx(
    M::PModule{K},
    N::PModule{K},
    pi,
    # NOTE: opts is positional (refactor pattern)
    opts::InvariantOptions;
    directions = :auto,
    offsets = :auto,
    n_dirs::Integer = 100,
    n_offsets::Integer = 50,
    max_den::Integer = 8,
    include_axes::Bool = false,
    normalize_dirs::Symbol = :L1,
    weight::Union{Symbol,Function,Real} = :lesnick_l1,
    offset_weights = nothing,
    box2 = nothing,
    p = 2,
    q = 1,
    cache = nothing,
    slice_kwargs...
)::Float64 where {K}

    strict0 = opts.strict === nothing ? true : opts.strict
    threads0 = opts.threads === nothing ? (Threads.nthreads() > 1) : opts.threads

    return _slice_based_barcode_distance(M, N, pi;
        dirs = directions,
        offs = offsets,
        ndirs = n_dirs,
        noff = n_offsets,
        max_den = max_den,
        include_axes = include_axes,
        normalize_dirs = normalize_dirs,
        dist_fn = wasserstein_distance,
        dist_kwargs = (p=p, q=q),
        weight_mode = :scale,
        weight = weight,
        offset_weights = offset_weights,
        threads = threads0,
        cache = cache,
        strict = strict0,
        box = opts.box,
        box2 = box2,
        slice_kwargs...)
end


"""
    matching_wasserstein_distance_approx(M, N, pi, slices; p=2, q=1)

Slice-explicit variant (mirrors `matching_distance_approx(M,N,pi,slices)`):
each element of `slices` can be either:

- a chain `Vector{Int}` (interpreted as (chain, weights=nothing, t=0, w=1))
- or a tuple `(chain, weights, t, w)` where `w` scales the per-slice distance

The output is:
    max_slice ( w * wasserstein_distance(barcode_slice_M, barcode_slice_N; p, q) )
"""
function matching_wasserstein_distance_approx(
    M::PModule{K},
    N::PModule{K},
    pi::PLikeEncodingMap,
    slices::Vector;
    p=2,
    q=1
)::Float64 where {K}
    d = 0.0
    for slice in slices
        chain = slice isa Vector ? slice : slice[1]
        weights = slice isa Vector ? nothing : slice[2]
        t = slice isa Vector ? 0 : slice[3]
        w = slice isa Vector ? 1 : slice[4]

        bcM = slice_barcode(M, pi, chain, weights, t)
        bcN = slice_barcode(N, pi, chain, weights, t)
        ds = w * wasserstein_distance(bcM, bcN; p=p, q=q)
        if ds > d
            d = ds
        end
    end
    return d
end



struct PersistenceLandscape1D
    tgrid::Vector{Float64}
    values::Matrix{Float64}
end

Base.size(pl::PersistenceLandscape1D) = size(pl.values)
Base.getindex(pl::PersistenceLandscape1D, k::Int, i::Int) = pl.values[k, i]
Base.getindex(pl::PersistenceLandscape1D, k::Int) = view(pl.values, k, :)

"""
    landscape_value(pl, k, t; extrapolate=false) -> Float64

Evaluate the k-th landscape layer at parameter value `t` by piecewise-linear
interpolation on the stored grid `pl.tgrid`.

If `t` lies outside the grid and `extrapolate=false` (default), this returns 0.0.
If `extrapolate=true`, it clamps to the nearest endpoint value.
"""
function landscape_value(pl::PersistenceLandscape1D, k::Int, t::Real; extrapolate::Bool=false)::Float64
    1 <= k <= size(pl.values, 1) || error("landscape_value: k out of range")
    tt = float(t)
    isnan(tt) && throw(ArgumentError("landscape evaluation time cannot be NaN"))
    tg = pl.tgrid
    nt = length(tg)

    if nt == 0
        return 0.0
    elseif nt == 1
        return extrapolate || tt == tg[1] ? pl.values[k, 1] : 0.0
    end

    # Outside the sampled window.
    if tt < tg[1]
        return extrapolate ? pl.values[k, 1] : 0.0
    elseif tt > tg[end]
        return extrapolate ? pl.values[k, end] : 0.0
    elseif tt == tg[end]
        return pl.values[k, end]
    end

    # Find i with tg[i] <= tt < tg[i+1].
    i = searchsortedlast(tg, tt)
    t0 = tg[i]
    t1 = tg[i + 1]
    v0 = pl.values[k, i]
    v1 = pl.values[k, i + 1]

    # Linear interpolation (t0 < t1 is guaranteed by construction).
    alpha = (tt - t0) / (t1 - t0)
    return (1.0 - alpha) * v0 + alpha * v1
end

# Treat both signs of zero as the same knot.
function _clean_tgrid(tgrid)::Vector{Float64}
    tg = Float64[t for t in tgrid]
    all(isfinite, tg) || throw(ArgumentError("tgrid must contain only finite values"))
    sort!(tg)
    unique!(x -> iszero(x) ? 0.0 : x, tg)
    length(tg) >= 2 ||
        throw(ArgumentError("tgrid needs at least two distinct points in Float64"))
    return tg
end

# Internal: the tent function associated to an interval (b,d).
# This is max(0, min(t-b, d-t)), i.e. a triangle with peak at (b+d)/2.
@inline function _tent_value(b::Real, d::Real, t::Real)::Float64
    v = min(_endpoint_difference(t, b), _endpoint_difference(d, t))
    return v > 0 ? v : 0.0
end

"""
    persistence_landscape(bar; kmax=5, tgrid=nothing, nsteps=401) -> PersistenceLandscape1D

Compute the first `kmax` layers of the 1D persistence landscape associated to a
barcode `bar`.

Input formats for `bar`
-----------------------
- `Dict((birth, death) => multiplicity)`
- `Vector{Tuple{birth, death}}` (multiplicity 1)

Evaluation
----------
If `tgrid` is provided, the landscape is sampled on that grid (after sorting and
de-duplication). Supply at least two distinct finite grid points representable
as `Float64`. If `tgrid=nothing`, a default uniform grid with `nsteps` points
is chosen from `min(birth)` to `max(death)`. Intervals with equal finite
endpoints contribute zero at every time and do not affect those bounds.

The output stores a matrix `values` of size `(kmax, length(tgrid))` where
`values[k,i]` equals the k-th landscape layer evaluated at `tgrid[i]`.
"""
function persistence_landscape(
    bar;
    kmax::Int=5,
    tgrid=nothing,
    nsteps::Int=401
)::PersistenceLandscape1D
    kmax >= 1 || error("persistence_landscape: kmax must be >= 1")

    pts = _checked_barcode_points(bar)

    # Simultaneous events may be retained in the barcode. Empty intervals
    # have no tent and must not set the limits of an inferred grid.
    if tgrid === nothing
        pts = filter(p -> first(p) != last(p),pts)
        if isempty(pts)
            tg = Float64[0.0, 1.0]
        else
            bmin = minimum(p[1] for p in pts)
            dmax = maximum(p[2] for p in pts)
            (bmin < dmax) || (dmax = bmin + 1.0)
            tg = collect(range(Float64(bmin), Float64(dmax); length=nsteps))
        end
    else
        tg = collect(tgrid)
    end

    tg = _clean_tgrid(tg)
    nt = length(tg)
    vals = zeros(Float64, kmax, nt)
    _persistence_landscape_values!(vals, pts, tg; tent_scratch=Float64[])
    return PersistenceLandscape1D(tg, vals)
end

function _persistence_landscape_values!(
    dest::AbstractMatrix{Float64},
    pts::AbstractVector{<:Tuple{<:Real,<:Real}},
    tg::AbstractVector{<:Real};
    tent_scratch::Vector{Float64}=Float64[],
)
    kmax = size(dest, 1)
    nt = size(dest, 2)
    length(tg) == nt || error("_persistence_landscape_values!: destination width must match tgrid length")
    fill!(dest, 0.0)
    isempty(pts) && return dest

    empty!(tent_scratch)
    sizehint!(tent_scratch, length(pts))

    @inbounds for (b, d) in pts
        _check_metric_interval((b,d))
    end

    @inbounds for j in 1:nt
        t = float(tg[j])
        empty!(tent_scratch)
        for idx in eachindex(pts)
            b, d = pts[idx]
            b == d && continue
            v = _tent_value(b, d, t)
            v > 0 && push!(tent_scratch, v)
        end
        if !isempty(tent_scratch)
            sort!(tent_scratch; rev=true)
            m = min(kmax, length(tent_scratch))
            for k in 1:m
                dest[k, j] = tent_scratch[k]
            end
        end
    end
    return dest
end

function _persistence_landscape_values!(
    dest::AbstractMatrix{Float64},
    bar,
    tg::AbstractVector{<:Real};
    points_scratch::Vector{Tuple{Float64,Float64}}=Tuple{Float64,Float64}[],
    tent_scratch::Vector{Float64}=Float64[],
)
    pts = _checked_barcode_points(bar, points_scratch)
    return _persistence_landscape_values!(dest, pts, tg; tent_scratch)
end


"""
    MPLandscape

A finite-sampled approximation of a multiparameter persistence landscape.

This stores a family of 1D persistence landscapes indexed by a finite list of
slice directions and offsets.

Fields
------
- `kmax`: number of landscape layers stored per slice.
- `tgrid`: common evaluation grid for all slices.
- `values`: an array of size `(ndirs, noffsets, kmax, length(tgrid))`.
  `values[i,j,k,l]` is the k-th landscape layer at `tgrid[l]` for slice
  `(direction[i], offset[j])`.
- `weights`: an `(ndirs, noffsets)` matrix of nonnegative slice weights.
- `directions`, `offsets`: metadata as passed/used in construction.

See also `mp_landscape_distance` and `mp_landscape_kernel`.
"""

# ----- Slice vectorizations and sliced kernels -------------------------------

"""
    PersistenceImage1D

A persistence image for a 1D barcode (equivalently, a 1D persistence diagram),
represented on a rectangular grid.

We use the common (birth, persistence) coordinate system by default, where each
interval (b, d) is mapped to the point (b, d-b).

The `values` matrix is indexed as `values[iy, ix]` with:
- `ix` indexing `xgrid` (birth),
- `iy` indexing `ygrid` (persistence or death, depending on `coords`).
"""
struct PersistenceImage1D{X<:Real,Y<:Real}
    xgrid::Vector{X}
    ygrid::Vector{Y}
    values::Matrix{Float64}
end

PersistenceImage1D(x::AbstractVector{X}, y::AbstractVector{Y}, z::AbstractMatrix) where {X<:Real,Y<:Real} =
    PersistenceImage1D{X,Y}(x,y,z)

_increasing_grid(g) = all(i -> g[i-1] < g[i], 2:length(g))
function _image_grid(grid)
    g = collect(grid)
    g isa AbstractVector{<:Real} && !isempty(g) && all(isfinite,g) && _increasing_grid(g) ||
        throw(ArgumentError("image centers must form a nonempty, finite, strictly increasing grid"))
    return g
end

# Build a Float64 grid from a (lo, hi) range and a requested number of points.
function _grid_from_range(rng, n::Int)::Vector{Float64}
    n >= 1 || error("_grid_from_range: n must be >= 1")
    lo, hi = rng
    lo = float(lo)
    hi = float(hi)
    if !(isfinite(lo) && isfinite(hi))
        error("_grid_from_range: range endpoints must be finite")
    end
    if hi < lo
        error("_grid_from_range: need lo <= hi")
    end
    if lo == hi
        # Expand a degenerate range so range(...) makes sense.
        lo -= 0.5
        hi += 0.5
    end
    return collect(range(lo, hi; length=n))
end

# Extract global bounds from a single barcode:
# returns (bmin, dmax, pmax, n_intervals).
function _barcode_bounds_birth_death(bar)
    bmin = Inf
    dmax = -Inf
    pmax = 0.0
    n = 0
    for (bd, mult) in bar
        iszero(_barcode_multiplicity(mult)) && continue
        b0, d0 = bd
        b = float(b0)
        d = float(d0)
        d > b || continue
        bmin = min(bmin, b)
        dmax = max(dmax, d)
        pmax = max(pmax, d - b)
        n += mult
    end
    if bmin == Inf
        # Empty barcode: choose a harmless default.
        bmin = 0.0
        dmax = 1.0
        pmax = 1.0
        n = 0
    end
    return bmin, dmax, pmax, n
end

# Weight assigned to a single interval.
# This is used for persistence images, silhouettes, and entropy.
# Exact coordinates stay exact through subtraction; transcendental feature
# kernels then use numerical arguments. Other numeric types retain their own
# arithmetic, including values tracked by automatic differentiation.
@inline _numerical_feature_scalar(x) = x
@inline _numerical_feature_scalar(x::Union{AlgebraicReal,Rational}) = Float64(x)
@inline _feature_coordinate(x) = x
@inline _feature_coordinate(x::Union{Integer,Rational}) = AlgebraicReal(x)

function _finite_feature_interval(b,d)
    isfinite(b) && isfinite(d) ||
        throw(ArgumentError("this feature requires finite endpoints, so drop or cap essential intervals first"))
    b <= d || throw(ArgumentError("birth must not exceed death"))
    return nothing
end

@inline _persistence_length(b,d) = _numerical_feature_scalar(_feature_coordinate(d) - _feature_coordinate(b))
@inline _persistence_length(b::Integer,d::Integer) = Float64(big(d)-big(b))

function _interval_weight(weighting, b::Real, d::Real; p::Real=1)::Float64
    if weighting isa Function
        return float(weighting(b, d))
    end
    if weighting == :none
        return 1.0
    elseif weighting == :persistence
        pers = _persistence_length(b,d)
        pers < 0 && return 0.0
        return pers^_numerical_feature_scalar(float(p))
    else
        error("_interval_weight: unknown weighting $(weighting); supported: :none, :persistence, or a function")
    end
end

# Normalize a Float64 matrix in-place.
function _normalize_matrix!(A::AbstractMatrix{Float64}, mode::Symbol)
    mode == :none && return A
    if mode == :l1
        s = sum(abs.(A))
        s > 0 && (A ./= s)
    elseif mode == :l2
        s = norm(A)
        s > 0 && (A ./= s)
    elseif mode == :max
        m = maximum(A)
        m > 0 && (A ./= m)
    else
        error("_normalize_matrix!: normalize must be :none, :l1, :l2, or :max")
    end
    return A
end

# Keep exact inputs through the displacement. Scale before squaring so neither
# machine integer pixels nor the square of the bandwidth can overflow.
@inline function _image_squared_offset(x, center, sigma)
    # A floating birth can still be one unit away from a large integral center.
    c = x isa AbstractFloat && _wide_slice_integer(center) ? big(center)//1 : center
    return abs2(_numerical_feature_scalar(_endpoint_difference(x,c) / sigma))
end

function _image_term(bd, mult, coords, weighting, p)
    _finite_feature_interval(bd...)
    b, d = _feature_coordinate(bd[1]), _feature_coordinate(bd[2])
    x, y = coords === :birth_persistence ? (b, d-b) :
           coords === :birth_death ? (b, d) :
           coords === :midlife_persistence ? ((b+d)/2, d-b) :
           throw(ArgumentError("unknown coords=$coords"))
    # User weights see the original endpoints, without a change of type.
    a, z = weighting isa Function ? bd : (b,d)
    return x, y, mult * _interval_weight(weighting, a, z; p)
end

"""
    persistence_image(bar; ... ) -> PersistenceImage1D

Compute a persistence image for a 1D barcode `bar` (a dictionary mapping
interval endpoints `(b, d)` to multiplicity).

Each interval contributes a Gaussian centered at (birth, persistence) by
default. Images, silhouettes, entropy and barcode summaries require finite
endpoints. Drop essential intervals or give them a finite upper bound first.

Keywords:
- `xgrid`, `ygrid` give finite, strictly increasing centers. The image stores
  the supplied coordinates at their original precision.
- `sigma`: finite positive Gaussian bandwidth.
- `coords`: `:birth_persistence` (default), `:birth_death` or `:midlife_persistence`.
- `weighting`: `:persistence` (default), `:none`, or a function `(b,d)->w`.
- `p`: exponent used when `weighting=:persistence`.
- `normalize`: `:none` (default), `:l1`, `:l2`, or `:max`.

Notes:
- The discretization is by evaluation at grid centers (not exact pixel integrals).
- Empty barcodes yield an all-zero image.
"""
function persistence_image(bar;
                           xgrid=0:0.1:1,
                           ygrid=0:0.1:1,
                           sigma=0.1,
                           coords=:birth_persistence,
                           weighting=:persistence,
                           p=1,
                           normalize=:none,
                           differentiable::Bool=false,
                           threads::Bool = (Threads.nthreads() > 1))

    sigma isa Real && isfinite(sigma) && sigma > 0 ||
        throw(ArgumentError("persistence_image needs a finite positive bandwidth"))
    _check_barcode(bar)
    xg, yg = _image_grid(xgrid), _image_grid(ygrid)
    terms = [_image_term(bd, mult, coords, weighting, p) for (bd, mult) in bar if !iszero(mult)]

    if !differentiable
        pixels = zeros(Float64, length(yg), length(xg))
        _foreach_workchunk(length(xg); threads) do work, _
            for ix in work, (x, y, w) in terms
                dx2 = _image_squared_offset(x, xg[ix], sigma)
                for iy in eachindex(yg)
                    dy2 = _image_squared_offset(y, yg[iy], sigma)
                    pixels[iy,ix] += w * exp(-0.5 * (dx2 + dy2))
                end
            end
        end
        _normalize_matrix!(pixels, normalize)
        return PersistenceImage1D(xg, yg, pixels)
    end

    # Keep the differentiable calculation free of array mutation.
    img = [sum((w * exp(-0.5 * (_image_squared_offset(x, xi, sigma) +
                                _image_squared_offset(y, yi, sigma)))
                for (x, y, w) in terms); init=0.0) for yi in yg, xi in xg]

    # Non-mutating normalization
    img = normalize == :none ? img :
          normalize == :l1  ? (sum(abs, img) > 0 ? img ./ sum(abs, img) : img) :
          normalize == :l2  ? (sqrt(sum(abs2, img)) > 0 ? img ./ sqrt(sum(abs2, img)) : img) :
          normalize == :max ? (maximum(abs, img) > 0 ? img ./ maximum(abs, img) : img) :
          error("unknown normalize=$normalize")

    return PersistenceImage1D(xg, yg, img)
end

"""
    feature_map(x; kind=:persistence_image, flatten=true, differentiable=false, kwargs...)

Compute a fixed-size numeric representation suitable for ML.

Currently supported:
- `x` is a barcode dictionary and `kind=:persistence_image`
- `x` is a `PersistenceImage1D`

If `flatten=true`, returns a vector in column-major order.
If `differentiable=true` and kind supports it, avoids mutation (Zygote-friendly).
"""
function feature_map(x;
                     kind::Symbol = :persistence_image,
                     flatten::Bool = true,
                     differentiable::Bool = false,
                     kwargs...)
    mat = if x isa PersistenceImage1D
        x.values
    elseif kind == :persistence_image
        persistence_image(x; differentiable=differentiable, kwargs...).values
    else
        error("unsupported feature_map kind=$kind for input $(typeof(x))")
    end
    return flatten ? vec(mat) : mat
end

"""
    feature_vector(x; kwargs...)

Alias for `feature_map(x; flatten=true, ...)`.
"""
feature_vector(x; kwargs...) = feature_map(x; flatten=true, kwargs...)


"""
    persistence_silhouette(bar; tgrid, weighting=:persistence, p=1, normalize=true)

Compute a persistence silhouette for a 1D barcode.

A silhouette is the weighted average (by default, persistence weights) of the
tent functions associated to each interval. If `normalize=true`, the output is
divided by the total weight, so the result is scale-stable.

This is a standard 1D functional summary, distinct from landscapes:
- landscapes take successive maxima of tents (layered max),
- silhouettes average tents (weighted sum / average).
"""
function persistence_silhouette(
    bar;
    tgrid,
    weighting=:persistence,
    p::Real=1,
    normalize::Bool=true
)::Vector{Float64}
    tg = _clean_tgrid(tgrid)
    out = zeros(Float64, length(tg))
    denom = 0.0

    for (bd, mult) in bar
        iszero(_barcode_multiplicity(mult)) && continue
        b0, d0 = bd
        _finite_feature_interval(b0,d0)
        b = _feature_coordinate(b0)
        d = _feature_coordinate(d0)
        d > b || continue

        w = float(mult) * _interval_weight(weighting, b0, d0; p=p)
        w == 0.0 && continue

        denom += w
        for it in eachindex(tg)
            out[it] += w * _tent_value(b, d, tg[it])
        end
    end

    if normalize && denom > 0.0
        out ./= denom
    end
    return out
end

"""
    barcode_entropy(bar; normalize=true, base=exp(1), weighting=:persistence, p=1) -> Float64

Compute "persistent entropy" for a barcode.

We interpret the barcode as a multiset of intervals. Each interval gets a
nonnegative weight `w_i` (by default, persistence^p). We normalize to a
probability distribution and return Shannon entropy.

- `normalize=true` divides by `log(n_intervals)` (common in the literature),
  yielding values in [0, 1] when there are at least 2 intervals.
- `base` must be finite, positive and different from one. The default uses
  the natural logarithm.
"""
function barcode_entropy(
    bar;
    normalize::Bool=true,
    base::Real=exp(1),
    weighting=:persistence,
    p::Real=1
)::Float64
    base = _numerical_feature_scalar(float(base))
    isfinite(base) && base > 0 && base != 1 ||
        throw(ArgumentError("entropy base must be positive, finite and different from one"))

    tot = 0.0
    n = 0
    ws = Vector{Tuple{Float64, Int}}()

    for (bd, mult) in bar
        iszero(_barcode_multiplicity(mult)) && continue
        b, d = bd
        _finite_feature_interval(b,d)
        d > b || continue

        w = _interval_weight(weighting, b, d; p=p)
        w = max(w, 0.0)
        w == 0.0 && continue

        push!(ws, (w, mult))
        tot += w * float(mult)
        n += mult
    end

    (tot > 0.0 && n > 0) || return 0.0

    invlogbase = 1.0 / log(base)
    H = 0.0
    for (w, mult) in ws
        p_i = w / tot
        H -= float(mult) * p_i * (log(p_i) * invlogbase)
    end

    if normalize && n > 1
        H /= (log(float(n)) * invlogbase)
    end
    return H
end

"""
    barcode_summary(bar; normalize_entropy=true) -> NamedTuple

Summary statistics for a 1D barcode. Intended for quick diagnostics and
lightweight ML features.

Returns a NamedTuple with fields:
- `n_intervals`
- `total_persistence`
- `max_persistence`
- `mean_persistence`
- `l2_persistence`
- `entropy`
"""
function barcode_summary(bar; normalize_entropy::Bool=true)
    n = 0
    total = 0.0
    maxp = 0.0
    sumsq = 0.0

    for (bd, mult) in bar
        iszero(_barcode_multiplicity(mult)) && continue
        b, d = bd
        _finite_feature_interval(b,d)
        d > b || continue

        pers = _persistence_length(b,d)
        n += mult
        total += float(mult) * pers
        maxp = max(maxp, pers)
        sumsq += float(mult) * pers * pers
    end

    meanp = (n > 0) ? (total / float(n)) : 0.0
    l2p = sqrt(sumsq)
    ent = barcode_entropy(bar; normalize=normalize_entropy)

    return (n_intervals=n,
            total_persistence=total,
            max_persistence=maxp,
            mean_persistence=meanp,
            l2_persistence=l2p,
            entropy=ent)
end

const _DEFAULT_BARCODE_SUMMARY_FIELDS =
    (:n_intervals, :total_persistence, :max_persistence, :mean_persistence, :l2_persistence, :entropy)

function _barcode_summary_vector(bar; fields=_DEFAULT_BARCODE_SUMMARY_FIELDS, normalize_entropy::Bool=true)
    nt = barcode_summary(bar; normalize_entropy=normalize_entropy)
    return Float64[float(getproperty(nt, f)) for f in fields]
end

# Flatten a PersistenceLandscape1D to a single feature vector.
# Convention: k-major ordering, i.e.
#   [L_1(t1), ..., L_1(tN), L_2(t1), ..., L_2(tN), ...]
function _landscape_feature_vector(pl::PersistenceLandscape1D)::Vector{Float64}
    kmax, nt = size(pl.values)
    out = Vector{Float64}(undef, kmax * nt)
    idx = 1
    for k in 1:kmax
        for it in 1:nt
            out[idx] = pl.values[k, it]
            idx += 1
        end
    end
    return out
end

# Flatten a PersistenceImage1D to a single feature vector.
# Convention: y-major ordering, with x varying fastest:
#   [row1(x1..xN), row2(x1..xN), ...]
function _image_feature_vector(PI::PersistenceImage1D)::Vector{Float64}
    ny, nx = size(PI.values)
    out = Vector{Float64}(undef, nx * ny)
    idx = 1
    for iy in 1:ny
        for ix in 1:nx
            out[idx] = PI.values[iy, ix]
            idx += 1
        end
    end
    return out
end

# Typed explicit slice specs for stable statistics pipelines.
#
# `values === nothing` means endpoint indices are used (index barcode mode).
# Numeric endpoint values retain exact rational/algebraic coordinates.
@inline _to_int_vec(v::Vector{Int}) = v
@inline _to_int_vec(v::AbstractVector{<:Integer}) = Int.(v)

# Parse slice specs at API boundaries.
# Supported inputs:
# - chain::Vector{Int}
# - NamedTuple/struct with fields (chain, [values], [weight])
# - Tuple (chain, [values], [weight])
function _parse_slice_spec(spec; default_weight::Real = 1.0, weight_fn = nothing)
    chain = nothing
    values = nothing
    w = default_weight

    if spec isa AbstractVector{<:Integer}
        chain = spec
    elseif spec isa SliceSpec
        chain = spec.chain
        values = spec.values
        w = spec.weight
    elseif spec isa Tuple
        length(spec) >= 1 || error("_parse_slice_spec: tuple slice spec must have at least a chain")
        chain = spec[1]
        length(spec) >= 2 && (values = spec[2])
        length(spec) >= 3 && (w = spec[3])
    else
        hasproperty(spec, :chain) || error("_parse_slice_spec: unrecognized slice spec (missing :chain field)")
        chain = getproperty(spec, :chain)
        hasproperty(spec, :values) && (values = getproperty(spec, :values))
        if hasproperty(spec, :weight)
            w = getproperty(spec, :weight)
        elseif weight_fn !== nothing && hasproperty(spec, :dir)
            w = weight_fn(spec)
        end
    end

    chain isa AbstractVector{<:Integer} || error("_parse_slice_spec: slice chain must be an integer vector")
    chain_vec = chain isa Vector{Int} ? chain : collect(Int, chain)
    return (chain = chain_vec, values = values, weight = float(w))
end

const _SliceValues = Union{Nothing,Vector{Int},Vector{Float64},Vector{Rational{BigInt}},Vector{AlgebraicReal}}

@inline function _normalize_slice_values(v)::_SliceValues
    if v === nothing
        return nothing
    elseif v isa AbstractVector && all(x -> x isa Real, v) &&
           (eltype(v) <: AlgebraicReal || any(x -> x isa AlgebraicReal, v))
        return AlgebraicReal.(v)
    elseif v isa AbstractVector && all(x -> x isa Real, v) &&
           (eltype(v) <: Union{Rational,BigFloat} ||
            any(x -> x isa Union{Rational,BigFloat} || x isa Integer && !(typemin(Int) <= x <= typemax(Int)), v) ||
            (any(x -> x isa Integer, v) && any(x -> x isa AbstractFloat, v)))
        return _binary_rational.(v)
    elseif _values_are_int_vector(v)
        return (v isa Vector{Int}) ? copy(v) : collect(Int, v)
    elseif v isa AbstractVector{<:Real}
        return (v isa Vector{Float64}) ? copy(v) : Float64[float(x) for x in v]
    elseif v isa AbstractVector && all(x -> x isa Real, v)
        return Float64[float(x) for x in v]
    end
    throw(ArgumentError("collect_slices: unsupported values payload type $(typeof(v))"))
end

function _slice_mode_from_vals(vals::Vector{_SliceValues})::Symbol
    n_none = 0
    n_int = 0
    n_float = 0
    n_exact = 0
    for v in vals
        if v === nothing
            n_none += 1
        elseif v isa Vector{Int}
            n_int += 1
        elseif v isa Vector{Float64}
            n_float += 1
        elseif v isa Union{Vector{AlgebraicReal},Vector{Rational{BigInt}}}
            n_exact += 1
        else
            throw(ArgumentError("collect_slices: unsupported values payload type $(typeof(v))"))
        end
    end
    n = length(vals)
    if n_none == n
        return :none
    elseif n_int == n
        return :int
    elseif n_float == n
        return :float
    elseif (n_int + n_float + n_exact) == n
        return :real
    end
    throw(ArgumentError("collect_slices: mixed values modes (some with values, some without) are not supported in typed mode"))
end

function _collect_slices_none(chains::Vector{Vector{Int}}, weights::Vector{Float64})
    out = Vector{SliceSpec{Float64,Nothing}}(undef, length(chains))
    @inbounds for i in eachindex(chains)
        out[i] = SliceSpec{Float64,Nothing}(chains[i], nothing, weights[i])
    end
    return out
end

function _collect_slices_int(chains::Vector{Vector{Int}}, vals::Vector{_SliceValues}, weights::Vector{Float64})
    out = Vector{SliceSpec{Float64,Vector{Int}}}(undef, length(chains))
    @inbounds for i in eachindex(chains)
        vi = vals[i]
        vi === nothing && throw(ArgumentError("collect_slices(values_mode=:int): values[$i] is missing"))
        if vi isa Vector{Int}
            out[i] = SliceSpec{Float64,Vector{Int}}(chains[i], copy(vi), weights[i])
        elseif _values_are_int_vector(vi)
            out[i] = SliceSpec{Float64,Vector{Int}}(chains[i], round.(Int, vi), weights[i])
        else
            throw(ArgumentError("collect_slices(values_mode=:int): values[$i] is not integer-valued"))
        end
    end
    return out
end

function _collect_slices_float(chains::Vector{Vector{Int}}, vals::Vector{_SliceValues}, weights::Vector{Float64})
    out = Vector{SliceSpec{Float64,Vector{Float64}}}(undef, length(chains))
    @inbounds for i in eachindex(chains)
        vi = vals[i]
        vi === nothing && throw(ArgumentError("collect_slices(values_mode=:float): values[$i] is missing"))
        out[i] = SliceSpec{Float64,Vector{Float64}}(chains[i], Float64.(vi), weights[i])
    end
    return out
end

function _collect_slices_real(chains::Vector{Vector{Int}}, vals::Vector{_SliceValues}, weights::Vector{Float64})
    T = any(v -> v isa Vector{AlgebraicReal}, vals) ? AlgebraicReal :
        any(v -> v isa Union{Vector{Int},Vector{Rational{BigInt}}}, vals) ? Rational{BigInt} : Float64
    out = Vector{SliceSpec{Float64,Vector{T}}}(undef, length(chains))
    @inbounds for i in eachindex(chains)
        vi = vals[i]
        vi === nothing && throw(ArgumentError("collect_slices(values_mode=:real): values[$i] is missing"))
        out[i] = SliceSpec{Float64,Vector{T}}(chains[i], T.(vi), weights[i])
    end
    return out
end

"""
    collect_slices(slices; default_weight=1.0, values=nothing, values_mode=:auto, weight_fn=nothing)

Normalize boundary slice specs into a concrete, type-stable `Vector{SliceSpec}`.

`values_mode` options:
- `:auto`  infer from input (all `nothing`, all integer vectors, or all numeric vectors),
- `:none`  force index-mode slices (`values = nothing`),
- `:int`   force integer-valued endpoints,
- `:real`  preserve rational/algebraic endpoints and promote mixed numeric inputs exactly,
- `:float` force floating-point endpoints.
"""
function collect_slices(slices::AbstractVector;
                        default_weight::Real=1.0,
                        values=nothing,
                        values_mode::Symbol=:auto,
                        weight_fn=nothing)
    n = length(slices)
    chains = Vector{Vector{Int}}(undef, n)
    vals = Vector{_SliceValues}(undef, n)
    weights = Vector{Float64}(undef, n)

    has_values_override = values !== nothing
    if has_values_override
        (values isa AbstractVector && length(values) == n) ||
            throw(ArgumentError("collect_slices: values must be a vector of length length(slices) or nothing"))
    end

    @inbounds for i in 1:n
        chain, spec_vals, w = _parse_slice_spec(slices[i]; default_weight=default_weight, weight_fn=weight_fn)
        chains[i] = chain
        vals[i] = _normalize_slice_values(has_values_override ? values[i] : spec_vals)
        weights[i] = w
    end

    mode = values_mode
    if mode == :auto
        mode = _slice_mode_from_vals(vals)
    elseif mode == :index
        mode = :none
    elseif !(mode in (:none, :int, :float, :real))
        throw(ArgumentError("collect_slices: values_mode must be :auto, :none, :int, :real, :float, or :index"))
    end

    if mode == :none
        return _collect_slices_none(chains, weights)
    elseif mode == :int
        return _collect_slices_int(chains, vals, weights)
    elseif mode == :real
        return _collect_slices_real(chains, vals, weights)
    else
        return _collect_slices_float(chains, vals, weights)
    end
end

# Generic iterable boundary: force materialization once at the boundary.
collect_slices(slices_iter; kwargs...) = collect_slices(collect(slices_iter); kwargs...)

# Already typed fast-path.
collect_slices(slices::AbstractVector{<:SliceSpec}; kwargs...) = slices

# Convenience for exact-slice family outputs returning NamedTuple with a :slices field.
collect_slices(x::NamedTuple; kwargs...) =
    hasproperty(x, :slices) ? collect_slices(getproperty(x, :slices); kwargs...) :
    throw(ArgumentError("collect_slices: expected NamedTuple with :slices"))

const SLICE_SPEC_SCHEMA_VERSION = 1

"""
    save_slices_json(path, slices; kwargs...) -> path

Serialize typed slice specs as JSON for reproducible statistics workflows.

Exact endpoints use the same rational/minimal-polynomial coordinate records
owned by `Serialization`; no floating approximation enters their saved values.
"""
function save_slices_json(path::AbstractString, slices; kwargs...)
    specs = collect_slices(slices; kwargs...)
    mode = String(_slice_mode_from_vals(_SliceValues[_normalize_slice_values(s.values) for s in specs]))
    rows = Vector{Dict{String,Any}}(undef, length(specs))
    @inbounds for i in eachindex(specs)
        s = specs[i]
        rows[i] = Dict(
            "chain" => s.chain,
            "values" => s.values === nothing ? nothing : s.values,
            "weight" => float(s.weight),
        )
        if s.values !== nothing && !(eltype(s.values) <: Integer)
            Serialization._store_coordinate_vector!(rows[i], "values", s.values)
        end
    end
    obj = Dict(
        "kind" => "slice_specs",
        "schema_version" => SLICE_SPEC_SCHEMA_VERSION,
        "values_mode" => mode,
        "slices" => rows,
    )
    open(path, "w") do io
        JSON3.write(io, obj; allow_inf=true, indent=2)
    end
    return path
end

"""
    load_slices_json(path; values_mode=:auto) -> Vector{SliceSpec}

Load typed slice specs from JSON created by `save_slices_json`.
"""
function load_slices_json(path::AbstractString; values_mode::Symbol=:auto)
    obj = open(JSON3.read, path)
    kind = haskey(obj, "kind") ? String(obj["kind"]) : ""
    kind == "slice_specs" || throw(ArgumentError("load_slices_json: unsupported kind $(kind)"))
    ver = haskey(obj, "schema_version") ? Int(obj["schema_version"]) : 0
    ver == SLICE_SPEC_SCHEMA_VERSION || throw(ArgumentError("load_slices_json: unsupported schema_version $(ver)"))
    rows = haskey(obj, "slices") ? obj["slices"] : Any[]
    spec_rows = Vector{NamedTuple{(:chain,:values,:weight),Tuple{Vector{Int},_SliceValues,Float64}}}(undef, length(rows))
    @inbounds for i in eachindex(rows)
        r = rows[i]
        chain = haskey(r, "chain") ? Vector{Int}(Int.(collect(r["chain"]))) : Int[]
        vals = haskey(r, "values") ? r["values"] : nothing
        vals2 = if haskey(r, "exact_values")
            vals === nothing && throw(ArgumentError("load_slices_json: exact_values requires an empty numeric values array"))
            _normalize_slice_values(Serialization._coordinate_vector_from_obj(vals, r["exact_values"]))
        else
            vals === nothing ? nothing : _normalize_slice_values(collect(vals))
        end
        w = haskey(r, "weight") ? float(r["weight"]) : 1.0
        spec_rows[i] = (chain=chain, values=vals2, weight=w)
    end
    mode = if values_mode == :auto
        haskey(obj, "values_mode") ? Symbol(String(obj["values_mode"])) : :auto
    else
        values_mode
    end
    mode == :index && (mode = :none)
    return collect_slices(spec_rows; values_mode=mode)
end

function _matching_distance_approx_specs(
    M::PModule{K},
    N::PModule{K},
    slices::AbstractVector{<:SliceSpec{<:Real,Nothing}},
)::Float64 where {K}
    best = 0.0
    @inbounds for spec in slices
        isempty(spec.chain) && continue
        bM = slice_barcode(M, spec.chain; values=nothing)
        bN = slice_barcode(N, spec.chain; values=nothing)
        best = max(best, float(spec.weight) * bottleneck_distance(bM, bN))
    end
    return best
end

function _matching_distance_approx_specs(
    M::PModule{K},
    N::PModule{K},
    slices::AbstractVector{<:SliceSpec{<:Real,<:AbstractVector{<:Integer}}},
)::Float64 where {K}
    best = 0.0
    @inbounds for spec in slices
        isempty(spec.chain) && continue
        bM = slice_barcode(M, spec.chain; values=spec.values)
        bN = slice_barcode(N, spec.chain; values=spec.values)
        best = max(best, float(spec.weight) * bottleneck_distance(bM, bN))
    end
    return best
end

function _matching_distance_approx_specs(
    M::PModule{K},
    N::PModule{K},
    slices::AbstractVector{<:SliceSpec{<:Real,<:AbstractVector{<:Real}}},
)::Float64 where {K}
    best = 0.0
    @inbounds for spec in slices
        isempty(spec.chain) && continue
        bM = slice_barcode(M, spec.chain; values=spec.values)
        bN = slice_barcode(N, spec.chain; values=spec.values)
        best = max(best, float(spec.weight) * bottleneck_distance(bM, bN))
    end
    return best
end

const _EMPTY_CHAIN_POOL = Int[]
const _PooledChainSlice = SubArray{Int,1,Vector{Int},Tuple{UnitRange{Int}},true}

struct _PooledChainRows <: AbstractVector{_PooledChainSlice}
    pool::Vector{Int}
    start::Vector{Int}
    len::Vector{Int}
end

"""
    CompiledSlicePlan

Precompiled slice geometry for repeated `slice_barcodes`/distance queries on a fixed
encoding map and sampling configuration.
"""
struct CompiledSlicePlan{T<:Real}
    dirs::Vector{Vector{T}}
    offs::Vector{Vector{T}}
    weights::Matrix{Float64}
    chain_pool::Vector{Int}
    chain_start::Vector{Int}
    chain_len::Vector{Int}
    chains::_PooledChainRows
    vals_pool::Vector{T}
    vals_start::Vector{Int}
    vals_len::Vector{Int}
    nd::Int
    no::Int
end

@inline Base.size(rows::_PooledChainRows) = (length(rows.start),)
@inline Base.length(rows::_PooledChainRows) = length(rows.start)
@inline Base.IndexStyle(::Type{<: _PooledChainRows}) = IndexLinear()
@inline function Base.getindex(rows::_PooledChainRows, idx::Int)
    s = rows.start[idx]
    l = rows.len[idx]
    return l == 0 ? @view(_EMPTY_CHAIN_POOL[1:0]) : @view(rows.pool[s:(s + l - 1)])
end

@inline _plan_chain(plan::CompiledSlicePlan, idx::Int) = plan.chains[idx]
@inline function _plan_vals(plan::CompiledSlicePlan, idx::Int)
    s = plan.vals_start[idx]
    l = plan.vals_len[idx]
    return l == 0 ? @view(plan.vals_pool[1:0]) : @view(plan.vals_pool[s:(s + l - 1)])
end

@inline function _compiled_slice_plan(
    dirs::Vector{Vector{T}},
    offs::Vector{Vector{T}},
    W::Matrix{Float64},
    chain_pool::Vector{Int},
    chain_start::Vector{Int},
    chain_len::Vector{Int},
    vals_pool::Vector{T},
    vals_start::Vector{Int},
    vals_len::Vector{Int},
    nd::Int,
    no::Int,
) where {T<:Real}
    return CompiledSlicePlan(
        dirs,
        offs,
        W,
        chain_pool,
        chain_start,
        chain_len,
        _PooledChainRows(chain_pool, chain_start, chain_len),
        vals_pool,
        vals_start,
        vals_len,
        nd,
        no,
    )
end

function _compiled_slice_plan_from_vectors(
    dirs::Vector{Vector{T}},
    offs::Vector{Vector{T}},
    W::Matrix{Float64},
    chains::Vector{Vector{Int}},
    vals_tmp::Vector{Vector{T}},
    nd::Int,
    no::Int,
) where {T<:Real}
    ns = length(chains)
    chain_start = zeros(Int, ns)
    chain_len = zeros(Int, ns)
    vals_start = zeros(Int, ns)
    vals_len = zeros(Int, ns)

    total_chain = 0
    total_vals = 0
    @inbounds for idx in 1:ns
        lc = length(chains[idx])
        lv = length(vals_tmp[idx])
        chain_len[idx] = lc
        vals_len[idx] = lv
        if lc > 0
            chain_start[idx] = total_chain + 1
            total_chain += lc
        end
        if lv > 0
            vals_start[idx] = total_vals + 1
            total_vals += lv
        end
    end

    chain_pool = Vector{Int}(undef, total_chain)
    vals_pool = Vector{T}(undef, total_vals)
    @inbounds for idx in 1:ns
        lc = chain_len[idx]
        lc == 0 || copyto!(chain_pool, chain_start[idx], chains[idx], 1, lc)
        lv = vals_len[idx]
        lv == 0 || copyto!(vals_pool, vals_start[idx], vals_tmp[idx], 1, lv)
    end

    return _compiled_slice_plan(dirs, offs, W, chain_pool, chain_start, chain_len,
                                vals_pool, vals_start, vals_len, nd, no)
end

mutable struct _SliceChainCountState
    n::Int
end

@inline function (state::_SliceChainCountState)(::Int, ::Float64)
    state.n += 1
    return nothing
end

mutable struct _SliceChainFillState
    chain_pool::Vector{Int}
    vals_pool::Vector{Float64}
    chain_pos::Int
    vals_pos::Int
end

@inline function (state::_SliceChainFillState)(rid::Int, t::Float64)
    state.chain_pool[state.chain_pos] = rid
    state.vals_pool[state.vals_pos] = t
    state.chain_pos += 1
    state.vals_pos += 1
    return nothing
end

@inline function _slice_chain_count(
    pi,
    x0::Vector{Float64},
    dir::Vector{Float64},
    opts::InvariantOptions;
    locate_ws = nothing,
    kwargs...
)
    state = _SliceChainCountState(0)
    tail = _slice_chain_visit(pi, x0, dir, opts, state; locate_ws=locate_ws, kwargs...)
    return state.n, state.n + tail.removed
end

@inline function _slice_chain_fill!(
    chain_pool::Vector{Int},
    chain_start::Int,
    vals_pool::Vector{Float64},
    vals_start::Int,
    pi,
    x0::Vector{Float64},
    dir::Vector{Float64},
    opts::InvariantOptions;
    locate_ws = nothing,
    kwargs...
)
    state = _SliceChainFillState(chain_pool, vals_pool, chain_start, vals_start)
    tail = _slice_chain_visit(pi, x0, dir, opts, state; locate_ws=locate_ws, kwargs...)
    tail.removed && (vals_pool[state.vals_pos] = _sample_endpoint(tail))
    return nothing
end


mutable struct SlicePlanCache <: AbstractSlicePlanCache
    lock::ReentrantLock
    plans::Dict{_StructuralCacheKey,CompiledSlicePlan}
end

SlicePlanCache() = SlicePlanCache(ReentrantLock(), Dict{_StructuralCacheKey,CompiledSlicePlan}())

const _GLOBAL_SLICE_PLAN_CACHE = SlicePlanCache()

function clear_slice_plan_cache!(cache::SlicePlanCache = _GLOBAL_SLICE_PLAN_CACHE)
    Base.lock(cache.lock)
    try
        empty!(cache.plans)
    finally
        Base.unlock(cache.lock)
    end
    return nothing
end

"""
    SliceModuleCache(M)

Module-specific cache wrapper used by `run_invariants` and compiled-plan
surfaces. The cache stores packed per-plan barcode grids so repeated distance,
kernel, and feature queries on the same `(module, plan)` reuse slice barcodes.
"""
struct SliceBarcodeCacheKey
    plan_id::UInt
    value_mode::Symbol
end

struct SliceLandscapeCacheKey
    plan_id::UInt
    kmax::Int
    tgrid_len::Int
    tgrid_hash::UInt
    tgrid_first::Float64
    tgrid_last::Float64
end

const _SampledBarcodes = Union{PackedBarcodeGrid{PackedFloatBarcode},
                              PackedBarcodeGrid{PackedBarcode{Rational{BigInt}}},
                              PackedBarcodeGrid{PackedBarcode{AlgebraicReal}}}

mutable struct SliceModuleCache{K,F<:AbstractCoeffField,MatT<:AbstractMatrix{K}}
    M::PModule{K,F,MatT}
    lock::ReentrantLock
    packed_plan_barcodes::Dict{SliceBarcodeCacheKey,_SampledBarcodes}
    landscape_plan_features::Dict{SliceLandscapeCacheKey,Vector{Vector{Float64}}}
end

"""
    SliceModulePairCache(A, B)

Pair cache for two modules sharing one compiled slice plan.
"""
struct SliceModulePairCache{CA<:SliceModuleCache,CB<:SliceModuleCache}
    A::CA
    B::CB
end

const _GLOBAL_SLICE_MODULE_CACHE_LOCK = ReentrantLock()
const _GLOBAL_SLICE_MODULE_CACHE = IdDict{Any,SliceModuleCache}()

function clear_slice_module_cache!()
    Base.lock(_GLOBAL_SLICE_MODULE_CACHE_LOCK)
    try
        empty!(_GLOBAL_SLICE_MODULE_CACHE)
    finally
        Base.unlock(_GLOBAL_SLICE_MODULE_CACHE_LOCK)
    end
    return nothing
end

function module_cache(M::PModule{K,F,MatT}) where {K,F<:AbstractCoeffField,MatT<:AbstractMatrix{K}}
    Base.lock(_GLOBAL_SLICE_MODULE_CACHE_LOCK)
    try
        cache = get(_GLOBAL_SLICE_MODULE_CACHE, M, nothing)
        if cache === nothing
            cache = SliceModuleCache{K,F,MatT}(
                M,
                ReentrantLock(),
                Dict{SliceBarcodeCacheKey,_SampledBarcodes}(),
                Dict{SliceLandscapeCacheKey,Vector{Vector{Float64}}}(),
            )
            _GLOBAL_SLICE_MODULE_CACHE[M] = cache
        end
        return cache::SliceModuleCache{K,F,MatT}
    finally
        Base.unlock(_GLOBAL_SLICE_MODULE_CACHE_LOCK)
    end
end

@inline module_cache(A::PModule, B::PModule) = SliceModulePairCache(module_cache(A), module_cache(B))

@inline _slice_plan_barcode_key(plan::CompiledSlicePlan) =
    SliceBarcodeCacheKey(UInt(objectid(plan)), :t)

@inline function _slice_plan_landscape_key(
    plan::CompiledSlicePlan,
    tgrid::AbstractVector{Float64},
    kmax::Int,
)
    n = length(tgrid)
    first_t = n == 0 ? NaN : tgrid[1]
    last_t = n == 0 ? NaN : tgrid[end]
    return SliceLandscapeCacheKey(
        UInt(objectid(plan)),
        kmax,
        n,
        _tgrid_cache_hash(tgrid),
        first_t,
        last_t,
    )
end

function _slice_barcodes_plan_packed_uncached(
    M::PModule{K},
    plan::CompiledSlicePlan{T};
    threads::Bool = (Threads.nthreads() > 1),
) where {K,T}
    ns = plan.nd * plan.no
    bars = _packed_grid_undef(PackedBarcode{T}, plan.nd, plan.no)
    max_chain = isempty(plan.chain_len) ? 0 : maximum(plan.chain_len)
    if max_chain == 0
        @inbounds for idx in 1:ns
            bars[idx] = PackedBarcode{T}(EndpointPair{T}[], Int[])
        end
        return bars
    end

    build_cache!(M.Q; cover=true, updown=true)
    cc = _get_cover_cache(M.Q)
    nQ = nvertices(M.Q)
    use_array_memo = _use_array_memo(nQ)

    _foreach_workchunk(ns; threads=threads) do work, _
        local memo, rank_work, plan_idx, chain, vals
        memo = use_array_memo ? _new_array_memo(K, nQ) : Dict{Tuple{Int,Int}, AbstractMatrix{K}}()
        rank_work = Matrix{Int}(undef, max_chain, max_chain)
        @inbounds for idx in work
            plan_idx = _plan_idx(plan.no, mod1(idx, plan.nd), div(idx - 1, plan.nd) + 1)
            chain = _plan_chain(plan, plan_idx)
            if isempty(chain)
                bars[idx] = PackedBarcode{T}(EndpointPair{T}[], Int[])
                continue
            end
            vals = _plan_vals(plan, plan_idx)
            bars[idx] = _slice_barcode_packed_with_workspace(
                M,
                chain,
                _slice_endpoints(chain, vals),
                cc,
                memo,
                rank_work,
            )
        end
    end
    return bars
end

function _slice_barcodes_plan_packed_cached(
    cache::SliceModuleCache,
    plan::CompiledSlicePlan;
    threads::Bool = (Threads.nthreads() > 1),
)
    key = _slice_plan_barcode_key(plan)
    Base.lock(cache.lock)
    try
        bars = get(cache.packed_plan_barcodes, key, nothing)
        bars === nothing || return bars
    finally
        Base.unlock(cache.lock)
    end

    bars = _slice_barcodes_plan_packed_uncached(cache.M, plan; threads=threads)

    Base.lock(cache.lock)
    try
        return get!(cache.packed_plan_barcodes, key, bars)
    finally
        Base.unlock(cache.lock)
    end
end

@inline function _slice_barcodes_plan_result_from_packed(
    bars::PackedBarcodeGrid,
    plan::CompiledSlicePlan;
    packed::Bool,
    cached_bars::Bool=false,
)
    # Results own their mutable storage. Only the module cache retains the
    # packed buffers. All callers may share a plan, including its coordinates.
    if packed && cached_bars
        owned = similar(bars.flat)
        for (i,b) in enumerate(bars.flat)
            owned[i] = PackedBarcode(copy(b.pairs),copy(b.mults))
        end
        bars = typeof(bars)(owned,plan.nd,plan.no)
    end
    return _slice_barcodes_result_from_packed(bars,copy(plan.weights),copy.(plan.dirs),
                                              copy.(plan.offs);packed)
end

"""
    SliceBarcodesResult

Typed owner-level result wrapper for sliced barcode families.

This stores:
- `barcodes`: the computed barcode collection, either dense or packed,
- `weights`: slice weights aligned with the barcode collection,
- `dirs`: the sampled slice directions,
- `offs`: the sampled slice offsets/basepoints.

Use semantic accessors such as [`slice_barcodes`](@ref), [`slice_weights`](@ref),
[`slice_directions`](@ref), [`slice_offsets`](@ref), and
[`packed_barcodes`](@ref) to inspect the result. The returned arrays can be
edited independently of the cached slice plan and other results. Prefer
`describe(result)` for cheap-first inspection before unpacking the full barcode
collection.
"""
struct SliceBarcodesResult{B,W,D,O}
    barcodes::B
    weights::W
    dirs::D
    offs::O
end

@inline _slice_barcodes_result(barcodes, weights, dirs, offs) =
    SliceBarcodesResult(barcodes, weights, dirs, offs)

@inline _slice_barcodes_result_without_geometry(barcodes, weights) =
    _slice_barcodes_result(barcodes, weights, Any[], Any[])

"""
    SliceFeaturesResult

Typed owner-level result wrapper for sliced feature workflows.

This stores:
- `features`: the aggregated feature payload,
- `weights`: the slice weights used for aggregation,
- `featurizer`: the chosen per-slice feature family,
- `aggregate`: the cross-slice aggregation mode.

Use [`slice_features`](@ref), [`slice_weights`](@ref), [`feature_kind`](@ref),
and [`feature_aggregate`](@ref) instead of reading fields directly. Prefer
`describe(result)` for cheap-first inspection before unpacking the feature
payload.
"""
struct SliceFeaturesResult{F,W,FT,AT}
    features::F
    weights::W
    featurizer::FT
    aggregate::AT
end

@inline _slice_features_result(features, weights; featurizer, aggregate) =
    SliceFeaturesResult(features, weights, featurizer, aggregate)

@inline function _slice_barcodes_result_from_packed(
    bars,
    weights::AbstractMatrix{Float64},
    dirs,
    offs;
    packed::Bool,
)
    if packed
        return _slice_barcodes_result(bars, weights, dirs, offs)
    end
    dicts = [_barcode_from_packed(bars[i,j]) for i in axes(weights,1), j in axes(weights,2)]
    return _slice_barcodes_result(dicts, weights, dirs, offs)
end

@inline function _slice_barcodes_plan_result_uncached(
    M::PModule{K},
    plan::CompiledSlicePlan;
    packed::Bool = false,
    threads::Bool = (Threads.nthreads() > 1),
) where {K}
    bars = _slice_barcodes_plan_packed_uncached(M, plan; threads=threads)
    return _slice_barcodes_plan_result_from_packed(bars, plan; packed=packed)
end

"""
    SliceBarcodesTask(; packed=false, threads=Threads.nthreads() > 1)

Task descriptor for `run_invariants(plan, module_cache, task)` that computes
slice barcodes on a compiled plan.
"""
Base.@kwdef struct SliceBarcodesTask
    packed::Bool = false
    threads::Bool = (Threads.nthreads() > 1)
end

"""
    SliceDistanceTask(; ...)

Task descriptor for per-slice distance aggregation over a compiled plan.
"""
Base.@kwdef struct SliceDistanceTask{F,NT,AT}
    dist_fn::F = bottleneck_distance
    dist_kwargs::NT = NamedTuple()
    weight_mode::Symbol = :integrate
    agg::AT = :mean
    agg_p::Float64 = 2.0
    agg_norm::Float64 = 1.0
    threads::Bool = (Threads.nthreads() > 1)
end

"""
    SliceKernelTask(; ...)

Task descriptor for sliced kernel aggregation over a compiled plan.
"""
Base.@kwdef struct SliceKernelTask{KT,GT}
    kind::KT = :bottleneck_gaussian
    sigma::Float64 = 1.0
    gamma::GT = nothing
    p::Float64 = 2.0
    q::Float64 = Inf
    tgrid = nothing
    tgrid_nsteps::Int = 401
    kmax::Int = 5
    threads::Bool = (Threads.nthreads() > 1)
end

# ----- UX layer: inspection, accessors, and validation -----------------------

"""
    SliceInvariantValidationSummary

Compact wrapper around a validation report produced by the `SliceInvariants`
`check_*` helpers.

Every wrapped report contains at least:
- `kind`: symbolic object kind
- `valid`: overall validation result
- `issues`: a tuple of human-readable validation issues
"""
struct SliceInvariantValidationSummary{R}
    report::R
end

"""
    slice_invariant_validation_summary(report) -> SliceInvariantValidationSummary

Wrap a raw validation report returned by the `SliceInvariants` UX-layer
`check_*` helpers in a compact display-oriented object.
"""
@inline slice_invariant_validation_summary(report::NamedTuple) = SliceInvariantValidationSummary(report)

@inline function _sliceinv_issue_report(
    kind::Symbol,
    valid::Bool;
    issues::AbstractVector{<:AbstractString}=String[],
    kwargs...,
)
    return (; kind, valid, issues=Tuple(String.(issues)), kwargs...)
end

@inline function _throw_invalid_sliceinvariants(fname::Symbol, issues::AbstractVector{<:AbstractString})
    msg = isempty(issues) ? "invalid object" : " - " * join(issues, "\n - ")
    Base.throw(ArgumentError(string(fname, ": validation failed\n", msg)))
end

function Base.show(io::IO, summary::SliceInvariantValidationSummary)
    r = summary.report
    print(io, "SliceInvariantValidationSummary(kind=", r.kind,
          ", valid=", r.valid,
          ", issues=", length(r.issues), ")")
end

function Base.show(io::IO, ::MIME"text/plain", summary::SliceInvariantValidationSummary)
    r = summary.report
    println(io, "SliceInvariantValidationSummary")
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

@inline _sliceinv_callable_label(f::Function) = string(f)
@inline _sliceinv_callable_label(f) = string(typeof(f))

@inline _sliceinv_point_kind(x::AbstractVector{<:Integer}) = :integer_vector
@inline _sliceinv_point_kind(x::AbstractVector{<:AbstractFloat}) = :float_vector
@inline _sliceinv_point_kind(x::AbstractVector{<:Real}) = :real_vector
@inline _sliceinv_point_kind(x::NTuple{N,<:Integer}) where {N} = :integer_tuple
@inline _sliceinv_point_kind(x::NTuple{N,<:AbstractFloat}) where {N} = :float_tuple
@inline _sliceinv_point_kind(x::NTuple{N,<:Real}) where {N} = :real_tuple
@inline _sliceinv_point_kind(x::Tuple) = all(v -> v isa Real, x) ? :real_tuple : :invalid
@inline _sliceinv_point_kind(::Any) = :invalid

@inline _sliceinv_point_length(x::AbstractVector) = length(x)
@inline _sliceinv_point_length(x::Tuple) = length(x)
@inline _sliceinv_point_length(::Any) = nothing

@inline _sliceinv_plan_ambient_dim(plan::CompiledSlicePlan) =
    !isempty(plan.dirs) ? length(first(plan.dirs)) :
    !isempty(plan.offs) ? length(first(plan.offs)) : 0

"""
    landscape_grid(pl)
    landscape_values(pl)
    landscape_layers(pl)

Cheap semantic accessors for a [`PersistenceLandscape1D`](@ref).

Use these before reading raw storage fields directly.
"""
@inline landscape_grid(pl::PersistenceLandscape1D) = pl.tgrid
@inline landscape_values(pl::PersistenceLandscape1D) = pl.values
@inline landscape_layers(pl::PersistenceLandscape1D)::Int = size(pl.values, 1)
@inline feature_dimension(pl::PersistenceLandscape1D)::Int = length(pl.values)

"""
    image_xgrid(PI)
    image_ygrid(PI)
    image_values(PI)

Cheap semantic accessors for a [`PersistenceImage1D`](@ref).

Use [`image_shape`](@ref) for the cheap shape summary and `image_values(PI)` when
you explicitly need the image matrix.
"""
@inline image_xgrid(PI::PersistenceImage1D) = PI.xgrid
@inline image_ygrid(PI::PersistenceImage1D) = PI.ygrid
@inline image_values(PI::PersistenceImage1D) = PI.values
@inline image_shape(PI::PersistenceImage1D) = size(PI.values)

"""
    plan_directions(plan)
    plan_offsets(plan)
    plan_weights(plan)

Cheap semantic accessors for a [`CompiledSlicePlan`](@ref).

Use these before reaching into the plan's internal fields directly.
"""
@inline plan_directions(plan::CompiledSlicePlan) = plan.dirs
@inline plan_offsets(plan::CompiledSlicePlan) = plan.offs
@inline plan_weights(plan::CompiledSlicePlan) = plan.weights
@inline nslices(plan::CompiledSlicePlan)::Int = plan.nd * plan.no
@inline total_weight(plan::CompiledSlicePlan)::Float64 = sum(plan.weights)
@inline plan_has_values(plan::CompiledSlicePlan)::Bool = any(>(0), plan.vals_len)
@inline plan_value_mode(::CompiledSlicePlan) = :t

"""
    slice_spec(plan, idx) -> SliceSpec

Return the `idx`-th explicit slice encoded by a compiled plan.

This is the canonical semantic accessor for recovering one weighted slice from a
[`CompiledSlicePlan`](@ref) without materializing the entire collection via
[`collect_slices`](@ref). After repeated labels have been removed, `values`
includes one extra endpoint computed from the last two original sample
times. `slice_chain` itself returns one time per recorded label.
"""
function slice_spec(plan::CompiledSlicePlan, idx::Int)
    1 <= idx <= nslices(plan) || throw(BoundsError(plan, idx))
    i = div(idx - 1, plan.no) + 1
    j = (idx - 1) % plan.no + 1
    return SliceSpec(
        Vector{Int}(_plan_chain(plan, idx));
        values=collect(_plan_vals(plan, idx)),
        weight=plan.weights[i, j],
    )
end

"""
    slice_barcodes(result)
    slice_weights(result)
    slice_directions(result)
    slice_offsets(result)
    packed_barcodes(result)

Semantic accessors for a [`SliceBarcodesResult`](@ref).

`packed_barcodes(result)` returns the stored packed barcode grid when the result
was computed in packed mode and `nothing` otherwise.
"""
@inline slice_barcodes(result::SliceBarcodesResult) = result.barcodes
@inline slice_weights(result::SliceBarcodesResult) = result.weights
@inline slice_directions(result::SliceBarcodesResult) = result.dirs
@inline slice_offsets(result::SliceBarcodesResult) = result.offs
@inline packed_barcodes(result::SliceBarcodesResult) =
    result.barcodes isa PackedBarcodeGrid ? result.barcodes : nothing

"""
    slice_features(result)
    slice_weights(result)
    feature_kind(result)
    feature_aggregate(result)

Semantic accessors for a [`SliceFeaturesResult`](@ref).
"""
@inline slice_features(result::SliceFeaturesResult) = result.features
@inline slice_weights(result::SliceFeaturesResult) = result.weights
@inline feature_kind(result::SliceFeaturesResult) = result.featurizer
@inline feature_aggregate(result::SliceFeaturesResult) = result.aggregate

"""
    cached_barcode_plan_count(cache)
    cached_landscape_plan_count(cache)

Cheap scalar cache inspectors for a [`SliceModuleCache`](@ref).
"""
@inline source_module(cache::SliceModuleCache) = cache.M
@inline left_cache(pair::SliceModulePairCache) = pair.A
@inline right_cache(pair::SliceModulePairCache) = pair.B
@inline cached_barcode_plan_count(cache::SliceModuleCache)::Int = length(cache.packed_plan_barcodes)
@inline cached_landscape_plan_count(cache::SliceModuleCache)::Int = length(cache.landscape_plan_features)

"""
    task_kind(task)
    task_threads(task)
    distance_function(task)
    kernel_kind(task)

Cheap semantic accessors for slice task descriptors.
"""
@inline task_kind(::SliceBarcodesTask) = :barcodes
@inline task_kind(::SliceDistanceTask) = :distance
@inline task_kind(::SliceKernelTask) = :kernel
@inline task_threads(task::Union{SliceBarcodesTask,SliceDistanceTask,SliceKernelTask}) = task.threads
@inline distance_function(task::SliceDistanceTask) = task.dist_fn
@inline kernel_kind(task::SliceKernelTask) = task.kind
@inline kernel_sigma(task::SliceKernelTask) = task.sigma

@inline _slice_barcodes_result_shape(result::SliceBarcodesResult) = size(slice_barcodes(result))
@inline _slice_barcodes_result_slice_count(result::SliceBarcodesResult)::Int = length(slice_weights(result))

@inline function _slice_features_result_shape(result::SliceFeaturesResult)
    feats = slice_features(result)
    return feats isa Number ? nothing : size(feats)
end

@inline _slice_features_result_slice_count(result::SliceFeaturesResult)::Int = length(slice_weights(result))

@inline function _sliceinv_describe(result::SliceBarcodesResult)
    return (;
        kind=:slice_barcodes_result,
        packed=!isnothing(packed_barcodes(result)),
        barcode_shape=_slice_barcodes_result_shape(result),
        weight_shape=size(slice_weights(result)),
        slice_count=_slice_barcodes_result_slice_count(result),
        ndirections=length(slice_directions(result)),
        noffsets=length(slice_offsets(result)),
        total_weight=sum(slice_weights(result)),
    )
end

@inline function _sliceinv_describe(result::SliceFeaturesResult)
    return (;
        kind=:slice_features_result,
        feature_kind=feature_kind(result),
        aggregate=feature_aggregate(result),
        scalar_output=slice_features(result) isa Number,
        feature_shape=_slice_features_result_shape(result),
        weight_shape=size(slice_weights(result)),
        slice_count=_slice_features_result_slice_count(result),
        total_weight=sum(slice_weights(result)),
    )
end

@inline function _sliceinv_describe(pl::PersistenceLandscape1D)
    return (;
        kind=:persistence_landscape_1d,
        grid_length=length(landscape_grid(pl)),
        landscape_layers=landscape_layers(pl),
        feature_dimension=feature_dimension(pl),
        t_range=isempty(pl.tgrid) ? nothing : (pl.tgrid[1], pl.tgrid[end]),
    )
end

@inline function _sliceinv_describe(PI::PersistenceImage1D)
    return (;
        kind=:persistence_image_1d,
        image_shape=image_shape(PI),
        feature_dimension=length(PI.values),
        x_range=isempty(PI.xgrid) ? nothing : (PI.xgrid[1], PI.xgrid[end]),
        y_range=isempty(PI.ygrid) ? nothing : (PI.ygrid[1], PI.ygrid[end]),
    )
end

@inline function _sliceinv_describe(plan::CompiledSlicePlan)
    return (;
        kind=:compiled_slice_plan,
        ambient_dim=_sliceinv_plan_ambient_dim(plan),
        ndirections=plan.nd,
        noffsets=plan.no,
        nslices=nslices(plan),
        total_weight=total_weight(plan),
        has_values=plan_has_values(plan),
        value_mode=plan_value_mode(plan),
    )
end

@inline function _sliceinv_describe(cache::SlicePlanCache)
    Base.lock(cache.lock)
    try
        plans = collect(values(cache.plans))
        return (;
            kind=:slice_plan_cache,
            cached_plans=length(plans),
            ambient_dims=Tuple(sort!(collect(Set(_sliceinv_plan_ambient_dim(plan) for plan in plans)))),
        )
    finally
        Base.unlock(cache.lock)
    end
end

@inline function _sliceinv_describe(cache::SliceModuleCache)
    return (;
        kind=:slice_module_cache,
        source_module_type=typeof(source_module(cache)),
        poset_size=nvertices(source_module(cache).Q),
        cached_barcode_plans=cached_barcode_plan_count(cache),
        cached_landscape_plans=cached_landscape_plan_count(cache),
    )
end

@inline function _sliceinv_describe(pair::SliceModulePairCache)
    left = left_cache(pair)
    right = right_cache(pair)
    return (;
        kind=:slice_module_pair_cache,
        left_poset_size=nvertices(source_module(left).Q),
        right_poset_size=nvertices(source_module(right).Q),
        left_cached_barcode_plans=cached_barcode_plan_count(left),
        right_cached_barcode_plans=cached_barcode_plan_count(right),
        left_cached_landscape_plans=cached_landscape_plan_count(left),
        right_cached_landscape_plans=cached_landscape_plan_count(right),
    )
end

@inline function _sliceinv_describe(task::SliceBarcodesTask)
    return (;
        kind=:slice_barcodes_task,
        task_kind=task_kind(task),
        packed=task.packed,
        threads=task_threads(task),
    )
end

@inline function _sliceinv_describe(task::SliceDistanceTask)
    return (;
        kind=:slice_distance_task,
        task_kind=task_kind(task),
        distance_function=_sliceinv_callable_label(distance_function(task)),
        weight_mode=task.weight_mode,
        agg=task.agg === mean ? :mean : task.agg === maximum ? :max : task.agg,
        agg_p=task.agg_p,
        agg_norm=task.agg_norm,
        threads=task_threads(task),
    )
end

@inline function _sliceinv_describe(task::SliceKernelTask)
    return (;
        kind=:slice_kernel_task,
        task_kind=task_kind(task),
        kernel_kind=kernel_kind(task),
        sigma=kernel_sigma(task),
        gamma=task.gamma,
        p=task.p,
        q=task.q,
        kmax=task.kmax,
        tgrid_nsteps=task.tgrid_nsteps,
        threads=task_threads(task),
    )
end

describe(pl::PersistenceLandscape1D) = _sliceinv_describe(pl)
describe(PI::PersistenceImage1D) = _sliceinv_describe(PI)
describe(result::SliceBarcodesResult) = _sliceinv_describe(result)
describe(result::SliceFeaturesResult) = _sliceinv_describe(result)
describe(plan::CompiledSlicePlan) = _sliceinv_describe(plan)
describe(cache::SlicePlanCache) = _sliceinv_describe(cache)
describe(cache::SliceModuleCache) = _sliceinv_describe(cache)
describe(pair::SliceModulePairCache) = _sliceinv_describe(pair)
describe(task::SliceBarcodesTask) = _sliceinv_describe(task)
describe(task::SliceDistanceTask) = _sliceinv_describe(task)
describe(task::SliceKernelTask) = _sliceinv_describe(task)

function Base.show(io::IO, pl::PersistenceLandscape1D)
    d = _sliceinv_describe(pl)
    print(io, "PersistenceLandscape1D(k=", d.landscape_layers,
          ", ngrid=", d.grid_length, ")")
end

function Base.show(io::IO, ::MIME"text/plain", pl::PersistenceLandscape1D)
    d = _sliceinv_describe(pl)
    print(io, "PersistenceLandscape1D",
          "\n  landscape_layers = ", d.landscape_layers,
          "\n  grid_length = ", d.grid_length,
          "\n  feature_dimension = ", d.feature_dimension,
          "\n  t_range = ", d.t_range)
end

function Base.show(io::IO, PI::PersistenceImage1D)
    d = _sliceinv_describe(PI)
    print(io, "PersistenceImage1D(shape=", d.image_shape, ")")
end

function Base.show(io::IO, ::MIME"text/plain", PI::PersistenceImage1D)
    d = _sliceinv_describe(PI)
    print(io, "PersistenceImage1D",
          "\n  image_shape = ", d.image_shape,
          "\n  feature_dimension = ", d.feature_dimension,
          "\n  x_range = ", d.x_range,
          "\n  y_range = ", d.y_range)
end

function Base.show(io::IO, result::SliceBarcodesResult)
    d = _sliceinv_describe(result)
    print(io, "SliceBarcodesResult(shape=", d.barcode_shape,
          ", packed=", d.packed, ")")
end

function Base.show(io::IO, ::MIME"text/plain", result::SliceBarcodesResult)
    d = _sliceinv_describe(result)
    print(io, "SliceBarcodesResult",
          "\n  barcode_shape = ", d.barcode_shape,
          "\n  weight_shape = ", d.weight_shape,
          "\n  slice_count = ", d.slice_count,
          "\n  packed = ", d.packed,
          "\n  ndirections = ", d.ndirections,
          "\n  noffsets = ", d.noffsets,
          "\n  total_weight = ", d.total_weight)
end

function Base.show(io::IO, result::SliceFeaturesResult)
    d = _sliceinv_describe(result)
    print(io, "SliceFeaturesResult(kind=", d.feature_kind,
          ", aggregate=", d.aggregate, ")")
end

function Base.show(io::IO, ::MIME"text/plain", result::SliceFeaturesResult)
    d = _sliceinv_describe(result)
    print(io, "SliceFeaturesResult",
          "\n  feature_kind = ", d.feature_kind,
          "\n  aggregate = ", d.aggregate,
          "\n  scalar_output = ", d.scalar_output,
          "\n  feature_shape = ", d.feature_shape,
          "\n  weight_shape = ", d.weight_shape,
          "\n  slice_count = ", d.slice_count,
          "\n  total_weight = ", d.total_weight)
end

function Base.show(io::IO, plan::CompiledSlicePlan)
    d = _sliceinv_describe(plan)
    print(io, "CompiledSlicePlan(n=", d.ambient_dim,
          ", slices=", d.nslices,
          ", dirs=", d.ndirections,
          ", offsets=", d.noffsets, ")")
end

function Base.show(io::IO, ::MIME"text/plain", plan::CompiledSlicePlan)
    d = _sliceinv_describe(plan)
    print(io, "CompiledSlicePlan",
          "\n  ambient_dim = ", d.ambient_dim,
          "\n  ndirections = ", d.ndirections,
          "\n  noffsets = ", d.noffsets,
          "\n  nslices = ", d.nslices,
          "\n  total_weight = ", d.total_weight,
          "\n  has_values = ", d.has_values,
          "\n  value_mode = ", d.value_mode)
end

function Base.show(io::IO, cache::SlicePlanCache)
    d = _sliceinv_describe(cache)
    print(io, "SlicePlanCache(cached_plans=", d.cached_plans, ")")
end

function Base.show(io::IO, ::MIME"text/plain", cache::SlicePlanCache)
    d = _sliceinv_describe(cache)
    print(io, "SlicePlanCache",
          "\n  cached_plans = ", d.cached_plans,
          "\n  ambient_dims = ", d.ambient_dims)
end

function Base.show(io::IO, cache::SliceModuleCache)
    d = _sliceinv_describe(cache)
    print(io, "SliceModuleCache(poset_size=", d.poset_size,
          ", barcodes=", d.cached_barcode_plans,
          ", landscapes=", d.cached_landscape_plans, ")")
end

function Base.show(io::IO, ::MIME"text/plain", cache::SliceModuleCache)
    d = _sliceinv_describe(cache)
    print(io, "SliceModuleCache",
          "\n  source_module_type = ", d.source_module_type,
          "\n  poset_size = ", d.poset_size,
          "\n  cached_barcode_plans = ", d.cached_barcode_plans,
          "\n  cached_landscape_plans = ", d.cached_landscape_plans)
end

function Base.show(io::IO, pair::SliceModulePairCache)
    d = _sliceinv_describe(pair)
    print(io, "SliceModulePairCache(left=", d.left_poset_size,
          ", right=", d.right_poset_size, ")")
end

function Base.show(io::IO, ::MIME"text/plain", pair::SliceModulePairCache)
    d = _sliceinv_describe(pair)
    print(io, "SliceModulePairCache",
          "\n  left_poset_size = ", d.left_poset_size,
          "\n  right_poset_size = ", d.right_poset_size,
          "\n  left_cached_barcode_plans = ", d.left_cached_barcode_plans,
          "\n  right_cached_barcode_plans = ", d.right_cached_barcode_plans,
          "\n  left_cached_landscape_plans = ", d.left_cached_landscape_plans,
          "\n  right_cached_landscape_plans = ", d.right_cached_landscape_plans)
end

function Base.show(io::IO, task::SliceBarcodesTask)
    d = _sliceinv_describe(task)
    print(io, "SliceBarcodesTask(packed=", d.packed,
          ", threads=", d.threads, ")")
end

function Base.show(io::IO, ::MIME"text/plain", task::SliceBarcodesTask)
    d = _sliceinv_describe(task)
    print(io, "SliceBarcodesTask",
          "\n  packed = ", d.packed,
          "\n  threads = ", d.threads)
end

function Base.show(io::IO, task::SliceDistanceTask)
    d = _sliceinv_describe(task)
    print(io, "SliceDistanceTask(dist=", d.distance_function,
          ", agg=", d.agg,
          ", threads=", d.threads, ")")
end

function Base.show(io::IO, ::MIME"text/plain", task::SliceDistanceTask)
    d = _sliceinv_describe(task)
    print(io, "SliceDistanceTask",
          "\n  distance_function = ", d.distance_function,
          "\n  weight_mode = ", d.weight_mode,
          "\n  agg = ", d.agg,
          "\n  agg_p = ", d.agg_p,
          "\n  agg_norm = ", d.agg_norm,
          "\n  threads = ", d.threads)
end

function Base.show(io::IO, task::SliceKernelTask)
    d = _sliceinv_describe(task)
    print(io, "SliceKernelTask(kind=", d.kernel_kind,
          ", sigma=", d.sigma,
          ", threads=", d.threads, ")")
end

function Base.show(io::IO, ::MIME"text/plain", task::SliceKernelTask)
    d = _sliceinv_describe(task)
    print(io, "SliceKernelTask",
          "\n  kernel_kind = ", d.kernel_kind,
          "\n  sigma = ", d.sigma,
          "\n  gamma = ", d.gamma,
          "\n  p = ", d.p,
          "\n  q = ", d.q,
          "\n  kmax = ", d.kmax,
          "\n  tgrid_nsteps = ", d.tgrid_nsteps,
          "\n  threads = ", d.threads)
end

"""
    landscape_summary(pl) -> NamedTuple
    persistence_image_summary(PI) -> NamedTuple
    slice_plan_summary(plan) -> NamedTuple
    slice_cache_summary(cache) -> NamedTuple
    slice_pair_cache_summary(pair) -> NamedTuple
    slice_task_summary(task) -> NamedTuple
    slice_collection_summary(slices) -> NamedTuple

Owner-local cheap-first summaries for the `SliceInvariants` subsystem.

Use these before asking for raw slice collections, packed barcode grids, or
feature arrays.

# Example

```julia
using TamerOp

# Assume `pi` is an encoding map and `M`, `N` are modules on its region poset.
opts = TamerOp.Advanced.InvariantOptions(box=([0.0], [3.0]))

plan = TamerOp.Advanced.compile_slice_plan(
    pi, opts; directions=[[1.0]], offsets=[[0.0], [1.0]], tmin=0.0, tmax=3.0, nsteps=33
)
cache = TamerOp.Advanced.module_cache(M)
paircache = TamerOp.Advanced.module_cache(M, N)

TamerOp.describe(plan)
TamerOp.Advanced.slice_plan_summary(plan)
TamerOp.Advanced.run_invariants(plan, cache, TamerOp.Advanced.SliceBarcodesTask())
TamerOp.Advanced.run_invariants(plan, paircache, TamerOp.Advanced.SliceDistanceTask())
TamerOp.Advanced.slice_features(M, plan; featurizer=:landscape)
```
"""
@inline landscape_summary(pl::PersistenceLandscape1D) = describe(pl)
@inline persistence_image_summary(PI::PersistenceImage1D) = describe(PI)
@inline slice_plan_summary(plan::CompiledSlicePlan) = describe(plan)
@inline slice_cache_summary(cache::SlicePlanCache) = describe(cache)
@inline slice_cache_summary(cache::SliceModuleCache) = describe(cache)
@inline slice_pair_cache_summary(pair::SliceModulePairCache) = describe(pair)
@inline slice_task_summary(task::Union{SliceBarcodesTask,SliceDistanceTask,SliceKernelTask}) = describe(task)

function slice_collection_summary(slices)
    specs = collect_slices(slices)
    isempty(specs) && return (;
        kind=:slice_collection,
        nslices=0,
        values_mode=nothing,
        total_weight=0.0,
        max_chain_length=0,
    )
    values_modes = unique(
        values(spec) === nothing ? :index :
        (eltype(values(spec)) <: Integer ? :integer : :real)
        for spec in specs
    )
    return (;
        kind=:slice_collection,
        nslices=length(specs),
        values_mode=length(values_modes) == 1 ? only(values_modes) : Tuple(values_modes),
        total_weight=sum(float(weight(spec)) for spec in specs),
        max_chain_length=maximum(length(chain(spec)) for spec in specs),
    )
end

"""
    check_persistence_landscape(pl; throw=false) -> NamedTuple

Validate the structural contract of a [`PersistenceLandscape1D`](@ref).

This is the preferred explicit validator for hand-built landscape objects.
"""
function check_persistence_landscape(pl::PersistenceLandscape1D; throw::Bool=false)
    issues = String[]
    tg = landscape_grid(pl)
    vals = landscape_values(pl)

    size(vals, 2) == length(tg) ||
        push!(issues, "landscape values has $(size(vals, 2)) columns, expected $(length(tg)) from tgrid.")
    all(isfinite, tg) || push!(issues, "landscape grid must be finite.")
    all(isfinite, vals) || push!(issues, "landscape values must be finite.")
    any(<(0.0), vals) && push!(issues, "landscape values must be nonnegative.")
    length(tg) >= 2 || push!(issues, "landscape grid must contain at least two points.")
    all(diff(tg) .> 0.0) || push!(issues, "landscape grid must be strictly increasing.")
    if size(vals, 1) >= 2
        @inbounds for k in 1:(size(vals, 1) - 1), j in axes(vals, 2)
            vals[k + 1, j] <= vals[k, j] + 1e-12 || begin
                push!(issues, "landscape layers must be pointwise nonincreasing in k.")
                break
            end
        end
    end

    valid = isempty(issues)
    throw && !valid && _throw_invalid_sliceinvariants(:check_persistence_landscape, issues)
    return _sliceinv_issue_report(:persistence_landscape_1d, valid;
                                  grid_length=length(tg),
                                  landscape_layers=landscape_layers(pl),
                                  feature_dimension=feature_dimension(pl),
                                  issues=issues)
end

"""
    check_persistence_image(PI; throw=false) -> NamedTuple

Validate the structural contract of a [`PersistenceImage1D`](@ref).

This is the preferred explicit validator for hand-built persistence-image
objects.
"""
function check_persistence_image(PI::PersistenceImage1D; throw::Bool=false)
    issues = String[]
    xg = image_xgrid(PI)
    yg = image_ygrid(PI)
    vals = image_values(PI)

    size(vals) == (length(yg), length(xg)) ||
        push!(issues, "image values has size $(size(vals)), expected ($(length(yg)), $(length(xg))) from the grids.")
    all(isfinite, xg) || push!(issues, "xgrid must be finite.")
    all(isfinite, yg) || push!(issues, "ygrid must be finite.")
    all(isfinite, vals) || push!(issues, "image values must be finite.")
    any(<(0.0), vals) && push!(issues, "image values must be nonnegative.")
    length(xg) >= 1 || push!(issues, "xgrid must contain at least one point.")
    length(yg) >= 1 || push!(issues, "ygrid must contain at least one point.")
    !_increasing_grid(xg) && push!(issues, "xgrid must be strictly increasing.")
    !_increasing_grid(yg) && push!(issues, "ygrid must be strictly increasing.")

    valid = isempty(issues)
    throw && !valid && _throw_invalid_sliceinvariants(:check_persistence_image, issues)
    return _sliceinv_issue_report(:persistence_image_1d, valid;
                                  image_shape=image_shape(PI),
                                  feature_dimension=length(vals),
                                  issues=issues)
end

"""
    check_compiled_slice_plan(plan; throw=false) -> NamedTuple

Validate the structural contract of a compiled slice plan.

This is the preferred explicit validator before debugging malformed hand-built
plans or caches in notebooks.
"""
function check_compiled_slice_plan(plan::CompiledSlicePlan; throw::Bool=false)
    issues = String[]
    ns = nslices(plan)
    ambient = _sliceinv_plan_ambient_dim(plan)

    size(plan.weights) == (plan.nd, plan.no) ||
        push!(issues, "weights has size $(size(plan.weights)), expected ($(plan.nd), $(plan.no)).")
    length(plan.dirs) == plan.nd ||
        push!(issues, "expected $(plan.nd) directions, found $(length(plan.dirs)).")
    length(plan.offs) == plan.no ||
        push!(issues, "expected $(plan.no) offsets, found $(length(plan.offs)).")
    length(plan.chain_start) == ns ||
        push!(issues, "chain_start has length $(length(plan.chain_start)), expected $ns.")
    length(plan.chain_len) == ns ||
        push!(issues, "chain_len has length $(length(plan.chain_len)), expected $ns.")
    length(plan.vals_start) == ns ||
        push!(issues, "vals_start has length $(length(plan.vals_start)), expected $ns.")
    length(plan.vals_len) == ns ||
        push!(issues, "vals_len has length $(length(plan.vals_len)), expected $ns.")
    length(plan.chains) == ns ||
        push!(issues, "pooled chain rows has length $(length(plan.chains)), expected $ns.")

    @inbounds for (i, dir) in pairs(plan.dirs)
        length(dir) == ambient || push!(issues, "direction $i has length $(length(dir)), expected $ambient.")
        all(isfinite, dir) || push!(issues, "direction $i contains non-finite entries.")
    end
    @inbounds for (j, off) in pairs(plan.offs)
        length(off) == ambient || push!(issues, "offset $j has length $(length(off)), expected $ambient.")
        all(isfinite, off) || push!(issues, "offset $j contains non-finite entries.")
    end

    all(isfinite, plan.weights) || push!(issues, "weights must be finite.")
    any(<(0), plan.weights) && push!(issues, "weights must be nonnegative.")

    chain_pool_len = length(plan.chain_pool)
    vals_pool_len = length(plan.vals_pool)
    @inbounds for idx in eachindex(plan.chain_len)
        lc = plan.chain_len[idx]
        sc = plan.chain_start[idx]
        lc >= 0 || push!(issues, "chain_len[$idx] is negative.")
        if lc == 0
            sc == 0 || push!(issues, "chain_start[$idx] must be 0 when chain_len[$idx] == 0.")
        else
            1 <= sc <= chain_pool_len || push!(issues, "chain_start[$idx] is out of bounds.")
            sc + lc - 1 <= chain_pool_len || push!(issues, "chain row $idx exceeds chain_pool bounds.")
        end

        lv = plan.vals_len[idx]
        sv = plan.vals_start[idx]
        lv >= 0 || push!(issues, "vals_len[$idx] is negative.")
        if lv == 0
            sv == 0 || push!(issues, "vals_start[$idx] must be 0 when vals_len[$idx] == 0.")
        else
            1 <= sv <= vals_pool_len || push!(issues, "vals_start[$idx] is out of bounds.")
            sv + lv - 1 <= vals_pool_len || push!(issues, "value row $idx exceeds vals_pool bounds.")
            lv in (lc,lc+1) || push!(issues, "value row $idx must give one time per label and an optional terminal endpoint.")
        end
    end

    valid = isempty(issues)
    throw && !valid && _throw_invalid_sliceinvariants(:check_compiled_slice_plan, issues)
    return _sliceinv_issue_report(:compiled_slice_plan, valid;
                                  ambient_dim=ambient,
                                  ndirections=plan.nd,
                                  noffsets=plan.no,
                                  nslices=ns,
                                  total_weight=total_weight(plan),
                                  has_values=plan_has_values(plan),
                                  value_mode=plan_value_mode(plan),
                                  issues=issues)
end

"""
    check_slice_plan_cache(cache; throw=false) -> NamedTuple

Validate a [`SlicePlanCache`](@ref) by checking each cached compiled plan.
"""
function check_slice_plan_cache(cache::SlicePlanCache; throw::Bool=false)
    Base.lock(cache.lock)
    try
        reports = [check_compiled_slice_plan(plan; throw=false) for plan in values(cache.plans)]
        issues = String[]
        for (idx, report) in pairs(reports)
            report.valid || push!(issues, "cached plan $idx is invalid.")
        end
        valid = isempty(issues)
        throw && !valid && _throw_invalid_sliceinvariants(:check_slice_plan_cache, issues)
        return _sliceinv_issue_report(:slice_plan_cache, valid;
                                      cached_plans=length(reports),
                                      invalid_plans=count(report -> !report.valid, reports),
                                      issues=issues)
    finally
        Base.unlock(cache.lock)
    end
end

"""
    check_slice_module_cache(cache; throw=false) -> NamedTuple

Validate a module-side slice cache.
"""
function check_slice_module_cache(cache::SliceModuleCache; throw::Bool=false)
    issues = String[]
    M = source_module(cache)
    M isa PModule || push!(issues, "cache source_module is not a PModule.")
    valid = isempty(issues)
    throw && !valid && _throw_invalid_sliceinvariants(:check_slice_module_cache, issues)
    return _sliceinv_issue_report(:slice_module_cache, valid;
                                  poset_size=nvertices(M.Q),
                                  cached_barcode_plans=cached_barcode_plan_count(cache),
                                  cached_landscape_plans=cached_landscape_plan_count(cache),
                                  issues=issues)
end

"""
    check_slice_module_pair_cache(pair; throw=false) -> NamedTuple

Validate a paired module cache used by sliced distances and kernels.
"""
function check_slice_module_pair_cache(pair::SliceModulePairCache; throw::Bool=false)
    left_report = check_slice_module_cache(left_cache(pair); throw=false)
    right_report = check_slice_module_cache(right_cache(pair); throw=false)
    issues = String[]
    left_report.valid || push!(issues, "left cache is invalid.")
    right_report.valid || push!(issues, "right cache is invalid.")
    valid = isempty(issues)
    throw && !valid && _throw_invalid_sliceinvariants(:check_slice_module_pair_cache, issues)
    return _sliceinv_issue_report(:slice_module_pair_cache, valid;
                                  left_valid=left_report.valid,
                                  right_valid=right_report.valid,
                                  left_cached_barcode_plans=cached_barcode_plan_count(left_cache(pair)),
                                  right_cached_barcode_plans=cached_barcode_plan_count(right_cache(pair)),
                                  issues=issues)
end

"""
    check_slice_barcodes_task(task; throw=false) -> NamedTuple

Validate a [`SliceBarcodesTask`](@ref).
"""
function check_slice_barcodes_task(task::SliceBarcodesTask; throw::Bool=false)
    issues = String[]
    valid = isempty(issues)
    throw && !valid && _throw_invalid_sliceinvariants(:check_slice_barcodes_task, issues)
    return _sliceinv_issue_report(:slice_barcodes_task, valid;
                                  packed=task.packed,
                                  threads=task.threads,
                                  issues=issues)
end

"""
    check_slice_distance_task(task; throw=false) -> NamedTuple

Validate a [`SliceDistanceTask`](@ref).
"""
function check_slice_distance_task(task::SliceDistanceTask; throw::Bool=false)
    issues = String[]
    agg_mode = task.agg === mean ? :mean : task.agg === maximum ? :max : task.agg
    task.weight_mode in (:integrate, :scale) ||
        push!(issues, "weight_mode must be :integrate or :scale.")
    (agg_mode in (:mean, :pmean, :max) || agg_mode isa Function) ||
        push!(issues, "agg must be :mean, :pmean, :max, mean, maximum, or a callable.")
    (task.agg_p > 0 || isinf(task.agg_p)) ||
        push!(issues, "agg_p must be positive or Inf.")
    (isfinite(task.agg_norm) && task.agg_norm > 0) ||
        push!(issues, "agg_norm must be finite and positive.")
    valid = isempty(issues)
    throw && !valid && _throw_invalid_sliceinvariants(:check_slice_distance_task, issues)
    return _sliceinv_issue_report(:slice_distance_task, valid;
                                  distance_function=_sliceinv_callable_label(task.dist_fn),
                                  weight_mode=task.weight_mode,
                                  agg=agg_mode,
                                  agg_p=task.agg_p,
                                  agg_norm=task.agg_norm,
                                  issues=issues)
end

"""
    check_slice_kernel_task(task; throw=false) -> NamedTuple

Validate a [`SliceKernelTask`](@ref).
"""
function check_slice_kernel_task(task::SliceKernelTask; throw::Bool=false)
    issues = String[]
    allowed_kind = task.kind isa Function ||
        task.kind in (:bottleneck_gaussian, :bottleneck_laplacian,
                      :wasserstein_gaussian, :wasserstein_laplacian,
                      :landscape_linear, :landscape_gaussian, :landscape_laplacian)
    allowed_kind || push!(issues, "kernel kind must be one of the documented symbols or a callable.")
    (isfinite(task.sigma) && task.sigma > 0) || push!(issues, "sigma must be finite and positive.")
    (task.gamma === nothing || isfinite(float(task.gamma))) || push!(issues, "gamma must be finite when provided.")
    (isfinite(task.p) && task.p > 0) || push!(issues, "p must be finite and positive.")
    ((isfinite(task.q) && task.q > 0) || isinf(task.q)) || push!(issues, "q must be positive or Inf.")
    task.kmax >= 1 || push!(issues, "kmax must be >= 1.")
    task.tgrid_nsteps >= 2 || push!(issues, "tgrid_nsteps must be >= 2.")
    if task.tgrid !== nothing
        try
            _clean_tgrid(task.tgrid)
        catch err
            push!(issues, "tgrid is invalid: $(err)")
        end
    end
    valid = isempty(issues)
    throw && !valid && _throw_invalid_sliceinvariants(:check_slice_kernel_task, issues)
    return _sliceinv_issue_report(:slice_kernel_task, valid;
                                  kernel_kind=task.kind,
                                  sigma=task.sigma,
                                  p=task.p,
                                  q=task.q,
                                  kmax=task.kmax,
                                  tgrid_nsteps=task.tgrid_nsteps,
                                  issues=issues)
end

"""
    check_slice_direction(pi, dir; throw=false) -> NamedTuple

Validate the dimension and orientation of a nonzero slice direction.
"""
function check_slice_direction(pi_or_enc, dir; throw::Bool=false)
    pi = _unwrap_compiled(pi_or_enc)
    issues = String[]
    ambient = pi isa PLikeEncodingMap ? dimension(pi) : nothing
    dir_kind = _sliceinv_point_kind(dir)
    len = _sliceinv_point_length(dir)
    pi isa PLikeEncodingMap || push!(issues, "expected PLikeEncodingMap or CompiledEncoding{<:PLikeEncodingMap}.")
    dir_kind === :invalid && push!(issues, "direction must be a real tuple or real vector.")
    ambient !== nothing && len !== nothing && len != ambient &&
        push!(issues, "direction has length $len, expected ambient dimension $ambient.")
    if dir_kind !== :invalid && (dir isa AbstractVector{<:Real} || dir isa Tuple)
        all(isfinite, dir) || push!(issues, "direction entries must be finite.")
        try
            _oriented_slice_direction(pi, dir)
        catch err
            push!(issues, sprint(showerror, err))
        end
    end
    valid = isempty(issues)
    throw && !valid && _throw_invalid_sliceinvariants(:check_slice_direction, issues)
    return _sliceinv_issue_report(:slice_direction, valid;
                                  ambient_dim=ambient,
                                  query_kind=dir_kind,
                                  direction_length=len,
                                  issues=issues)
end

"""
    check_slice_basepoint(pi, x0; throw=false) -> NamedTuple

Validate one slice basepoint against the ambient dimension of an encoding map.
"""
function check_slice_basepoint(pi_or_enc, x0; throw::Bool=false)
    pi = _unwrap_compiled(pi_or_enc)
    issues = String[]
    ambient = pi isa PLikeEncodingMap ? dimension(pi) : nothing
    x_kind = _sliceinv_point_kind(x0)
    len = _sliceinv_point_length(x0)
    pi isa PLikeEncodingMap || push!(issues, "expected PLikeEncodingMap or CompiledEncoding{<:PLikeEncodingMap}.")
    x_kind === :invalid && push!(issues, "basepoint must be a real tuple or real vector.")
    ambient !== nothing && len !== nothing && len != ambient &&
        push!(issues, "basepoint has length $len, expected ambient dimension $ambient.")
    if x_kind !== :invalid && (x0 isa AbstractVector{<:Real} || x0 isa Tuple)
        all(isfinite, x0) || push!(issues, "basepoint entries must be finite.")
    end
    valid = isempty(issues)
    throw && !valid && _throw_invalid_sliceinvariants(:check_slice_basepoint, issues)
    return _sliceinv_issue_report(:slice_basepoint, valid;
                                  ambient_dim=ambient,
                                  query_kind=x_kind,
                                  basepoint_length=len,
                                  issues=issues)
end

"""
    check_slice_request(pi, x0, dir, opts; throw=false) -> NamedTuple

Validate the cheap request contract for direct slice queries.
"""
function check_slice_request(pi_or_enc, x0, dir, opts=InvariantOptions(); throw::Bool=false)
    pi = _unwrap_compiled(pi_or_enc)
    issues = String[]
    base_report = check_slice_basepoint(pi_or_enc, x0; throw=false)
    dir_report = check_slice_direction(pi_or_enc, dir; throw=false)
    !base_report.valid && append!(issues, String.(base_report.issues))
    !dir_report.valid && append!(issues, String.(dir_report.issues))

    box_kind = nothing
    box_report = nothing
    if !(opts isa InvariantOptions)
        push!(issues, "opts must be an InvariantOptions value.")
    else
        box_kind = opts.box === nothing ? :none : opts.box === :auto ? :auto : :explicit
        if opts.box === :auto
            if pi isa PLikeEncodingMap
                try
                    box_report = _normalize_box(window_box(pi))
                catch err
                    push!(issues, "automatic window_box inference failed: $(sprint(showerror, err))")
                end
            end
        elseif opts.box !== nothing
            try
                lo, hi = _normalize_box(opts.box)
                box_report = (lo, hi)
                ambient = pi isa PLikeEncodingMap ? dimension(pi) : nothing
                ambient !== nothing && length(lo) != ambient &&
                    push!(issues, "box has dimension $(length(lo)), expected ambient dimension $ambient.")
            catch err
                push!(issues, "box is invalid: $(sprint(showerror, err))")
            end
        end
    end

    valid = isempty(issues)
    throw && !valid && _throw_invalid_sliceinvariants(:check_slice_request, issues)
    return _sliceinv_issue_report(:slice_request, valid;
                                  ambient_dim=(pi isa PLikeEncodingMap ? dimension(pi) : nothing),
                                  basepoint_valid=base_report.valid,
                                  direction_valid=dir_report.valid,
                                  box_kind=box_kind,
                                  box=box_report,
                                  issues=issues)
end

"""
    check_slice_specs(slices; throw=false) -> NamedTuple

Validate an explicit slice collection or anything accepted by
[`collect_slices`](@ref).
"""
function check_slice_specs(slices; throw::Bool=false)
    issues = String[]
    specs = SliceSpec[]
    try
        specs = collect_slices(slices)
    catch err
        push!(issues, sprint(showerror, err))
    end
    reports = NamedTuple[]
    if isempty(issues)
        reports = [check_slice_spec(spec; throw=false) for spec in specs]
        for (idx, report) in pairs(reports)
            report.valid || append!(issues, ["slice $idx: " * issue for issue in report.issues])
            ch = chain(specs[idx])
            # Vertex numbers need not follow the order of the poset.
            times = values(specs[idx])
            times === nothing || issorted(times) || push!(issues, "slice $idx times are not nondecreasing.")
            allunique(ch) || push!(issues, "slice $idx chain contains repeated region ids.")
        end
    end
    value_modes = isempty(specs) ? () : Tuple(unique(values(spec) === nothing ? :index :
        (eltype(values(spec)) <: Integer ? :integer : :real) for spec in specs))
    valid = isempty(issues)
    throw && !valid && _throw_invalid_sliceinvariants(:check_slice_specs, issues)
    return _sliceinv_issue_report(:slice_specs, valid;
                                  nslices=length(specs),
                                  values_mode=length(value_modes) == 1 ? only(value_modes) : value_modes,
                                  total_weight=sum(float(weight(spec)) for spec in specs),
                                  max_chain_length=isempty(specs) ? 0 : maximum(length(chain(spec)) for spec in specs),
                                  issues=issues)
end

@inline _plan_idx(no::Int, i::Int, j::Int) = (i - 1) * no + j

"""
    collect_slices(plan::CompiledSlicePlan; values=:t) -> Vector{SliceSpec}

Convert a compiled slice plan into an explicit typed slice list, useful for
serialization or passing precompiled slices through other APIs.
"""
function collect_slices(plan::CompiledSlicePlan{T}; values::Symbol=:t) where {T}
    ns = plan.nd * plan.no
    if values == :index
        specs = Vector{SliceSpec{Float64,Nothing}}(undef, ns)
        @inbounds for i in 1:plan.nd, j in 1:plan.no
            idx = _plan_idx(plan.no, i, j)
            specs[idx] = SliceSpec{Float64,Nothing}(Vector{Int}(_plan_chain(plan, idx)), nothing, plan.weights[i, j])
        end
        return specs
    elseif values == :t
        specs = Vector{SliceSpec{Float64,Vector{T}}}(undef, ns)
        @inbounds for i in 1:plan.nd, j in 1:plan.no
            idx = _plan_idx(plan.no, i, j)
            specs[idx] = SliceSpec{Float64,Vector{T}}(
                Vector{Int}(_plan_chain(plan, idx)),
                Vector{T}(_plan_vals(plan, idx)),
                plan.weights[i, j],
            )
        end
        return specs
    end
    throw(ArgumentError("collect_slices(plan): values must be :t or :index"))
end


function _plan_cache_key(
    pi,
    directions,
    offsets,
    normalize_dirs::Symbol,
    n_dirs::Integer,
    n_offsets::Integer,
    max_den::Integer,
    include_axes::Bool,
    offset_margin::Real,
    drop_unknown::Bool,
    strict_kw,
    box_kw,
    direction_weight,
    offset_weights,
    normalize_weights::Bool,
    filtered::NamedTuple,
    arithmetic,
)
    strict_code = strict_kw === nothing ? Int8(-1) : (Bool(strict_kw) ? Int8(1) : Int8(0))
    return _structural_cache_key((
        UInt(objectid(pi)),
        arithmetic,
        normalize_dirs,
        Int(n_dirs),
        Int(n_offsets),
        Int(max_den),
        include_axes,
        offset_margin,
        drop_unknown,
        strict_code,
        box_kw,
        directions,
        offsets,
        (direction_weight, offset_weights, normalize_weights),
        filtered,
    ))
end

include("slice_invariants/exact_grades.jl")

function _check_slice_coordinates(pi, directions, offsets)
    n = dimension(pi)
    all(d -> length(d) == n, directions) || throw(ArgumentError("slice direction dimension mismatch"))
    all(x -> length(x) == n, offsets) || throw(ArgumentError("slice offset dimension mismatch"))
    all(x -> all(isfinite,x), offsets) || throw(ArgumentError("slice offsets must be finite"))
    return nothing
end

"""
    compile_slice_plan(pi::PLikeEncodingMap; ...) -> CompiledSlicePlan

Precompute `(chain, values)` for each sampled `(direction, offset)` slice once, then
reuse with `slice_barcodes(M, plan; packed=true)` across many modules.
"""
function compile_slice_plan(
    pi::PLikeEncodingMap,
    opts::InvariantOptions=InvariantOptions();
    directions = :auto,
    offsets = :auto,
    n_dirs::Integer = 16,
    n_offsets::Integer = 9,
    max_den::Integer = 8,
    include_axes::Bool = false,
    normalize_dirs::Symbol = :none,
    direction_weight::Union{Symbol,Function,Real} = :none,
    offset_weights = nothing,
    normalize_weights::Bool = true,
    offset_margin::Real = 0.05,
    drop_unknown::Bool = true,
    threads::Bool = (Threads.nthreads() > 1),
    cache::Union{Nothing,SlicePlanCache} = nothing,
    slice_kwargs...
)
    dirs0 = directions
    offs0 = offsets

    if dirs0 === :auto || dirs0 === nothing
        dirs0 = default_directions(pi;
                                   n_dirs = n_dirs,
                                   max_den = max_den,
                                   include_axes = include_axes,
                                   normalize = (normalize_dirs == :none ? :none : normalize_dirs))
    end

    haskey(slice_kwargs, :box) &&
        throw(ArgumentError("compile_slice_plan: pass box via opts::InvariantOptions, not keyword :box"))
    haskey(slice_kwargs, :strict) &&
        throw(ArgumentError("compile_slice_plan: pass strict via opts::InvariantOptions, not keyword :strict"))

    box_kw = opts.box
    strict_kw = opts.strict

    filtered = _slice_parameters(slice_kwargs)
    infer_window = box_kw === nothing && _needs_slice_window(filtered)
    T = _slice_arithmetic(pi, dirs0, offs0, box_kw, filtered)

    key = cache === nothing ? nothing : _plan_cache_key(
        pi, directions, offsets, normalize_dirs, n_dirs, n_offsets, max_den,
        include_axes, offset_margin, drop_unknown, strict_kw, box_kw,
        direction_weight, offset_weights, normalize_weights, filtered, T,
    )

    if cache !== nothing
        Base.lock(cache.lock)
        try
            cached = get(cache.plans, key, nothing)
            cached === nothing || return cached
        finally
            Base.unlock(cache.lock)
        end
    end

    if offs0 === :auto || offs0 === nothing
        opts_offsets = InvariantOptions(box = infer_window ? :auto : box_kw, pl_mode = opts.pl_mode)
        offs0 = default_offsets(pi, opts_offsets; n_offsets = n_offsets, margin = offset_margin)
    end
    # With no requested window, exact sampling starts and ends on the
    # source bounds. An explicit :auto requests the padded window_box.
    box = infer_window ? (T === nothing ? :auto : encoding_box(pi, opts; margin=0)) : box_kw
    opts_chain = InvariantOptions(box=box, strict=strict_kw, pl_mode=opts.pl_mode)
    _check_slice_coordinates(pi, dirs0, offs0)
    if !isempty(offs0) && length(offs0[1]) == 0
        empty_plan = _compiled_slice_plan(
            Vector{Vector{Float64}}(),
            Vector{Vector{Float64}}(),
            zeros(Float64, 0, 0),
            Int[],
            Int[],
            Int[],
            Float64[],
            Int[],
            Int[],
            0,
            0,
        )
        if cache !== nothing
            Base.lock(cache.lock)
            try
                cache.plans[key] = empty_plan
            finally
                Base.unlock(cache.lock)
            end
        end
        return empty_plan
    end

    if T !== nothing
        plan = _compile_exact_slices(T, pi, dirs0, offs0, opts_chain, normalize_dirs,
            direction_weight, offset_weights, normalize_weights, drop_unknown, filtered)
        cache === nothing || lock(cache.lock) do
            cache.plans[key] = plan
        end
        return plan
    end
    offs_vec = Vector{Vector{Float64}}(undef, length(offs0))
    @inbounds for j in eachindex(offs0)
        x0 = offs0[j]
        if x0 isa AbstractVector
            offs_vec[j] = Float64[float(v) for v in x0]
        elseif x0 isa Tuple
            offs_vec[j] = Float64[float(v) for v in x0]
        else
            throw(ArgumentError("compile_slice_plan: expected offset basepoints as vectors/tuples, got $(typeof(x0))."))
        end
    end

    dirs_in = [_normalize_dir(dir, normalize_dirs) for dir in dirs0]
    dirs_vec = Vector{Vector{Float64}}(undef, length(dirs_in))
    @inbounds for i in eachindex(dirs_in)
        dirs_vec[i] = Float64[dirs_in[i][k] for k in eachindex(dirs_in[i])]
    end

    nd = length(dirs_vec)
    no = length(offs_vec)
    nd > 0 || error("compile_slice_plan: directions is empty")
    no > 0 || error("compile_slice_plan: offsets is empty")

    wdir = Vector{Float64}(undef, nd)
    @inbounds for i in 1:nd
        wdir[i] = _encoding_direction_weight(pi, dirs_vec[i], direction_weight)
    end
    woff = _offset_sample_weights(offs_vec, offset_weights)

    W = _slice_weight_matrix(wdir,woff,normalize_weights)

    ns = nd * no
    chain_len = zeros(Int, ns)
    vals_len = zeros(Int, ns)
    _foreach_workchunk(ns; threads=threads) do work, _
        local locate_ws, i, j, n
        locate_ws = _SliceLocateBatchWorkspace()
        @inbounds for idx in work
            i = div(idx - 1, no) + 1
            j = (idx - 1) % no + 1
            chain_len[idx], vals_len[idx] = _slice_chain_count(
                pi,
                offs_vec[j],
                dirs_vec[i],
                opts_chain;
                drop_unknown = drop_unknown,
                locate_ws = locate_ws,
                filtered...,
            )
        end
    end

    chain_start = zeros(Int, ns)
    vals_start = zeros(Int, ns)
    total_chain = 0
    total_vals = 0
    @inbounds for idx in 1:ns
        lc = chain_len[idx]
        lv = vals_len[idx]
        if lc > 0
            chain_start[idx] = total_chain + 1
            total_chain += lc
        end
        if lv > 0
            vals_start[idx] = total_vals + 1
            total_vals += lv
        end
    end

    chain_pool = Vector{Int}(undef, total_chain)
    vals_pool = Vector{Float64}(undef, total_vals)

    _foreach_workchunk(ns; threads=threads) do work, _
        local locate_ws, i, j, n
        locate_ws = _SliceLocateBatchWorkspace()
        @inbounds for idx in work
            i = div(idx - 1, no) + 1
            j = mod1(idx, no)
            chain_len[idx] == 0 && continue
            _slice_chain_fill!(
                chain_pool,
                chain_start[idx],
                vals_pool,
                vals_start[idx],
                pi,
                offs_vec[j],
                dirs_vec[i],
                opts_chain;
                drop_unknown = drop_unknown,
                locate_ws = locate_ws,
                filtered...,
            )
        end
    end

    !drop_unknown && 0 in chain_pool && _unknown_barcode_sample()
    plan = _compiled_slice_plan(
        dirs_vec,
        offs_vec,
        W,
        chain_pool,
        chain_start,
        chain_len,
        vals_pool,
        vals_start,
        vals_len,
        nd,
        no,
    )

    if cache !== nothing
        Base.lock(cache.lock)
        try
            existing = get(cache.plans, key, nothing)
            if existing === nothing
                cache.plans[key] = plan
            else
                plan = existing
            end
        finally
            Base.unlock(cache.lock)
        end
    end

    return plan
end

"""
    compile_slices(pi, opts::InvariantOptions=InvariantOptions(); kwargs...) -> CompiledSlicePlan

Public phase-1 compile entrypoint. This is a thin adapter over `compile_slice_plan`
that resolves `box`/`strict`/`threads` through `InvariantOptions`.
"""
function compile_slices(
    pi::PLikeEncodingMap,
    opts::InvariantOptions=InvariantOptions();
    kwargs...
)
    kwargs_nt = NamedTuple(kwargs)
    haskey(kwargs_nt, :box) &&
        throw(ArgumentError("compile_slices: pass box via opts::InvariantOptions, not keyword :box"))
    haskey(kwargs_nt, :strict) &&
        throw(ArgumentError("compile_slices: pass strict via opts::InvariantOptions, not keyword :strict"))
    kwargs2 = (; (k => v for (k, v) in pairs(kwargs_nt) if k != :threads)...)
    return compile_slice_plan(pi, opts;
                              threads = _default_threads(get(kwargs_nt, :threads, opts.threads)),
                              kwargs2...)
end

compile_slices(pi::CompiledEncoding{<:PLikeEncodingMap}, opts::InvariantOptions=InvariantOptions(); kwargs...) =
    compile_slices(pi.pi, opts; kwargs...)

function slice_barcodes(
    M::PModule{K},
    plan::CompiledSlicePlan;
    packed::Bool = false,
    threads::Bool = (Threads.nthreads() > 1),
) where {K}
    bars = _slice_barcodes_plan_packed_cached(module_cache(M), plan; threads=threads)
    return _slice_barcodes_plan_result_from_packed(bars, plan; packed, cached_bars=true)
end

# A sampled chain needs only ranks of its subintervals. Keep the ambient
# diagram implicit, including when the same label occurs at several times.
function _diagram_slice_barcodes(M::_ImplicitDiagram, pi, opts;
        cache=nothing, packed::Bool=false, values=nothing,
        threads::Bool=_default_threads(opts.threads), kwargs...)
    plan = compile_slices(pi, opts; cache, threads, kwargs...)
    return _barcodes_on_plan(M, plan, values; packed, threads)
end

# Choose the endpoint type after extending the times, independently of the
# coordinate type used to locate the sampled grades.
function _barcodes_on_plan(M::_QueryDiagram, plan, values; packed, threads)
    values === nothing || (values = _checked_slice_values(values))
    T = values === nothing ? eltype(plan.vals_pool) : eltype(values)
    bars = _packed_grid_undef(PackedBarcode{T}, plan.nd, plan.no)
    _foreach_workchunk(plan.nd * plan.no; threads) do work, _
        for idx in work
            row = _plan_idx(plan.no, mod1(idx,plan.nd), div(idx-1,plan.nd)+1)
            chain = _plan_chain(plan,row)
            m = length(chain)
            if m == 0
                bars[idx] = PackedBarcode{T}(EndpointPair{T}[],Int[])
                continue
            end
            times = values === nothing ? _plan_vals(plan,row) : values
            length(times) in (m,m+1) || throw(ArgumentError("expected one time per label and an optional endpoint"))
            bars[idx] = _chain_barcode(M,chain,_slice_endpoints(chain,times))
        end
    end
    return _slice_barcodes_plan_result_from_packed(bars,plan;packed)
end

@inline function run_invariants(plan::CompiledSlicePlan, cache::SliceModuleCache, task::SliceBarcodesTask)
    bars = _slice_barcodes_plan_packed_cached(cache, plan; threads=task.threads)
    return _slice_barcodes_plan_result_from_packed(bars, plan; packed=task.packed, cached_bars=true)
end

@inline run_invariants(plan::CompiledSlicePlan, M::PModule, task::SliceBarcodesTask) =
    run_invariants(plan, module_cache(M), task)

@inline function _slice_distance_fast_kind(task::SliceDistanceTask)
    dist_fn = task.dist_fn
    if dist_fn === bottleneck_distance || dist_fn === matching_distance
        return :bottleneck
    elseif dist_fn === wasserstein_distance || dist_fn === matching_wasserstein_distance
        return :wasserstein
    end
    return :none
end

@inline function _packed_distance_value!(
    scratch::_SliceKernelScratch,
    bcM::PackedFloatBarcode,
    bcN::PackedFloatBarcode,
    kind::Symbol,
    task::SliceDistanceTask,
)::Float64
    _points_from_packed!(scratch.points_a, bcM)
    _points_from_packed!(scratch.points_b, bcN)
    if kind === :bottleneck
        return _bottleneck_distance_points(
            scratch.points_a,
            scratch.points_b;
            backend = get(task.dist_kwargs, :backend, :auto),
        )
    elseif kind === :wasserstein
        return _wasserstein_distance_points(
            scratch.points_a,
            scratch.points_b;
            p = get(task.dist_kwargs, :p, 2),
            q = get(task.dist_kwargs, :q, Inf),
            backend = get(task.dist_kwargs, :backend, :auto),
        )
    end
    error("_packed_distance_value!: unsupported distance kind=$kind")
end

function _packed_slice_distance_shard(
    bcsM::PackedBarcodeGrid{PackedFloatBarcode},
    bcsN::PackedBarcodeGrid{PackedFloatBarcode},
    W::AbstractMatrix{Float64},
    task::SliceDistanceTask,
    dist_kind::Symbol,
    reduction::Symbol,
    indices,
)::Float64
    # Each invocation owns its mutable point buffers and accumulator. Keeping
    # them in this function prevents capture by a surrounding threaded loop.
    scratch = _SliceKernelScratch()
    if reduction === :max
        best = 0.0
        @inbounds for idx in indices
            w = W[idx]
            w == 0.0 && continue
            d = _packed_distance_value!(scratch, bcsM[idx], bcsN[idx], dist_kind, task)
            best = max(best, w * d)
        end
        return best
    elseif reduction === :pmean
        p = float(task.agg_p)
        acc = 0.0
        @inbounds for idx in indices
            w = W[idx]
            w == 0.0 && continue
            d = _packed_distance_value!(scratch, bcsM[idx], bcsN[idx], dist_kind, task)
            acc += w * d^p
        end
        return acc
    end

    acc = 0.0
    @inbounds for idx in indices
        w = W[idx]
        w == 0.0 && continue
        acc += w * _packed_distance_value!(scratch, bcsM[idx], bcsN[idx], dist_kind, task)
    end
    return acc
end

function _run_slice_distance_from_packed_barcodes(
    bcsM::PackedBarcodeGrid{PackedFloatBarcode},
    bcsN::PackedBarcodeGrid{PackedFloatBarcode},
    W::AbstractMatrix{Float64},
    task::SliceDistanceTask,
)::Float64
    agg_mode = (task.agg === mean) ? :mean : (task.agg === maximum) ? :max : task.agg
    agg_mode in (:mean, :pmean, :max) || return _run_slice_distance_from_barcodes_generic(bcsM, bcsN, W, task)

    dist_kind = _slice_distance_fast_kind(task)
    dist_kind === :none && return _run_slice_distance_from_barcodes_generic(bcsM, bcsN, W, task)

    sumw = sum(W)
    sumw == 0.0 && return 0.0
    task.weight_mode in (:scale, :integrate) ||
        return _run_slice_distance_from_barcodes_generic(bcsM, bcsN, W, task)

    reduction = task.weight_mode === :scale ? :max : agg_mode
    total = if task.threads && Threads.nthreads() > 1
        nshards = min(length(bcsM), Threads.nthreads())
        partials = zeros(Float64, nshards)
        Threads.@threads for slot in 1:nshards
            partials[slot] = _packed_slice_distance_shard(
                bcsM, bcsN, W, task, dist_kind, reduction, slot:nshards:length(bcsM))
        end
        reduction === :max ? maximum(partials) : sum(partials)
    else
        _packed_slice_distance_shard(bcsM, bcsN, W, task, dist_kind, reduction, eachindex(bcsM))
    end
    reduction === :max && return total / float(task.agg_norm)
    reduction === :pmean && return ((total / sumw)^(1 / float(task.agg_p))) / float(task.agg_norm)
    return (total / sumw) / float(task.agg_norm)
end

function _run_slice_distance_from_barcodes_generic(
    bcsM,
    bcsN,
    W::AbstractMatrix{Float64},
    task::SliceDistanceTask,
)::Float64
    sumw = sum(W)
    if sumw == 0.0
        return 0.0
    end

    agg_mode = (task.agg === mean) ? :mean : (task.agg === maximum) ? :max : task.agg
    dist_fn = task.dist_fn
    dist_kwargs = task.dist_kwargs
    threads = task.threads

    if task.weight_mode == :scale
        if threads && Threads.nthreads() > 1
            nT = Threads.nthreads()
            best_by_slot = fill(0.0, nT)
            Threads.@threads for slot in 1:nT
                local best, w, d
                best = 0.0
                for idx in slot:nT:length(bcsM)
                    w = W[idx]
                    w == 0.0 && continue
                    d = dist_fn(bcsM[idx], bcsN[idx]; dist_kwargs...)
                    best = max(best, w * d)
                end
                best_by_slot[slot] = best
            end
            return maximum(best_by_slot) / float(task.agg_norm)
        end
        best = 0.0
        for idx in eachindex(bcsM)
            w = W[idx]
            w == 0.0 && continue
            d = dist_fn(bcsM[idx], bcsN[idx]; dist_kwargs...)
            best = max(best, w * d)
        end
        return best / float(task.agg_norm)
    elseif task.weight_mode == :integrate
        if agg_mode == :mean
            if threads && Threads.nthreads() > 1
                nT = Threads.nthreads()
                acc_by_slot = fill(0.0, nT)
                Threads.@threads for slot in 1:nT
                    local acc, w
                    acc = 0.0
                    for idx in slot:nT:length(bcsM)
                        w = W[idx]
                        w == 0.0 && continue
                        acc += w * dist_fn(bcsM[idx], bcsN[idx]; dist_kwargs...)
                    end
                    acc_by_slot[slot] = acc
                end
                acc = sum(acc_by_slot)
                return (acc / sumw) / float(task.agg_norm)
            end
            acc = 0.0
            for idx in eachindex(bcsM)
                w = W[idx]
                w == 0.0 && continue
                acc += w * dist_fn(bcsM[idx], bcsN[idx]; dist_kwargs...)
            end
            return (acc / sumw) / float(task.agg_norm)
        elseif agg_mode == :pmean
            p = float(task.agg_p)
            if threads && Threads.nthreads() > 1
                nT = Threads.nthreads()
                acc_by_slot = fill(0.0, nT)
                Threads.@threads for slot in 1:nT
                    local acc, w, d
                    acc = 0.0
                    for idx in slot:nT:length(bcsM)
                        w = W[idx]
                        w == 0.0 && continue
                        d = dist_fn(bcsM[idx], bcsN[idx]; dist_kwargs...)
                        acc += w * d^p
                    end
                    acc_by_slot[slot] = acc
                end
                acc = sum(acc_by_slot)
                return ((acc / sumw)^(1 / p)) / float(task.agg_norm)
            end
            acc = 0.0
            for idx in eachindex(bcsM)
                w = W[idx]
                w == 0.0 && continue
                d = dist_fn(bcsM[idx], bcsN[idx]; dist_kwargs...)
                acc += w * d^p
            end
            return ((acc / sumw)^(1 / p)) / float(task.agg_norm)
        elseif agg_mode == :max
            if threads && Threads.nthreads() > 1
                nT = Threads.nthreads()
                best_by_slot = fill(0.0, nT)
                Threads.@threads for slot in 1:nT
                    local best, w, d
                    best = 0.0
                    for idx in slot:nT:length(bcsM)
                        w = W[idx]
                        w == 0.0 && continue
                        d = dist_fn(bcsM[idx], bcsN[idx]; dist_kwargs...)
                        best = max(best, w * d)
                    end
                    best_by_slot[slot] = best
                end
                return maximum(best_by_slot) / float(task.agg_norm)
            end
            best = 0.0
            for idx in eachindex(bcsM)
                w = W[idx]
                w == 0.0 && continue
                d = dist_fn(bcsM[idx], bcsN[idx]; dist_kwargs...)
                best = max(best, w * d)
            end
            return best / float(task.agg_norm)
        elseif agg_mode isa Function
            if threads && Threads.nthreads() > 1
                vals = Vector{Float64}(undef, length(bcsM))
                Threads.@threads for idx in 1:length(bcsM)
                    vals[idx] = dist_fn(bcsM[idx], bcsN[idx]; dist_kwargs...)
                end
                return float(agg_mode(vals)) / float(task.agg_norm)
            end
            vals = Float64[]
            for idx in eachindex(bcsM)
                push!(vals, dist_fn(bcsM[idx], bcsN[idx]; dist_kwargs...))
            end
            return float(agg_mode(vals)) / float(task.agg_norm)
        else
            throw(ArgumentError("run_invariants: unknown agg=$(task.agg)"))
        end
    end
    throw(ArgumentError("run_invariants: unknown weight_mode=$(task.weight_mode)"))
end

function _run_slice_distance_from_barcodes(
    bcsM,
    bcsN,
    W::AbstractMatrix{Float64},
    task::SliceDistanceTask,
)::Float64
    if _SLICE_USE_PACKED_DISTANCE_FASTPATH[] &&
       bcsM isa PackedBarcodeGrid{PackedFloatBarcode} &&
       bcsN isa PackedBarcodeGrid{PackedFloatBarcode}
        return _run_slice_distance_from_packed_barcodes(bcsM, bcsN, W, task)
    end
    return _run_slice_distance_from_barcodes_generic(bcsM, bcsN, W, task)
end

function run_invariants(plan::CompiledSlicePlan, cache::SliceModulePairCache, task::SliceDistanceTask)::Float64
    dataM = run_invariants(plan, cache.A, SliceBarcodesTask(; packed = true, threads = task.threads))
    dataN = run_invariants(plan, cache.B, SliceBarcodesTask(; packed = true, threads = task.threads))
    return _run_slice_distance_from_barcodes(dataM.barcodes, dataN.barcodes, plan.weights, task)
end

function run_invariants(plan::CompiledSlicePlan, modules::Tuple{<:PModule,<:PModule}, task::SliceDistanceTask)::Float64
    return run_invariants(plan, module_cache(modules[1], modules[2]), task)
end

@inline _kernel_uses_points_fast(kind::Symbol) =
    kind in (:bottleneck_gaussian, :bottleneck_laplacian, :wasserstein_gaussian, :wasserstein_laplacian)
@inline _kernel_uses_points_fast(::Any) = false

@inline _kernel_uses_landscape_features(kind::Symbol) =
    kind in (:landscape_gaussian, :landscape_laplacian, :landscape_linear)
@inline _kernel_uses_landscape_features(::Any) = false

@inline _all_packed_float_grid(::PackedBarcodeGrid{PackedFloatBarcode}) = true
function _all_packed_float_grid(bcs)
    @inbounds for idx in eachindex(bcs)
        bcs[idx] isa PackedFloatBarcode || return false
    end
    return true
end

@inline function _kernel_from_points(
    ptsA::Vector{Tuple{Float64,Float64}},
    ptsB::Vector{Tuple{Float64,Float64}},
    kind::Symbol,
    sigma::Float64,
    gamma,
    p::Float64,
    q::Float64,
)::Float64
    if kind === :bottleneck_gaussian
        sigma > 0 || error("_run_slice_kernel_from_barcodes: sigma must be > 0")
        d = bottleneck_distance(ptsA, ptsB)
        g = (gamma === nothing) ? (1.0 / (2.0 * sigma^2)) : float(gamma)
        return exp(-g * d * d)
    elseif kind === :bottleneck_laplacian
        sigma > 0 || error("_run_slice_kernel_from_barcodes: sigma must be > 0")
        d = bottleneck_distance(ptsA, ptsB)
        return exp(-d / sigma)
    elseif kind === :wasserstein_gaussian
        sigma > 0 || error("_run_slice_kernel_from_barcodes: sigma must be > 0")
        d = wasserstein_distance(ptsA, ptsB; p=p, q=q)
        return exp(-(d * d) / (2.0 * sigma^2))
    elseif kind === :wasserstein_laplacian
        sigma > 0 || error("_run_slice_kernel_from_barcodes: sigma must be > 0")
        d = wasserstein_distance(ptsA, ptsB; p=p, q=q)
        return exp(-d / sigma)
    else
        error("_run_slice_kernel_from_barcodes: unsupported fast point kernel kind=$kind")
    end
end

function _landscape_feature_cache(
    bcs,
    tgrid::Vector{Float64},
    kmax::Int;
    threads::Bool,
)
    out = Vector{Vector{Float64}}(undef, length(bcs))
    if threads && Threads.nthreads() > 1
        Threads.@threads for idx in eachindex(out)
            local pl
            pl = persistence_landscape(bcs[idx]; kmax=kmax, tgrid=tgrid)
            out[idx] = _landscape_feature_vector(pl)
        end
    else
        @inbounds for idx in eachindex(out)
            pl = persistence_landscape(bcs[idx]; kmax=kmax, tgrid=tgrid)
            out[idx] = _landscape_feature_vector(pl)
        end
    end
    return out
end

function _landscape_feature_cache(
    cache::SliceModuleCache,
    plan::CompiledSlicePlan,
    bars::PackedBarcodeGrid{PackedFloatBarcode},
    tgrid::Vector{Float64},
    kmax::Int;
    threads::Bool,
)
    key = _slice_plan_landscape_key(plan, tgrid, kmax)
    Base.lock(cache.lock)
    try
        feats = get(cache.landscape_plan_features, key, nothing)
        feats === nothing || return feats
    finally
        Base.unlock(cache.lock)
    end

    feats = _landscape_feature_cache(bars, tgrid, kmax; threads=threads)

    Base.lock(cache.lock)
    try
        return get!(cache.landscape_plan_features, key, feats)
    finally
        Base.unlock(cache.lock)
    end
end

@inline function _kernel_from_features(
    vA::Vector{Float64},
    vB::Vector{Float64},
    kind::Symbol,
    sigma::Float64,
    gamma,
)::Float64
    if kind === :landscape_linear
        return dot(vA, vB)
    elseif kind === :landscape_gaussian
        sigma > 0 || error("_run_slice_kernel_from_barcodes: sigma must be > 0")
        d2 = 0.0
        @inbounds for i in eachindex(vA, vB)
            d = vA[i] - vB[i]
            d2 += d * d
        end
        g = (gamma === nothing) ? (1.0 / (2.0 * sigma^2)) : float(gamma)
        return exp(-g * d2)
    elseif kind === :landscape_laplacian
        sigma > 0 || error("_run_slice_kernel_from_barcodes: sigma must be > 0")
        d2 = 0.0
        @inbounds for i in eachindex(vA, vB)
            d = vA[i] - vB[i]
            d2 += d * d
        end
        return exp(-sqrt(d2) / sigma)
    else
        error("_run_slice_kernel_from_barcodes: unsupported feature kernel kind=$kind")
    end
end

function _run_slice_kernel_from_features(
    featM::AbstractVector{<:AbstractVector{Float64}},
    featN::AbstractVector{<:AbstractVector{Float64}},
    W::AbstractMatrix{Float64},
    task::SliceKernelTask,
)::Float64
    length(featM) == length(featN) || error("run_invariants: feature grid shape mismatch")

    sumw = sum(W)
    sumw > 0.0 || error("run_invariants: total weight is zero")
    threads = task.threads && Threads.nthreads() > 1

    if threads
        nT = Threads.nthreads()
        acc_by_slot = fill(0.0, nT)
        Threads.@threads for slot in 1:nT
            local acc, w
            acc = 0.0
            for idx in slot:nT:length(featM)
                w = W[idx]
                w == 0.0 && continue
                acc += w * _kernel_from_features(featM[idx], featN[idx], task.kind, task.sigma, task.gamma)
            end
            acc_by_slot[slot] = acc
        end
        return sum(acc_by_slot) / sumw
    end

    acc = 0.0
    @inbounds for idx in eachindex(featM)
        w = W[idx]
        w == 0.0 && continue
        acc += w * _kernel_from_features(featM[idx], featN[idx], task.kind, task.sigma, task.gamma)
    end
    return acc / sumw
end

function _run_slice_kernel_from_barcodes(
    bM,
    bN,
    W::AbstractMatrix{Float64},
    task::SliceKernelTask,
)::Float64
    size(bM) == size(bN) || error("run_invariants: barcode grid shape mismatch")

    sumw = sum(W)
    sumw > 0.0 || error("run_invariants: total weight is zero")
    kind = task.kind
    threads = task.threads && Threads.nthreads() > 1

    # Landscape kernels: compile per-slice feature vectors once per module+plan pair,
    # then run one typed weighted aggregation pass.
    if _kernel_uses_landscape_features(kind)
        tg = task.tgrid
        if tg === nothing
            tg = _default_tgrid_from_barcodes(vcat(vec(bM), vec(bN)); nsteps=task.tgrid_nsteps)
        end
        tg = _clean_tgrid(tg)
        featM = _landscape_feature_cache(bM, tg, task.kmax; threads=threads)
        featN = _landscape_feature_cache(bN, tg, task.kmax; threads=threads)
        return _run_slice_kernel_from_features(featM, featN, W, task)
    end

    # Fast point-kernel path on packed barcodes.
    if _kernel_uses_points_fast(kind) && _all_packed_float_grid(bM) && _all_packed_float_grid(bN)
        acc_by_slot = zeros(Float64, threads ? min(length(bM), Threads.nthreads()) : 1)
        _foreach_workchunk(length(bM); threads=threads) do work, slot
            local scratch = _SliceKernelScratch()
            local acc = 0.0
            for idx in work
                local w = W[idx]
                w == 0.0 && continue
                _points_from_packed!(scratch.points_a, bM[idx]::PackedFloatBarcode)
                _points_from_packed!(scratch.points_b, bN[idx]::PackedFloatBarcode)
                acc += w * _kernel_from_points(
                    scratch.points_a, scratch.points_b, kind, task.sigma, task.gamma, task.p, task.q)
            end
            acc_by_slot[slot] = acc
        end
        return sum(acc_by_slot) / sumw
    end

    tg = task.tgrid
    if tg !== nothing
        tg = _clean_tgrid(tg)
    end

    nd, no = size(bM)
    if threads
        nT = Threads.nthreads()
        acc_by_slot = fill(0.0, nT)
        Threads.@threads for slot in 1:nT
            local acc, i, j, w
            acc = 0.0
            for k in slot:nT:(nd * no)
                i = div(k - 1, no) + 1
                j = (k - 1) % no + 1
                w = W[i, j]
                w == 0.0 && continue
                acc += w * _barcode_kernel(bM[i, j], bN[i, j];
                                           kind=kind, sigma=task.sigma, gamma=task.gamma,
                                           p=task.p, q=task.q, tgrid=tg, kmax=task.kmax)
            end
            acc_by_slot[slot] = acc
        end
        return sum(acc_by_slot) / sumw
    end

    acc = 0.0
    for i in 1:nd, j in 1:no
        w = W[i, j]
        w == 0.0 && continue
        acc += w * _barcode_kernel(bM[i, j], bN[i, j];
                                   kind=kind, sigma=task.sigma, gamma=task.gamma,
                                   p=task.p, q=task.q, tgrid=tg, kmax=task.kmax)
    end
    return acc / sumw
end

function run_invariants(plan::CompiledSlicePlan, cache::SliceModulePairCache, task::SliceKernelTask)::Float64
    dataM = run_invariants(plan, cache.A, SliceBarcodesTask(; packed = true, threads = task.threads))
    dataN = run_invariants(plan, cache.B, SliceBarcodesTask(; packed = true, threads = task.threads))
    if _SLICE_USE_LANDSCAPE_FEATURE_CACHE[] &&
       _kernel_uses_landscape_features(task.kind) &&
       dataM.barcodes isa PackedBarcodeGrid{PackedFloatBarcode} &&
       dataN.barcodes isa PackedBarcodeGrid{PackedFloatBarcode}
        tg = task.tgrid
        if tg === nothing
            tg = _default_tgrid_from_barcodes(vcat(vec(dataM.barcodes), vec(dataN.barcodes)); nsteps=task.tgrid_nsteps)
        end
        tg = _clean_tgrid(tg)
        featM = _landscape_feature_cache(cache.A, plan, dataM.barcodes, tg, task.kmax; threads=task.threads)
        featN = _landscape_feature_cache(cache.B, plan, dataN.barcodes, tg, task.kmax; threads=task.threads)
        return _run_slice_kernel_from_features(featM, featN, plan.weights, task)
    end
    return _run_slice_kernel_from_barcodes(dataM.barcodes, dataN.barcodes, plan.weights, task)
end

function run_invariants(plan::CompiledSlicePlan, modules::Tuple{<:PModule,<:PModule}, task::SliceKernelTask)::Float64
    return run_invariants(plan, module_cache(modules[1], modules[2]), task)
end

"""
    slice_barcodes(M, slices; default_weight=1.0, normalize_weights=true) -> SliceBarcodesResult

Compute the 1D slice barcodes of a (multi-parameter) module `M` for an explicit
collection of slice specs.

Each slice spec can be:
- a chain `Vector{Int}`,
- a NamedTuple `(chain=..., values=..., weight=...)`,
- a Tuple `(chain, values, weight)`.

Returns a [`SliceBarcodesResult`](@ref). Use [`slice_barcodes`](@ref) and
[`slice_weights`](@ref) on that result for cheap-first inspection.
"""
function slice_barcodes(M::PModule{K}, slices::AbstractVector;
                        default_weight::Real=1.0,
                        normalize_weights::Bool=true,
                        values=nothing,
                        threads::Bool=Threads.nthreads() > 1,
                        packed::Bool=false) where {K}
    specs = collect_slices(slices; default_weight=default_weight, values=values)
    return slice_barcodes(M, specs; normalize_weights=normalize_weights, threads=threads, packed=packed)
end

# Determine one storage type after extending the times of each slice. A
# single last step may require wider integers than any of the input times.
function _batch_endpoint_type(slices, ::Type{T}) where T
    T <: Union{Base.BitInteger,Rational{<:Base.BitInteger}} || return T
    for spec in slices
        times = spec.values
        if length(times) == length(spec.chain)
            E = eltype(_checked_slice_values(times))
            E === T || return E
        end
    end
    return T
end

function _explicit_barcodes(M, slices, ::Type{T}, normalize, threads, packed) where T
    weights = Float64[spec.weight for spec in slices]
    _check_slice_weights(weights)
    for (i,spec) in enumerate(slices)
        isempty(spec.chain) && (weights[i] = 0.0)
    end
    _prepare_slice_weights!(weights,normalize && any(s -> !isempty(s.chain),slices))

    bars = Vector{PackedBarcode{T}}(undef,length(slices))
    _foreach_workchunk(length(slices);threads) do work, _
        for i in work
            spec = slices[i]
            if isempty(spec.chain)
                bars[i] = PackedBarcode{T}(EndpointPair{T}[],Int[])
            else
                times = spec.values === nothing ? nothing : convert(AbstractVector{T},spec.values)
                bars[i] = _slice_barcode_packed(M,spec.chain; values=times)
            end
        end
    end
    result = packed ? bars : _barcode_from_packed.(bars)
    return _slice_barcodes_result_without_geometry(result,weights)
end

function slice_barcodes(M::PModule, slices::AbstractVector{<:SliceSpec{<:Real,Nothing}};
                        normalize_weights::Bool=true, threads::Bool=Threads.nthreads() > 1,
                        packed::Bool=false)
    return _explicit_barcodes(M,slices,Int,normalize_weights,threads,packed)
end

function slice_barcodes(M::PModule, slices::AbstractVector{<:SliceSpec{<:Real,<:AbstractVector{T}}};
                        normalize_weights::Bool=true, threads::Bool=Threads.nthreads() > 1,
                        packed::Bool=false) where {T<:Real}
    E = _batch_endpoint_type(slices,T)
    return _explicit_barcodes(M,slices,E,normalize_weights,threads,packed)
end

slice_barcodes(M::PModule{K}, chain::AbstractVector{Int}; kwargs...) where {K} =
    slice_barcodes(M, [chain]; kwargs...)

"""
    slice_barcodes(M, pi; directions, offsets, ...) -> SliceBarcodesResult

Compute slice barcodes via a finite encoding map `pi` (Rn or Zn style).

This mirrors the "geometric slicing" API of `mp_landscape`:

- `directions`: list of direction vectors.
- `offsets`: list of basepoints (one per offset).
- For Rn/PL encodings: provide `tmin, tmax, nsteps`.
- For Zn encodings: provide `kmin, kmax_param`.

Weights:
- `direction_weight` applies `_direction_weight` (e.g. :lesnick_l1).
- `offset_weights` can be:
  * `nothing` (uniform), or
  * a vector of length `length(offsets)`, or
  * a function `x0 -> weight`.

Returns a [`SliceBarcodesResult`](@ref) carrying the barcode grid, weight
matrix, and the direction/offset metadata used to generate it. Use
`packed=true` when downstream code can remain on the packed-barcode path.
"""
function slice_barcodes(
    M::PModule{K},
    pi;
    opts::InvariantOptions = InvariantOptions(),
    directions = :auto,
    offsets = :auto,
    normalize_dirs::Symbol = :none,
    direction_weight::Union{Symbol,Function,Real} = :none,
    offset_weights = nothing,
    normalize_weights::Bool = true,
    drop_unknown::Bool = true,
    values = nothing,
    threads::Bool = (Threads.nthreads() > 1),
    packed::Bool = false,
    slice_kwargs...
) where {K}
    if directions === :auto || directions === nothing
        error("slice_barcodes: provide directions explicitly for non-PLike encodings")
    end
    if offsets === :auto || offsets === nothing
        error("slice_barcodes: provide offsets explicitly for non-PLike encodings")
    end

    box0 = get(slice_kwargs, :box, opts.box)
    strict0 = get(slice_kwargs, :strict, opts.strict)
    slice_kwargs0 = (;
        (k => v for (k, v) in pairs(slice_kwargs)
            if k != :box && k != :strict)...)

    opts_chain = InvariantOptions(
        axes = opts.axes,
        axes_policy = opts.axes_policy,
        max_axis_len = opts.max_axis_len,
        box = box0,
        threads = opts.threads,
        strict = strict0,
        pl_mode = opts.pl_mode,
    )
    filtered = _slice_parameters(slice_kwargs0)
    if opts_chain.box === nothing && _needs_slice_window(filtered)
        opts_chain = InvariantOptions(box = :auto, strict = opts_chain.strict,
                                      threads = opts.threads, axes = opts.axes,
                                      axes_policy = opts.axes_policy, max_axis_len = opts.max_axis_len,
                                      pl_mode = opts.pl_mode)
    end


    dirs_in = [_normalize_dir(dir, normalize_dirs) for dir in directions]
    offs0 = offsets

    nd = length(dirs_in)
    no = length(offs0)
    nd > 0 || error("slice_barcodes: directions is empty")
    no > 0 || error("slice_barcodes: offsets is empty")

    wdir = Vector{Float64}(undef, nd)
    for i in 1:nd
        wdir[i] = _encoding_direction_weight(pi, dirs_in[i], direction_weight)
    end
    woff = _offset_sample_weights(offs0, offset_weights)

    W = _slice_weight_matrix(wdir,woff,normalize_weights)

    values === nothing || (values = _checked_slice_values(values))
    scalar = _slice_arithmetic(pi, directions, offsets, box0, filtered)
    T = values === nothing ? something(scalar, Float64) : eltype(values)
    bars = _packed_grid_undef(PackedBarcode{T}, nd, no)
    _foreach_workchunk(nd * no; threads) do work, _
        for idx in work
            i, j = mod1(idx,nd), div(idx-1,nd)+1
            chain, times = slice_chain(pi, offs0[j], dirs_in[i], opts_chain; drop_unknown, filtered...)
            !drop_unknown && 0 in chain && _unknown_barcode_sample()
            endpoints = values === nothing ? convert(AbstractVector{T}, times) : values
            bars[idx] = isempty(chain) ? PackedBarcode{T}(EndpointPair{T}[],Int[]) :
                _slice_barcode_packed(M,chain; values=endpoints, check_chain=false)
        end
    end
    return _slice_barcodes_result_from_packed(bars, W, dirs_in, offs0; packed)
end

function _prepare_geometric_slice_query(
    pi::PLikeEncodingMap,
    opts::InvariantOptions;
    directions = :auto,
    offsets = :auto,
    n_dirs::Integer = 16,
    n_offsets::Integer = 9,
    max_den::Integer = 8,
    include_axes::Bool = false,
    normalize_dirs::Symbol = :none,
    direction_weight::Union{Symbol,Function,Real} = :none,
    offset_weights = nothing,
    normalize_weights::Bool = true,
    offset_margin::Real = 0.05,
    slice_kwargs...
)
    box0 = get(slice_kwargs, :box, opts.box)
    strict0 = get(slice_kwargs, :strict, opts.strict)
    slice_kwargs0 = (; (k => v for (k, v) in pairs(slice_kwargs) if k != :box && k != :strict)...)

    opts_compile = InvariantOptions(
        axes = opts.axes,
        axes_policy = opts.axes_policy,
        max_axis_len = opts.max_axis_len,
        box = box0,
        threads = opts.threads,
        strict = strict0,
        pl_mode = opts.pl_mode,
    )

    dirs0 = directions
    offs0 = offsets
    if dirs0 === :auto || dirs0 === nothing
        dirs0 = default_directions(
            pi;
            n_dirs = n_dirs,
            max_den = max_den,
            include_axes = include_axes,
            normalize = (normalize_dirs == :none ? :none : normalize_dirs),
        )
    end

    opts_offsets = InvariantOptions(box = opts_compile.box, pl_mode = opts_compile.pl_mode)
    opts_chain = opts_compile
    filtered = _slice_parameters(slice_kwargs0)
    if opts_chain.box === nothing && _needs_slice_window(filtered)
        opts_offsets = InvariantOptions(box = :auto, pl_mode = opts_compile.pl_mode)
        opts_chain = InvariantOptions(
            box = :auto,
            strict = opts_compile.strict,
            threads = opts.threads,
            axes = opts.axes,
            axes_policy = opts.axes_policy,
            max_axis_len = opts.max_axis_len,
            pl_mode = opts_compile.pl_mode,
        )
    end


    if offs0 === :auto || offs0 === nothing
        offs0 = default_offsets(pi, opts_offsets; n_offsets = n_offsets, margin = offset_margin)
    end

    _check_slice_coordinates(pi, dirs0, offs0)
    if !isempty(offs0) && length(offs0[1]) == 0
        return (; dirs_in = Vector{Vector{Float64}}(), offs = offs0, weights = zeros(Float64, 0, 0), opts_chain, filtered)
    end

    dirs_in = [_normalize_dir(dir, normalize_dirs) for dir in dirs0]
    nd = length(dirs_in)
    no = length(offs0)
    nd > 0 || error("slice_barcodes: directions is empty")
    no > 0 || error("slice_barcodes: offsets is empty")

    wdir = Vector{Float64}(undef, nd)
    @inbounds for i in 1:nd
        wdir[i] = _encoding_direction_weight(pi, dirs_in[i], direction_weight)
    end
    woff = _offset_sample_weights(offs0, offset_weights)
    W = _slice_weight_matrix(wdir,woff,normalize_weights)

    return (; dirs_in, offs = offs0, weights = W, opts_chain, filtered)
end

function _slice_barcodes_geometric_packed(
    M::PModule{K},
    dirs_in,
    offs0,
    pi::PLikeEncodingMap,
    opts_chain::InvariantOptions,
    filtered::NamedTuple;
    drop_unknown::Bool = true,
    threads::Bool = (Threads.nthreads() > 1),
) where {K}
    nd = length(dirs_in)
    no = length(offs0)
    ns = nd * no
    bars = _packed_grid_undef(PackedFloatBarcode, nd, no)

    build_cache!(M.Q; cover=true, updown=true)
    cc = _get_cover_cache(M.Q)
    nQ = nvertices(M.Q)
    use_array_memo = _use_array_memo(nQ)

    _foreach_workchunk(ns; threads=threads) do work, _
        local memo, rank_work, locate_ws, i, j, chain, tvals, m
        memo = use_array_memo ? _new_array_memo(K, nQ) : Dict{Tuple{Int,Int}, AbstractMatrix{K}}()
        rank_work = Matrix{Int}(undef, 0, 0)
        locate_ws = _SliceLocateBatchWorkspace()
        @inbounds for idx in work
            i = mod1(idx, nd)
            j = div(idx - 1, nd) + 1
            chain, tvals = _slice_chain_collect(
                pi,
                offs0[j],
                dirs_in[i],
                opts_chain;
                endpoints = true,
                drop_unknown = drop_unknown,
                locate_ws = locate_ws,
                filtered...,
            )
            if isempty(chain)
                bars[idx] = _empty_packed_float_barcode()
                continue
            end
            m = length(chain)
            if size(rank_work, 1) < m
                rank_work = Matrix{Int}(undef, m, m)
            end
            bars[idx] = _slice_barcode_packed_with_workspace(
                M,
                chain,
                _slice_endpoints(chain, tvals),
                cc,
                memo,
                rank_work,
            )
        end
    end
    return bars
end

# Every shard owns its mutable barcode, rank, map and locate workspaces.
# A function boundary keeps these bindings private even when tasks migrate.
function _slice_pair_distance_geometric_shard(
    M::PModule{K},
    N::PModule{K},
    dirs_in,
    offs0,
    W,
    pi,
    opts_chain,
    filtered,
    task,
    ccM,
    ccN,
    dist_kind,
    indices,
    reduction::Val{R},
    drop_unknown::Bool,
)::Float64 where {K,R}
    nQM, nQN = nvertices(M.Q), nvertices(N.Q)
    memoM = _use_array_memo(nQM) ? _new_array_memo(K, nQM) : Dict{Tuple{Int,Int}, AbstractMatrix{K}}()
    memoN = _use_array_memo(nQN) ? _new_array_memo(K, nQN) : Dict{Tuple{Int,Int}, AbstractMatrix{K}}()
    rankM = Matrix{Int}(undef, 0, 0)
    rankN = Matrix{Int}(undef, 0, 0)
    locate_ws = _SliceLocateBatchWorkspace()
    scratch = _SliceKernelScratch()
    nd = length(dirs_in)
    p = float(task.agg_p)
    result = 0.0
    @inbounds for idx in indices
        i = mod1(idx, nd)
        j = div(idx - 1, nd) + 1
        w = W[i, j]
        w == 0.0 && continue
        chain, tvals = _slice_chain_collect(
            pi, offs0[j], dirs_in[i], opts_chain;
            endpoints=true, drop_unknown=drop_unknown, locate_ws=locate_ws, filtered...,
        )
        isempty(chain) && continue
        m = length(chain)
        if size(rankM, 1) < m
            rankM = Matrix{Int}(undef, m, m)
        end
        if size(rankN, 1) < m
            rankN = Matrix{Int}(undef, m, m)
        end
        endpoints = _slice_endpoints(chain, tvals)
        pbM = _slice_barcode_packed_with_workspace(M, chain, endpoints, ccM, memoM, rankM)
        pbN = _slice_barcode_packed_with_workspace(N, chain, endpoints, ccN, memoN, rankN)
        d = _packed_distance_value!(scratch, pbM, pbN, dist_kind, task)
        if R === :max
            result = max(result, w * d)
        elseif R === :mean
            result += w * d
        else
            result += w * d^p
        end
    end
    return result
end

function _slice_pair_distance_geometric_packed_fast(
    M::PModule{K},
    N::PModule{K},
    dirs_in,
    offs0,
    W::AbstractMatrix{Float64},
    pi::PLikeEncodingMap,
    opts_chain::InvariantOptions,
    filtered::NamedTuple,
    task::SliceDistanceTask;
    drop_unknown::Bool = true,
)::Float64 where {K}
    ns = length(dirs_in) * length(offs0)
    sumw = sum(W)
    sumw == 0.0 && return 0.0
    agg_mode = (task.agg === mean) ? :mean : (task.agg === maximum) ? :max : task.agg
    reduction = if task.weight_mode == :scale || agg_mode == :max
        Val(:max)
    elseif task.weight_mode == :integrate && agg_mode == :mean
        Val(:mean)
    elseif task.weight_mode == :integrate && agg_mode == :pmean
        Val(:pmean)
    else
        error("_slice_pair_distance_geometric_packed_fast: unsupported reduction")
    end

    build_cache!(M.Q; cover=true, updown=true)
    build_cache!(N.Q; cover=true, updown=true)
    ccM = _get_cover_cache(M.Q)
    ccN = _get_cover_cache(N.Q)
    dist_kind = _slice_distance_fast_kind(task)
    nshards = task.threads ? min(Threads.nthreads(), ns) : 1
    partials = Vector{Float64}(undef, nshards)
    if nshards > 1
        Threads.@threads for slot in 1:nshards
            partials[slot] = _slice_pair_distance_geometric_shard(
                M, N, dirs_in, offs0, W, pi, opts_chain, filtered,
                task, ccM, ccN, dist_kind, slot:nshards:ns, reduction, drop_unknown,
            )
        end
    else
        partials[1] = _slice_pair_distance_geometric_shard(
            M, N, dirs_in, offs0, W, pi, opts_chain, filtered,
            task, ccM, ccN, dist_kind, 1:ns, reduction, drop_unknown,
        )
    end
    result = if reduction isa Val{:max}
        maximum(partials)
    elseif reduction isa Val{:mean}
        sum(partials) / sumw
    else
        (sum(partials) / sumw)^(1 / float(task.agg_p))
    end
    return result / float(task.agg_norm)
end

function _slice_pair_distance_geometric(
    M::PModule{K},
    N::PModule{K},
    dirs_in,
    offs0,
    W::AbstractMatrix{Float64},
    pi::PLikeEncodingMap,
    opts_chain::InvariantOptions,
    filtered::NamedTuple,
    task::SliceDistanceTask;
    drop_unknown::Bool = true,
) where {K}
    nd = length(dirs_in)
    no = length(offs0)
    ns = nd * no
    agg_mode = (task.agg === mean) ? :mean : (task.agg === maximum) ? :max : task.agg
    if _SLICE_USE_PACKED_DISTANCE_FASTPATH[] &&
       _slice_distance_fast_kind(task) != :none &&
       agg_mode in (:mean, :pmean, :max)
        return _slice_pair_distance_geometric_packed_fast(
            M, N, dirs_in, offs0, W, pi, opts_chain, filtered, task;
            drop_unknown = drop_unknown,
        )
    end
    barsM = _packed_grid_undef(PackedFloatBarcode, nd, no)
    barsN = _packed_grid_undef(PackedFloatBarcode, nd, no)

    build_cache!(M.Q; cover=true, updown=true)
    build_cache!(N.Q; cover=true, updown=true)
    ccM = _get_cover_cache(M.Q)
    ccN = _get_cover_cache(N.Q)
    nQM = nvertices(M.Q)
    nQN = nvertices(N.Q)
    use_array_memo_M = _use_array_memo(nQM)
    use_array_memo_N = _use_array_memo(nQN)
    threads = task.threads && Threads.nthreads() > 1

    _foreach_workchunk(ns; threads=threads) do work, _
        local memoM, memoN, rankM, rankN, locate_ws, i, j, chain, tvals, m, endpoints
        memoM = use_array_memo_M ? _new_array_memo(K, nQM) : Dict{Tuple{Int,Int}, AbstractMatrix{K}}()
        memoN = use_array_memo_N ? _new_array_memo(K, nQN) : Dict{Tuple{Int,Int}, AbstractMatrix{K}}()
        rankM = Matrix{Int}(undef, 0, 0)
        rankN = Matrix{Int}(undef, 0, 0)
        locate_ws = _SliceLocateBatchWorkspace()
        @inbounds for idx in work
            i = mod1(idx, nd)
            j = div(idx - 1, nd) + 1
            if W[idx] == 0.0
                barsM[idx] = _empty_packed_float_barcode()
                barsN[idx] = _empty_packed_float_barcode()
                continue
            end
            chain, tvals = _slice_chain_collect(
                pi,
                offs0[j],
                dirs_in[i],
                opts_chain;
                endpoints = true,
                drop_unknown = drop_unknown,
                locate_ws = locate_ws,
                filtered...,
            )
            if isempty(chain)
                barsM[idx] = _empty_packed_float_barcode()
                barsN[idx] = _empty_packed_float_barcode()
                continue
            end
            m = length(chain)
            if size(rankM, 1) < m
                rankM = Matrix{Int}(undef, m, m)
            end
            if size(rankN, 1) < m
                rankN = Matrix{Int}(undef, m, m)
            end
            endpoints = _slice_endpoints(chain, tvals)
            barsM[idx] = _slice_barcode_packed_with_workspace(M, chain, endpoints, ccM, memoM, rankM)
            barsN[idx] = _slice_barcode_packed_with_workspace(N, chain, endpoints, ccN, memoN, rankN)
        end
    end

    return _run_slice_distance_from_barcodes(barsM, barsN, W, task)
end

function slice_barcodes(
    M::PModule{K},
    pi::PLikeEncodingMap;
    opts::InvariantOptions = InvariantOptions(),
    directions = :auto,
    offsets = :auto,
    n_dirs::Integer = 16,
    n_offsets::Integer = 9,
    max_den::Integer = 8,
    include_axes::Bool = false,
    normalize_dirs::Symbol = :none,
    direction_weight::Union{Symbol,Function,Real} = :none,
    offset_weights = nothing,
    normalize_weights::Bool = true,
    offset_margin::Real = 0.05,
    drop_unknown::Bool = true,
    values = nothing,
    threads::Bool = (Threads.nthreads() > 1),
    packed::Bool = false,
    cache::Union{Nothing,SlicePlanCache} = nothing,
    slice_kwargs...
) where {K}
    pi0 = _unwrap_compiled(pi)
    T = _slice_arithmetic(pi0, directions, offsets, opts.box, _slice_parameters(slice_kwargs))
    if values !== nothing || T !== nothing || cache !== nothing
        plan = compile_slices(pi0, opts; directions=directions, offsets=offsets,
            n_dirs=n_dirs, n_offsets=n_offsets, max_den=max_den, include_axes=include_axes,
            normalize_dirs=normalize_dirs, direction_weight=direction_weight,
            offset_weights=offset_weights, normalize_weights=normalize_weights,
            offset_margin=offset_margin, drop_unknown=drop_unknown, threads=threads,
            cache=cache, slice_kwargs...)
        values === nothing && return slice_barcodes(M, plan; packed, threads)
        return _barcodes_on_plan(M, plan, values; packed, threads)
    end
    prep = _prepare_geometric_slice_query(
        pi,
        opts;
        directions = directions,
        offsets = offsets,
        n_dirs = n_dirs,
        n_offsets = n_offsets,
        max_den = max_den,
        include_axes = include_axes,
        normalize_dirs = normalize_dirs,
        direction_weight = direction_weight,
        offset_weights = offset_weights,
        normalize_weights = normalize_weights,
        offset_margin = offset_margin,
        slice_kwargs...,
    )

    if isempty(prep.dirs_in)
        bars0 = packed ? _packed_grid_undef(PackedFloatBarcode, 0, 0) : Matrix{FloatBarcode}(undef, 0, 0)
        return _slice_barcodes_result(bars0, prep.weights, prep.dirs_in, prep.offs)
    end

    bars = _slice_barcodes_geometric_packed(
        M, prep.dirs_in, prep.offs, pi, prep.opts_chain, prep.filtered; drop_unknown, threads)
    return _slice_barcodes_result_from_packed(bars, prep.weights, prep.dirs_in, prep.offs; packed)
end

# -----------------------------------------------------------------------------
# Opts-aware slice_barcodes adapter
# -----------------------------------------------------------------------------

function slice_barcodes(M::PModule, pi::Union{ZnEncodingMap,CompiledEncoding{<:ZnEncodingMap}},
                        opts::InvariantOptions; threads::Bool=_default_threads(opts.threads), kwargs...)
    return slice_barcodes(M, pi; opts, threads, kwargs...)
end

# Bounds from a collection of barcodes.
function _barcode_bounds_collection(bcs)
    bmin = Inf
    dmax = -Inf
    pmax = 0.0
    for bc in bcs
        for (bd, mult) in bc
            iszero(_barcode_multiplicity(mult)) && continue
            b0, d0 = bd
            b = float(b0)
            d = float(d0)
            d > b || continue
            bmin = min(bmin, b)
            dmax = max(dmax, d)
            pmax = max(pmax, d - b)
        end
    end
    if bmin == Inf
        bmin = 0.0
        dmax = 1.0
        pmax = 1.0
    end
    return bmin, dmax, pmax
end

# Convert a user featurizer output to a numeric vector.
function _as_feature_vector(x)::Vector{Float64}
    if x isa Real
        return Float64[float(x)]
    elseif x isa AbstractVector
        return Float64[float(v) for v in x]
    else
        error("featurizer must return a real or a vector of reals; got $(typeof(x))")
    end
end

# Default t-grid (global, so features align across slices).
function _default_tgrid_from_barcodes(bcs; nsteps::Int=401)::Vector{Float64}
    bmin, dmax, _ = _barcode_bounds_collection(bcs)
    nsteps < 2 && (nsteps = 2)
    if bmin == dmax
        bmin -= 0.5
        dmax += 0.5
    end
    return collect(range(bmin, dmax; length=nsteps))
end

# Default image grids (global, so features align across slices).
function _default_image_grids_from_barcodes(
    bcs;
    img_xgrid=nothing,
    img_ygrid=nothing,
    img_birth_range=nothing,
    img_pers_range=nothing,
    img_nbirth::Int=20,
    img_npers::Int=20
)
    bmin, dmax, pmax = _barcode_bounds_collection(bcs)

    xg = if img_xgrid === nothing
        br = (img_birth_range === nothing) ? (bmin, dmax) : img_birth_range
        _grid_from_range(br, img_nbirth)
    else
        Float64[float(x) for x in collect(img_xgrid)]
    end

    yg = if img_ygrid === nothing
        pr = (img_pers_range === nothing) ? (0.0, pmax) : img_pers_range
        _grid_from_range(pr, img_npers)
    else
        Float64[float(y) for y in collect(img_ygrid)]
    end

    return xg, yg
end

# Aggregate per-slice feature vectors (explicit slices).
function _aggregate_feature_vectors(
    feats::AbstractVector{<:AbstractVector{Float64}},
    W::AbstractVector{Float64};
    aggregate::Symbol=:mean,
    unwrap_scalar::Bool=true
)
    ns = length(feats)
    ns > 0 || error("_aggregate_feature_vectors: empty feature list")
    d = length(feats[1])

    # Shape check
    for i in 2:ns
        length(feats[i]) == d || error("_aggregate_feature_vectors: feature length mismatch")
    end

    if aggregate == :stack
        A = zeros(Float64, ns, d)
        for i in 1:ns
            for j in 1:d
                A[i, j] = feats[i][j]
            end
        end
        if unwrap_scalar && d == 1
            return vec(A)
        end
        return A
    elseif aggregate == :sum || aggregate == :mean
        acc = zeros(Float64, d)
        sumw = sum(W)
        for i in 1:ns
            w = W[i]
            w == 0.0 && continue
            for j in 1:d
                acc[j] += w * feats[i][j]
            end
        end
        if aggregate == :mean
            sumw > 0.0 || error("slice_features: total weight is zero")
            acc ./= sumw
        end
        if unwrap_scalar && d == 1
            return acc[1]
        end
        return acc
    else
        error("slice_features: aggregate must be :mean, :sum, or :stack")
    end
end

# Aggregate per-slice feature vectors (geometric slices, 2D array of slices).
function _aggregate_feature_vectors(
    feats::AbstractMatrix{<:AbstractVector{Float64}},
    W::AbstractMatrix{Float64};
    aggregate::Symbol=:mean,
    unwrap_scalar::Bool=true
)
    nd, no = size(feats)
    d = length(feats[1, 1])

    # Shape check
    for i in 1:nd, j in 1:no
        length(feats[i, j]) == d || error("_aggregate_feature_vectors: feature length mismatch")
    end

    if aggregate == :stack
        A = zeros(Float64, nd, no, d)
        for i in 1:nd, j in 1:no
            for k in 1:d
                A[i, j, k] = feats[i, j][k]
            end
        end
        if unwrap_scalar && d == 1
            B = zeros(Float64, nd, no)
            for i in 1:nd, j in 1:no
                B[i, j] = A[i, j, 1]
            end
            return B
        end
        return A
    elseif aggregate == :sum || aggregate == :mean
        acc = zeros(Float64, d)
        sumw = sum(W)
        for i in 1:nd, j in 1:no
            w = W[i, j]
            w == 0.0 && continue
            for k in 1:d
                acc[k] += w * feats[i, j][k]
            end
        end
        if aggregate == :mean
            sumw > 0.0 || error("slice_features: total weight is zero")
            acc ./= sumw
        end
        if unwrap_scalar && d == 1
            return acc[1]
        end
        return acc
    else
        error("slice_features: aggregate must be :mean, :sum, or :stack")
    end
end

"""
    slice_features(M, slices; featurizer=:landscape, aggregate=:mean, ...) -> SliceFeaturesResult
    slice_features(M, pi; directions, offsets, featurizer=:landscape, aggregate=:mean, ...) -> SliceFeaturesResult

Compute multiparameter "slice features" by:
1) slicing a multi-parameter module into many 1D modules (fibers/lines),
2) computing a 1D featurization per slice,
3) aggregating across slices.

This supports the standard ML pipeline described in the multiparameter
literature (slice barcodes -> aggregate 1D vectorizations).

Supported `featurizer` values:
- `:landscape`  -> flatten persistence landscapes on a common `tgrid`
- `:image`      -> flatten persistence images on common grids
- `:silhouette` -> persistence silhouette on a common `tgrid`
- `:entropy`    -> persistent entropy (scalar)
- `:summary`    -> a small vector of summary stats
- or any function `bc -> real_or_vector`

Aggregation modes (`aggregate`):
- `:mean`  -> weighted average
- `:sum`   -> weighted sum
- `:stack` -> return per-slice features (matrix for explicit slices, 3D array for geometric slices)

Key options:
- `normalize_weights`: normalize slice weights (default true)
- `unwrap_scalar`: return scalar when the feature dimension is 1 (default true)

Returns a [`SliceFeaturesResult`](@ref). Use [`slice_features`](@ref) on the
result for the feature payload and [`slice_weights`](@ref) for the aligned
slice weights.
"""
function slice_features(
    M::PModule{K},
    slices::AbstractVector;
    featurizer=:landscape,
    aggregate::Symbol=:mean,
    default_weight::Real=1.0,
    normalize_weights::Bool=true,
    unwrap_scalar::Bool=true,
    threads::Bool = (Threads.nthreads() > 1),
    # Landscape / silhouette defaults:
    kmax::Int=5,
    tgrid=nothing,
    tgrid_nsteps::Int=401,
    # Silhouette options:
    sil_weighting=:persistence,
    sil_p::Real=1,
    sil_normalize::Bool=true,
    # Image options:
    img_xgrid=nothing,
    img_ygrid=nothing,
    img_birth_range=nothing,
    img_pers_range=nothing,
    img_nbirth::Int=20,
    img_npers::Int=20,
    img_sigma::Real=1.0,
    img_coords::Symbol=:birth_persistence,
    img_weighting=:persistence,
    img_p::Real=1,
    img_normalize::Symbol=:none,
    # Entropy options:
    entropy_normalize::Bool=true,
    entropy_weighting=:persistence,
    entropy_p::Real=1,
    # Summary options:
    summary_fields=_DEFAULT_BARCODE_SUMMARY_FIELDS,
    summary_normalize_entropy::Bool=true
) where {K}
    specs = collect_slices(slices; default_weight=default_weight)
    data = slice_barcodes(M, specs;
        normalize_weights=normalize_weights,
        threads=threads,
        packed=true)
    bcs = data.barcodes
    W = data.weights

    # Global grids if needed
    tg = tgrid
    if (featurizer == :landscape || featurizer == :silhouette) && tg === nothing
        tg = _default_tgrid_from_barcodes(bcs; nsteps=tgrid_nsteps)
    end
    if tg !== nothing
        tg = _clean_tgrid(tg)
    end

    xg = nothing
    yg = nothing
    if featurizer == :image
        xg, yg = _default_image_grids_from_barcodes(
            bcs;
            img_xgrid=img_xgrid,
            img_ygrid=img_ygrid,
            img_birth_range=img_birth_range,
            img_pers_range=img_pers_range,
            img_nbirth=img_nbirth,
            img_npers=img_npers
        )
    end

    feats = Vector{Vector{Float64}}(undef, length(bcs))
    if threads && Threads.nthreads() > 1
        Threads.@threads for i in 1:length(bcs)
            local bc, pl, s, PI, e
            bc = bcs[i]
            if featurizer == :landscape
                pl = persistence_landscape(bc; kmax=kmax, tgrid=tg)
                feats[i] = _landscape_feature_vector(pl)
            elseif featurizer == :silhouette
                s = persistence_silhouette(bc; tgrid=tg, weighting=sil_weighting, p=sil_p, normalize=sil_normalize)
                feats[i] = Float64[s...]
            elseif featurizer == :image
                PI = persistence_image(bc;
                                       xgrid=xg,
                                       ygrid=yg,
                                       sigma=img_sigma,
                                       coords=img_coords,
                                       weighting=img_weighting,
                                       p=img_p,
                                       normalize=img_normalize)
                feats[i] = _image_feature_vector(PI)
            elseif featurizer == :entropy
                e = barcode_entropy(bc; normalize=entropy_normalize, weighting=entropy_weighting, p=entropy_p)
                feats[i] = Float64[float(e)]
            elseif featurizer == :summary
                feats[i] = _barcode_summary_vector(bc; fields=summary_fields, normalize_entropy=summary_normalize_entropy)
            elseif featurizer isa Function
                feats[i] = _as_feature_vector(featurizer(bc))
            else
                error("slice_features: unknown featurizer $(featurizer)")
            end
        end
    else
        for i in 1:length(bcs)
            bc = bcs[i]
            if featurizer == :landscape
                pl = persistence_landscape(bc; kmax=kmax, tgrid=tg)
                feats[i] = _landscape_feature_vector(pl)
            elseif featurizer == :silhouette
                s = persistence_silhouette(bc; tgrid=tg, weighting=sil_weighting, p=sil_p, normalize=sil_normalize)
                feats[i] = Float64[s...]
            elseif featurizer == :image
                PI = persistence_image(bc;
                                       xgrid=xg,
                                       ygrid=yg,
                                       sigma=img_sigma,
                                       coords=img_coords,
                                       weighting=img_weighting,
                                       p=img_p,
                                       normalize=img_normalize)
                feats[i] = _image_feature_vector(PI)
            elseif featurizer == :entropy
                e = barcode_entropy(bc; normalize=entropy_normalize, weighting=entropy_weighting, p=entropy_p)
                feats[i] = Float64[float(e)]
            elseif featurizer == :summary
                feats[i] = _barcode_summary_vector(bc; fields=summary_fields, normalize_entropy=summary_normalize_entropy)
            elseif featurizer isa Function
                feats[i] = _as_feature_vector(featurizer(bc))
            else
                error("slice_features: unknown featurizer $(featurizer)")
            end
        end
    end

    out = _aggregate_feature_vectors(feats, W; aggregate=aggregate, unwrap_scalar=unwrap_scalar)
    return _slice_features_result(out, W; featurizer=featurizer, aggregate=aggregate)
end

slice_features(M::PModule{K}, chain::AbstractVector{Int}; kwargs...) where {K} =
    slice_features(M, [chain]; kwargs...)

function slice_features(
    M::PModule{K},
    plan::CompiledSlicePlan;
    featurizer=:landscape,
    aggregate::Symbol=:mean,
    normalize_weights::Bool=true,
    unwrap_scalar::Bool=true,
    threads::Bool = (Threads.nthreads() > 1),
    # Landscape / silhouette defaults:
    kmax::Int=5,
    tgrid=nothing,
    tgrid_nsteps::Int=401,
    # Silhouette options:
    sil_weighting=:persistence,
    sil_p::Real=1,
    sil_normalize::Bool=true,
    # Image options:
    img_xgrid=nothing,
    img_ygrid=nothing,
    img_birth_range=nothing,
    img_pers_range=nothing,
    img_nbirth::Int=20,
    img_npers::Int=20,
    img_sigma::Real=1.0,
    img_coords::Symbol=:birth_persistence,
    img_weighting=:persistence,
    img_p::Real=1,
    img_normalize::Symbol=:none,
    # Entropy options:
    entropy_normalize::Bool=true,
    entropy_weighting=:persistence,
    entropy_p::Real=1,
    # Summary options:
    summary_fields=_DEFAULT_BARCODE_SUMMARY_FIELDS,
    summary_normalize_entropy::Bool=true
) where {K}
    cacheM = module_cache(M)
    data = slice_barcodes(M, plan; packed=true, threads=threads)
    bcs = data.barcodes
    W = normalize_weights ? data.weights : copy(data.weights)

    # Global grids if needed
    tg = tgrid
    if (featurizer == :landscape || featurizer == :silhouette) && tg === nothing
        tg = _default_tgrid_from_barcodes(bcs; nsteps=tgrid_nsteps)
    end
    if tg !== nothing
        tg = _clean_tgrid(tg)
    end

    if featurizer == :landscape &&
       _SLICE_USE_LANDSCAPE_FEATURE_CACHE[] &&
       bcs isa PackedBarcodeGrid{PackedFloatBarcode}
        feats = _landscape_feature_cache(cacheM, plan, bcs, tg, kmax; threads=threads)
        out = _aggregate_feature_vectors(reshape(feats, size(bcs)...), W; aggregate=aggregate, unwrap_scalar=unwrap_scalar)
        return _slice_features_result(out, W; featurizer=featurizer, aggregate=aggregate)
    end

    xg = nothing
    yg = nothing
    if featurizer == :image
        xg, yg = _default_image_grids_from_barcodes(
            bcs;
            img_xgrid=img_xgrid,
            img_ygrid=img_ygrid,
            img_birth_range=img_birth_range,
            img_pers_range=img_pers_range,
            img_nbirth=img_nbirth,
            img_npers=img_npers
        )
    end

    nd, no = size(bcs)
    feats = Array{Vector{Float64}}(undef, nd, no)
    if threads && Threads.nthreads() > 1
        Threads.@threads for k in 1:(nd * no)
            local i, j, bc, pl, s, PI, e
            i = div(k - 1, no) + 1
            j = (k - 1) % no + 1
            bc = bcs[i, j]
            if featurizer == :landscape
                pl = persistence_landscape(bc; kmax=kmax, tgrid=tg)
                feats[i, j] = _landscape_feature_vector(pl)
            elseif featurizer == :silhouette
                s = persistence_silhouette(bc; tgrid=tg, weighting=sil_weighting, p=sil_p, normalize=sil_normalize)
                feats[i, j] = Float64[s...]
            elseif featurizer == :image
                PI = persistence_image(bc;
                                       xgrid=xg,
                                       ygrid=yg,
                                       sigma=img_sigma,
                                       coords=img_coords,
                                       weighting=img_weighting,
                                       p=img_p,
                                       normalize=img_normalize)
                feats[i, j] = _image_feature_vector(PI)
            elseif featurizer == :entropy
                e = barcode_entropy(bc; normalize=entropy_normalize, weighting=entropy_weighting, p=entropy_p)
                feats[i, j] = Float64[float(e)]
            elseif featurizer == :summary
                feats[i, j] = _barcode_summary_vector(bc; fields=summary_fields, normalize_entropy=summary_normalize_entropy)
            elseif featurizer isa Function
                feats[i, j] = _as_feature_vector(featurizer(bc))
            else
                error("slice_features: unknown featurizer $(featurizer)")
            end
        end
    else
        for i in 1:nd, j in 1:no
            bc = bcs[i, j]
            if featurizer == :landscape
                pl = persistence_landscape(bc; kmax=kmax, tgrid=tg)
                feats[i, j] = _landscape_feature_vector(pl)
            elseif featurizer == :silhouette
                s = persistence_silhouette(bc; tgrid=tg, weighting=sil_weighting, p=sil_p, normalize=sil_normalize)
                feats[i, j] = Float64[s...]
            elseif featurizer == :image
                PI = persistence_image(bc;
                                       xgrid=xg,
                                       ygrid=yg,
                                       sigma=img_sigma,
                                       coords=img_coords,
                                       weighting=img_weighting,
                                       p=img_p,
                                       normalize=img_normalize)
                feats[i, j] = _image_feature_vector(PI)
            elseif featurizer == :entropy
                e = barcode_entropy(bc; normalize=entropy_normalize, weighting=entropy_weighting, p=entropy_p)
                feats[i, j] = Float64[float(e)]
            elseif featurizer == :summary
                feats[i, j] = _barcode_summary_vector(bc; fields=summary_fields, normalize_entropy=summary_normalize_entropy)
            elseif featurizer isa Function
                feats[i, j] = _as_feature_vector(featurizer(bc))
            else
                error("slice_features: unknown featurizer $(featurizer)")
            end
        end
    end

    out = _aggregate_feature_vectors(feats, W; aggregate=aggregate, unwrap_scalar=unwrap_scalar)
    return _slice_features_result(out, W; featurizer=featurizer, aggregate=aggregate)
end

function slice_features(
    M::PModule{K},
    pi;
    opts::InvariantOptions=InvariantOptions(),
    directions=nothing,
    offsets=nothing,
    featurizer=:landscape,
    aggregate::Symbol=:mean,
    normalize_weights::Bool=true,
    unwrap_scalar::Bool=true,
    threads::Bool = (Threads.nthreads() > 1),
    # Geometric slice parameters:
    tmin::Union{Real,Nothing}=nothing,
    tmax::Union{Real,Nothing}=nothing,
    nsteps::Int=401,
    kmin=nothing,
    kmax_param=nothing,
    strict::Bool=true,
    drop_unknown::Bool=true,
    dedup::Bool=true,
    normalize_dirs::Symbol=:none,
    direction_weight::Symbol=:none,
    offset_weights=nothing,
    # Landscape / silhouette defaults:
    kmax::Int=5,
    tgrid=nothing,
    tgrid_nsteps::Int=401,
    # Silhouette options:
    sil_weighting=:persistence,
    sil_p::Real=1,
    sil_normalize::Bool=true,
    # Image options:
    img_xgrid=nothing,
    img_ygrid=nothing,
    img_birth_range=nothing,
    img_pers_range=nothing,
    img_nbirth::Int=20,
    img_npers::Int=20,
    img_sigma::Real=1.0,
    img_coords::Symbol=:birth_persistence,
    img_weighting=:persistence,
    img_p::Real=1,
    img_normalize::Symbol=:none,
    # Entropy options:
    entropy_normalize::Bool=true,
    entropy_weighting=:persistence,
    entropy_p::Real=1,
    # Summary options:
    summary_fields=_DEFAULT_BARCODE_SUMMARY_FIELDS,
    summary_normalize_entropy::Bool=true,
    cache::Union{Nothing,SlicePlanCache}=nothing,
    slice_kwargs...
) where {K}
    strict0 = opts.strict === nothing ? strict : opts.strict
    opts0 = InvariantOptions(
        axes=opts.axes,
        axes_policy=opts.axes_policy,
        max_axis_len=opts.max_axis_len,
        box=opts.box,
        threads=opts.threads,
        strict=strict0,
        pl_mode=opts.pl_mode,
    )
    data = slice_barcodes(M, pi;
                          opts=opts0,
                          directions=directions,
                          offsets=offsets,
                          tmin=tmin,
                          tmax=tmax,
                          nsteps=nsteps,
                          kmin=kmin,
                          kmax_param=kmax_param,
                          drop_unknown=drop_unknown,
                          dedup=dedup,
                          normalize_dirs=normalize_dirs,
                          direction_weight=direction_weight,
                          offset_weights=offset_weights,
                          normalize_weights=normalize_weights,
                          cache=cache,
                          packed=true,
                          slice_kwargs...)

    bcs = data.barcodes
    W = data.weights

    # Global grids if needed
    tg = tgrid
    if (featurizer == :landscape || featurizer == :silhouette) && tg === nothing
        tg = _default_tgrid_from_barcodes(bcs; nsteps=tgrid_nsteps)
    end
    if tg !== nothing
        tg = _clean_tgrid(tg)
    end

    xg = nothing
    yg = nothing
    if featurizer == :image
        xg, yg = _default_image_grids_from_barcodes(
            bcs;
            img_xgrid=img_xgrid,
            img_ygrid=img_ygrid,
            img_birth_range=img_birth_range,
            img_pers_range=img_pers_range,
            img_nbirth=img_nbirth,
            img_npers=img_npers
        )
    end

    nd, no = size(bcs)
    feats = Array{Vector{Float64}}(undef, nd, no)
    if threads && Threads.nthreads() > 1
        Threads.@threads for k in 1:(nd * no)
            local i, j, bc, pl, s, PI, e
            i = div(k - 1, no) + 1
            j = (k - 1) % no + 1
            bc = bcs[i, j]
            if featurizer == :landscape
                pl = persistence_landscape(bc; kmax=kmax, tgrid=tg)
                feats[i, j] = _landscape_feature_vector(pl)
            elseif featurizer == :silhouette
                s = persistence_silhouette(bc; tgrid=tg, weighting=sil_weighting, p=sil_p, normalize=sil_normalize)
                feats[i, j] = Float64[s...]
            elseif featurizer == :image
                PI = persistence_image(bc;
                                       xgrid=xg,
                                       ygrid=yg,
                                       sigma=img_sigma,
                                       coords=img_coords,
                                       weighting=img_weighting,
                                       p=img_p,
                                       normalize=img_normalize)
                feats[i, j] = _image_feature_vector(PI)
            elseif featurizer == :entropy
                e = barcode_entropy(bc; normalize=entropy_normalize, weighting=entropy_weighting, p=entropy_p)
                feats[i, j] = Float64[float(e)]
            elseif featurizer == :summary
                feats[i, j] = _barcode_summary_vector(bc; fields=summary_fields, normalize_entropy=summary_normalize_entropy)
            elseif featurizer isa Function
                feats[i, j] = _as_feature_vector(featurizer(bc))
            else
                error("slice_features: unknown featurizer $(featurizer)")
            end
        end
    else
        for i in 1:nd, j in 1:no
            bc = bcs[i, j]
            if featurizer == :landscape
                pl = persistence_landscape(bc; kmax=kmax, tgrid=tg)
                feats[i, j] = _landscape_feature_vector(pl)
            elseif featurizer == :silhouette
                s = persistence_silhouette(bc; tgrid=tg, weighting=sil_weighting, p=sil_p, normalize=sil_normalize)
                feats[i, j] = Float64[s...]
            elseif featurizer == :image
                PI = persistence_image(bc;
                                       xgrid=xg,
                                       ygrid=yg,
                                       sigma=img_sigma,
                                       coords=img_coords,
                                       weighting=img_weighting,
                                       p=img_p,
                                       normalize=img_normalize)
                feats[i, j] = _image_feature_vector(PI)
            elseif featurizer == :entropy
                e = barcode_entropy(bc; normalize=entropy_normalize, weighting=entropy_weighting, p=entropy_p)
                feats[i, j] = Float64[float(e)]
            elseif featurizer == :summary
                feats[i, j] = _barcode_summary_vector(bc; fields=summary_fields, normalize_entropy=summary_normalize_entropy)
            elseif featurizer isa Function
                feats[i, j] = _as_feature_vector(featurizer(bc))
            else
                error("slice_features: unknown featurizer $(featurizer)")
            end
        end
    end

    out = _aggregate_feature_vectors(feats, W; aggregate=aggregate, unwrap_scalar=unwrap_scalar)
    return _slice_features_result(out, W; featurizer=featurizer, aggregate=aggregate)
end

# Kernel between 1D barcodes (used by slice_kernel).
function _barcode_kernel(
    bA,
    bB;
    kind=:bottleneck_gaussian,
    sigma::Real=1.0,
    gamma=nothing,

    # Wasserstein kernel parameters:
    p::Real=2,
    q::Real=Inf,

    # Landscape kernel parameters:
    tgrid=nothing,
    kmax::Int=5
)::Float64
    if kind isa Function
        return float(kind(bA, bB))
    end

    if kind == :bottleneck_gaussian
        d = bottleneck_distance(bA, bB)
        g = (gamma === nothing) ? (1.0 / (2.0 * float(sigma)^2)) : float(gamma)
        float(sigma) > 0 || error("_barcode_kernel: sigma must be > 0 for gaussian kernels")
        return exp(-g * d * d)
    elseif kind == :bottleneck_laplacian
        d = bottleneck_distance(bA, bB)
        float(sigma) > 0 || error("_barcode_kernel: sigma must be > 0 for laplacian kernels")
        return exp(-d / float(sigma))
    elseif kind == :landscape_gaussian
        tgrid === nothing && error("_barcode_kernel: tgrid required for landscape kernels")
        plA = persistence_landscape(bA; kmax=kmax, tgrid=tgrid)
        plB = persistence_landscape(bB; kmax=kmax, tgrid=tgrid)
        vA = _landscape_feature_vector(plA)
        vB = _landscape_feature_vector(plB)
        d = norm(vA - vB)
        g = (gamma === nothing) ? (1.0 / (2.0 * float(sigma)^2)) : float(gamma)
        float(sigma) > 0 || error("_barcode_kernel: sigma must be > 0 for gaussian kernels")
        return exp(-g * d * d)
    elseif kind == :landscape_laplacian
        tgrid === nothing && error("_barcode_kernel: tgrid required for landscape kernels")
        plA = persistence_landscape(bA; kmax=kmax, tgrid=tgrid)
        plB = persistence_landscape(bB; kmax=kmax, tgrid=tgrid)
        vA = _landscape_feature_vector(plA)
        vB = _landscape_feature_vector(plB)
        d = norm(vA - vB)
        float(sigma) > 0 || error("_barcode_kernel: sigma must be > 0 for laplacian kernels")
        return exp(-d / float(sigma))
    elseif kind == :landscape_linear
        tgrid === nothing && error("_barcode_kernel: tgrid required for landscape kernels")
        plA = persistence_landscape(bA; kmax=kmax, tgrid=tgrid)
        plB = persistence_landscape(bB; kmax=kmax, tgrid=tgrid)
        vA = _landscape_feature_vector(plA)
        vB = _landscape_feature_vector(plB)
        return dot(vA, vB)
    elseif kind == :wasserstein_gaussian
        sigma > 0 || error("_barcode_kernel: sigma must be > 0")
        d = wasserstein_distance(bA, bB; p=p, q=q)
        return exp(-(d * d) / (2 * float(sigma)^2))
    elseif kind == :wasserstein_laplacian
        sigma > 0 || error("_barcode_kernel: sigma must be > 0")
        d = wasserstein_distance(bA, bB; p=p, q=q)
        return exp(-d / float(sigma))
    else
        error("_barcode_kernel: unknown kind $(kind)")
    end
end

"""
    slice_kernel(M, N, slices; kind=:bottleneck_gaussian, ...) -> Float64
    slice_kernel(M, N, pi; directions, offsets, kind=:bottleneck_gaussian, ...) -> Float64

Compute a sliced kernel by:
- restricting `M` and `N` to each slice,
- computing a 1D kernel per slice,
- averaging (weighted) across slices.

This matches the "sliced-kernel" pattern common in the multiparameter
literature (integrate 1-parameter kernels over lines).

Supported `kind` values:
- `:bottleneck_gaussian`  (Gaussian kernel on bottleneck distance)
- `:bottleneck_laplacian` (Laplacian kernel on bottleneck distance)
- `:landscape_gaussian`   (Gaussian kernel on L2 distance between landscape vectors)
- `:landscape_laplacian`
- `:landscape_linear`     (linear kernel on landscape vectors)
- `:wasserstein_gaussian` (Gaussian kernel on p-Wasserstein distance)
- `:wasserstein_laplacian`
- or any function `(bcM, bcN) -> Float64`
"""
function slice_kernel(
    M::PModule{K},
    N::PModule{K},
    slices::AbstractVector;
    kind=:bottleneck_gaussian,
    sigma::Real=1.0,
    gamma=nothing,
    p::Real = 2,
    q::Real = Inf,
    default_weight::Real=1.0,
    normalize_weights::Bool=true,
    # Landscape kernel parameters:
    tgrid=nothing,
    tgrid_nsteps::Int=401,
    kmax::Int=5,
    threads::Bool = (Threads.nthreads() > 1)
)::Float64 where {K}
    dataM = slice_barcodes(M, slices;
                           default_weight=default_weight,
                           normalize_weights=normalize_weights,
                           packed=true,
                           threads=threads)
    dataN = slice_barcodes(N, slices;
                           default_weight=default_weight,
                           normalize_weights=normalize_weights,
                           packed=true,
                           threads=threads)

    bM = dataM.barcodes
    bN = dataN.barcodes
    W = dataM.weights

    length(bM) == length(bN) || error("slice_kernel: slice list length mismatch")

    tg = tgrid
    if (kind == :landscape_gaussian || kind == :landscape_laplacian || kind == :landscape_linear) && tg === nothing
        # Choose a common global grid based on both families of barcodes.
        tg = _default_tgrid_from_barcodes(vcat(bM, bN); nsteps=tgrid_nsteps)
    end
    if tg !== nothing
        tg = _clean_tgrid(tg)
    end

    sumw = sum(W)
    sumw > 0.0 || error("slice_kernel: total weight is zero")

    if threads && Threads.nthreads() > 1
        nT = Threads.nthreads()
        acc_by_slot = fill(0.0, nT)
        Threads.@threads for slot in 1:nT
            local acc, w
            acc = 0.0
            for i in slot:nT:length(bM)
                w = W[i]
                w == 0.0 && continue
                acc += w * _barcode_kernel(bM[i], bN[i];
                                           kind=kind, sigma=sigma, gamma=gamma,
                                           p=p, q=q, tgrid=tg, kmax=kmax)
            end
            acc_by_slot[slot] = acc
        end
        acc = sum(acc_by_slot)
    else
        acc = 0.0
        for i in 1:length(bM)
            w = W[i]
            w == 0.0 && continue
            acc += w * _barcode_kernel(bM[i], bN[i];
                                       kind=kind, sigma=sigma, gamma=gamma,
                                       p=p, q=q, tgrid=tg, kmax=kmax)
        end
    end

    # Always return the weighted average (not the raw weighted sum).
    return acc / sumw
end

slice_kernel(M::PModule{K}, N::PModule{K}, chain::AbstractVector{Int}; kwargs...) where {K} =
    slice_kernel(M, N, [chain]; kwargs...)

function slice_kernel(
    M::PModule{K},
    N::PModule{K},
    plan::CompiledSlicePlan;
    kind=:bottleneck_gaussian,
    sigma::Real=1.0,
    gamma=nothing,
    p::Real = 2,
    q::Real = Inf,
    tgrid=nothing,
    tgrid_nsteps::Int=401,
    kmax::Int=5,
    threads::Bool = (Threads.nthreads() > 1),
)::Float64 where {K}
    task = SliceKernelTask(;
        kind = kind,
        sigma = float(sigma),
        gamma = gamma,
        p = float(p),
        q = float(q),
        tgrid = tgrid,
        tgrid_nsteps = tgrid_nsteps,
        kmax = kmax,
        threads = threads,
    )
    return run_invariants(plan, module_cache(M, N), task)
end

function slice_kernel(
    M::PModule{K},
    N::PModule{K},
    pi;
    directions=nothing,
    offsets=nothing,
    kind=:bottleneck_gaussian,
    sigma::Real=1.0,
    gamma=nothing,
    p::Real = 2,
    q::Real = Inf,
    normalize_weights::Bool=true,
    # Geometric slice parameters:
    tmin::Union{Real,Nothing}=nothing,
    tmax::Union{Real,Nothing}=nothing,
    nsteps::Int=401,
    kmin=nothing,
    kmax_param=nothing,
    strict::Bool=true,
    drop_unknown::Bool=true,
    dedup::Bool=true,
    normalize_dirs::Symbol=:none,
    direction_weight::Symbol=:none,
    offset_weights=nothing,
    # Landscape kernel parameters:
    tgrid=nothing,
    tgrid_nsteps::Int=401,
    kmax::Int=5,
    threads::Bool = (Threads.nthreads() > 1),
    slice_kwargs...
)::Float64 where {K}
    box0 = get(slice_kwargs, :box, nothing)
    strict0 = get(slice_kwargs, :strict, strict)
    tmin0 = tmin
    tmax0 = tmax
    if box0 === nothing && tmin0 === nothing && tmax0 === nothing && pi isa PLikeEncodingMap
        box0 = :auto
    end
    opts_compile = InvariantOptions(box = box0, strict = strict0, threads = threads)
    slice_kwargs0 = (; (k => v for (k, v) in pairs(slice_kwargs) if k != :box && k != :strict)...)
    plan = compile_slices(
        pi,
        opts_compile;
        directions = directions,
        offsets = offsets,
        normalize_dirs = normalize_dirs,
        direction_weight = direction_weight,
        offset_weights = offset_weights,
        normalize_weights = normalize_weights,
        drop_unknown = drop_unknown,
        threads = threads,
        tmin = tmin,
        tmax = tmax,
        nsteps = nsteps,
        kmin = kmin,
        kmax_param = kmax_param,
        dedup = dedup,
        slice_kwargs0...
    )
    task = SliceKernelTask(;
        kind = kind,
        sigma = float(sigma),
        gamma = gamma,
        p = float(p),
        q = float(q),
        tgrid = tgrid,
        tgrid_nsteps = tgrid_nsteps,
        kmax = kmax,
        threads = threads,
    )
    return run_invariants(plan, module_cache(M, N), task)
end

# Convenience wrappers: allow working directly with presentations.
slice_barcodes(H::FringeModule{K}, args...; kwargs...) where {K} =
    slice_barcodes(pmodule_from_fringe(H), args...; kwargs...)
slice_features(H::FringeModule{K}, args...; kwargs...) where {K} =
    slice_features(pmodule_from_fringe(H), args...; kwargs...)
slice_kernel(H::FringeModule{K}, H2::FringeModule{K}, args...; kwargs...) where {K} =
    slice_kernel(pmodule_from_fringe(H), pmodule_from_fringe(H2), args...; kwargs...)

import ..CoreModules: _register_runtime_cache!
_register_runtime_cache!(:slice_plans, _GLOBAL_SLICE_PLAN_CACHE.plans; retention=:until_reset, cache_lock=_GLOBAL_SLICE_PLAN_CACHE.lock)
_register_runtime_cache!(:slice_modules, _GLOBAL_SLICE_MODULE_CACHE; retention=:until_reset, cache_lock=_GLOBAL_SLICE_MODULE_CACHE_LOCK)

import ..CoreModules: _session_helper_counts
_session_helper_counts(cache::SlicePlanCache) = lock(() -> (plans=length(cache.plans),), cache.lock)

end # module SliceInvariants
