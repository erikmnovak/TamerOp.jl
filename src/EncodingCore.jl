"""
    EncodingCore

Shared encoding-map abstractions, compiled encoding wrappers, and query-shape
validation for the finite-encoding layer.

Ownership map
- `AbstractPLikeEncodingMap` defines the shared contract for encoding-map
  objects that support `dimension`, `locate`, and batched query classification.
- [`CompiledEncoding`](@ref) owns the inspectable wrapper that attaches a
  backend encoding map to its finite encoding poset.
- [`GridEncodingMap`](@ref) owns the lightweight axis-aligned grid encoding
  implementation used in tests, examples, and backend-adjacent workflows.
- `check_encoding_map`, `check_compiled_encoding`, `check_query_point`, and
  `check_query_matrix` own the canonical notebook-friendly validation surface
  for encoding objects and query shapes.
- [`encoding_summary`](@ref) and the semantic accessors
  `encoding_poset`/`encoding_map`/`encoding_axes`/`encoding_representatives`
  own cheap inspection of compiled/query-facing encoding objects.

What this module does not own
- finite encoding records such as `EncodingMap`, `UptightEncoding`, and
  postcomposition helpers; those belong to `Encoding`,
- backend-specific finite encodings such as `ZnEncoding` and PL encodings,
- geometry ownership for polyhedral or region-level exact queries; those belong
  to `PLBackend` and `PLPolyhedra`,
- workflow orchestration and invariant algorithms; those belong to `Results`,
  `Workflow`, and the invariant-family owners.

Contributor note
- put shared query-shape contracts, compiled-wrapper semantics, and lightweight
  encoding inspection here,
- keep finite-poset encoding semantics in `Encoding`,
- keep backend-specific region geometry and exact-membership machinery in
  `ZnEncoding`, `PLBackend`, or `PLPolyhedra`,
- keep workflow result wrappers and user-facing orchestration out of this owner.
"""
module EncodingCore

using ..CoreModules: QQ, EncodingCache, SessionCache, _encoding_cache!, _WORKFLOW_ENCODING_CACHE_KEY
using ..ExactReals: AlgebraicReal, _grade_convert

include("encoding_core/grade_domains.jl")

"""
    AbstractPLikeEncodingMap

Abstract supertype for encoding-map objects used throughout the finite-encoding
and PL backends.
"""
abstract type AbstractPLikeEncodingMap end

const PLikeEncodingMap = AbstractPLikeEncodingMap

function check_encoding_map end
function check_compiled_encoding end
function check_query_point end
function check_query_matrix end
function encoding_summary end
function encoding_poset end
function encoding_map end
function encoding_axes end
function encoding_representatives end

"""
    EncodingValidationSummary

Display wrapper for validation reports returned by the `EncodingCore`
`check_*` helpers.

The canonical encoding validators still return structured `NamedTuple`s for
easy programmatic inspection. Wrap one of those reports with
[`encoding_validation_summary`](@ref) when you want a compact notebook/REPL
presentation of the same information.
"""
struct EncodingValidationSummary{R}
    report::R
end

"""
    encoding_validation_summary(report) -> EncodingValidationSummary

Wrap an encoding validation report in a display-oriented object.

Use this when you want the report returned by
[`check_encoding_map`](@ref), [`check_compiled_encoding`](@ref),
[`check_query_point`](@ref), or [`check_query_matrix`](@ref) to print as a
compact mathematical summary with issues laid out line by line.
"""
@inline encoding_validation_summary(report::NamedTuple) = EncodingValidationSummary(report)

@inline _encoding_issue_report(kind::Symbol, valid::Bool; kwargs...) =
    (; kind, valid, kwargs...)

function _throw_invalid_encoding(kind::Symbol, issues::Vector{String})
    throw(ArgumentError(string(kind, ": ", isempty(issues) ? "invalid encoding object." : join(issues, " "))))
end

@inline _representative_dim(x::NTuple{N,<:Any}) where {N} = N
@inline _representative_dim(x::AbstractVector) = length(x)
@inline _representative_dim(::Any) = nothing

function _check_axes_contract(axes, dim::Int, issues::Vector{String})
    axes === nothing && return nothing
    axes isa Tuple || push!(issues, "axes must be a tuple of coordinate axes.")
    axes isa Tuple || return nothing
    length(axes) == dim || push!(issues, "axes tuple length $(length(axes)) does not match encoding dimension $dim.")
    for (i, axis) in pairs(axes)
        axis isa AbstractVector || push!(issues, "axis $i must be an abstract vector of coordinates.")
    end
    return nothing
end

function _check_representative_contract(reps, dim::Int, issues::Vector{String})
    reps === nothing && return nothing
    reps isa AbstractVector || reps isa Tuple || push!(issues, "representatives must be a finite tuple/vector of sample points.")
    (reps isa AbstractVector || reps isa Tuple) || return nothing
    for (i, rep) in pairs(reps)
        rdim = _representative_dim(rep)
        rdim === nothing && begin
            push!(issues, "representative $i does not expose a coordinate dimension.")
            continue
        end
        rdim == dim || push!(issues, "representative $i has dimension $rdim, expected $dim.")
    end
    return nothing
end

function _encoding_describe(pi::AbstractPLikeEncodingMap)
    return (;
        kind=:encoding_map,
        map_type=typeof(pi),
        parameter_dim=dimension(pi),
        has_axes=_supports_axes(pi),
        has_representatives=_supports_representatives(pi),
    )
end

"""
    encoding_summary(enc) -> NamedTuple

Return a compact semantic summary of an encoding object.

Inspection does not generate axes or representatives. The `has_axes` and
`has_representatives` flags report supported accessors or explicitly supplied
metadata; call those accessors when the actual data is needed.

This is the owner-module inspection entrypoint for [`CompiledEncoding`](@ref)
and encoding-map objects such as [`GridEncodingMap`](@ref). It mirrors the
shared `describe(...)` surface without requiring users to know that the generic
is owned elsewhere.

Best practices
- use `encoding_summary(...)` when you are already working inside
  `EncodingCore` or `TamerOp.Advanced`;
- use the semantic accessors [`encoding_poset`](@ref), [`encoding_map`](@ref),
  [`encoding_axes`](@ref), and [`encoding_representatives`](@ref) for specific
  payloads;
- keep `check_encoding_map(...)` and `check_compiled_encoding(...)` for
  contract validation.
"""
encoding_summary(pi::AbstractPLikeEncodingMap) = _encoding_describe(pi)

"""
    CompiledEncoding(P, pi; axes=nothing, reps=nothing, meta=NamedTuple())

Primary wrapper for an encoding map together with its finite encoding poset.

`CompiledEncoding` is the canonical object to pass around once an encoding map
`pi` has been attached to the finite poset `P` it indexes. It stores optional
axes and representative points so high-level code can inspect the encoding
without reaching into backend-specific fields.

Mathematical/contract meaning
- `P` is the finite encoding poset whose region labels are returned by
  `locate(pi, x)`,
- `pi` is the backend encoding map that classifies query points,
- `axes` and `reps` are optional semantic metadata for inspection and plotting,
- `meta` is backend/cache payload and should be treated as an implementation
  detail rather than ordinary mathematical data.

Query contract
- `locate(enc, x)` forwards to the wrapped encoding map,
- `locate_many(enc, X)` and `locate_many!(dest, enc, X)` forward likewise,
- the default point contract is one real coordinate vector per query, with
  outside queries conventionally returning `0`.

Best practice:
- construct with [`compile_encoding`](@ref) instead of calling the struct
  constructor directly;
- inspect with [`encoding_summary`](@ref) or `describe(enc)`,
  [`encoding_poset`](@ref),
  [`encoding_map`](@ref), [`encoding_axes`](@ref), and
  [`encoding_representatives`](@ref);
- validate hand-built objects with [`check_compiled_encoding`](@ref) before
  using them in workflow code.

This owner does not decide what the underlying finite encoding is; that belongs
to `Encoding`, `ZnEncoding`, `PLBackend`, or `PLPolyhedra`. `CompiledEncoding`
only standardizes the inspectable/query-facing wrapper surface.
"""
struct CompiledEncoding{PiType,PType,AxesType,RepsType,MetaType} <: AbstractPLikeEncodingMap
    P::PType
    pi::PiType
    axes::AxesType
    reps::RepsType
    meta::MetaType
end

"""
    compile_encoding(P, pi; axes=nothing, reps=nothing, meta=NamedTuple()) -> CompiledEncoding

Attach an encoding map `pi` to the finite encoding poset `P`.

The returned [`CompiledEncoding`](@ref) is the canonical advanced-user wrapper
for encoding maps. It records:
- the finite encoding poset `P`,
- the backend map object `pi`,
- optional coordinate axes,
- optional representative points,
- backend metadata/cache payload in `meta`.

Defaults:
- `axes=nothing` leaves axes to the map's accessor, evaluated only on request;
- `reps=nothing` leaves representatives to the map's accessor, evaluated only
  on request;
- `meta=NamedTuple()` keeps the wrapper lightweight unless a backend/cache
  layer explicitly needs metadata.

Use this when you want an inspectable encoding object. Simple workflow code
should usually rely on higher-level `encode(...)` entrypoints instead. For
inspection inside `EncodingCore`, prefer [`encoding_summary`](@ref) over direct
field access. Wrapping never generates axes or representatives. To retain
precomputed metadata, supply `axes=axes_from_encoding(pi)` or
`reps=representatives(pi)` explicitly.
"""
function compile_encoding(P, pi; axes=nothing, reps=nothing, meta=NamedTuple())
    return CompiledEncoding(P, pi, axes, reps, meta)
end

compile_encoding(::Any, ::Nothing; kwargs...) = nothing

function Base.getproperty(enc::CompiledEncoding, name::Symbol)
    if name === :P || name === :pi || name === :axes || name === :reps || name === :meta
        return getfield(enc, name)
    end
    return getproperty(getfield(enc, :pi), name)
end

function Base.propertynames(enc::CompiledEncoding, private::Bool=false)
    return (fieldnames(typeof(enc))..., propertynames(enc.pi, private)...)
end

function Base.show(io::IO, enc::CompiledEncoding)
    d = _encoding_describe(enc)
    print(io, "CompiledEncoding(map=", nameof(d.map_type),
          ", parameter_dim=", d.parameter_dim,
          ", has_axes=", d.has_axes,
          ", has_representatives=", d.has_representatives, ")")
end

function Base.show(io::IO, ::MIME"text/plain", enc::CompiledEncoding)
    d = _encoding_describe(enc)
    print(io, "CompiledEncoding",
          "\n  poset_type: ", d.poset_type,
          "\n  map_type: ", d.map_type,
          "\n  parameter_dim: ", d.parameter_dim,
          "\n  has_axes: ", d.has_axes,
          "\n  has_representatives: ", d.has_representatives,
          "\n  meta_type: ", d.meta_type)
end

"""
    locate(pi, x)

Classify a query point `x` into the region index of an encoding map.

Public contract:
- `x` is normally an `AbstractVector{<:Real}` of length equal to
  [`dimension(pi)`](@ref);
- tuple queries are only supported when an encoding-map type explicitly defines
  them;
- outside the encoding domain, the conventional return value is `0`.

For user-facing code, prefer vector queries unless the owner encoding-map type
documents tuple support explicitly. Use [`check_query_point`](@ref) when you
want to validate query shape before calling `locate`.
"""
function locate end
"""
    locate_many!(dest, pi, X; kwargs...) -> dest

Classify many query points at once.

`X` is expected to store one query per column, so `size(X, 1)` is the ambient
 parameter dimension and `size(X, 2)` is the number of queries. `dest` must
 have length `size(X, 2)`.

Use `locate_many!` for repeated classification work; it is the canonical
 batched contract for backend implementations. For a fresh output vector, use
 [`locate_many`](@ref). Use [`check_query_matrix`](@ref) when you want to
 validate a batched query shape before calling `locate_many!`.
"""
function locate_many! end
"""
    locate_many(pi, X; kwargs...) -> Vector{Int}

Allocate an output vector and classify all query columns of `X`.

This is a convenience wrapper around [`locate_many!`](@ref). Advanced users who
 care about allocations should prefer `locate_many!`.
"""
function locate_many end

const _ENCODINGCORE_CACHED_LOCATE_STYLE = Ref(true)
const _LOCATE_STYLE_LOCK = Base.ReentrantLock()
const _LOCATE_STYLE_CACHE = Dict{Tuple{DataType,Bool,Bool,Bool},UInt8}()

const _LOCATE_STYLE_PLAIN = UInt8(0)
const _LOCATE_STYLE_STRICT_ONLY = UInt8(1)
const _LOCATE_STYLE_STRICT_CLOSURE = UInt8(2)

@inline _geometry_fingerprint(pi) = UInt(objectid(pi))
@inline _geometry_fingerprint(enc::CompiledEncoding) = _geometry_fingerprint(enc.pi)
@inline _locate_style_owner(pi) = typeof(pi)
@inline _locate_style_owner(enc::CompiledEncoding) = _locate_style_owner(enc.pi)

"""
    check_query_point(pi, x; throw=false) -> NamedTuple

Validate the shape of a single query point against the default public
`EncodingCore` locate contract.

The canonical public contract expects `x` to be an `AbstractVector{<:Real}` of
length equal to [`dimension(pi)`](@ref). Tuple queries are intentionally not
treated as valid here, because tuple support is owner-specific and not part of
the default contract.

Use this helper when validating user input before calling [`locate`](@ref).
Wrap the returned report with [`encoding_validation_summary`](@ref) when you
want a readable notebook or REPL summary.
"""
function check_query_point(pi::AbstractPLikeEncodingMap, x; throw::Bool=false)
    issues = String[]
    dim = try
        dimension(pi)
    catch err
        push!(issues, "dimension(pi) failed: $(sprint(showerror, err))")
        0
    end
    dim = dim isa Integer ? Int(dim) : 0
    if !(x isa AbstractVector{<:Real})
        push!(issues, "query point must be an AbstractVector{<:Real} of length $dim.")
    elseif dim > 0 && length(x) != dim
        push!(issues, "query point length $(length(x)) does not match encoding dimension $dim.")
    elseif pi isa GridEncodingMap && _grid_locate(pi, x) == 0
        push!(issues, "query point is outside the grid source.")
    end
    valid = isempty(issues)
    throw && !valid && _throw_invalid_encoding(:encoding_query_point, issues)
    return _encoding_issue_report(:encoding_query_point, valid;
                                  map_type=typeof(pi),
                                  parameter_dim=dim,
                                  query_type=typeof(x),
                                  query_length=(x isa AbstractVector ? length(x) : nothing),
                                  issues=issues)
end

check_query_point(enc::CompiledEncoding, x; throw::Bool=false) =
    check_query_point(enc.pi, x; throw=throw)

"""
    check_query_matrix(pi, X; throw=false) -> NamedTuple

Validate the shape of a batched query matrix against the default public
`EncodingCore` locate-many contract.

The canonical public contract expects `X` to be an `AbstractMatrix{<:Real}`
with one query per column, so `size(X, 1)` must equal
[`dimension(pi)`](@ref). A finite source takes one vertex name or index at a time
and has no coordinate matrix.

Use this helper when validating user input before calling
[`locate_many!`](@ref) or [`locate_many`](@ref). Wrap the returned report with
[`encoding_validation_summary`](@ref) when you want a readable notebook or REPL
summary.
"""
function check_query_matrix(pi::AbstractPLikeEncodingMap, X; throw::Bool=false)
    issues = String[]
    dim = try
        dimension(pi)
    catch err
        push!(issues, "dimension(pi) failed: $(sprint(showerror, err))")
        0
    end
    dim === nothing && push!(issues, "a finite source takes vertex names or indices.")
    if !(X isa AbstractMatrix{<:Real})
        push!(issues, "query matrix must be an AbstractMatrix{<:Real} with one query per column.")
    elseif dim isa Integer && dim > 0 && size(X, 1) != dim
        push!(issues, "query matrix row count $(size(X, 1)) does not match encoding dimension $dim.")
    end
    valid = isempty(issues)
    throw && !valid && _throw_invalid_encoding(:encoding_query_matrix, issues)
    return _encoding_issue_report(:encoding_query_matrix, valid;
                                  map_type=typeof(pi),
                                  parameter_dim=dim,
                                  matrix_type=typeof(X),
                                  size=(X isa AbstractMatrix ? size(X) : nothing),
                                  issues=issues)
end

check_query_matrix(enc::CompiledEncoding, X; throw::Bool=false) =
    check_query_matrix(enc.pi, X; throw=throw)

@inline function _locate_style_tag(style::UInt8)
    style == _LOCATE_STYLE_STRICT_CLOSURE && return Val(:strict_closure)
    style == _LOCATE_STYLE_STRICT_ONLY && return Val(:strict_only)
    return Val(:plain)
end

function _probe_locate_style(pi, x0::AbstractVector{<:Real}; strict::Bool, closure::Bool)
    try
        locate(pi, x0; strict=strict, closure=closure)
        return _LOCATE_STYLE_STRICT_CLOSURE
    catch err
        err isa MethodError || rethrow()
    end
    try
        locate(pi, x0; strict=strict)
        return _LOCATE_STYLE_STRICT_ONLY
    catch err
        err isa MethodError || rethrow()
    end
    locate(pi, x0)
    return _LOCATE_STYLE_PLAIN
end

function _probe_locate_many_style(pi, x0::AbstractVector{<:Real}; strict::Bool, closure::Bool)
    probe = Matrix{eltype(x0)}(undef, length(x0), 1)
    @inbounds for i in eachindex(x0)
        probe[i, 1] = x0[i]
    end
    dest = Vector{Int}(undef, 1)
    try
        locate_many!(dest, pi, probe; strict=strict, closure=closure)
        return _LOCATE_STYLE_STRICT_CLOSURE
    catch err
        err isa MethodError || rethrow()
    end
    try
        locate_many!(dest, pi, probe; strict=strict)
        return _LOCATE_STYLE_STRICT_ONLY
    catch err
        err isa MethodError || rethrow()
    end
    locate_many!(dest, pi, probe)
    return _LOCATE_STYLE_PLAIN
end

function _locate_call_style(pi, x0::AbstractVector{<:Real}; strict::Bool, closure::Bool, batched::Bool=false)
    if !_ENCODINGCORE_CACHED_LOCATE_STYLE[]
        style = batched ?
            _probe_locate_many_style(pi, x0; strict=strict, closure=closure) :
            _probe_locate_style(pi, x0; strict=strict, closure=closure)
        return _locate_style_tag(style)
    end
    key = (_locate_style_owner(pi), strict, closure, batched)
    Base.lock(_LOCATE_STYLE_LOCK)
    try
        cached = get(_LOCATE_STYLE_CACHE, key, typemin(UInt8))
        if cached != typemin(UInt8)
            return _locate_style_tag(cached)
        end
    finally
        Base.unlock(_LOCATE_STYLE_LOCK)
    end
    style = batched ?
        _probe_locate_many_style(pi, x0; strict=strict, closure=closure) :
        _probe_locate_style(pi, x0; strict=strict, closure=closure)
    Base.lock(_LOCATE_STYLE_LOCK)
    try
        _LOCATE_STYLE_CACHE[key] = style
    finally
        Base.unlock(_LOCATE_STYLE_LOCK)
    end
    return _locate_style_tag(style)
end

function _clear_locate_style_cache!()
    Base.lock(_LOCATE_STYLE_LOCK)
    try
        empty!(_LOCATE_STYLE_CACHE)
    finally
        Base.unlock(_LOCATE_STYLE_LOCK)
    end
    return nothing
end

function locate(pi::AbstractPLikeEncodingMap, x::NTuple{N,<:Real}; kwargs...) where {N}
    _ = kwargs
    throw(ArgumentError("locate($(typeof(pi)), tuple query) is not part of the default public contract. Pass a real vector of length $N, or define an explicit tuple overload for this encoding-map type."))
end

locate(enc::CompiledEncoding, x; kwargs...) = locate(enc.pi, x; kwargs...)
locate(enc::CompiledEncoding, x::NTuple{N,<:Real}; kwargs...) where {N} = locate(enc.pi, x; kwargs...)
locate(enc::CompiledEncoding, x::AbstractVector; kwargs...) = locate(enc.pi, x; kwargs...)

function locate_many!(dest::AbstractVector{<:Integer}, pi::AbstractPLikeEncodingMap,
                      X::AbstractMatrix{<:Real}; kwargs...)
    length(dest) == size(X, 2) || throw(ArgumentError("locate_many!: destination length $(length(dest)) must equal the number of query columns $(size(X, 2))."))
    @inbounds for j in 1:size(X, 2)
        dest[j] = locate(pi, view(X, :, j); kwargs...)
    end
    return dest
end

function locate_many(pi::AbstractPLikeEncodingMap, X::AbstractMatrix{<:Real}; kwargs...)
    out = Vector{Int}(undef, size(X, 2))
    return locate_many!(out, pi, X; kwargs...)
end

locate_many!(dest::AbstractVector{<:Integer}, enc::CompiledEncoding, X::AbstractMatrix{<:Real}; kwargs...) =
    locate_many!(dest, enc.pi, X; kwargs...)
locate_many!(dest::AbstractVector{<:Integer}, enc::CompiledEncoding, X::AbstractMatrix{<:AbstractFloat}; kwargs...) =
    locate_many!(dest, enc.pi, X; kwargs...)
locate_many(enc::CompiledEncoding, X::AbstractMatrix{<:Real}; kwargs...) =
    locate_many(enc.pi, X; kwargs...)
locate_many(enc::CompiledEncoding, X::AbstractMatrix{<:AbstractFloat}; kwargs...) =
    locate_many(enc.pi, X; kwargs...)

"""
    dimension(pi) -> Int or nothing

Return the number of coordinates. A finite source with vertex names or
numbers has no coordinate dimension and returns `nothing`.
"""
function dimension end

dimension(enc::CompiledEncoding) = dimension(enc.pi)

"""
    representatives(pi)

Return representative points for the regions of `pi`, when available.

Representatives are optional data. On a grid this returns an indexable
view of the Cartesian product in the original coordinates. Other classifiers
may construct all representatives when you call this accessor. Prefer
[`encoding_summary`](@ref) for cheap inspection, and request representatives
explicitly for plotting or diagnostics. They do not replace the encoding map.
"""
function representatives end

@inline representatives(::AbstractPLikeEncodingMap) = nothing

const _REPRESENTATIVES_FALLBACK_METHOD = which(representatives, Tuple{AbstractPLikeEncodingMap})

@inline _supports_representatives(::Any) = false

@inline function _supports_representatives(pi::AbstractPLikeEncodingMap)
    return which(representatives, Tuple{typeof(pi)}) !== _REPRESENTATIVES_FALLBACK_METHOD
end

function representatives(enc::CompiledEncoding)
    enc.reps === nothing ? representatives(enc.pi) : enc.reps
end

@inline _supports_representatives(enc::CompiledEncoding) =
    enc.reps !== nothing || _supports_representatives(enc.pi)

function _select_representatives(reps, labels, n)
    reps === nothing && return nothing
    length(reps) == length(labels) || throw(ArgumentError("expected one representative per intermediate vertex"))
    n <= length(labels) || return nothing
    firsts = zeros(Int,n)
    for (i,v) in enumerate(labels)
        iszero(firsts[v]) && (firsts[v] = i)
    end
    any(iszero,firsts) && return nothing
    return [reps[i] for i in firsts]
end
_assigned_representatives(pi, labels, n) = _select_representatives(representatives(pi),labels,n)
function _assigned_representatives(pi::CompiledEncoding, labels, n)
    pi.reps === nothing && return _assigned_representatives(pi.pi,labels,n)
    return _select_representatives(pi.reps,labels,n)
end

"""
    axes_from_encoding(pi)

Return coordinate axes derived from the encoding, when available.

Axes are optional semantic metadata. When present, they are useful for
 inspection and plotting of grid/product-style encodings.
"""
function axes_from_encoding end

@inline axes_from_encoding(::AbstractPLikeEncodingMap) = nothing

const _AXES_FALLBACK_METHOD = which(axes_from_encoding, Tuple{AbstractPLikeEncodingMap})

@inline _supports_axes(::Any) = false
@inline _supports_axes(pi::AbstractPLikeEncodingMap) =
    which(axes_from_encoding, Tuple{typeof(pi)}) !== _AXES_FALLBACK_METHOD
@inline _supports_axes(enc::CompiledEncoding) =
    enc.axes !== nothing || _supports_axes(enc.pi)

function axes_from_encoding(enc::CompiledEncoding)
    enc.axes === nothing ? axes_from_encoding(enc.pi) : enc.axes
end

@inline function _compile_encoding_cached(P, pi, session_cache::Union{Nothing,SessionCache})
    ec = session_cache === nothing ? EncodingCache() :
         _encoding_cache!(session_cache, _WORKFLOW_ENCODING_CACHE_KEY)
    if pi isa CompiledEncoding
        return compile_encoding(P, pi.pi; axes=pi.axes, reps=pi.reps, meta=ec)
    end
    return compile_encoding(P, pi; meta=ec)
end

"""
    GridEncodingMap(P, coords; orientation=ntuple(_->1, N), integer_axes=ntuple(_->false, N))

Axis-aligned grid encoding map for a product-style grid of coordinates.

`coords[i]` stores the sorted coordinates along axis `i`, and `orientation[i]`
indicates whether the axis is used directly (`+1`) or with reversed sign
(`-1`). The first stored coordinate is included. The last cell is unbounded
toward increasing stored coordinates. Reversing the corresponding chain
in `P` reverses the source order while preserving cell membership. Set
`integer_axes[i]` to true to restrict coordinate `i` to integers. Integer
thresholds alone do not restrict the source.

Contract
- `P` is the finite region poset indexed by the grid,
- `coords[i]` is the ordered axis used to classify coordinate `i`,
- `locate(pi, x)` expects a real vector of length `N` and returns either a
  1-based region label in `P` or `0` for an out-of-domain query,
- `locate_many!` expects one query per column.

Best practice:
- use sorted, duplicate-free coordinate vectors;
- inspect with `describe(pi)`, [`dimension`](@ref), and
  [`axes_from_encoding`](@ref);
- validate hand-built objects with [`check_encoding_map`](@ref) before wiring
  them into higher-level code.
"""
struct GridEncodingMap{N,T,P} <: AbstractPLikeEncodingMap
    P::P
    coords::NTuple{N,Vector{T}}
    orientation::NTuple{N,Int}
    sizes::NTuple{N,Int}
    strides::NTuple{N,Int}
    integer_axes::NTuple{N,Bool}

    function GridEncodingMap{N,T,P}(poset, coords, orientation, sizes, strides;
                                    integer_axes=ntuple(_ -> false, N)) where {N,T,P}
        new{N,T,P}(poset, coords, orientation, sizes, strides, integer_axes)
    end
end

function _grid_strides(sizes::NTuple{N,Int}) where {N}
    strides = Vector{Int}(undef, N)
    strides[1] = 1
    for i in 2:N
        strides[i] = strides[i - 1] * sizes[i - 1]
    end
    return ntuple(i -> strides[i], N)
end

# Finite posets supply their vertex count when the poset owner is loaded.
_grid_vertex_count(P) = nothing
_grid_order_matches(P, sizes, strides) = false

function GridEncodingMap(P, coords::NTuple{N,AbstractVector};
                         orientation::NTuple{N,Int}=ntuple(_ -> 1, N),
                         integer_axes::NTuple{N,Bool}=ntuple(_ -> false, N)) where {N}
    N > 0 || throw(ArgumentError("GridEncodingMap: expected at least one axis."))
    T = promote_type(map(eltype, coords)...)
    # A floating axis must not move a cut supplied on an exact axis. QQ
    # also represents the actual binary value of a finite floating cut.
    if T <: AbstractFloat && any(a -> eltype(a) <: Union{Integer,Rational}, coords)
        T = QQ
    end
    coords = map(a -> a isa Vector{T} ? a : T[_grade_convert(T, x) for x in a], coords)
    sizes = map(length, coords)
    total = foldl(Base.checked_mul, sizes; init=1)
    vertices = _grid_vertex_count(P)
    vertices === nothing || total == vertices ||
        throw(ArgumentError("GridEncodingMap: grid size $total does not match $vertices vertices."))
    for i in 1:N
        orientation[i] in (-1, 1) || throw(ArgumentError("GridEncodingMap: orientation[$i] must be +1 or -1."))
        integer_axes[i] && !all(isinteger, coords[i]) &&
            throw(ArgumentError("GridEncodingMap: expected integer thresholds on axis $i."))
    end
    return GridEncodingMap{N,T,typeof(P)}(P, coords, orientation, sizes, _grid_strides(sizes); integer_axes)
end

# Derive the domain from the same coordinates used by lookup. No separate
# window or copy of a grid's cut list has to stay in sync with the classifier.
_grade_axes(pi) = nothing
# Coordinate arithmetic required before classifying a sampled grade.
_sample_type(pi) = nothing
_sample_type(pi::CompiledEncoding) = _sample_type(pi.pi)
function _sample_type(pi::GridEncodingMap)
    any(a -> eltype(a) <: AlgebraicReal, pi.coords) && return AlgebraicReal
    any(pi.integer_axes) || any(a -> eltype(a) <: Union{Integer,Rational,BigFloat}, pi.coords) ? QQ : nothing
end

# Coordinate metadata can list a wall twice or contain no walls at all.
# A sampled surface needs a point in each cell, including any singleton.
_sampling_axes(pi) = axes_from_encoding(pi)
_sampling_axes(pi::CompiledEncoding) = pi.axes === nothing ? _sampling_axes(pi.pi) : pi.axes

# Infer a finite sampling window from the source, without enumerating the
# target or choosing one grade from every fiber.
_sampling_bounds(pi) = nothing
_sampling_bounds(pi::CompiledEncoding) = _sampling_bounds(pi.pi)
_sampling_bounds(pi::GridEncodingMap) =
    map((axis, sign) -> minmax(_orient(sign, first(axis)), _orient(sign, last(axis))), pi.coords, pi.orientation)

_grade_axes(pi::CompiledEncoding) = _grade_axes(pi.pi)
function _grade_axes(pi::GridEncodingMap)
    # Storage order determines the finite endpoint. The chain also determines
    # the order in which a line traverses the source.
    return map(pi.coords, pi.orientation, _grid_directions(pi), pi.integer_axes) do coords, sign, direction, integer
        bound = _grade_value(first(coords))
        sign == 1 ? _GradeAxis(; integer, direction, lower=bound, left_closed=true) :
                    _GradeAxis(; integer, direction, upper=-bound, right_closed=true)
    end
end

function _source_directions(pi)
    axes = _grade_axes(pi)
    axes === nothing || return map(a -> a.direction, axes)
    n = dimension(pi)
    n === nothing && throw(ArgumentError("lines require a source with coordinates"))
    return ntuple(_ -> 1, n)
end
_source_directions(pi::CompiledEncoding) = _source_directions(pi.pi)
_source_directions(pi::GridEncodingMap) = _grid_directions(pi)


# Coordinates use the product order unless the classifier specifies another
# order. A comparison of labels alone cannot establish an order on grades.
_source_precedes(pi, x, y) =
    length(x) == length(y) && all(i -> x[i] <= y[i], eachindex(x))
_source_precedes(pi::CompiledEncoding, x, y) = _source_precedes(pi.pi, x, y)
_grid_directions(P, orientation) = orientation
_grid_directions(pi::GridEncodingMap) = _grid_directions(pi.P, pi.orientation)
function _source_precedes(pi::GridEncodingMap, x, y)
    directions = _grid_directions(pi)
    return all(i -> _axis_precedes(directions[i], x[i], y[i]), eachindex(directions))
end

# A pair outside the source has no map. Only a permissive rank query can
# assign a value to it. Check the original grades even on a cache hit.
function _ordered_labels(pi, x, y, labels=(locate(pi, x), locate(pi, y)))
    (first(labels) == 0 || last(labels) == 0) && return nothing
    _source_precedes(pi, x, y) || throw(ArgumentError("expected ordered source grades"))
    return labels
end
# Bounds are a separate question. A permissive query may skip a grade
# outside the window, but cannot turn a malformed coordinate into a zero.
function _check_grade_coordinates(x, integer_axes)
    x isa Union{AbstractVector,Tuple} && length(x) == length(integer_axes) ||
        throw(ArgumentError("expected $(length(integer_axes)) grade coordinates"))
    for (t, integer) in zip(x, integer_axes)
        t isa Real && isfinite(t) || throw(ArgumentError("expected finite real coordinates"))
        integer && !isinteger(t) && throw(ArgumentError("expected an integer on a lattice axis"))
    end
    return x
end
_rank_grade(pi,x) = x
_rank_grade(pi::GridEncodingMap,x) = _check_grade_coordinates(x, pi.integer_axes)
_rank_grade(pi::CompiledEncoding,x) = _rank_grade(pi.pi,x)
_outside_window(pi, x) = false
_outside_window(pi::CompiledEncoding, x) = _outside_window(pi.pi, x)
function _rank_label(pi, x, strict)
    grade = _rank_grade(pi,x)
    !strict && _outside_window(pi,grade) && return 0
    return locate(pi,grade)
end
function _rank_labels(pi, x, y, strict; labels=(_rank_label(pi,x,strict), _rank_label(pi,y,strict)))
    ordered = _ordered_labels(pi, x, y, labels)
    strict && ordered === nothing && error("rank_map: one or both grades lie outside the encoding")
    return ordered
end

dimension(pi::GridEncodingMap{N}) where {N} = N
axes_from_encoding(pi::GridEncodingMap) = pi.coords

# A grid here means that each cell is a separate vertex, in native order.
# A map with cuts and a further quotient need not have this property.
_grid_classifier(::Any) = nothing
_grid_classifier(pi::GridEncodingMap) = pi
_grid_classifier(enc::CompiledEncoding) = _grid_classifier(enc.pi)

# A finite assignment changes the target. Membership in the original grid
# still governs grade queries, even when the new target is not a grid.
_source_grid(pi) = _grid_classifier(pi)
_source_grid(pi::CompiledEncoding) = _source_grid(pi.pi)

_classifier_size(::Any) = nothing
_classifier_size(pi::CompiledEncoding) = _grid_vertex_count(pi.P)
_classifier_size(pi::GridEncodingMap) = prod(pi.sizes)

"""
    encoding_poset(enc) -> P

Return the finite encoding poset attached to an encoding object when that notion
is available.

For [`CompiledEncoding`](@ref), this is the canonical accessor for the stored
poset `P`. Use it instead of reaching into `enc.P` directly.
"""
encoding_poset(enc::CompiledEncoding) = enc.P
encoding_poset(pi::GridEncodingMap) = pi.P

"""
    encoding_map(enc) -> pi

Return the underlying encoding-map object.

For [`CompiledEncoding`](@ref), this is the backend map object that actually
implements classification. Use it instead of reading `enc.pi` directly.
"""
encoding_map(enc::CompiledEncoding) = enc.pi
encoding_map(pi::AbstractPLikeEncodingMap) = pi

"""
    encoding_axes(enc) -> axes or nothing

Return semantic coordinate axes for an encoding object, when available.

Axes are optional metadata. They are useful for inspection and plotting, but
not required for the core classification contract.
"""
encoding_axes(enc::CompiledEncoding) = axes_from_encoding(enc)
encoding_axes(pi::AbstractPLikeEncodingMap) = axes_from_encoding(pi)

"""
    encoding_representatives(enc) -> reps or nothing

Return representative points for the regions of an encoding object, when
available.

This explicitly requests representative data and may enumerate all regions.
Use [`encoding_summary`](@ref) for inspection without generating this data.
Representatives should not replace the underlying encoding map.
"""
encoding_representatives(enc::CompiledEncoding) = representatives(enc)
encoding_representatives(pi::AbstractPLikeEncodingMap) = representatives(pi)

function _encoding_describe(enc::CompiledEncoding)
    return (;
        kind=:compiled_encoding,
        poset_type=typeof(enc.P),
        map_type=typeof(enc.pi),
        parameter_dim=dimension(enc),
        has_axes=_supports_axes(enc),
        has_representatives=_supports_representatives(enc),
        meta_type=typeof(enc.meta),
    )
end

function _encoding_describe(pi::GridEncodingMap)
    return (;
        kind=:grid_encoding_map,
        poset_type=typeof(pi.P),
        parameter_dim=dimension(pi),
        axis_sizes=Tuple(pi.sizes),
        orientation=pi.orientation,
        integer_axes=pi.integer_axes,
        nregions=prod(pi.sizes),
    )
end

function Base.show(io::IO, pi::GridEncodingMap)
    d = _encoding_describe(pi)
    print(io, "GridEncodingMap(parameter_dim=", d.parameter_dim,
          ", axis_sizes=", d.axis_sizes, ")")
end

function Base.show(io::IO, ::MIME"text/plain", pi::GridEncodingMap)
    d = _encoding_describe(pi)
    print(io, "GridEncodingMap",
          "\n  poset_type: ", d.poset_type,
          "\n  parameter_dim: ", d.parameter_dim,
          "\n  axis_sizes: ", repr(d.axis_sizes),
          "\n  orientation: ", repr(d.orientation),
          "\n  nregions: ", d.nregions)
end

@inline function _grid_locate(pi::GridEncodingMap{N}, x) where {N}
    length(x) == N || throw(ArgumentError("GridEncodingMap.locate: expected a query vector of length $N, got length $(length(x))."))
    lin = 1
    for i in 1:N
        t = x[i]
        isfinite(t) && (!pi.integer_axes[i] || isinteger(t)) || return 0
        u = _orient(pi.orientation[i], t)
        # Signed zeros determine the same threshold.
        idx = searchsortedlast(pi.coords[i], iszero(u) ? zero(u) : u)
        idx == 0 && return 0
        lin += (idx - 1) * pi.strides[i]
    end
    return lin
end

locate(pi::GridEncodingMap, x::AbstractVector{<:Real}) = _grid_locate(pi, x)
locate(pi::GridEncodingMap, x::NTuple{N,<:Real}) where {N} = _grid_locate(pi, x)
locate(pi::GridEncodingMap, x::Tuple{Vararg{Real}}) = _grid_locate(pi, x)

function locate_many!(dest::AbstractVector{<:Integer}, pi::GridEncodingMap{N},
                      X::AbstractMatrix{<:Real}; kwargs...) where {N}
    size(X, 1) == N || throw(ArgumentError("locate_many!: expected query matrix with $N rows, got $(size(X, 1))."))
    length(dest) == size(X, 2) || throw(ArgumentError("locate_many!: destination length $(length(dest)) must equal the number of query columns $(size(X, 2))."))
    for j in axes(X, 2)
        dest[j] = _grid_locate(pi, view(X, :, j))
    end
    return dest
end

# A product can have many more cells than the sum of its axis lengths.
# Decode a vertex when requested, in the same order used by _grid_locate.
struct _GridRepresentatives{N,T,P} <: AbstractVector{NTuple{N,T}}
    grid::P
end
Base.size(points::_GridRepresentatives) = (prod(points.grid.sizes),)
Base.IndexStyle(::Type{<:_GridRepresentatives}) = IndexLinear()
function Base.getindex(points::_GridRepresentatives{N,T}, i::Int) where {N,T}
    pi = points.grid
    cell = CartesianIndices(pi.sizes)[i]
    return ntuple(k -> convert(T, _orient(pi.orientation[k],pi.coords[k][cell[k]])), N)
end
function representatives(pi::GridEncodingMap{N,T}) where {N,T}
    # The first threshold is the smallest. Only a reversed axis can widen.
    wide = T <: Base.BitInteger && any(eachindex(pi.coords)) do i
        pi.orientation[i] == -1 && !isempty(pi.coords[i]) &&
            (T <: Unsigned || first(pi.coords[i]) == typemin(T))
    end
    R = if T <: Rational && -1 in pi.orientation
        QQ
    else
        wide ? BigInt : T
    end
    return _GridRepresentatives{N,R,typeof(pi)}(pi)
end

"""
    check_encoding_map(pi; throw=false) -> NamedTuple

Validate an encoding-map object against the canonical `EncodingCore` contract.

This helper is meant for advanced users constructing encoding maps by hand. It
 checks the ambient dimension, optional axes/representative metadata, and any
 owner-specific structural invariants.

Use `throw=true` when invalid data should raise immediately instead of
 returning a report. Wrap the returned report with
 [`encoding_validation_summary`](@ref) when you want a readable notebook or
 REPL summary.
"""
function check_encoding_map(pi::AbstractPLikeEncodingMap; throw::Bool=false)
    return _check_ambient_map(pi, true, throw)
end
function _check_ambient_map(pi, metadata, throw)
    issues = String[]
    dim = try
        dimension(pi)
    catch err
        push!(issues, "dimension(pi) failed: $(sprint(showerror, err))")
        0
    end
    dim isa Integer || push!(issues, "dimension(pi) must return an integer.")
    dim isa Integer && dim >= 1 || push!(issues, "dimension(pi) must be at least 1.")
    dim = dim isa Integer ? Int(dim) : 0
    if metadata && dim > 0
        try
            _check_axes_contract(encoding_axes(pi), dim, issues)
        catch err
            push!(issues, "axes_from_encoding(pi) failed: $(sprint(showerror, err))")
        end
        try
            _check_representative_contract(encoding_representatives(pi), dim, issues)
        catch err
            push!(issues, "representatives(pi) failed: $(sprint(showerror, err))")
        end
    end
    valid = isempty(issues)
    throw && !valid && _throw_invalid_encoding(:encoding_map, issues)
    return _encoding_issue_report(:encoding_map, valid;
                                  map_type=typeof(pi),
                                  parameter_dim=dim,
                                  issues=issues)
end

function check_encoding_map(pi::GridEncodingMap; throw::Bool=false)
    issues = String[]
    for i in 1:dimension(pi)
        axis = pi.coords[i]
        isempty(axis) && push!(issues, "axis $i must be nonempty.")
        all(isfinite,axis) || push!(issues, "axis $i must be finite.")
        all(j -> axis[j-1] < axis[j], 2:length(axis)) ||
            push!(issues, "axis $i must be strictly increasing.")
        pi.integer_axes[i] && !all(isinteger,axis) &&
            push!(issues, "axis $i requires integer thresholds.")
        (pi.orientation[i] == 1 || pi.orientation[i] == -1) ||
            push!(issues, "orientation[$i] must be +1 or -1.")
        length(axis) == pi.sizes[i] || push!(issues, "sizes[$i] does not match axis $i length.")
    end
    pi.strides == _grid_strides(pi.sizes) || push!(issues, "stored strides do not match axis sizes.")
    # Representatives are tuples drawn directly from these axes. Checking
    # the factors avoids a traversal of their Cartesian product.
    vertices = _grid_vertex_count(pi.P)
    if vertices !== nothing && prod(big.(pi.sizes)) != vertices
        push!(issues, "grid size does not match the vertex count.")
    elseif isempty(issues)
        try
            _grid_order_matches(pi.P, pi.sizes, pi.strides) ||
                push!(issues, "target order does not match the grid comparisons and numbering.")
        catch err
            err isa InterruptException && rethrow()
            push!(issues, "cannot verify the grid order: $(sprint(showerror, err))")
        end
    end
    valid = isempty(issues)
    throw && !valid && _throw_invalid_encoding(:encoding_map, issues)
    return _encoding_issue_report(:encoding_map, valid;
                                  map_type=typeof(pi),
                                  parameter_dim=dimension(pi),
                                  axis_sizes=Tuple(pi.sizes),
                                  issues=issues)
end

"""
    check_compiled_encoding(enc; throw=false) -> NamedTuple

Validate a [`CompiledEncoding`](@ref) against the canonical wrapper contract.

This checks the wrapped encoding map, optional axes/representatives, and basic
 wrapper consistency. Use it when building `CompiledEncoding` objects manually
 or when debugging encoding-map plumbing. Wrap the returned report with
 [`encoding_validation_summary`](@ref) when you want a readable notebook or
 REPL summary.
"""
function check_compiled_encoding(enc::CompiledEncoding; throw::Bool=false)
    return _check_compiled_encoding(enc, check_encoding_map, throw)
end

check_encoding_map(enc::CompiledEncoding; throw::Bool=false) = check_compiled_encoding(enc; throw)

# A generic map may compute all its optional metadata on demand. A composite
# needs the structural checks supplied by the owner, without sampling grades.
const _DEFAULT_MAP_CHECK = which(check_encoding_map, Tuple{AbstractPLikeEncodingMap})
function _check_classifier(pi)
    which(check_encoding_map, Tuple{typeof(pi)}) === _DEFAULT_MAP_CHECK &&
        return _check_ambient_map(pi, false, false)
    return check_encoding_map(pi)
end
_check_classifier(enc::CompiledEncoding) = _check_compiled_encoding(enc, _check_classifier, false)

function _check_compiled_encoding(enc, validate, throw)
    issues = String[]
    report = validate(enc.pi)
    report.valid || append!(issues, String.(report.issues))
    dim = try
        dimension(enc)
    catch err
        push!(issues, "dimension(enc) failed: $(sprint(showerror, err))")
        0
    end
    enc.P === nothing && push!(issues, "encoding poset must not be nothing.")
    expected = _classifier_size(enc.pi)
    count = _grid_vertex_count(enc.P)
    expected === nothing || count === nothing || count == expected ||
        push!(issues, "classifier target size $expected does not match the compiled poset size $count.")
    if dim isa Integer && dim > 0
        _check_axes_contract(enc.axes, Int(dim), issues)
        _check_representative_contract(enc.reps, Int(dim), issues)
    end
    valid = isempty(issues)
    throw && !valid && _throw_invalid_encoding(:compiled_encoding, issues)
    return _encoding_issue_report(:compiled_encoding, valid;
                                  poset_type=typeof(enc.P),
                                  map_type=typeof(enc.pi),
                                  parameter_dim=dim,
                                  has_axes=_supports_axes(enc),
                                  has_representatives=_supports_representatives(enc),
                                  issues=issues)
end

"""
    Base.show(io::IO, summary::EncodingValidationSummary)

Compact one-line summary for a wrapped encoding validation report.
"""
function Base.show(io::IO, summary::EncodingValidationSummary)
    report = summary.report
    kind = get(report, :kind, :encoding_validation)
    valid = get(report, :valid, false)
    issues = get(report, :issues, String[])
    print(io, "EncodingValidationSummary(kind=", kind,
          ", valid=", valid,
          ", issues=", length(issues), ")")
end

"""
    Base.show(io::IO, ::MIME\"text/plain\", summary::EncodingValidationSummary)

Verbose multi-line summary for a wrapped encoding validation report.
"""
function Base.show(io::IO, ::MIME"text/plain", summary::EncodingValidationSummary)
    report = summary.report
    kind = get(report, :kind, :encoding_validation)
    valid = get(report, :valid, false)
    issues = get(report, :issues, String[])
    println(io, "EncodingValidationSummary")
    println(io, "  kind = ", kind)
    println(io, "  valid = ", valid)
    for key in (:map_type, :poset_type, :parameter_dim, :axis_sizes, :has_axes, :has_representatives, :query_type, :query_length, :matrix_type, :size)
        haskey(report, key) || continue
        println(io, "  ", key, " = ", getfield(report, key))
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

import ..CoreModules: _register_runtime_cache!
_register_runtime_cache!(:encoding_dispatch, _LOCATE_STYLE_CACHE; retention=:type_dispatch, cache_lock=_LOCATE_STYLE_LOCK)

end # module EncodingCore
