# Validation and reuse for translations along one finite map.

"""
    MonotoneMapValidationSummary

Display-oriented validation summary for [`check_monotone_map`](@ref).

This wraps the monotone-map validation report so it prints compactly in the
REPL or notebooks while still exposing the underlying report fields through
property access such as `summary.valid` and `summary.issues`.
"""
struct MonotoneMapValidationSummary{R}
    report::R
end

"""
    CommonRefinementHomValidationSummary

Display-oriented validation summary for [`check_common_refinement_hom`](@ref).

This wraps the common-refinement Hom validation report so it prints compactly
without forcing users to inspect raw cache fields directly.
"""
struct CommonRefinementHomValidationSummary{R}
    report::R
end

"""
    monotone_map_validation_summary(report) -> MonotoneMapValidationSummary

Wrap a raw monotone-map validation report in a display-oriented summary object.
"""
@inline monotone_map_validation_summary(report::NamedTuple) = MonotoneMapValidationSummary(report)
@inline monotone_map_validation_summary(summary::MonotoneMapValidationSummary) = summary

"""
    common_refinement_hom_validation_summary(report) -> CommonRefinementHomValidationSummary

Wrap a raw common-refinement Hom validation report in a display-oriented
summary object.
"""
@inline common_refinement_hom_validation_summary(report::NamedTuple) = CommonRefinementHomValidationSummary(report)
@inline common_refinement_hom_validation_summary(summary::CommonRefinementHomValidationSummary) = summary

@inline Base.getproperty(summary::MonotoneMapValidationSummary, s::Symbol) =
    s === :report ? getfield(summary, :report) : getproperty(getfield(summary, :report), s)
@inline Base.getproperty(summary::CommonRefinementHomValidationSummary, s::Symbol) =
    s === :report ? getfield(summary, :report) : getproperty(getfield(summary, :report), s)

@inline Base.propertynames(summary::MonotoneMapValidationSummary, private::Bool=false) =
    private ? (:report, propertynames(getfield(summary, :report), true)...) : propertynames(getfield(summary, :report))
@inline Base.propertynames(summary::CommonRefinementHomValidationSummary, private::Bool=false) =
    private ? (:report, propertynames(getfield(summary, :report), true)...) : propertynames(getfield(summary, :report))

@inline describe(summary::MonotoneMapValidationSummary) = getfield(summary, :report)
@inline describe(summary::CommonRefinementHomValidationSummary) = getfield(summary, :report)

function Base.show(io::IO, summary::MonotoneMapValidationSummary)
    r = getfield(summary, :report)
    print(io, "MonotoneMapValidationSummary(valid=", r.valid,
          ", nsource=", r.nsource,
          ", ntarget=", r.ntarget,
          ", nissues=", length(r.issues), ")")
end

function Base.show(io::IO, summary::CommonRefinementHomValidationSummary)
    r = getfield(summary, :report)
    print(io, "CommonRefinementHomValidationSummary(valid=", r.valid,
          ", dimension=", r.dimension,
          ", translated=", r.translated_materialized,
          ", nissues=", length(r.issues), ")")
end

function Base.show(io::IO, ::MIME"text/plain", summary::MonotoneMapValidationSummary)
    r = getfield(summary, :report)
    print(io, "MonotoneMapValidationSummary",
          "\n  valid: ", r.valid,
          "\n  nsource: ", r.nsource,
          "\n  ntarget: ", r.ntarget,
          "\n  issues: ", isempty(r.issues) ? "none" : join(r.issues, "\n          "))
end

function Base.show(io::IO, ::MIME"text/plain", summary::CommonRefinementHomValidationSummary)
    r = getfield(summary, :report)
    print(io, "CommonRefinementHomValidationSummary",
          "\n  valid: ", r.valid,
          "\n  dimension: ", r.dimension,
          "\n  translated_materialized: ", r.translated_materialized,
          "\n  basis_matrix_materialized: ", r.basis_matrix_materialized,
          "\n  hom_materialized: ", r.hom_materialized,
          "\n  issues: ", isempty(r.issues) ? "none" : join(r.issues, "\n          "))
end

"""
    check_monotone_map(pi::EncodingMap; throw=false) -> MonotoneMapValidationSummary

Validate that an [`EncodingMap`](@ref) is order-preserving.

This is the notebook-friendly validation surface for hand-built monotone maps
used by change-of-poset routines. It checks:
- `length(pi.pi_of_q) == nvertices(pi.Q)`,
- all image labels lie in `1:nvertices(pi.P)`,
- every cover edge of `pi.Q` maps to a comparable pair in `pi.P`.

Use `describe(report)` when you want the raw structured report back.
"""
function check_monotone_map(pi::EncodingMap; throw::Bool=false)
    issues = String[]
    Q = pi.Q
    P = pi.P
    _check_assignment!(issues, Q, P, pi.pi_of_q)

    report = (;
        kind=:monotone_map,
        valid=isempty(issues),
        nsource=nvertices(Q),
        ntarget=nvertices(P),
        issues=issues,
    )
    if throw && !report.valid
        Base.throw(ArgumentError("check_monotone_map: " * join(report.issues, " ")))
    end
    return monotone_map_validation_summary(report)
end

@inline _translation_cache(session_cache::Union{Nothing,SessionCache}, pi::EncodingMap) =
    session_cache === nothing ? nothing : _encoding_cache!(session_cache, UInt(objectid(pi)))

# Cache keys retain the input objects. Session inputs and returned results
# are read-only until the session is cleared. Compute outside the lock and
# keep the first completed result when two callers request the same data.
_cached_translation(build, ::Nothing, key) = build()
function _cached_translation(build, cache::EncodingCache, key)
    entry = lock(cache.lock) do
        get(cache.geometry, key, nothing)
    end
    entry === nothing || return entry.value
    value = build()
    return lock(cache.lock) do
        get!(cache.geometry, key, GeometryCachePayload(value)).value
    end
end

function _check_translation(pi, object, expected)
    check_monotone_map(pi; throw=true)
    M = object isa PMorphism ? object.dom : object
    poset_equal(expected, M.Q) ||
        throw(ArgumentError("the module must live on the indicated poset of the finite map"))
end

# Cover lists shared by projections, or by all terms pushed to one target.
function _cover_layout(P)
    cache = _get_cover_cache(P)
    vertices = 1:nvertices(P)
    preds = [collect(_preds(cache, v)) for v in vertices]
    succs = [collect(_succs(cache, u)) for u in vertices]
    return (; cache, preds, succs)
end

function _module_on_covers(P, layout, dims, maps::Vector{Vector{A}}) where {K,A<:AbstractMatrix{K}}
    store = CoverEdgeMapStore{K,A}(layout.cache, layout.preds, layout.succs, maps; outgoing=true)
    return PModule(P, dims, store)
end
