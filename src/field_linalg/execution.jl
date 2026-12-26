# Input contracts, backend selection and reuse of exact factorizations.
# The element type selects the field. A supplied field is an assertion,
# never a request to reinterpret the matrix in a different characteristic.
@inline _field(A::AbstractArray) = field_from_eltype(eltype(A))

@inline function _check_input(field, A, backend)
    K = eltype(A)
    _check_field(K, field)
    backend in (:auto, :julia_exact, :julia_sparse, :exact) && return nothing
    backend == :modular && K === QQ && return nothing
    backend == :f2_bit && K === FpElem{2} && return nothing
    backend == :f3_table && K === FpElem{3} && return nothing
    backend == :fp_sparse && K <: FpElem && return nothing
    backend == :nemo && (K === QQ || field.p > 3) && return nothing
    throw(ArgumentError("unsupported exact linear algebra backend $backend for $field"))
end

@inline function _check_system(field, A, B, backend)
    _check_input(field, A, backend)
    _check_field(eltype(B), field)
    size(A, 1) == size(B, 1) || throw(DimensionMismatch(
        "expected $(size(A, 1)) right hand side rows, got $(size(B, 1))"))
    return nothing
end

"""
    FullColumnSolveFactor{F,S}

Reusable factor object for repeated `solve_fullcolumn(...)` calls with a fixed
left matrix `B`.

Create one with [`factor_fullcolumn`](@ref), then pass it back via
`solve_fullcolumn(B, Y; factor=fac)`.
"""
struct FullColumnSolveFactor{F,S}
    backend::Symbol
    payload::F
    summary::S
end

function Base.show(io::IO, fac::FullColumnSolveFactor)
    print(io, "FullColumnSolveFactor(backend=", fac.backend,
          ", payload=", nameof(typeof(fac.payload)),
          ", summary=", nameof(typeof(fac.summary)), ")")
end

factor_backend(fac::FullColumnSolveFactor) = fac.backend
elimination_summary(fac::FullColumnSolveFactor) = fac.summary
rank(fac::FullColumnSolveFactor) = rank(fac.summary)
nullspace(fac::FullColumnSolveFactor) = nullspace(fac.summary)
colspace(fac::FullColumnSolveFactor) = colspace(fac.summary)
_kernel_image_summary(fac::FullColumnSolveFactor) = _kernel_image_summary(fac.summary)

"""
    MatrixAnalysis

Reusable analysis of a matrix over an exact field. It stores an elimination
summary and, optionally, a full-column solve factor for repeated solves.
"""
struct MatrixAnalysis{S,F}
    backend::Symbol
    summary::S
    factor::F
end

function Base.show(io::IO, A::MatrixAnalysis)
    print(io, "MatrixAnalysis(backend=", A.backend,
          ", summary=", nameof(typeof(A.summary)),
          ", factor=", nameof(typeof(A.factor)), ")")
end

analysis_backend(A::MatrixAnalysis) = A.backend
elimination_summary(A::MatrixAnalysis) = A.summary
fullcolumn_factor(A::MatrixAnalysis) = A.factor
factor_backend(A::MatrixAnalysis) = A.factor === nothing ? nothing : factor_backend(A.factor)

rank(A::MatrixAnalysis) = rank(A.summary)
nullspace(A::MatrixAnalysis) = nullspace(A.summary)
colspace(A::MatrixAnalysis) = colspace(A.summary)
_kernel_image_summary(A::MatrixAnalysis) = _kernel_image_summary(A.summary)

@inline _unwrap_factor(factor) = factor
@inline _unwrap_factor(factor::FullColumnSolveFactor) = factor.payload
@inline _unwrap_factor(analysis::MatrixAnalysis) = _unwrap_factor(analysis.factor)
@inline _wrapped_factor_backend(::Any) = nothing
@inline _wrapped_factor_backend(factor::FullColumnSolveFactor) = factor.backend
@inline _wrapped_factor_backend(analysis::MatrixAnalysis) = analysis.factor === nothing ? nothing : factor_backend(analysis.factor)

@inline function _resolve_factor_backend(field::AbstractCoeffField, B;
                                         backend::Symbol=:auto, factor=nothing,
                                         cache::Bool=true)
    fac_backend = _wrapped_factor_backend(factor)
    if fac_backend !== nothing
        backend == :auto || backend == fac_backend ||
            error("solve_fullcolumn: explicit backend $backend does not match factor backend $fac_backend")
        return fac_backend
    end
    return field isa QQField ? _choose_solve_backend(field, B; backend=backend, factor=factor, cache=cache) :
                               _choose_linalg_backend(field, B; op=:solve, backend=backend)
end

@inline function _factor_fullcolumnQQ_cached(B::AbstractMatrix{<:QQ};
                                             cache::Bool=true,
                                             backend::Symbol=:julia_exact)
    if backend == :nemo
        if cache && _can_weak_cache_key(B)
            return get!(_NEMO_FULLCOLUMN_FACTOR_CACHE_QQ, B) do
                _factor_fullcolumn_nemoQQ(B)
            end
        end
        return _factor_fullcolumn_nemoQQ(B)
    end
    return cache ? _cached_fullcolumn_factorQQ(B) : _factor_fullcolumnQQ(B)
end

# A native factor stores only the inverse minor and its row indices.
# Consumers that already have the selected rows can apply it directly.
native_factor_type(::Type{K}) where {K} = FullColumnFactor{K}
native_factor_type(::Type{FpElem{2}}) = F2FullColumnFactor
native_factor_type(::Type{FpElem{3}}) = F3FullColumnFactor

native_factor(B::AbstractMatrix{QQ}) = _factor_fullcolumnQQ(B)
native_factor(B::AbstractMatrix{<:Union{FpElem{2},FpElem{3}}}) = _small_prime_factor(B)
native_factor(B::AbstractMatrix{<:FpElem}) = _factor_fullcolumn_fp(B)

apply_inverse_minor(factor::F2FullColumnFactor, Y, rows) = _apply_fullcolumn_factor_f2(factor, Y, rows)
apply_inverse_minor(factor::Union{FullColumnFactor,F3FullColumnFactor}, Y, rows) =
    _matmul(factor.invB, Y[rows, :])

_factor_scalar(::FullColumnFactor{K}) where {K} = K
_factor_scalar(::F2FullColumnFactor) = FpElem{2}
_factor_scalar(::F3FullColumnFactor) = FpElem{3}
_factor_scalar(::NemoFullColumnFactorQQ) = QQ
_factor_scalar(::NemoFullColumnFactorFp{p}) where {p} = FpElem{p}

# The gather kernels use unchecked row indices. Reject an incompatible
# factor before a solve can reach one of those kernels.
function _check_factor(field, B, factor)
    payload = _unwrap_factor(factor)
    payload === nothing && throw(ArgumentError("analysis does not carry a solve factor"))
    _check_field(_factor_scalar(payload), field)
    rows = payload.rows
    length(rows) == size(B, 2) && checkbounds(Bool, B, rows, :) ||
        throw(DimensionMismatch("solve factor has incompatible pivot rows"))
    return nothing
end

function _reusable_factor(B::AbstractMatrix{QQ}, backend, cache)
    return _factor_fullcolumnQQ_cached(B; backend, cache)
end

function _reusable_factor(B::AbstractMatrix{<:FpElem}, backend, cache)
    if eltype(B) === FpElem{2} || eltype(B) === FpElem{3}
        return _small_prime_factor(B, cache)
    elseif backend == :nemo
        if cache && _can_weak_cache_key(B)
            return get!(_NEMO_FULLCOLUMN_FACTOR_CACHE_FP, B) do
                _factor_fullcolumn_nemo_fp(_field(B), B)
            end
        end
        return _factor_fullcolumn_nemo_fp(_field(B), B)
    end
    return native_factor(B)
end

# Modular solves certify individual answers, but have no reusable factor.
function _reusable_backend(field, A, backend, op)
    be = if op == :solve
        field isa QQField && backend == :auto && _use_nemo_QQ_factor(A) ? :nemo :
            _choose_solve_backend(field, A; backend)
    else
        _choose_linalg_backend(field, A; op, backend)
    end
    be == :modular || return be
    return _have_nemo() ? :nemo : (_is_sparse_like(A) ? :julia_sparse : :julia_exact)
end

"""
    factor_fullcolumn(B; backend=:auto, cache=true)

Build a reusable factor and elimination summary for B. Pass the result as
`factor` to `solve_fullcolumn` while B remains unchanged.
"""
factor_fullcolumn(B::AbstractMatrix; kwargs...) = factor_fullcolumn(_field(B), B; kwargs...)

function factor_fullcolumn(field::AbstractCoeffField, B::AbstractMatrix;
                           backend::Symbol=:auto, cache::Bool=true)
    _check_input(field, B, backend)
    return _build_solve_factor(field, B, backend, cache, nothing)
end

function _build_solve_factor(field, B, backend, cache, summary)
    be = _reusable_backend(field, B, backend, :solve)
    payload = _reusable_factor(B, be, cache)
    data = summary === nothing ? elimination_summary(B; backend=be) : summary
    return FullColumnSolveFactor(be, payload, data)
end

"""
    analyze_matrix(A; backend=:auto, cache=true, fullcolumn_factor=false)

Share a single reduction across rank, kernel and image queries. With
`fullcolumn_factor=true`, also prepare a factor for repeated solves.
"""
analyze_matrix(A::AbstractMatrix; kwargs...) = analyze_matrix(_field(A), A; kwargs...)

function analyze_matrix(field::AbstractCoeffField, A::AbstractMatrix;
                        backend::Symbol=:auto, cache::Bool=true, fullcolumn_factor::Bool=false)
    _check_input(field, A, backend)
    be = _reusable_backend(field, A, backend, :rref)
    summary = elimination_summary(A; backend=be)
    factor = fullcolumn_factor ? _build_solve_factor(field, A, backend, cache, summary) : nothing
    return MatrixAnalysis(be, summary, factor)
end

# Shifted complexes share a lazy factor for the same basis. Only lookup
# and publication need the lock. The matrix must remain unchanged.
const FactorSlot{K} = Base.RefValue{Union{Nothing,FullColumnFactor{K}}}
const _FULLCOLUMN_FACTOR_LOCK = ReentrantLock()

factor_slot(::Type{K}) where {K} = FactorSlot{K}(nothing)

function fullcolumn_factor!(B::AbstractMatrix{K}, slot::FactorSlot{K}) where {K}
    size(B, 2) == 0 && return nothing
    cached = lock(() -> slot[], _FULLCOLUMN_FACTOR_LOCK)
    cached === nothing || return cached
    computed = if K === QQ
        _cached_fullcolumn_factorQQ(B; backend=:auto)
    elseif K !== FpElem{2} && K !== FpElem{3} && _choose_linalg_backend(_field(B), B; op=:solve) != :nemo
        _factor_fullcolumn_fp(B)
    else
        # Packed and Nemo kernels maintain their own factors.
        return nothing
    end
    return lock(_FULLCOLUMN_FACTOR_LOCK) do
        slot[] === nothing && (slot[] = computed)
        slot[]
    end
end

function _initialize_linalg_thresholds!(path::AbstractString)
    _LINALG_THRESHOLDS_INITIALIZED[] && return
    # Installed package sources may be read-only. A missing or machine-specific
    # profile leaves the built-in defaults in place; tuning is an explicit task.
    _load_linalg_thresholds!(; path=path, warn_on_mismatch=false)
    _LINALG_THRESHOLDS_INITIALIZED[] = true
    return nothing
end

__init__() = _initialize_linalg_thresholds!(_linalg_thresholds_path())
