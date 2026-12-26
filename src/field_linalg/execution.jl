# Check compatible inputs and reuse exact factorizations.

@inline function _check_coefficients(expected, actual)
    expected === actual || throw(ArgumentError(
        "incompatible coefficient types: expected $expected, got $actual"))
    return nothing
end

@inline function _check_system(A, B)
    _check_coefficients(eltype(A), eltype(B))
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
fullcolumn_factor(A::MatrixAnalysis) = A.factor
factor_backend(A::MatrixAnalysis) = A.factor === nothing ? nothing : factor_backend(A.factor)

const _AnalyzedMatrix = Union{MatrixAnalysis, FullColumnSolveFactor}

elimination_summary(A::_AnalyzedMatrix) = A.summary
rank(A::_AnalyzedMatrix) = rank(A.summary)
nullspace(A::_AnalyzedMatrix) = nullspace(A.summary)
colspace(A::_AnalyzedMatrix) = colspace(A.summary)
_kernel_image_summary(A::_AnalyzedMatrix) = _kernel_image_summary(A.summary)

@inline _unwrap_factor(factor) = factor
@inline _unwrap_factor(factor::FullColumnSolveFactor) = factor.payload
@inline _unwrap_factor(analysis::MatrixAnalysis) = _unwrap_factor(analysis.factor)

_factor_backend(A, factor::_AnalyzedMatrix) = factor_backend(factor)
_factor_backend(A, ::Union{NemoFullColumnFactorQQ,NemoFullColumnFactorFp}) = :nemo
_factor_backend(A, ::F2FullColumnFactor) = :f2_bit
_factor_backend(A, ::F3FullColumnFactor) = :f3_table
function _factor_backend(A, ::FullColumnFactor{K}) where {K}
    _is_sparse_like(A) || return :julia_exact
    return K === QQ ? :julia_sparse : :fp_sparse
end

function _reusable_factor(B::AbstractMatrix{QQ}, backend, cache)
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
native_factor(B::AbstractMatrix{<:FpElem}) = _inverse_minor_factor(B)

# A square matrix has only one possible minor. Reducing [B I] also
# detects singularity, so no preliminary pivot search is needed there.
function _inverse_minor_factor(B::AbstractMatrix{K}) where {K}
    m, n = size(B)
    n == 0 && return FullColumnFactor(Int[], zeros(K, 0, 0))
    rows = m == n ? collect(1:n) : _native_pivots(transpose(B))
    length(rows) == n || error("solve_fullcolumn: expected full column rank")
    # The inverse is dense. Convert the minor before adjoining the identity
    # so a sparse input does not convert the entire augmented block to CSC.
    minor = convert(Matrix{K}, m == n ? B : B[rows, :])
    inverse = _solve_augmented(minor, Matrix{K}(I, n, n), :julia_exact; fullcolumn=true)
    return FullColumnFactor(rows, inverse)
end

apply_inverse_minor(factor::F2FullColumnFactor, Y, rows) = _apply_fullcolumn_factor_f2(factor, Y, rows)
apply_inverse_minor(factor::Union{FullColumnFactor,F3FullColumnFactor}, Y, rows) =
    _matmul(factor.invB, Y[rows, :])

_factor_scalar(::FullColumnFactor{K}) where {K} = K
_factor_scalar(::F2FullColumnFactor) = FpElem{2}
_factor_scalar(::F3FullColumnFactor) = FpElem{3}
_factor_scalar(::NemoFullColumnFactorQQ) = QQ
_factor_scalar(::NemoFullColumnFactorFp{p}) where {p} = FpElem{p}

# Check compatibility before applying the selected inverse minor.
function _check_factor(B, factor)
    payload = _unwrap_factor(factor)
    payload === nothing && throw(ArgumentError("analysis does not carry a solve factor"))
    _check_coefficients(eltype(B), _factor_scalar(payload))
    rows = payload.rows
    length(rows) == size(B, 2) && checkbounds(Bool, B, rows, :) ||
        throw(DimensionMismatch("solve factor has incompatible pivot rows"))
    return nothing
end

function _reusable_factor(B::AbstractMatrix{<:FpElem}, backend, cache)
    if eltype(B) === FpElem{2} || eltype(B) === FpElem{3}
        return _small_prime_factor(B, cache)
    elseif backend == :nemo
        if cache && _can_weak_cache_key(B)
            return get!(_NEMO_FULLCOLUMN_FACTOR_CACHE_FP, B) do
                _factor_fullcolumn_nemo_fp(B)
            end
        end
        return _factor_fullcolumn_nemo_fp(B)
    end
    return native_factor(B)
end

"""
    factor_fullcolumn(B; backend=:auto, cache=true)

Build a reusable factor and elimination summary for B. Pass the result as
`factor` to `solve_fullcolumn` while B remains unchanged.
"""
function factor_fullcolumn(B::AbstractMatrix;
                           backend::Symbol=:auto, cache::Bool=true)
    return _build_solve_factor(B, backend, cache, nothing)
end

function _build_solve_factor(B, backend, cache, summary)
    be = _choose_linalg_backend(B; op=:factor, backend)
    payload = _reusable_factor(B, be, cache)
    data = summary === nothing ? elimination_summary(B; backend) : summary
    return FullColumnSolveFactor(be, payload, data)
end

"""
    analyze_matrix(A; backend=:auto, cache=true, fullcolumn_factor=false)

Share a single reduction across rank, kernel and image queries. With
`fullcolumn_factor=true`, also prepare a factor for repeated solves.
"""
function analyze_matrix(A::AbstractMatrix;
                        backend::Symbol=:auto, cache::Bool=true, fullcolumn_factor::Bool=false)
    be = _choose_linalg_backend(A; op=:summary, backend)
    summary = _elimination_summary(A, be)
    factor = fullcolumn_factor ? _build_solve_factor(A, backend, cache, summary) : nothing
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
    elseif K !== FpElem{2} && K !== FpElem{3} && _choose_linalg_backend(B; op=:factor) != :nemo
        native_factor(B)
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
