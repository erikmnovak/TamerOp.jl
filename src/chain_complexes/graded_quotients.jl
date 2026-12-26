# Chain and cochain complexes supply the degree and select the two adjacent
# differentials. Both use the same quotient once incoming and outgoing are known.
abstract type _GradedQuotient{K} end

"""
    HomologyData{K}

Homology in degree s. The quotient records the cycles, boundaries and
choice of representatives. Use dimensions, basis and coordinates to query it.
"""
struct HomologyData{K} <: _GradedQuotient{K}
    s::Int
    quotient::SubquotientData{K}
end

"""
    CohomologyData{K}

Cohomology in degree t. Exact differentials certify containment without
computing boundary coordinates. Numerical fields use a checked solve with
the supplied tolerance. Representatives are shared and computed on demand.
"""
struct CohomologyData{K} <: _GradedQuotient{K}
    t::Int
    quotient::SubquotientData{K}
end

# Preserve the conventional chain and cochain names for the same matrices.
@inline function Base.getproperty(H::_GradedQuotient, name::Symbol)
    S = getfield(H, :quotient)
    name === :dimC && return S.ambient_dim
    name in (:dimZ, :dimB, :dimH, :Bfull, :Hrep, :Bfull_factor, :field) &&
        return getproperty(S, name)
    name === :B && return S.Bbasis
    name === :Cx && return S.Bcoords
    name === :Q && return S.Hcoords
    name === (H isa HomologyData ? :Z : :K) && return S.Zbasis
    name === (H isa HomologyData ? :Zfactor : :Kfactor) && return S.Zsolve_factor
    return getfield(H, name)
end

function Base.propertynames(H::_GradedQuotient, private::Bool=false)
    degree, cycles, factor = H isa HomologyData ? (:s, :Z, :Zfactor) : (:t, :K, :Kfactor)
    return (degree, :dimC, :dimZ, :dimB, :dimH, cycles, :B, :Cx, :Q, :Bfull,
            :Hrep, factor, :Bfull_factor, :field, :quotient)
end

function _differential_quotient(field, incoming::AbstractMatrix{K}, outgoing::AbstractMatrix{K};
                                before=nothing, after=nothing, lazy_reps::Bool=true) where {K}
    _validate_complex_field(K, field)
    n = size(outgoing, 2)
    size(incoming, 1) == n || throw(DimensionMismatch("differentials disagree on the middle dimension"))
    n == 0 && return _zero_subquotient(K, 0; field)
    Z = if after !== nothing
        after.ker
    elseif size(outgoing, 1) == 0
        _eye_mat(K, n)
    else
        _diff_summary(field, outgoing).ker
    end
    B = if before !== nothing
        before.img
    elseif size(incoming, 2) == 0
        _empty_mat(K, n, 0)
    else
        _diff_summary(field, incoming).img
    end
    return _cycle_quotient(Z, B; field, cycle_differential=outgoing, lazy_reps)
end

"""
    homology_data(bd_next, bd_curr, s; field)

Return homology in degree `s`. The two matrices are the incoming boundary
from degree `s+1` and the outgoing boundary to degree `s-1`, respectively.
"""
function homology_data(bd_next::AbstractMatrix{K}, bd_curr::AbstractMatrix{K}, s::Int;
                       field::AbstractCoeffField=field_from_eltype(K)) where {K}
    return HomologyData(s, _differential_quotient(field, bd_next, bd_curr))
end

# Matrix i joins the groups at indices i and i+1. Its direction is the
# only convention that differs between the two range computations.
_adjacent_maps(::Type{HomologyData{K}}, i) where {K} = (i, i-1)
_adjacent_maps(::Type{CohomologyData{K}}, i) where {K} = (i-1, i)

function _group_at(::Type{G}, field, maps, dims, i::Int, degree::Int,
                   summaries=nothing, offset::Int=0) where {K,G<:_GradedQuotient{K}}
    a, b = _adjacent_maps(G, i)
    incoming = checkbounds(Bool, maps, a) ? maps[a] : _empty_mat(K, dims[i], 0)
    outgoing = checkbounds(Bool, maps, b) ? maps[b] : _empty_mat(K, 0, dims[i])
    summary(j) = summaries === nothing || !checkbounds(Bool, maps, j) ? nothing : summaries[j-offset]
    S = _differential_quotient(field, incoming, outgoing; before=summary(a), after=summary(b))
    return G(degree, S)
end

# A differential supplies the image in one degree and the kernel in the
# next. Eliminate it once and retain only maps touching the requested range.
function _graded_range(::Type{G}, field, maps, dims, indices::UnitRange{Int}, first_degree::Int;
                       threads::Bool=true) where {G<:_GradedQuotient}
    isempty(indices) && return G[]
    adjacent = max(1, first(indices)-1):min(last(indices), length(maps))
    parallel = threads && Threads.nthreads() > 1
    summaries = _diff_summaries(field, maps, adjacent; threads=parallel)
    group(i) = _group_at(G, field, maps, dims, i, first_degree + i - 1, summaries, first(adjacent)-1)
    out = Vector{G}(undef, length(indices))
    if parallel && length(indices) > 1
        Threads.@threads for j in eachindex(out)
            out[j] = group(indices[j])
        end
    else
        for j in eachindex(out)
            out[j] = group(indices[j])
        end
    end
    return out
end

"""
    homology_data(boundaries; field, threads=true)

Compute homology in degrees `0:length(boundaries)-1`. Matrix `boundaries[s]`
goes from degree `s` to degree `s-1`. The boundary out of degree zero is
zero. The last supplied matrix gives the boundaries in the last result.
"""
function homology_data(boundaries::AbstractVector{<:AbstractMatrix{K}};
                       field::AbstractCoeffField=field_from_eltype(K), threads::Bool=true) where {K}
    _validate_complex_field(K, field)
    dims = [size(d, 1) for d in boundaries]
    return _graded_range(HomologyData{K}, field, boundaries, dims, 1:length(boundaries), 0; threads)
end

_zero_cohomology_data(::Type{K}, t::Int; field=field_from_eltype(K)) where {K} =
    CohomologyData(t, _zero_subquotient(K, 0; field))

# A single row is also accepted as one ambient vector by the graded APIs.
function _graded_coordinates(H::_GradedQuotient{K}, z::AbstractVecOrMat{K}) where {K}
    if z isa AbstractMatrix && size(z, 1) != H.dimC && size(z) == (1, H.dimC)
        return subquotient_coordinates(H.quotient, vec(z))
    end
    size(z, 1) == H.dimC || error("wrong ambient dimension for a cycle, expected $(H.dimC) rows")
    return subquotient_coordinates(H.quotient, z)
end

homology_coordinates(H::HomologyData{K}, z::AbstractVecOrMat{K}) where {K} =
    _graded_coordinates(H, z)
cohomology_coordinates(H::CohomologyData{K}, z::AbstractVecOrMat{K}) where {K} =
    _graded_coordinates(H, z)

"""Lift one homology class or a matrix of classes to ambient cycles."""
homology_representative(H::HomologyData{K}, coords::AbstractVecOrMat{K}) where {K} =
    _lift(H.quotient, coords)

"""Lift one cohomology class or a matrix of classes to ambient cocycles."""
cohomology_representative(H::CohomologyData{K}, coords::AbstractVecOrMat{K}) where {K} =
    _lift(H.quotient, coords)
