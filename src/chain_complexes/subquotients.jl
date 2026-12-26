# A subquotient retains the inclusion B <= Z and a single choice of
# coordinates. A change of degree can share the entire object.
# Nonpivot columns select the representatives. Rational projection also
# uses the relations expressing the pivot classes in this complement.
struct _QuotientPivots{K}
    columns::Vector{Int}
    pivots::Vector{Int}
    relations::Union{Nothing,Matrix{K}}
end

struct _BasisCompletion{K}
    full::Matrix{K}
    complement::Matrix{K}
    columns::Vector{Int}
end

struct _QuotientProjection{K}
    rows::Vector{Int}
    proj::Matrix{K}
end

# Exact cycle membership and quotient coordinates use the same selected
# ambient rows. The remaining rows certify membership independently of the
# quotient projection, including when the quotient is zero.
struct _CheckedQuotientCoordPlan{K}
    rows::Vector{Int}
    check_rows::Vector{Int}
    check::Matrix{K}
    proj::Matrix{K}
end

# Compute coordinates, representatives and membership equations independently.
# For example, a rational projection does not need a full basis completion.
mutable struct _QuotientBasis{K}
    lock::ReentrantLock
    boundary::Union{Nothing,Matrix{K}}
    selection::Union{Nothing,_QuotientPivots{K}}
    completion::Union{Nothing,_BasisCompletion{K}}
    representatives::Union{Nothing,Matrix{K}}
    projection::Union{Nothing,_QuotientProjection{K}}
    checked::Union{Nothing,_CheckedQuotientCoordPlan{K}}
    factor::Base.RefValue{Union{Nothing,FieldLinAlg.FullColumnFactor{K}}}
end

"""
    SubquotientData{K}

A quotient of two subspaces `B <= Z` of a common ambient vector space.
Homology and cohomology retain one such quotient at each degree. A spectral
sequence term retains it at a bidegree.

Use `dimensions`, `basis`, `representatives` and `coordinates` to inspect the
quotient. The chosen basis and its ambient representatives are computed on
demand. Treat shared matrices as read-only.
"""
struct SubquotientData{K}
    numerator::_Subspace{K}
    denominator::_Subspace{K}
    choice::_QuotientBasis{K}
end

# Keep the inspectable matrices available without storing a second copy.
@inline function Base.getproperty(S::SubquotientData, name::Symbol)
    Z = getfield(S, :numerator)
    B = getfield(S, :denominator)
    name === :field && return Z.field
    name === :ambient_dim && return size(Z.basis, 1)
    name === :dimZ && return size(Z.basis, 2)
    name === :dimB && return size(B.basis, 2)
    name === :dimH && return size(Z.basis, 2) - size(B.basis, 2)
    name === :Zbasis && return Z.basis
    name === :Bbasis && return B.basis
    name === :Bcoords && return _boundary_coordinates(S)
    name === :Bfull && return _completion(S).full
    name === :Hcoords && return _completion(S).complement
    name === :Hrep && return _representatives(S)
    name === :Zsolve_rows && return Z.rows
    name === :Zsolve_basis && return Z.block
    name === :Zsolve_factor && return Z.factor
    name === :Bfull_factor && return getfield(S, :choice).factor
    return getfield(S, name)
end

function Base.propertynames(::SubquotientData, private::Bool=false)
    names = (:ambient_dim, :dimZ, :dimB, :dimH, :Zbasis, :Bbasis, :Bcoords,
             :Bfull, :Hcoords, :Hrep, :Zsolve_rows, :Zsolve_basis,
             :Zsolve_factor, :Bfull_factor, :field)
    return private ? (names..., :numerator, :denominator, :choice) : names
end

# Both construction routes supply independent bases. Coordinates can be
# absent only when an exact differential has already certified containment.
function _subquotient(Z::_Subspace{K}, B::Matrix{K}, coords) where {K}
    size(Z.basis, 1) == size(B, 1) || throw(DimensionMismatch("different ambient dimensions"))
    size(B, 2) <= size(Z.basis, 2) || error("denominator dimension exceeds numerator dimension")
    choice = _QuotientBasis{K}(ReentrantLock(), coords, nothing, nothing, nothing,
                               nothing, nothing, _fullcolumn_factor_ref(K))
    return SubquotientData(Z, _subspace(Z.field, B), choice)
end

# In a complex the two bases are already independent. Preserve them exactly.
# A numerical field uses the original checked solve, since its tolerance on
# the residual need not agree with a test on the product of differentials.
function _cycle_quotient(cycles::AbstractMatrix{K}, boundaries::AbstractMatrix{K};
                         field=field_from_eltype(K), cycle_differential=nothing,
                         lazy_reps::Bool=true) where {K}
    Z = _subspace(field, cycles)
    B = _concrete_mat(boundaries)
    size(Z.basis, 1) == size(B, 1) || throw(DimensionMismatch("different chain dimensions"))
    coords = if size(B, 2) == 0
        zeros(K, size(Z.basis, 2), 0)
    elseif cycle_differential !== nothing && !(field isa RealField)
        all(iszero, cycle_differential * B) || error("incoming boundaries are not cycles")
        nothing
    else
        _subspace_coordinates(Z, B)
    end
    S = _subquotient(Z, B, coords)
    lazy_reps || _representatives(S)
    return S
end

# Arbitrary generators can be dependent. Reduce in numerator coordinates
# so that the supplied numerator basis determines the ordering of classes.
function _subquotient_from_coordinates(Z::_Subspace{K}, generators::AbstractMatrix{K}) where {K}
    size(generators, 1) == size(Z.basis, 2) ||
        throw(DimensionMismatch("wrong number of numerator coordinates"))
    coords = isempty(generators) ? zeros(K, size(Z.basis, 2), 0) :
             FieldLinAlg.colspace(Z.field, _concrete_mat(generators))
    return _subquotient(Z, Z.basis * coords, coords)
end

"""
    subquotient_data(Zbasis, Bgens; field=field_from_eltype(eltype(Zbasis)))

Form `Z/B` from a basis of Z and possibly dependent generators of B.
Both matrices use ambient coordinates in columns. Every generator must
belong to Z. The supplied field and its tolerances apply to later queries.
"""
function subquotient_data(Zbasis::AbstractMatrix{K}, Bgens::AbstractMatrix{K};
                          field::AbstractCoeffField=field_from_eltype(K)) where {K}
    size(Bgens, 1) == size(Zbasis, 1) || error(
        "subquotient_data: expected numerator and denominator generators in the same ambient dimension")
    Z = _subspace(field, Zbasis)
    # Solving for generators also checks the rank of Z. The empty list
    # needs its own check, since it never enters a solver.
    if size(Bgens, 2) == 0 && FieldLinAlg.rank(field, Z.basis) != size(Zbasis, 2)
        throw(ArgumentError("subquotient_data: the numerator basis must have independent columns"))
    end
    return _subquotient_from_generators(Z, Bgens)
end

function _subquotient_from_generators(Z::_Subspace{K}, Bgens::AbstractMatrix{K}) where {K}
    if size(Bgens, 2) == 0
        return _subquotient(Z, zeros(K, size(Z.basis, 1), 0), zeros(K, size(Z.basis, 2), 0))
    end
    coords = try
        _subspace_coordinates(Z, Bgens)
    catch err
        err isa ErrorException || rethrow()
        error("subquotient_data: expected denominator generators to lie in the span of the numerator basis")
    end
    return _subquotient_from_coordinates(Z, coords)
end

function _zero_subquotient(::Type{K}, n::Int; field=field_from_eltype(K)) where {K}
    Z = _subspace(field, zeros(K, n, 0))
    return _subquotient(Z, Z.basis, zeros(K, 0, 0))
end
