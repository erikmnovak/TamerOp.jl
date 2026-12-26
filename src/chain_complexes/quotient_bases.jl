# A quotient basis uses the nonpivot rows of the denominator coordinates
# in ascending order. Both explicit lifts and direct projections use this
# choice. Each lazy result is published as a whole under the same lock.
@inline function _basis_entry!(compute, choice::_QuotientBasis, name::Symbol)
    cached = lock(() -> getfield(choice, name), choice.lock)
    cached === nothing || return cached
    # Solves can in turn request other entries. Keep them outside the lock.
    value = compute()
    return lock(choice.lock) do
        cached = getfield(choice, name)
        cached === nothing ? setfield!(choice, name, value) : cached
    end
end

function _boundary_coordinates(S::SubquotientData{K}) where {K}
    return _basis_entry!(S.choice, :boundary) do
        _subspace_coordinates(S.numerator, S.Bbasis)
    end::Matrix{K}
end

function _quotient_pivots(field, coords::Matrix{K}) where {K}
    n, r = size(coords)
    r == 0 && return _QuotientPivots{K}(collect(1:n), Int[], nothing)
    r == n && return _QuotientPivots{K}(Int[], collect(1:n), nothing)
    rows = Matrix(transpose(coords))
    reduced, indices = field isa RealField ? FieldLinAlg._colspace_with_pivots(field, rows) :
                                            FieldLinAlg.rref(field, rows; pivots=true)
    length(indices) == r || error("dependent denominator basis")
    # Some elimination backends return a tuple, others return a vector.
    pivots = collect(Int, indices)
    occupied = falses(n)
    occupied[pivots] .= true
    columns = findall(!, occupied)
    relations = field isa QQField ? reduced[:, columns] : nothing
    return _QuotientPivots{K}(columns, pivots, relations)
end

function _selection(S::SubquotientData{K}) where {K}
    return _basis_entry!(S.choice, :selection) do
        _quotient_pivots(S.field, S.Bcoords)
    end::_QuotientPivots{K}
end

# Complete the denominator with the selected standard basis vectors.
function _extend_basis(C::Matrix{K}, columns::Vector{Int}) where {K}
    n, r = size(C)
    isempty(columns) && return C
    r == 0 && return _eye_mat(K, n)
    full = zeros(K, n, n)
    full[:, 1:r] = C
    for (j, i) in enumerate(columns)
        full[i, r+j] = one(K)
    end
    return full
end

function extend_to_basis(C::Matrix{K}; field::AbstractCoeffField=field_from_eltype(K)) where {K}
    _validate_complex_field(K, field)
    size(C, 1) == 0 && return zeros(K, 0, 0)
    basis = size(C, 2) == 0 ? C : FieldLinAlg.colspace(field, C)
    return extend_to_basis_from_basis(basis; field)
end

function extend_to_basis_from_basis(C::Matrix{K}; field::AbstractCoeffField=field_from_eltype(K)) where {K}
    _validate_complex_field(K, field)
    return _extend_basis(C, _quotient_pivots(field, C).columns)
end

function _basis_completion(C::Matrix{K}, columns::Vector{Int}) where {K}
    full = _extend_basis(C, columns)
    r = size(C, 2)
    complement = r == 0 ? full : full[:, r+1:end]
    return _BasisCompletion(full, complement, columns)
end

function _completion(S::SubquotientData{K}) where {K}
    return _basis_entry!(S.choice, :completion) do
        _basis_completion(S.Bcoords, _selection(S).columns)
    end::_BasisCompletion{K}
end

# Lifting does not need the square completion, even when the denominator
# is nonempty. Each selected ambient column is already a representative.
function _representatives(S::SubquotientData{K}) where {K}
    return _basis_entry!(S.choice, :representatives) do
        S.dimB == 0 && return S.Zbasis
        S.dimH == 0 && return zeros(K, S.ambient_dim, 0)
        S.Zbasis[:, _selection(S).columns]
    end::Matrix{K}
end

# If R is the row reduction of the transposed denominator coordinates,
# write I for its pivots and J for their ordered complement. Since R[:,I]
# is the identity, the class of alpha has coordinates
# alpha[J] - transpose(R[:,J]) * alpha[I]. Apply this formula to the
# inverse cycle basis, so later queries only need the selected input rows.
function _projection_matrix(S::SubquotientData{QQ}, inverse_cycle::Matrix{QQ})
    S.dimB == 0 && return inverse_cycle
    selection = _selection(S)
    projection = inverse_cycle[selection.columns, :]
    relations = selection.relations::Matrix{QQ}
    correction = FieldLinAlg._mulQQ(transpose(relations), view(inverse_cycle, selection.pivots, :))
    @inbounds for i in eachindex(projection, correction)
        c = correction[i]
        iszero(c) || (projection[i] -= c)
    end
    return projection
end

# Projection on a known numerator element needs no membership equations.
# A checked query reuses this same projection after checking the other rows.
function _quotient_projection(S::SubquotientData{QQ})
    return _basis_entry!(S.choice, :projection) do
        if S.dimH == 0
            return _QuotientProjection(Int[], zeros(QQ, 0, 0))
        end
        Z = S.numerator
        factor = _fullcolumn_factor!(Z.field, Z.block, Z.factor)
        proj = _projection_matrix(S, factor.invB)
        _QuotientProjection(factor.rows, proj)
    end::_QuotientProjection{QQ}
end

function _quotient_coordinates(S::SubquotientData{QQ}, z::AbstractMatrix{QQ})
    # Do not construct boundary coordinates or publish a plan for invalid input.
    plan = lock(() -> S.choice.checked, S.choice.lock)
    equations = plan === nothing ? _membership_equations(S.numerator) : plan
    selected = _checked_rows(S.numerator, equations, z)
    if plan === nothing
        plan = _basis_entry!(S.choice, :checked) do
            proj = S.dimH == 0 ? zeros(QQ, 0, S.dimZ) : _quotient_projection(S).proj
            _CheckedQuotientCoordPlan(equations.rows, equations.check_rows, equations.check, proj)
        end
    end
    return FieldLinAlg._mulQQ(plan.proj, selected)
end

function _quotient_coordinates(S::SubquotientData{K}, z::AbstractMatrix{K}) where {K}
    alpha = _subspace_coordinates(S.numerator, z)
    S.dimH == 0 && return zeros(K, 0, size(z, 2))
    S.dimB == 0 && return alpha
    gamma = _solve_fullcolumn_cached(S.field, S.Bfull, alpha, S.Bfull_factor)
    return gamma[S.dimB+1:end, :]
end

# Used only when a chain map or the filtration already certifies membership.
function _project_known(S::SubquotientData{QQ}, z::AbstractVecOrMat{QQ})
    size(z, 1) == S.ambient_dim || throw(DimensionMismatch("wrong ambient dimension"))
    plan = _quotient_projection(S)
    rows = S.numerator.block === S.Zbasis ? plan.rows : S.numerator.rows[plan.rows]
    rhs = z isa AbstractVector ? view(z, rows) : view(z, rows, :)
    return FieldLinAlg._mulQQ(plan.proj, rhs)
end
function _project_known(S::SubquotientData{K}, z::AbstractVecOrMat{K}) where {K}
    return z isa AbstractVector ? vec(_quotient_coordinates(S, reshape(z, :, 1))) :
                                  _quotient_coordinates(S, z)
end

function _lift(S::SubquotientData{K}, coords::AbstractVecOrMat{K}) where {K}
    size(coords, 1) == S.dimH || throw(DimensionMismatch("expected $(S.dimH) quotient coordinates"))
    if S.dimH == 0
        return coords isa AbstractVector ? zeros(K, S.ambient_dim) :
                                           zeros(K, S.ambient_dim, size(coords, 2))
    end
    return FieldLinAlg._matmul(_representatives(S), coords)
end

"""
    subquotient_coordinates(S, z)

Check that each column belongs to the numerator and return its coordinates
modulo the denominator. A vector is interpreted as a single column.
"""
function subquotient_coordinates(S::SubquotientData{K}, z::AbstractVecOrMat{K}) where {K}
    size(z, 1) == S.ambient_dim || error("subquotient_coordinates: ambient dimension mismatch")
    return _quotient_coordinates(S, z isa AbstractVector ? reshape(z, :, 1) : z)
end

subquotient_representative(S::SubquotientData{K}, c::AbstractVecOrMat{K}) where {K} = _lift(S, c)
