# A subspace has an ambient basis and, for a filtered complex, a smaller
# block of rows containing its entire support. Factor only the latter.
struct _Subspace{K}
    basis::Matrix{K}
    rows::UnitRange{Int}
    block::Matrix{K}
    factor::FieldLinAlg.FactorSlot{K}
end

# Internal producers already supply a basis. The public constructor for
# an arbitrary numerator checks independence before entering this path.
function _subspace(basis::AbstractMatrix{K}) where {K}
    Z = _concrete_mat(basis)
    return _Subspace(Z, 1:size(Z, 1), Z, FieldLinAlg.factor_slot(K))
end

function _supported_subspace(n::Int, rows::UnitRange{Int}, block::AbstractMatrix{K}) where {K}
    size(block, 1) == length(rows) || throw(DimensionMismatch("wrong number of supported rows"))
    rows == 1:n && return _subspace(block)
    Z = zeros(K, n, size(block, 2))
    Z[rows, :] = block
    return _Subspace(Z, rows, _concrete_mat(block), FieldLinAlg.factor_slot(K))
end

function _supported_input(Z::_Subspace, z)
    Z.basis === Z.block && return true
    rows = Z.rows
    return all(iszero, view(z, 1:first(rows)-1, :)) &&
           all(iszero, view(z, last(rows)+1:size(z, 1), :))
end

function _subspace_coordinates(Z::_Subspace, z::AbstractMatrix)
    size(z, 1) == size(Z.basis, 1) || throw(DimensionMismatch("wrong ambient dimension"))
    _supported_input(Z, z) || error("input has nonzero entries outside the numerator")
    rhs = Z.basis === Z.block ? z : view(z, Z.rows, :)
    return FieldLinAlg.solve_fullcolumn(Z.block, rhs, Z.factor)
end

# Selected rows determine a candidate in the subspace. The remaining
# equations certify membership, including when the subspace is zero.
function _membership_equations(Z::_Subspace{QQ})
    factor = FieldLinAlg.fullcolumn_factor!(Z.block, Z.factor)
    rows = factor === nothing ? Int[] : factor.rows
    selected = falses(size(Z.block, 1))
    selected[rows] .= true
    others = findall(!, selected)
    check = factor === nothing || isempty(others) ?
        zeros(QQ, length(others), size(Z.block, 2)) :
        FieldLinAlg._mulQQ(view(Z.block, others, :), factor.invB)
    return (; rows, check_rows=others, check)
end

function _checked_rows(Z::_Subspace{QQ}, equations, z)
    _supported_input(Z, z) || error("input has nonzero entries outside the numerator")
    rhs = Z.basis === Z.block ? z : view(z, Z.rows, :)
    selected = view(rhs, equations.rows, :)
    FieldLinAlg._verify_solveQQ(equations.check, selected, view(rhs, equations.check_rows, :)) ||
        error("right-hand side is not in column space of B")
    return selected
end
