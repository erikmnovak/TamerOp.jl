# A subspace has an ambient basis and, for a filtered complex, a smaller
# block of rows containing its entire support. Factor only the latter.
# Factor slots are also shared by shifted homology/cohomology views. Only their
# lookup and publication use this lock; factorization and solves run outside it.
const _FULLCOLUMN_FACTOR_LOCK = ReentrantLock()

@inline _fullcolumn_factor_ref(::Type{K}) where {K} = Ref{Union{Nothing,FieldLinAlg.FullColumnFactor{K}}}(nothing)

@inline function _fullcolumn_factor!(field::AbstractCoeffField, B, ref::Base.RefValue{Union{Nothing,FieldLinAlg.FullColumnFactor{K}}}) where {K}
    native_prime = field isa PrimeField && field.p > 3 &&
                   FieldLinAlg._choose_linalg_backend(field, B; op=:solve) != :nemo
    (field isa QQField || native_prime) || return nothing
    factor = lock(() -> ref[], _FULLCOLUMN_FACTOR_LOCK)
    if factor === nothing && size(B, 2) > 0
        computed = field isa QQField ? FieldLinAlg._cached_fullcolumn_factorQQ(B; backend=:auto) :
                                      FieldLinAlg._factor_fullcolumn_fp(B)
        factor = lock(_FULLCOLUMN_FACTOR_LOCK) do
            ref[] === nothing && (ref[] = computed)
            ref[]
        end
    end
    return factor
end

@inline function _solve_fullcolumn_cached(field::AbstractCoeffField, B, Y; check_rhs::Bool=true)
    if field isa QQField
        return FieldLinAlg._solve_fullcolumnQQ(B, Y; check_rhs=check_rhs, cache=true)
    end
    return FieldLinAlg.solve_fullcolumn(field, B, Y; check_rhs=check_rhs)
end

@inline function _solve_fullcolumn_cached(field::QQField, B, Y, factor::FieldLinAlg.FullColumnFactor{QQ}; check_rhs::Bool=true)
    return FieldLinAlg._solve_fullcolumn_factorQQ(B, factor, Y; check_rhs=check_rhs, backend=:auto)
end

@inline function _solve_fullcolumn_cached(field::PrimeField, B::AbstractMatrix{FpElem{p}}, Y,
                                          factor::FieldLinAlg.FullColumnFactor{FpElem{p}};
                                          check_rhs::Bool=true) where {p}
    return FieldLinAlg._solve_fullcolumn_factor_fp(B, factor, Y; check_rhs=check_rhs)
end

@inline function _solve_fullcolumn_cached(field::AbstractCoeffField,
                                          B, Y,
                                          factor_ref::Base.RefValue{Union{Nothing,FieldLinAlg.FullColumnFactor{K}}};
                                          check_rhs::Bool=true) where {K}
    factor = _fullcolumn_factor!(field, B, factor_ref)
    return factor === nothing ?
        _solve_fullcolumn_cached(field, B, Y; check_rhs=check_rhs) :
        _solve_fullcolumn_cached(field, B, Y, factor; check_rhs=check_rhs)
end

struct _Subspace{K}
    field::AbstractCoeffField
    basis::Matrix{K}
    rows::UnitRange{Int}
    block::Matrix{K}
    factor::Base.RefValue{Union{Nothing,FieldLinAlg.FullColumnFactor{K}}}
end

# Internal producers already supply a basis. The public constructor for
# an arbitrary numerator checks independence before entering this path.
function _subspace(field, basis::AbstractMatrix{K}) where {K}
    _validate_complex_field(K, field)
    Z = _concrete_mat(basis)
    return _Subspace(field, Z, 1:size(Z, 1), Z, _fullcolumn_factor_ref(K))
end

function _supported_subspace(field, n::Int, rows::UnitRange{Int}, block::AbstractMatrix{K}) where {K}
    size(block, 1) == length(rows) || throw(DimensionMismatch("wrong number of supported rows"))
    rows == 1:n && return _subspace(field, block)
    _validate_complex_field(K, field)
    Z = zeros(K, n, size(block, 2))
    Z[rows, :] = block
    return _Subspace(field, Z, rows, _concrete_mat(block), _fullcolumn_factor_ref(K))
end

function _supported_input(Z::_Subspace, z)
    Z.basis === Z.block && return true
    rows = Z.rows
    return all(iszero, view(z, 1:first(rows)-1, :)) &&
           all(iszero, view(z, last(rows)+1:size(z, 1), :))
end

function _subspace_coordinates(Z::_Subspace, z::AbstractMatrix)
    size(z, 1) == size(Z.basis, 1) || throw(DimensionMismatch("wrong ambient dimension"))
    # A numerical field may accept small residuals outside the support.
    # Only the full solve can apply its tolerance to that input.
    _supported_input(Z, z) || return _solve_fullcolumn_cached(Z.field, Z.basis, z)
    rhs = Z.basis === Z.block ? z : view(z, Z.rows, :)
    return _solve_fullcolumn_cached(Z.field, Z.block, rhs, Z.factor)
end

# Selected rows determine a candidate in the subspace. The remaining
# equations certify membership, including when the subspace is zero.
function _membership_equations(Z::_Subspace{QQ})
    factor = _fullcolumn_factor!(Z.field, Z.block, Z.factor)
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
