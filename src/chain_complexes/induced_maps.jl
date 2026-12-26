# An ambient map acts on columns. Most are matrices, but an inclusion
# of a filtration step can embed the columns directly without forming one.
struct _InducedMap{K,A}
    source::SubquotientData{K}
    target::SubquotientData{K}
    apply::A

    function _InducedMap(apply::A, S::SubquotientData{K}, T::SubquotientData{K}) where {K,A}
        S.field == T.field || throw(ArgumentError(
            "source and target must use the same coefficient field and tolerances"))
        return new{K,A}(S, T, apply)
    end
end

function _InducedMap(S::SubquotientData{K}, T::SubquotientData{K}, f::AbstractMatrix{K};
                     restricted::Bool=false) where {K}
    size(f) == (T.ambient_dim, S.ambient_dim) || error(
        "expected a linear map of size ($(T.ambient_dim), $(S.ambient_dim)), got $(size(f))")
    if restricted
        rows = S.numerator.rows
        return _InducedMap(S, T) do X
            FieldLinAlg._matmul(view(f, :, rows), view(X, rows, :))
        end
    end
    return _InducedMap(X -> FieldLinAlg._matmul(f, X), S, T)
end

# A map descends precisely when it preserves numerators and denominators.
# The source boundaries and chosen lifts span its numerator, so checking
# their images suffices. Neither check can be inferred from a zero class.
function _induced_matrix(F::_InducedMap{K}; certified::Bool=false) where {K}
    S, T = F.source, F.target
    if !certified && S.dimB > 0
        _subspace_coordinates(T.denominator, F.apply(S.Bbasis))
    end
    if S.dimH == 0 || (certified && T.dimH == 0)
        return zeros(K, T.dimH, S.dimH)
    end
    images = F.apply(_representatives(S))
    return certified ? _project_known(T, images) : subquotient_coordinates(T, images)
end

"""
    induced_map_on_subquotients(source, target, f)

Compute the matrix induced by an ambient linear map. Check both numerator
and denominator containment, including when the induced map has no entries.
"""
function induced_map_on_subquotients(source::SubquotientData, target::SubquotientData,
                                    f::AbstractMatrix)
    return _induced_matrix(_InducedMap(source, target, f))
end

"""Return the map induced by the degree s component of a chain map."""
function induced_map_on_homology(source::HomologyData, target::HomologyData, f::AbstractMatrix)
    return induced_map_on_subquotients(source.quotient, target.quotient, f)
end

"""Return the map induced by the degree t component of a cochain map."""
function induced_map_on_cohomology(source::CohomologyData, target::CohomologyData, f::AbstractMatrix)
    return induced_map_on_subquotients(source.quotient, target.quotient, f)
end
