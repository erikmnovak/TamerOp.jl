# Finite identity maps and polynomial membership patterns.
struct _FiniteFringeMap
    order::_FiniteGrades
end
dimension(::_FiniteFringeMap) = nothing
EncodingCore._classifier_size(pi::_FiniteFringeMap) = pi.order.n
EncodingCore._supports_representatives(::_FiniteFringeMap) = true
_finite_identity_order(pi) = nothing
_finite_identity_order(pi::_FiniteFringeMap) = pi.order
representatives(pi::_FiniteFringeMap) = _finite_grades(pi.order,1:pi.order.n)
_single_representative(pi::_FiniteFringeMap,v) =
    _finite_representative(pi.order,v)
axes_from_encoding(::_FiniteFringeMap) = nothing
locate(pi::_FiniteFringeMap, x) = _fringe_grade(pi.order, x)
_source_precedes(pi::_FiniteFringeMap, x, y) =
    _fringe_leq(pi.order, locate(pi, x), locate(pi, y))

function check_encoding_map(pi::_FiniteFringeMap; throw::Bool=false)
    P = pi.order
    issues = String[]
    if P.labels !== nothing && sort!(collect(values(P.labels))) != (1:P.n)
        push!(issues, "vertex names must correspond bijectively to the finite grades")
    end
    throw && !isempty(issues) && Base.throw(ArgumentError(first(issues)))
    return (; kind=:encoding_map, valid=isempty(issues), issues, parameter_dim=nothing,
            map_type=typeof(pi), vertices=P.n)
end
function check_query_point(pi::_FiniteFringeMap, x; throw::Bool=false)
    issues = String[]
    try
        locate(pi, x)
    catch err
        (throw || !(err isa ArgumentError)) && rethrow()
        push!(issues, sprint(showerror, err))
    end
    return (; kind=:encoding_query_point, valid=isempty(issues), issues, parameter_dim=nothing,
            map_type=typeof(pi))
end

struct _FringeEncodingMap <: AbstractPLikeEncodingMap
    parameters::Vector{String}
    exprs::Vector{_FringeExpr}
    labels::Dict{BitVector,Int}
end

dimension(pi::_FringeEncodingMap) = length(pi.parameters)
_single_representative(::_FringeEncodingMap,v) = nothing
EncodingCore._sample_type(::_FringeEncodingMap) = QQ
EncodingCore._classifier_size(pi::_FringeEncodingMap) = length(pi.labels)

function _locate_fringe(pi, x)
    grade = _fringe_coordinates(length(pi.parameters), x, false)
    bits = BitVector(_fringe_eval(e, grade) for e in pi.exprs)
    return pi.labels[bits]
end

locate(pi::_FringeEncodingMap, x::AbstractVector{<:Real}) = _locate_fringe(pi, x)
locate(pi::_FringeEncodingMap, x::NTuple{N,<:Real}) where {N} = _locate_fringe(pi, x)
locate(pi::_FringeEncodingMap, x::Tuple{Vararg{Real}}) = _locate_fringe(pi, x)
