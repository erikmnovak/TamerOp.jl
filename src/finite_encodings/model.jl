# A classifier partitions its source and assigns labels in the target order.
# The diagram supplies the vector spaces and maps at those labels.

"""An unsupported Fenc selector, operation or resource requirement."""
struct UnsupportedFenc <: Exception
    reason::String
end
Base.showerror(io::IO, e::UnsupportedFenc) = print(io, "Fenc: ", e.reason)
_encoding_error(msg) = throw(ArgumentError("Fenc: $msg"))
_unsupported(msg) = throw(UnsupportedFenc(msg))
const _Cell = NTuple{2,Int}
const _Contract = NTuple{4,Int}
const _Contraction = Tuple{Int,_Contract}
const _DEFAULT_MAX_CELLS = 250_000

function _check_cell_budget(limit)
    limit === nothing || (limit isa Int && limit > 0) ||
        _encoding_error("expected a positive max_cells or nothing")
    return limit
end

struct _CutAxis
    values::Union{Vector{QQ},Vector{_GradeValue}}
    strict::BitVector
    step::_GradeValue
    size::Int
    # Lattice predicates are normalized for lookup. Stored equality also
    # distinguishes an open cut at k from a closed cut at k+1.
    written_strict::BitVector
end
_CutAxis(values,strict,step,size) = _CutAxis(values,strict,step,size,strict)

# Several cases may name the same vertex. Keep the predicate text to write
# a new label without having to reconstruct the formula from its syntax tree.
struct _RegionCase
    label::Int
    formula::String
    predicate::_FringeExpr
end

struct _Assignment
    ends::Vector{Int}
    first::Vector{Int}
    ranges::BitVector
end
function _assignment_value(a, k, i)
    a.first[k] + (a.ranges[k] ? i - (k == 1 ? 0 : a.ends[k-1]) - 1 : 0)
end
Base.getindex(a::_Assignment, i::Int) = _assignment_value(a,searchsortedfirst(a.ends,i),i)

function _encoding_call(f)
    try
        return f()
    catch e
        e isa UnsupportedFringe && _unsupported(e.reason)
        e isa OverflowError && _unsupported("count or product exceeds the supported index range")
        if e isa ArgumentError && startswith(e.msg,"Fringe: ")
            _encoding_error(chop(e.msg; head=8,tail=0))
        end
        rethrow()
    end
end

# Strict validation is a precondition of evaluation. A syntax check alone
# can leave the index of a quotient undefined.
struct _Partition{I}
    domain::Symbol
    parameters::Vector{String}
    source::Union{Vector{_GradeAxis},_FiniteGrades}
    target::Symbol
    order::Union{Nothing,_FiniteGrades}
    names::Vector{String}
    classifier::Symbol
    axes::Vector{_CutAxis}
    assignments::Vector{_Assignment}
    cases::Vector{_RegionCase}
    contractions::Vector{_Contraction}
    index::I
    validated::Bool
end

abstract type _Presentation end

struct _Model{F,D,I} <: _Presentation
    partition::_Partition{I}
    field::F
    diagram::Symbol
    data::D
end

_model(m::_Model) = m

# A presentation exposes the same inspectable fields whether it was
# constructed in memory or read from an external representation.
@inline function Base.getproperty(m::_Model, name::Symbol)
    name in fieldnames(typeof(m)) && return getfield(m, name)
    return getfield(getfield(m, :partition), name)
end
Base.propertynames(m::_Model, private::Bool=false) =
    (fieldnames(typeof(m))..., fieldnames(typeof(m.partition))...)

function _partition(; domain, source, target, order, classifier,
                    parameters=String[], names=String[], axes=_CutAxis[],
                    assignments=_Assignment[], cases=_RegionCase[],
                    contractions=_Contraction[], index=nothing, validated=true)
    return _Partition(domain, parameters, source, target, order, names, classifier,
                      axes, assignments, cases, contractions, index, validated)
end

# A constant diagram needs only its dimension. Each other representation
# defines its own kind, dimension and map operations next to the data.
_diagram_kind(::Int) = :constant

function _presentation(field, data; kwargs...)
    return _Model(_partition(; kwargs...), field, _diagram_kind(data), data)
end

field(d::_Presentation) = d.field
_source_dimension(d) = d.domain === :finite ? nothing : length(d.parameters)
DataTypes.parameter_dim(d::_Presentation) = _source_dimension(d)
_target_size(d) = d.order === nothing ? d.index.count : d.order.n
"""
    fenc_summary(doc)

Inspect the source, target, classifier, diagram and validation status.
The `parameters` entry lists the type, direction and endpoints of each
coordinate in its original units. For a finite source it is `nothing`.
The size of an unchecked image target is unknown. This is also `describe(doc)`.
"""
function fenc_summary(d::_Presentation)
    parameters = d.domain === :finite ? nothing :
        [merge((; name=d.parameters[i]), _axis_description(a)) for (i,a) in enumerate(d.source)]
    return (; kind=:fenc, field=d.field, domain=d.domain, parameters,
        parameter_dim=DataTypes.parameter_dim(d), target=d.target, classifier=d.classifier,
        diagram=d.diagram, vertices=(!d.validated && d.order === nothing ? nothing : _target_size(d)),
        validated=d.validated)
end
describe(d::_Presentation) = fenc_summary(d)

function Base.show(io::IO, m::_Model)
    print(io, "Finite encoding (", m.classifier, ", ", m.diagram,
          ", vertices=", describe(m).vertices, ")")
end
@inline function _encoding_report(
    kind::Symbol,
    valid::Bool;
    issues::AbstractVector{<:AbstractString}=String[],
    kwargs...,
)
    return (; kind, valid, issues=Tuple(String.(issues)), kwargs...)
end
