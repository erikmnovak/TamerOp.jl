# Recover a source partition without enumerating the target or converting grades to text.
# Traverse postcomposition from the final target back to the original
# partition. Store the assignments in the order a grade encounters them.
function _classifier_stages(pi, n)
    stages = Vector{Int}[]
    while pi isa Union{CompiledEncoding,Encoding.PostcomposedEncodingMap}
        EncodingCore._classifier_size(pi) == n || _encoding_error("classifier and target have different sizes")
        if pi isa CompiledEncoding
            pi=pi.pi
        else
            length(pi.pi_of_q) == nvertices(pi.Q) || _encoding_error("wrong number of intermediate labels")
            all(v -> 1 <= v <= n,pi.pi_of_q) || _encoding_error("assignment outside the target")
            pushfirst!(stages,pi.pi_of_q)
            n=nvertices(pi.Q)
            pi=pi.pi0
        end
    end
    count = EncodingCore._classifier_size(pi)
    count === nothing || count == n || _encoding_error("assignment and classifier have different sizes")
    return pi, stages
end

function _refinement_base(pi)
    while pi isa Union{CompiledEncoding,Encoding.PostcomposedEncodingMap}
        pi = pi isa CompiledEncoding ? pi.pi : pi.pi0
    end
    return pi
end

_refinement_partition(enc) = _source_partition(_refinement_base(enc.pi))
_source_partition(pi::_PartitionMap) = pi.partition
_source_partition(pi::_FiniteFringeMap) = (;domain=:finite, source=pi.order)
_source_partition(pi::Encoding.EncodingMap) = (;domain=:finite, source=_native_order(pi.Q))

function _source_partition(pi::GridEncodingMap)
    source = collect(EncodingCore._grade_axes(pi))
    axes = map(eachindex(source)) do i
        backwards = source[i].direction != pi.orientation[i]
        values = _GradeValue[_grade_value(c) for c in Iterators.drop(pi.coords[i],1)]
        if backwards
            reverse!(values)
            map!(-, values, values)
        end
        _cut_axis(source[i], "x$i", values, BitVector(fill(backwards,length(values))))
    end
    return (;domain=:product,parameters=["x$i" for i in eachindex(source)],
            source,axes,classifier=:cuts)
end

function _source_partition(pi::Union{ZnEncoding.ZnEncodingMap,PLBackend.PLEncodingMapBoxes})
    lattice = pi isa ZnEncoding.ZnEncodingMap
    source = fill(_GradeAxis(integer=lattice),pi.n)
    parameters = ["x$i" for i in 1:pi.n]
    axes = map(1:pi.n) do i
        values = _GradeValue[_grade_value(v) for v in pi.coords[i]]
        flags = lattice ? falses(length(values)) : BitVector(pi.coord_flags[i] .== 0x02)
        _cut_axis(source[i],parameters[i],values,flags)
    end
    return (;domain=lattice ? :lattice : :real,parameters,source,axes,classifier=:cuts)
end

function _source_partition(pi::PLPolyhedra.PLEncodingMap)
    parameters = ["x$i" for i in 1:pi.n]
    cases = [_region_case(i,_polyhedron_predicate(h),parameters)
             for (i,h) in enumerate(pi.regions)]
    return (;domain=:real,parameters,source=fill(_GradeAxis(),pi.n),classifier=:regions,cases)
end

function _source_partition(pi::_FringeEncodingMap)
    cases = Vector{_RegionCase}(undef,length(pi.labels))
    for (bits,label) in pi.labels
        terms = [bits[i] ? expr : _fringe_node(:not,expr) for (i,expr) in enumerate(pi.exprs)]
        cases[label] = _region_case(label,_conjunction(terms),pi.parameters)
    end
    return (;domain=:real,parameters=pi.parameters,source=fill(_GradeAxis(),length(pi.parameters)),
            classifier=:regions,cases)
end

_source_partition(pi) = _unsupported("no source partition for $(typeof(pi))")
