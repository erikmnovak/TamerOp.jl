# Adapt a compact diagram to the selected-query and restriction interfaces.
mutable struct _CompactDiagram{D,P,C} <: Modules._ImplicitDiagram
    model::D
    classifier::C
    P::P
    limit::Union{Int,Nothing}
    cached::Union{Nothing,PModule}
    lock::ReentrantLock
end
field(M::_CompactDiagram)=M.model.field
_result_payload_poset(M::_CompactDiagram)=M.P
_module_materialized(M::_CompactDiagram)=M.cached!==nothing
Results._try_module_dims(M::_CompactDiagram) = M.cached === nothing ? nothing : M.cached.dims
Results._coefficient_field(M::_CompactDiagram)=M.model.field

# A diagram can be reused with a different classifier. Only the original
# pairing can answer grade queries or be written directly from the file.
function _original_model(enc::EncodingResult)
    M, pi = enc.M, enc.pi
    M isa _CompactDiagram && enc.P === M.P || return nothing
    pi isa CompiledEncoding && pi.pi === M.classifier || return nothing
    return M.model
end

# A grade already determines a file label. For an implicit image, converting
# it to an integer and back could scan an entire column of representatives.
_grade_dimension(d,x) = _encoding_call(() -> _label_dimension(d,_locate_label(d,_checked_grade(d,x))))

function Modules.dim_at(M::_CompactDiagram, v::Integer)
    i = Modules._diagram_vertex(M.P,v)
    return _label_dimension(M.model,_vertex_label(M,i))
end

function _endpoint_labels(M::_CompactDiagram, source, target)
    a = _vertex_label(M,source)
    return a, source == target ? a : _vertex_label(M,target)
end

function Modules.structure_map(M::_CompactDiagram; source::Integer, target::Integer)
    a = Modules._diagram_vertex(M.P,source)
    b = Modules._diagram_vertex(M.P,target)
    return _encoding_call(() -> _label_map(M.model,_endpoint_labels(M,a,b)...))
end

function Results.module_dims(M::_CompactDiagram)
    _check_expansion(nvertices(M.P),M.limit)
    M.cached === nothing || return M.cached.dims
    return [_label_dimension(M.model,_vertex_label(M,i)) for i in 1:nvertices(M.P)]
end
function Modules._restricted_diagram(M::_CompactDiagram, P, vertices)
    P === M.P && _check_expansion(nvertices(P),M.limit)
    d = M.model
    labels = [_vertex_label(M,i) for i in vertices]
    dims = Int[_label_dimension(d,i) for i in labels]
    K = coeff_type(d.field)
    maps = Dict{_Cell,Matrix{K}}()
    entries = Int128(0)
    for (i,j) in FiniteFringe.cover_edges(P)
        entries += widen(dims[i])*dims[j]
        M.limit === nothing || entries <= 20_000_000 ||
            _unsupported("dense cover maps exceed 20 million entries. Use individual queries or explicitly allow expansion with max_regions=nothing")
        maps[i,j] = Matrix(_label_map(d,labels[i],labels[j]))
    end
    return PModule{K}(P,dims,maps;field=d.field)
end

function materialize_module(M::_CompactDiagram)
    lock(M.lock) do
        M.cached === nothing || return M.cached
        M.cached = Modules._restricted_diagram(M,M.P,1:nvertices(M.P))
        return M.cached
    end
end


# Only the recovered grid changes numbering. Translate a vertex at the
# diagram boundary, including for individual rank queries before expansion.
function _vertex_label(M::_CompactDiagram,i)
    grid = EncodingCore._grid_classifier(M.classifier)
    grid === nothing && return _vertex_label(M.model,i)
    1 <= i <= nvertices(M.P) || _encoding_error("vertex $i out of bounds")
    return _cell_number(grid.sizes,Tuple(CartesianIndices(grid.sizes)[i]))
end

function _encoding_result(d;max_regions=10_000, compile=EncodingCore.compile_encoding)
    _require_validated(d)
    max_regions===nothing || (max_regions isa Int && max_regions>0) ||
        _encoding_error("max_regions must be a positive integer or nothing")
    model = _model(d)
    P,classifier = _target_and_map(model.partition, max_regions)
    pi=compile(P,classifier)
    M=_CompactDiagram(model,classifier,P,max_regions,nothing,ReentrantLock())
    opts=EncodingOptions(;backend=:data,field=d.field,max_regions)
    return EncodingResult(P,M,pi; presentation=d,opts)
end

# Attach a checked classifier to a diagram already in its chosen bases.
# The order must agree vertex by vertex before rebinding the classifier.
function _attach_classifier(M::PModule, parts, limit)
    P, pi = _target_and_map(_partition(; parts...), limit)
    FiniteFringe.poset_equal(P, M.Q) ||
        throw(ArgumentError("classifier and module have different targets"))
    if pi isa GridEncodingMap
        pi = GridEncodingMap(M.Q, pi.coords; orientation=pi.orientation, integer_axes=pi.integer_axes)
    else
        pi = _PartitionMap(pi.partition, limit, M.Q)
    end
    return EncodingResult(M.Q, M, EncodingCore.compile_encoding(M.Q, pi);
                          opts=EncodingOptions(; field=M.field))
end
