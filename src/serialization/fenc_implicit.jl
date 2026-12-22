# Invert an assignment on sorted disjoint intervals. A run i..j can be
# intersected with the requested labels without visiting its j-i+1 entries.
function _assignment_preimage(stage, intervals)
    out = UnitRange{Int}[]
    function append_range(lo,hi)
        if !isempty(out) && last(out[end]) == lo-1
            out[end] = first(out[end]):hi
        else
            push!(out,lo:hi)
        end
    end
    start = 1
    for k in eachindex(stage.ends)
        stop = stage.ends[k]
        a = stage.first[k]
        b = stage.ranges[k] ? (stop-start)+a : a
        i = searchsortedfirst(intervals,a:a;by=last)
        while i <= length(intervals) && first(intervals[i]) <= b
            if stage.ranges[k]
                lo,hi = max(first(intervals[i]),a),min(last(intervals[i]),b)
                append_range(start+(lo-a),start+(hi-a))
            else
                append_range(start,stop)
            end
            i += 1
        end
        start = stop+1
    end
    return out
end

_single_representative(pi::CompiledEncoding,v) = _single_representative(pi.pi,v)
_single_representative(pi::GridEncodingMap,v) = EncodingCore.representatives(pi)[v]
_single_representative(pi::Encoding.EncodingMap,v) = findfirst(==(v),pi.pi_of_q)
_finite_representative(Q,v) = Q.labels === nothing ? v : only(k for (k,i) in Q.labels if i == v)
function _single_representative(pi::Encoding.PostcomposedEncodingMap,v)
    for i in eachindex(pi.pi_of_q)
        pi.pi_of_q[i] == v || continue
        x = _single_representative(pi.pi0,i)
        x === nothing || return x
    end
    return nothing
end
function _single_representative(pi::_FencMap,v)
    d = pi.doc
    d.classifier === :regions && return nothing
    intervals = [v:v]
    for stage in Iterators.reverse(d.assignments)
        intervals = _assignment_preimage(stage,intervals)
        isempty(intervals) && return nothing
    end
    i = first(first(intervals))
    d.domain === :finite && return _finite_representative(d.source,i)
    return _fenc_sample_cell(d,i)
end
function _single_representative(pi,v)
    _fenc_limit("indexed representatives are unavailable for $(typeof(pi))")
end

"""
    encoding_representative(enc, vertex)

Return one source grade classified at the given numerical vertex of a grid,
finite table or Fenc encoding. Return `nothing` for an empty fiber or a
polynomial classifier without sampled grades. Compact assignments are
searched as intervals. This query does not construct the other spaces or
require representatives for any other label.
"""
function encoding_representative(enc::EncodingResult,vertex::Integer)
    v = Modules._diagram_vertex(enc.P,vertex)
    enc.pi === nothing && _fenc_error("missing source classifier")
    return _single_representative(enc.pi,v)
end

# A constant diagram on a nonempty grid is the pullback of a single
# vector space. Drop every cut, retaining the original grading domain.
function _constant_grid(enc)
    d = _original_fenc(enc)
    return d !== nothing && d.diagram === :constant && d.target === :cells
end
function _coarsen_constant_grid(enc)
    d = _original_fenc(enc)
    buf = IOBuffer()
    println(buf,d.domain === :real ? "fenc" : "fenc $(d.domain)")
    println(buf,_fenc_field(d.field))
    if d.domain === :product
        for (name,axis) in zip(d.parameters,d.source)
            _fenc_write_parameter(buf,name,axis)
        end
    else
        println(buf,"parameters ",join(d.parameters,' '))
    end
    println(buf,"target cells\nclassifier cuts")
    for name in d.parameters
        println(buf,"axis ",name)
    end
    println(buf,"diagram constant ",d.data)
    return _fenc_result(read_fenc(seekstart(buf));max_regions=enc.M.limit)
end

"""
    encoding_requirements(enc)

Inspect the size and available computation paths before expanding an encoding.
`source_cells` counts cells before assignment, when known. `max_regions`
is the active Fenc diagram limit. `within_limit` only checks this count,
not the storage needed by the spaces and maps. The coarsening path is
`:constant_grid`, `:fringe` or `:module`. For a product of chains,
`local_betti` indicates that the local formula applies, subject to the
size of each predecessor cube.
"""
function encoding_requirements(enc::EncodingResult)
    n = nvertices(enc.P)
    limit = enc.M isa _FencModule ? enc.M.limit : nothing
    pi = _refinement_base(enc.pi)
    cells = if pi isa _FencMap
        d = pi.doc
        d.domain === :finite ? d.source.n :
            isempty(d.axes) ? nothing : prod(big(a.size) for a in d.axes)
    elseif pi isa GridEncodingMap
        prod(big,pi.sizes)
    elseif pi isa Encoding.EncodingMap
        nvertices(pi.Q)
    end
    coarsening = _constant_grid(enc) ? :constant_grid :
        enc.H !== nothing && !(enc.M isa _FencModule) ? :fringe : :module
    return (;source_cells=cells, target_vertices=n,max_regions=limit,
        within_limit=limit === nothing || n <= limit,materialized=_module_materialized(enc.M),
        coarsening,local_betti=enc.P isa Union{ProductOfChainsPoset,GridPoset},
        original_fenc=_original_fenc(enc) !== nothing)
end
