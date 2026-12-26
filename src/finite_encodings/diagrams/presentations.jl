# The two construction paths share the exact grades and sparse columns.
# Constructing an encoding in memory never requires a detour through text.
function _scc_presentation(S,cl)
    DataTypes.parameter_dim(S) == 2 || _encoding_error("a quotient presentation requires two parameters")
    cl in (:joins,:cuts,:collapse) || _encoding_error("expected classifier=:joins, :cuts or :collapse")
    k = length(S.ranks)==2 ? 1 : length(S.ranks)==3 && first(S.ranks)==0 ? 2 :
        _encoding_error("expected an SCC2020 presentation with ranks r g or r g 0")
    length(S.grades[k]) == S.ranks[k] || _encoding_error("generator grades are required")
    axes = _CutAxis[]
    for i in 1:2
        values = sort!(unique!(QQ[p[i] for j in (k,k+1) for p in S.grades[j]]))
        push!(axes, _CutAxis(values,falses(length(values)),zero(QQ),length(values)+1))
    end
    grade(p) = ntuple(i -> 1+searchsortedfirst(axes[i].values,p[i]),2)
    q = _QuotientPresentation(_Cell[grade(p) for p in S.grades[k]],
                      _Cell[grade(p) for p in S.grades[k+1]], dropzeros!(copy(S.boundaries[k])))
    return axes,q
end

function _contraction_boxes(steps,sizes)
    applicable(iterate,steps) || _encoding_error("expected a collection of contraction rectangles")
    boxes = _Contraction[]
    for record in steps
        record isa Tuple && length(record) == 3 ||
            _encoding_error("expected (direction, xspan, yspan) for each contraction")
        axis,x,y = record
        dir = axis === :x ? 1 : axis === :y ? 2 : _encoding_error("expected :x or :y")
        for (span,n) in zip((x,y),sizes)
            span isa AbstractUnitRange{<:Integer} && !(eltype(span) <: Bool) &&
                1 <= first(span) <= last(span) <= n ||
                _encoding_error("expected a nonempty range of cell indices in 1:$n")
        end
        push!(boxes,(dir,(first(x),last(x),first(y),last(y))))
    end
    return boxes
end

function _quotient_model(field, domain, parameters, source, axes, q, classifier;
                         contractions=nothing, max_cells=_DEFAULT_MAX_CELLS)
    _check_cell_budget(max_cells)
    classifier in (:cuts,:joins,:collapse) || _encoding_error("expected :cuts, :joins or :collapse")
    (classifier === :collapse) == (contractions !== nothing) ||
        _encoding_error("supply contractions exactly when classifier=:collapse")
    sizes = [axis.size for axis in axes]
    boxes = classifier === :collapse ? _contraction_boxes(contractions,sizes) : _Contraction[]
    target = classifier === :cuts ? :cells : :image
    parts = _build_classifier(domain, parameters, source, target, nothing, classifier;
                              axes, contractions=boxes)
    return _assemble_model(field, parts, q, max_cells)
end

# A quotient may be classified by cells, joins or contractions. This is
# the only point where the classifier needs the diagram to form its target.
function _assemble_model(field, parts, data, max_cells)
    index = nothing
    if data isa _QuotientPresentation
        parts.target in (:cells, :image) && length(parts.axes) == 2 ||
            _encoding_error("quotient requires a planar grid or its image")
        sizes = [a.size for a in parts.axes]
        for (x,y) in Iterators.flatten((data.births, data.relations))
            1 <= x <= sizes[1] && 1 <= y <= sizes[2] ||
                _encoding_error("birth outside the grid")
        end
        if parts.validated
            index = _quotient_index(data, parts.classifier, parts.contractions,
                                    sizes, field, max_cells)
        end
    elseif parts.target === :image
        _encoding_error("target image requires a quotient diagram")
    end
    return _presentation(field, data; parts..., index)
end

function _quotient_index(q,classifier,boxes,sizes,field,max_cells)
    classifier === :collapse && return _collapse_index(q,boxes,sizes,field,max_cells)
    classifier === :joins && return _join_index(q)
    return nothing
end

function _from_scc(S,classifier; kwargs...)
    axes, q = _scc_presentation(S,classifier)
    return _quotient_model(S.field,:real,["x","y"],fill(_GradeAxis(),2),axes,q,classifier;kwargs...)
end

function _window_quotient(pi::GridEncodingMap{2},F,q,limit)
    axes = [_CutAxis(c[2:end],falses(length(c)-1),zero(QQ),length(c)) for c in pi.coords]
    source = collect(EncodingCore._grade_axes(pi))
    model = _quotient_model(F,:product,["x1","x2"],source,axes,q,:cuts)
    return _CompactDiagram(model,pi,pi.P,limit,nothing,ReentrantLock())
end
