# Source grades and numbered vertices have distinct order and validity checks.
function _encoding_grade(enc, x)
    enc.pi === nothing && throw(ArgumentError("no source classifier is available. Use target vertex numbers"))
    return _source_grade(enc.presentation, enc.pi, x)
end

function _source_grade(presentation, pi, x)
    return EncodingCore._rank_grade(pi, x)
end

"""
    dim_at(enc::EncodingResult, x)
    dim_at(enc::EncodingResult; vertex)

Return the dimension at source grade `x` or at the numbered target `vertex`.
An integer supplied as a grade belongs to the source, even when the target
also uses integers. A grade outside the source has no assigned space.
"""
function Modules.dim_at(enc::EncodingResult, x)
    original = _original_model(enc)
    original === nothing || return _grade_dimension(original, x)
    v = locate(enc.pi, _encoding_grade(enc, x))
    v == 0 && throw(ArgumentError("dim_at: grade lies outside the encoding"))
    return dim_at(enc.M, v)
end
Modules.dim_at(enc::EncodingResult; vertex) = dim_at(enc.M, Modules._diagram_vertex(enc.P, vertex))

"""
    structure_map(enc::EncodingResult, x, y)
    structure_map(enc::EncodingResult; source, target)

Return the matrix from grade `x` to grade `y`, or between numbered target
vertices. The positional form requires ordered grades in the source. The
keyword form checks the target order. Columns refer to the space at the
first endpoint and rows to the space at the second.

Each vertex uses the same basis across queries. Treat the matrix as read-only.
Use `rank_map` when only the rank is needed.
"""
function Modules.structure_map(enc::EncodingResult, x, y)
    original = _original_model(enc)
    original === nothing || return Modules.structure_map(original, x, y)
    labels = _ordered_labels(enc.pi, _encoding_grade(enc, x), _encoding_grade(enc, y))
    labels === nothing && throw(ArgumentError("structure_map: a grade lies outside the encoding"))
    return Modules.structure_map(enc.M; source=first(labels), target=last(labels))
end
function Modules.structure_map(enc::EncodingResult; source, target)
    a = Modules._diagram_vertex(enc.P, source)
    b = Modules._diagram_vertex(enc.P, target)
    return Modules.structure_map(enc.M; source=a, target=b)
end

function _grade_rank(target_rank, enc::EncodingResult, x, y, opts)
    # Query implicit diagrams directly to avoid numbering both labels. A native
    # grid can also return zero for a grade outside its window.
    original = _original_model(enc)
    if original !== nothing
        if opts.strict === false && original.domain === :product
            # Validate both grades before either can short-circuit the query.
            EncodingCore._rank_grade(enc.pi, x)
            EncodingCore._rank_grade(enc.pi, y)
            (EncodingCore._outside_window(enc.pi,x) || EncodingCore._outside_window(enc.pi,y)) && return 0
        end
        if opts.strict !== false || _grid_classifier(enc.pi) === nothing
            return _encoding_call(() -> _source_rank(original,x,y))
        end
    end
    labels = _rank_labels(enc.pi, _encoding_grade(enc, x), _encoding_grade(enc, y), opts.strict !== false)
    labels === nothing && return 0
    return target_rank(enc.M,first(labels),last(labels))
end
"""Rank at two source grades or between two Fenc target labels."""
function _presentation_rank(d::_Presentation,x,y)
    return _encoding_call(() -> _source_rank(d,x,y))
end
function _presentation_rank(d::_Presentation;source,target)
    return _encoding_call(() -> _target_rank(
        _require_validated(d), _checked_label(d,source), _checked_label(d,target)))
end
