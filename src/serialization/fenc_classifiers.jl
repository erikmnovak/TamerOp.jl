# A closed initial threshold with no final bound gives the same cells as
# GridEncodingMap. Keep other domains and very long range records implicit.
_fenc_cut(a, j) = iszero(a.step) ? a.values[j] : first(a.values) + (j-1)*a.step

function _fenc_window_grid(d,max_regions)
    d.domain === :product && d.target === :cells || return nothing
    for (axis,cuts) in zip(d.source,d.axes)
        lo, hi, closed, _ = _oriented_bounds(axis)
        lo !== nothing && closed && hi === nothing && !any(cuts.strict) || return nothing
        !iszero(cuts.step) && cuts.size > _FENC_MAX_CELLS && return nothing
    end
    coords = ntuple(length(d.axes)) do i
        lo = first(_oriented_bounds(d.source[i]))
        a = d.axes[i]
        T = lo isa QQ && eltype(a.values) === QQ && a.step isa QQ ? QQ : AlgebraicReal
        T[j == 1 ? lo : _fenc_cut(a,j-1) for j in 1:a.size]
    end
    P = _fenc_product(ProductOfChainsPoset(map(length,coords)),max_regions)
    return GridEncodingMap(P,coords; orientation=Tuple(a.direction for a in d.source),
                           integer_axes=Tuple(a.integer for a in d.source))
end

# Only the recovered grid changes numbering. Translate a vertex at the
# diagram boundary, including for individual rank queries before expansion.
function _fenc_vertex(M::_FencModule,i)
    grid = EncodingCore._grid_classifier(M.classifier)
    grid === nothing && return _fenc_vertex(M.doc,i)
    1 <= i <= nvertices(M.P) || _fenc_error("vertex $i out of bounds")
    return _fenc_number(grid.sizes,Tuple(CartesianIndices(grid.sizes)[i]))
end

EncodingCore._grade_axes(pi::_FencMap) = pi.doc.domain === :finite ? nothing : Tuple(pi.doc.source)
EncodingCore._classifier_size(pi::_FencMap) = _fenc_size(pi.doc)
function EncodingCore._sample_type(pi::_FencMap)
    d = pi.doc
    d.domain === :finite && return nothing
    any(a -> eltype(a.values) !== QQ || a.step isa AlgebraicReal,d.axes) &&
        return AlgebraicReal
    any(a -> a.lower isa AlgebraicReal || a.upper isa AlgebraicReal,d.source) &&
        return AlgebraicReal
    return QQ
end
function EncodingCore._rank_grade(pi::_FencMap,x)
    d = pi.doc
    d.domain === :product || return x
    return EncodingCore._check_grade_coordinates(x, (a.integer for a in d.source))
end
function EncodingCore._outside_window(pi::_FencMap,x)
    d = pi.doc
    d.domain === :product && x isa Union{AbstractVector,Tuple} &&
        length(x) == length(d.source) && all(t -> t isa Real && isfinite(t),x) &&
        any(i -> !_in_axis(d.source[i],_grade_value(x[i])),eachindex(d.source))
end
EncodingCore._supports_axes(pi::_FencMap) = !isempty(pi.doc.axes)
EncodingCore._supports_representatives(pi::_FencMap) = pi.doc.classifier !== :regions
function EncodingCore._source_precedes(pi::_FencMap,x,y)
    d = pi.doc
    return _fenc_precedes(d,_fenc_point(d,x),_fenc_point(d,y))
end

function ZnEncoding.critical_coordinates(pi::_FencMap)
    isempty(pi.doc.axes) && return nothing
    return map(Tuple(pi.doc.axes)) do a
        values = if iszero(a.step)
            a.values
        else
            _fenc_guard(a.size-1,pi.limit)
            [_fenc_cut(a,j) for j in 1:a.size-1]
        end
        pi.doc.domain === :lattice ? BigInt.(values) : values
    end
end

function EncodingCore.axes_from_encoding(pi::_FencMap)
    cuts = ZnEncoding.critical_coordinates(pi)
    return pi.doc.domain === :lattice ? map(ZnEncoding._slab_axis,cuts) : cuts
end

function EncodingCore._sampling_axes(pi::_FencMap)
    d = pi.doc
    isempty(d.axes) && return nothing
    d.domain === :lattice && return EncodingCore.axes_from_encoding(pi)
    # One point per cell, in oriented coordinates. A strict cut and an
    # inclusive cut at the same value delimit a singleton. Sampling both at
    # the threshold would visit that singleton twice and miss its successor.
    return ntuple(length(d.axes)) do i
        a,cuts = d.source[i],d.axes[i]
        iszero(cuts.step) || _fenc_guard(cuts.size-1,pi.limit)
        [_orient(a.direction,_fenc_sample(a,cuts,j)) for j in 1:cuts.size]
    end
end

# Work in increasing order. A closed left endpoint also handles singleton
# cells between an inclusive and a strict comparison at the same threshold.
function _fenc_sample(axis, cuts, j)
    lo,hi,closed,_ = _oriented_bounds(axis)
    if j > 1
        lo = _fenc_cut(cuts,j-1)
        closed = isempty(cuts.strict) || !cuts.strict[j-1]
    end
    j < cuts.size && (hi = _fenc_cut(cuts,j))
    t = if lo === nothing
        hi === nothing ? zero(QQ) : hi - 1
    elseif closed
        lo
    else
        hi === nothing ? lo + 1 : (lo + hi)/2
    end
    return _orient(axis.direction,axis.integer ? BigInt(t) : t)
end

function EncodingCore._sampling_bounds(pi::_FencMap)
    d = pi.doc
    isempty(d.axes) && return nothing
    return ntuple(length(d.axes)) do i
        axis, cuts = d.source[i], d.axes[i]
        # Use the actual extremum whenever the domain has one. A
        # representative only supplies a finite endpoint on an open side.
        lo,hi,lc,rc = _oriented_bounds(axis)
        first_grade = lc ? _orient(axis.direction,lo) : _fenc_sample(axis,cuts,1)
        last_grade = rc ? _orient(axis.direction,hi) : _fenc_sample(axis,cuts,cuts.size)
        minmax(first_grade,last_grade)
    end
end

# Take the first preimage of each label. A repeated label contributes just
# one candidate, even if its run represents billions of source cells.
function _fenc_preimages(d,limit,labels,n)
    positions = zeros(Int,n)
    a = first(d.assignments)
    start = 1
    for k in eachindex(a.ends)
        stop = a.ranges[k] ? a.ends[k] : start
        _fenc_guard(stop-start+1,limit)
        for i in start:stop
            v = a.first[k] + (i-start)
            for stage in Iterators.drop(d.assignments,1)
                v = stage[v]
            end
            v = labels[v]
            iszero(positions[v]) && (positions[v] = i)
        end
        start = a.ends[k]+1
    end
    return any(iszero,positions) ? nothing : positions
end

function _fenc_finite_grades(source, cells)
    source.labels === nothing && return collect(cells)
    names = Dict(v=>k for (k,v) in source.labels)
    return [names[i] for i in cells]
end

EncodingCore.representatives(pi::_FencMap) =
    EncodingCore._assigned_representatives(pi,1:_fenc_size(pi.doc),_fenc_size(pi.doc))

function EncodingCore._assigned_representatives(pi::_FencMap, labels, n)
    d = pi.doc
    d.classifier === :regions && return nothing
    _fenc_guard(n,pi.limit)
    n <= _fenc_size(d) || return nothing
    cells = if !isempty(d.assignments)
        _fenc_preimages(d,pi.limit,labels,n)
    elseif labels isa UnitRange
        labels
    else
        EncodingCore._select_representatives(1:_fenc_size(d),labels,n)
    end
    cells === nothing && return nothing
    d.domain === :finite && return _fenc_finite_grades(d.source,cells)
    return map(i -> _fenc_sample_cell(d,i),cells)
end
function _fenc_sample_cell(d,i)
    cell = if d.target === :image
        _fenc_vertex(d,i)
    else
        indices = CartesianIndices(reverse(Tuple(a.size for a in d.axes)))
        reverse(Tuple(indices[i]))
    end
    return ntuple(k -> _fenc_sample(d.source[k],d.axes[k],cell[k]),length(cell))
end

# Planar box and lattice views need the cuts, not a description of the
# generators that produced them. A small image can still have a huge grid.
# A few probes do not require drawing or enumerating all source cells.
function _fenc_cut_plane(pi::_FencMap; draw=true)
    d = pi.doc
    d.domain in (:real,:lattice) && length(d.axes) == 2 || return nothing
    !draw || pi.limit === nothing || prod(big(a.size) for a in d.axes) <= pi.limit || return nothing
    return d.domain
end
