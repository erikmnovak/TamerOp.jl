# A closed initial threshold with no final bound gives the same cells as
# GridEncodingMap. Keep other domains and very long range records implicit.
_cut_value(a, j) = iszero(a.step) ? a.values[j] : first(a.values) + (j-1)*a.step

function _window_grid(d,max_regions)
    d.domain === :product && d.target === :cells || return nothing
    for (axis,cuts) in zip(d.source,d.axes)
        lo, hi, closed, _ = _oriented_bounds(axis)
        lo !== nothing && closed && hi === nothing && !any(cuts.strict) || return nothing
        !iszero(cuts.step) && cuts.size > _DEFAULT_MAX_CELLS && return nothing
    end
    coords = ntuple(length(d.axes)) do i
        lo = first(_oriented_bounds(d.source[i]))
        a = d.axes[i]
        T = lo isa QQ && eltype(a.values) === QQ && a.step isa QQ ? QQ : AlgebraicReal
        T[j == 1 ? lo : _cut_value(a,j-1) for j in 1:a.size]
    end
    P = _limited_product(ProductOfChainsPoset(map(length,coords)),max_regions)
    return GridEncodingMap(P,coords; orientation=Tuple(a.direction for a in d.source),
                           integer_axes=Tuple(a.integer for a in d.source))
end
EncodingCore._grade_axes(pi::_PartitionMap) = pi.partition.domain === :finite ? nothing : Tuple(pi.partition.source)
EncodingCore._classifier_size(pi::_PartitionMap) = _target_size(pi.partition)
function EncodingCore._sample_type(pi::_PartitionMap)
    d = pi.partition
    d.domain === :finite && return nothing
    any(a -> eltype(a.values) !== QQ || a.step isa AlgebraicReal,d.axes) &&
        return AlgebraicReal
    any(a -> a.lower isa AlgebraicReal || a.upper isa AlgebraicReal,d.source) &&
        return AlgebraicReal
    return QQ
end
function EncodingCore._rank_grade(pi::_PartitionMap,x)
    d = pi.partition
    d.domain === :product || return x
    return EncodingCore._check_grade_coordinates(x, (a.integer for a in d.source))
end
function EncodingCore._outside_window(pi::_PartitionMap,x)
    d = pi.partition
    d.domain === :product && x isa Union{AbstractVector,Tuple} &&
        length(x) == length(d.source) && all(t -> t isa Real && isfinite(t),x) &&
        any(i -> !_in_axis(d.source[i],_grade_value(x[i])),eachindex(d.source))
end
EncodingCore._supports_axes(pi::_PartitionMap) = !isempty(pi.partition.axes)
EncodingCore._supports_representatives(pi::_PartitionMap) = pi.partition.classifier !== :regions
function EncodingCore._source_precedes(pi::_PartitionMap,x,y)
    d = pi.partition
    return _grade_precedes(d,_checked_grade(d,x),_checked_grade(d,y))
end

function ZnEncoding.critical_coordinates(pi::_PartitionMap)
    isempty(pi.partition.axes) && return nothing
    return map(Tuple(pi.partition.axes)) do a
        values = if iszero(a.step)
            a.values
        else
            _check_expansion(a.size-1,pi.limit)
            [_cut_value(a,j) for j in 1:a.size-1]
        end
        pi.partition.domain === :lattice ? BigInt.(values) : values
    end
end

function EncodingCore.axes_from_encoding(pi::_PartitionMap)
    cuts = ZnEncoding.critical_coordinates(pi)
    return pi.partition.domain === :lattice ? map(ZnEncoding._slab_axis,cuts) : cuts
end

function EncodingCore._sampling_axes(pi::_PartitionMap)
    d = pi.partition
    isempty(d.axes) && return nothing
    d.domain === :lattice && return EncodingCore.axes_from_encoding(pi)
    # One point per cell, in oriented coordinates. A strict cut and an
    # inclusive cut at the same value delimit a singleton. Sampling both at
    # the threshold would visit that singleton twice and miss its successor.
    return ntuple(length(d.axes)) do i
        a,cuts = d.source[i],d.axes[i]
        iszero(cuts.step) || _check_expansion(cuts.size-1,pi.limit)
        [_orient(a.direction,_sample_axis(a,cuts,j)) for j in 1:cuts.size]
    end
end

# Work in increasing order. A closed left endpoint also handles singleton
# cells between an inclusive and a strict comparison at the same threshold.
function _sample_axis(axis, cuts, j)
    lo,hi,closed,_ = _oriented_bounds(axis)
    if j > 1
        lo = _cut_value(cuts,j-1)
        closed = isempty(cuts.strict) || !cuts.strict[j-1]
    end
    j < cuts.size && (hi = _cut_value(cuts,j))
    t = if lo === nothing
        hi === nothing ? zero(QQ) : hi - 1
    elseif closed
        lo
    else
        hi === nothing ? lo + 1 : (lo + hi)/2
    end
    return _orient(axis.direction,axis.integer ? BigInt(t) : t)
end

function EncodingCore._sampling_bounds(pi::_PartitionMap)
    d = pi.partition
    isempty(d.axes) && return nothing
    return ntuple(length(d.axes)) do i
        axis, cuts = d.source[i], d.axes[i]
        # Use the actual extremum whenever the domain has one. A
        # representative only supplies a finite endpoint on an open side.
        lo,hi,lc,rc = _oriented_bounds(axis)
        first_grade = lc ? _orient(axis.direction,lo) : _sample_axis(axis,cuts,1)
        last_grade = rc ? _orient(axis.direction,hi) : _sample_axis(axis,cuts,cuts.size)
        minmax(first_grade,last_grade)
    end
end

# Take the first preimage of each label. A repeated label contributes just
# one candidate, even if its run represents billions of source cells.
function _label_preimages(d,limit,labels,n)
    positions = zeros(Int,n)
    a = first(d.assignments)
    start = 1
    for k in eachindex(a.ends)
        stop = a.ranges[k] ? a.ends[k] : start
        _check_expansion(stop-start+1,limit)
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

function _finite_grades(source, cells)
    source.labels === nothing && return collect(cells)
    names = Dict(v=>k for (k,v) in source.labels)
    return [names[i] for i in cells]
end

EncodingCore.representatives(pi::_PartitionMap) =
    EncodingCore._assigned_representatives(pi,1:_target_size(pi.partition),_target_size(pi.partition))

function EncodingCore._assigned_representatives(pi::_PartitionMap, labels, n)
    d = pi.partition
    d.classifier === :regions && return nothing
    _check_expansion(n,pi.limit)
    n <= _target_size(d) || return nothing
    cells = if !isempty(d.assignments)
        _label_preimages(d,pi.limit,labels,n)
    elseif labels isa UnitRange
        labels
    else
        EncodingCore._select_representatives(1:_target_size(d),labels,n)
    end
    cells === nothing && return nothing
    d.domain === :finite && return _finite_grades(d.source,cells)
    return map(i -> _sample_cell(d,i),cells)
end
function _sample_cell(d,i)
    cell = if d.target === :image
        _vertex_label(d,i)
    else
        indices = CartesianIndices(reverse(Tuple(a.size for a in d.axes)))
        reverse(Tuple(indices[i]))
    end
    return ntuple(k -> _sample_axis(d.source[k],d.axes[k],cell[k]),length(cell))
end

# Planar box and lattice views need the cuts, not a description of the
# generators that produced them. A small image can still have a huge grid.
# A few probes do not require drawing or enumerating all source cells.
function _cut_plane(pi::_PartitionMap; draw=true)
    d = pi.partition
    d.domain in (:real,:lattice) && length(d.axes) == 2 || return nothing
    !draw || pi.limit === nothing || prod(big(a.size) for a in d.axes) <= pi.limit || return nothing
    return d.domain
end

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
function _single_representative(pi::_PartitionMap,v)
    d = pi.partition
    intervals = [v:v]
    for stage in Iterators.reverse(d.assignments)
        intervals = _assignment_preimage(stage,intervals)
        isempty(intervals) && return nothing
    end
    i = first(first(intervals))
    d.domain === :finite && return _finite_representative(d.source,i)
    return _sample_cell(d,i)
end
function _single_representative(pi,v)
    _unsupported("indexed representatives are unavailable for $(typeof(pi))")
end

"""
    encoding_representative(enc, vertex; max_cells=250_000)

Return one original grade with this numerical label or `nothing` for an
empty fiber. Compact assignments are searched as intervals. Polynomial
cases use an exact real model. No other spaces or labels are required.
"""
function encoding_representative(enc::EncodingResult,vertex::Integer;kw...)
    return encoding_representative(encoding_fiber(enc,vertex;kw...))
end
