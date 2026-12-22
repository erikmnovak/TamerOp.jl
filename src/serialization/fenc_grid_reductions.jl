# For each axis list the last index of each interval with fixed tests.
# An upset starts at a generator coordinate. A downset ends there.
# Membership in a union is constant if membership in every part is.
struct _GridProjection
    sizes::Vector{Int}
    ends::Vector{Vector{Int}}
    widths::Vector{Int}
end

function _grid_blocks(d)
    sizes = d.order.sizes
    ends = [Int[n] for n in sizes]
    for r in d.data.spec.exprs, g in r.generators
        v = g-1
        for k in reverse(eachindex(sizes))
            v,i = divrem(v,sizes[k])
            stop = r.kind === :up ? i : i+1
            0 < stop < sizes[k] && push!(ends[k],stop)
        end
    end
    foreach(a -> sort!(unique!(a)),ends)
    widths = length.(ends)
    labels = _GridProjection(sizes,ends,widths)
    return (;labels,vertices=prod(widths))
end

function _fringe_blocks(d)
    d !== nothing && d.diagram === :fringe && d.order.n > 0 || return nothing
    count(>(1),d.order.sizes) >= 2 && return _grid_blocks(d)
    return _chain_blocks(d)
end

# File order advances the last coordinate first. For a table, a run
# continues to the end of the interval on the last uncollapsed axis,
# including every position on the axes after it.
function _grid_table_runs(d,g)
    (d.target === :cells || d.classifier === :regions) && return 0
    d.target === :source || return nothing
    k = findlast(>(1),g.widths)
    k === nothing && return 1
    return prod(@view g.sizes[1:k-1])*g.widths[k]
end

function _block_run(g::_GridProjection,i)
    v = i-1
    label,stride,stop = 0,1,0
    original_stride = 1
    for k in reverse(eachindex(g.sizes))
        v,x = divrem(v,g.sizes[k])
        j = searchsortedfirst(g.ends[k],x+1)
        if stop == 0 && g.widths[k] > 1
            stop = (i-1) - rem(i-1,original_stride) + (g.ends[k][j]-x)*original_stride
        end
        label += (j-1)*stride
        stride *= g.widths[k]
        original_stride *= g.sizes[k]
    end
    return label+1,stop == 0 ? original_stride : stop
end
Base.getindex(g::_GridProjection,i::Int) = first(_block_run(g,i))

# For a cell classifier keep the cuts themselves. There is no table
# between the original grid and the product of the reduced axes.
function _write_grid_cuts(io,d,g)
    println(io,"target cells\nclassifier cuts")
    for k in eachindex(d.axes)
        a,source = d.axes[k],d.source[k]
        indices = @view g.ends[k][1:end-1]
        flags = isempty(a.written_strict) ? falses(length(indices)) : a.written_strict[indices]
        # Integer strict cuts were shifted by one for lookup. Undo that
        # shift before writing the original comparison in its direction.
        values = [_fenc_cut(a,i) - Int(source.integer && flags[j]) for (j,i) in enumerate(indices)]
        _fenc_write_axis(io,d.parameters[k],values,flags;direction=source.direction)
    end
end

# A quotient on cells changes only at generator or relation births. On
# the common product of intervals every omitted arrow is an identity.
function _grid_checks(d,blocks,max_regions,max_cells)
    if d.diagram === :fringe
        grid = blocks === nothing ? _grid_blocks(d) : blocks
        return grid.labels.ends
    elseif d.diagram === :matrices
        _refinement_limit(d.order.n,max_regions,"max_regions")
        _refinement_limit(d.order.n,max_cells,"max_cells")
        return [collect(1:n) for n in d.order.sizes]
    end
    ends = [Int[n] for n in d.order.sizes]
    if d.diagram === :quotient
        for p in Iterators.flatten((d.data.births,d.data.relations)), k in eachindex(p)
            p[k] > 1 && push!(ends[k],p[k]-1)
        end
    end
    return ends
end

# Compare on the original target, including unused vertices. One corner
# per block and each edge to the next block suffice by functoriality.
function _verify_grid(d,e,u,v,mode,max_regions,max_cells)
    ends = map(_grid_checks(d,u,max_regions,max_cells),_grid_checks(e,v,max_regions,max_cells)) do a,b
        sort!(union(a,b))
    end
    sizes = d.order.sizes
    widths = Tuple(length.(ends))
    _refinement_limit(prod(widths),max_regions,"max_regions")
    _refinement_limit(prod(widths),max_cells,"max_cells")
    for p in CartesianIndices(widths)
        cell = ntuple(k -> ends[k][p[k]],length(widths))
        i = _fenc_number(sizes,cell)
        if _fenc_dim(d,i) != _fenc_dim(e,i)
            reason = "different dimensions at grid cell $cell"
            mode === :pullback && throw(_ComparisonObstruction(reason))
            _fenc_error(reason)
        end
        for k in eachindex(widths)
            p[k] == widths[k] && continue
            next = Base.setindex(cell,ends[k][p[k]+1],k)
            j = _fenc_number(sizes,next)
            L,R = _fenc_arrow(d,i,j),_fenc_arrow(e,i,j)
            _fenc_same_map(L,R) && continue
            if mode === :pullback && _fenc_rank(d.field,L) != _fenc_rank(e.field,R)
                throw(_ComparisonObstruction("different ranks from grid cell $cell to $next"))
            end
            _fenc_error("different matrices from grid cell $cell to $next")
        end
    end
    return true
end

function _grid_comparison(x,y,blocks,mode,max_regions,max_cells)
    u,v = blocks
    # All grid comparisons are witnessed for the identity and cell
    # classifiers. An arbitrary table may omit vertices or comparisons.
    if mode === :encoding || (mode === :pullback && x.target in (:source,:cells) &&
                               x.target === y.target && x.order.sizes == y.order.sizes &&
                               _same_classifier(x,y,max_cells))
        return _verify_grid(x,y,u,v,mode,max_regions,max_cells),x,y
    end
    # Rechecking an existing table can use the runs already present in
    # the other endpoint even when the budget for new runs is smaller.
    function reduce_to_blocks(d,partition,other)
        partition === nothing && return d
        runs = isempty(other.assignments) ? 0 : length(first(other.assignments).ends)
        limit = max_cells === nothing ? nothing : max(max_cells,runs)
        return _block_document(d,partition;max_cells=limit)
    end
    left = reduce_to_blocks(x,u,y)
    _same_records(left,y,max_cells) && return true,x,y
    if mode === :coarsening
        if _same_classifier(left,y,max_cells) && left.order.sizes == y.order.sizes
            return _verify_grid(left,y,nothing,nothing,mode,max_regions,max_cells),x,y
        end
        return false,x,y
    end
    right = reduce_to_blocks(y,v,x)
    return _same_records(x,right,max_cells) || _same_records(left,right,max_cells),left,right
end
