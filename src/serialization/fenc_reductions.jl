# Certificates that do not require a list of the target vertices.
# A constant diagram has one dimension and identity maps on every cover.
# The dimension alone does not certify the maps.
function _identity_arrow(A)
    n,m = size(A)
    n == m || return false
    n == 0 && return true
    if A isa _FringeMatrix
        A.form === :constant && return n == 1 && isone(only(A.values))
        return all(isone,A.values)
    end
    return _fringe_nnz(A) == n && all(i -> isone(A[i,i]),1:n)
end

# An upset is full iff it contains every minimal element, and dually for
# a downset. In an explicit order the edge dictionary omits the extrema.
function _fixed_region(P,r)
    r.kind in (:all,:empty) && return true
    up = r.kind === :up
    if !isempty(P.sizes)
        return (up ? 1 : P.n) in r.generators
    end
    edges = up ? P.pred : P.succ
    # Substituting an index in a family can repeat a literal generator.
    return count(v -> !haskey(edges,v),unique(r.generators)) == P.n-length(edges)
end

function _constant_dimension(d)
    d === nothing && return nothing
    _fenc_ready(d)
    d.diagram === :constant && return d.data
    if d.diagram === :matrices
        dims = d.data.dims.first
        isempty(dims) && return nothing
        all(==(first(dims)),dims) && all(_identity_arrow,values(d.data.maps)) || return nothing
        return first(dims)
    elseif d.diagram === :fringe && d.order.n > 0
        # The same active submatrix gives the same ordered image basis
        # everywhere. Compute its rank once, even for a repeated identity.
        all(r -> _fixed_region(d.order,r),d.data.spec.exprs) || return nothing
        return _fenc_fringe_rank(d.data,1,1)
    end
    return nothing
end

# A compact chain needs no permutation. For an explicitly listed order
# first require at least one written edge at each nonfinal vertex. This
# prevents a huge sparse antichain from triggering a vertex traversal.
function _chain_order(P)
    P.n == 0 && return nothing
    if !isempty(P.sizes)
        return count(>(1),P.sizes) <= 1 ? Base.OneTo(P.n) : nothing
    end
    length(P.succ) == length(P.pred) == P.n-1 || return nothing
    empty_edges = Int[]
    adj = [get(P.succ,i,empty_edges) for i in 1:P.n]
    order = _fenc_topo(P.n,adj)
    all(i -> order[i+1] in adj[order[i]],1:P.n-1) || return nothing
    return order
end

# Every upset starts at its least generator and every downset ends at its
# greatest generator. Store interval endpoints in chain order and the
# classifier assignment in the original file order.
function _chain_blocks(d)
    d !== nothing && d.diagram === :fringe || return nothing
    P = d.order
    order = _chain_order(P)
    order === nothing && return nothing
    position = order isa Base.OneTo ? order : invperm(order)
    ends = Int[P.n]
    for r in d.data.spec.exprs
        if r.kind === :up
            i = minimum(g -> position[g],r.generators)
            i > 1 && push!(ends,i-1)
        elseif r.kind === :down
            push!(ends,maximum(g -> position[g],r.generators))
        end
    end
    sort!(unique!(ends))
    labels = if order isa Base.OneTo
        _Assignment(ends,collect(eachindex(ends)),falses(length(ends)))
    else
        _Assignment(collect(1:P.n),[searchsortedfirst(ends,i) for i in position],falses(P.n))
    end
    return (;order,position,ends,labels,vertices=length(ends))
end

function _block_run(a::_Assignment,i)
    j = searchsortedfirst(a.ends,i)
    return a.first[j],a.ends[j]
end

# The outer assignment is constant on its runs. Intersect each increasing
# range of the inner assignment with those runs without expanding the range.
function _block_composition(inner,outer;max_runs=nothing)
    out = _Assignment(Int[],Int[],BitVector())
    function emit(stop,label)
        if !isempty(out.ends) && last(out.first) == label
            out.ends[end] = stop
        else
            max_runs === nothing || length(out.ends) < max_runs ||
                _fenc_limit("the projected label table exceeds max_cells=$max_runs")
            push!(out.ends,stop)
            push!(out.first,label)
            push!(out.ranges,false)
        end
    end
    offset = 0
    for k in eachindex(inner.ends)
        a,stop = inner.first[k],inner.ends[k]
        if inner.ranges[k]
            b = a + (stop-offset-1)
            i = a
            while true
                label,run_end = _block_run(outer,i)
                hi = min(b,run_end)
                emit(offset+(hi-a+1),label)
                hi == b && break
                i = hi+1
            end
        else
            emit(stop,outer[a])
        end
        offset = stop
    end
    return out
end

function _write_reduction_source(io,d)
    println(io,d.domain === :real ? "fenc" : "fenc $(d.domain)")
    println(io,_fenc_field(d.field))
    if d.domain === :finite
        _fenc_write_finite_source(io,d.source)
    elseif d.domain === :product
        for (name,axis) in zip(d.parameters,d.source)
            _fenc_write_parameter(io,name,axis)
        end
    else
        println(io,"parameters ",join(d.parameters,' '))
    end
end

function _block_generators(labels,r)
    isempty(r.generators) && return r.generators
    if labels isa _GridProjection
        return unique!([labels[i] for i in r.generators])
    end
    extremum = r.kind === :up ? minimum : maximum
    return Int[extremum(i -> labels[i],r.generators)]
end

# Keep the original rows, columns and coefficients in their original order.
# Send each generator to the block containing it.
function _write_block_fringe(io,data,blocks)
    doc,spec = data.doc,data.spec
    println(io,"diagram fringe")
    for (name,r) in zip(spec.names,spec.exprs)
        ids = _block_generators(blocks.labels,r)
        formula = r.kind === :all ? "true" : r.kind === :empty ? "false" :
                  string(r.kind,"(",join(ids,','),")")
        println(io,"region ",name," = ",formula)
    end
    # Family indices refer to the old target. Resolve them before writing
    # a different target. Ordinary repetitions keep their compact notation.
    cols = isempty(doc.families) ? doc.columns : spec.names[spec.cols]
    rows = isempty(doc.families) ? doc.rows : spec.names[spec.rows]
    _fringe_write_list(io,"columns",cols,blocks.vertices)
    _fringe_write_list(io,"rows",rows,blocks.vertices)
    _fringe_write_matrix(io,doc.matrix,_fringe_storage(doc.matrix,:auto))
end

function _block_document(d,blocks;max_cells=_FENC_MAX_CELLS)
    io = IOBuffer()
    _write_reduction_source(io,d)
    grid = blocks.labels isa _GridProjection
    if grid && d.target === :cells
        _write_grid_cuts(io,d,blocks.labels)
    else
        order = grid ? "grid "*join(blocks.labels.widths,' ') : "chain"
        println(io,"target\nvertices ",blocks.vertices,"\nrelations ",order)
        if d.classifier === :regions
            _fenc_write_cases(io,((c.label,c.formula) for c in d.cases),(blocks.labels,))
        else
            if d.domain === :finite
                println(io,"classifier table")
            else
                println(io,"classifier cuts")
                _fenc_write_cuts(io,d)
            end
            labels = blocks.labels
            if grid && isempty(d.assignments)
                identity = _Assignment([d.order.n],[1],trues(1))
                labels = _block_composition(identity,labels;max_runs=max_cells)
            end
            for assignment in Iterators.reverse(d.assignments)
                limit = grid && max_cells !== nothing ? max(max_cells,length(assignment.ends)) : nothing
                labels = _block_composition(assignment,labels;max_runs=limit)
            end
            _fenc_list(io,"labels",labels)
        end
    end
    _write_block_fringe(io,d.data,blocks)
    return read_fenc(seekstart(io))
end

function _constant_document(d,n)
    io = IOBuffer()
    _write_reduction_source(io,d)
    if d.domain === :finite
        println(io,"target\nvertices 1\nrelations 0\nclassifier table")
        println(io,d.source.n == 0 ? "labels ()" : "labels 1*$(d.source.n)")
    else
        println(io,"target cells\nclassifier cuts")
        for name in d.parameters
            println(io,"axis ",name)
        end
    end
    println(io,"diagram constant ",n)
    return read_fenc(seekstart(io))
end

function _coarsening_plan(enc,method=:auto)
    d = _original_fenc(enc)
    dimension = _constant_dimension(d)
    blocks = method === :auto && dimension === nothing ? _fringe_blocks(d) : nothing
    route = if dimension !== nothing
        d.target === :cells ? :constant_grid : :constant
    elseif blocks !== nothing
        blocks.labels isa _GridProjection ? :grid : :chain
    elseif method === :auto && _quotient_grid(d)
        :joins
    else
        enc.H !== nothing && !(enc.M isa _FencModule) ? :fringe : :module
    end
    table_runs = route === :grid ? _grid_table_runs(d,blocks.labels) : nothing
    return (;route,dimension,blocks,table_runs)
end

function _reduce_diagram(enc,plan;max_cells=_FENC_MAX_CELLS)
    d = _original_fenc(enc)
    if max_cells !== nothing && plan.table_runs !== nothing && plan.table_runs > max_cells
        _fenc_limit("the projected label table has $(plan.table_runs) runs, exceeding max_cells=$max_cells")
    end
    doc = plan.blocks === nothing ? _constant_document(d,plan.dimension) :
                                    _block_document(d,plan.blocks;max_cells)
    coarse = _fenc_result(doc;max_regions=enc.M.limit)
    return _with_link(coarse,_EncodingStep(enc,:coarsening,(;)))
end

# On a common chain, check the dimensions of each interval and the maps
# across adjacent intervals. Every other map is an identity or a composite.
function _chain_diagrams_equal(d,e,u,v,limit)
    _same_classifier(d,e,limit) || return false
    d.diagram === e.diagram && _same_fenc_diagram(d,e,limit) && return true
    chain = something(u,v)
    n = d.order.n
    ends = Int[n]
    for (doc,blocks) in ((d,u),(e,v))
        if blocks !== nothing
            append!(ends,blocks.ends)
        elseif doc.diagram === :matrices
            # Every change of dimension is a nonidentity cover, including
            # the zero maps inserted by validation at a zero space.
            for ((i,_),M) in doc.data.maps
                _identity_arrow(M) || push!(ends,chain.position[i])
            end
        elseif doc.diagram !== :constant
            return false
        end
    end
    for k in unique!(ends)
        i = chain.order[k]
        _fenc_dim(d,i) == _fenc_dim(e,i) || return false
        k == n && continue
        j = chain.order[k+1]
        _fenc_same_map(_fenc_arrow(d,i,j),_fenc_arrow(e,i,j)) || return false
    end
    return true
end

# A successful comparison of the reduced records proves the assertion on
# every old label. A different presentation can still agree on the source.
# In that case the ordinary pullback check can use the reduced classifiers.
function _chain_comparison(x,y,blocks,mode,limit)
    u,v = blocks
    _chain_diagrams_equal(x,y,u,v,limit) && return true,x,y
    mode === :encoding && return false,x,y
    left = u === nothing ? x : _block_document(x,u)
    if mode === :coarsening
        return _chain_diagrams_equal(left,y,_chain_blocks(left),v,limit),x,y
    end
    right = v === nothing ? y : _block_document(y,v)
    equal = _chain_diagrams_equal(left,right,_chain_blocks(left),_chain_blocks(right),limit)
    return equal,left,right
end
