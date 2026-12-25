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
    _require_validated(d)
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
        return _fringe_diagram_rank(d.data,1,1)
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
    order = _topological_order(P.n,adj)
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
                _unsupported("the projected label table exceeds max_cells=$max_runs")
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
function _project_fringe(data, labels, order)
    doc, spec = data.doc, data.spec
    regions = [_FiniteRegion(r.kind, _block_generators(labels,r)) for r in spec.exprs]
    definitions = Dict(zip(spec.names,regions))
    projected = (; spec.names, exprs=regions, spec.cols, spec.rows, order, definitions)
    return _FringeDiagram(doc, projected)
end

function _project_labels(d, labels, max_cells)
    grid = labels isa _GridProjection
    if grid && isempty(d.assignments)
        identity = _Assignment([d.order.n],[1],trues(1))
        return _block_composition(identity,labels;max_runs=max_cells)
    end
    for assignment in Iterators.reverse(d.assignments)
        limit = grid && max_cells !== nothing ? max(max_cells,length(assignment.ends)) : nothing
        labels = _block_composition(assignment,labels;max_runs=limit)
    end
    return labels
end

function _block_model(d,blocks; max_cells=_DEFAULT_MAX_CELLS)
    labels = blocks.labels
    grid = labels isa _GridProjection
    order = _product_order(grid ? labels.widths : [blocks.vertices])
    data = _project_fringe(d.data,labels,order)
    common = (;d.domain, d.parameters, d.source, order)
    if grid && d.target === :cells
        axes = _project_axes(d.axes,labels)
        return _presentation(d.field, data; common..., target=:cells, classifier=:cuts, axes)
    elseif d.classifier === :regions
        cases = [_RegionCase(labels[c.label],c.formula,c.predicate) for c in d.cases]
        return _presentation(d.field, data; common..., target=:declared, classifier=:regions, cases)
    end
    assignment = _project_labels(d,labels,max_cells)
    classifier = d.domain === :finite ? :table : :cuts
    return _presentation(d.field, data; common..., target=:declared, classifier,
                         axes=d.axes, assignments=[assignment])
end

function _constant_model(d,n)
    common = (;d.domain, d.parameters, d.source)
    if d.domain === :finite
        labels = d.source.n == 0 ? _Assignment(Int[],Int[],BitVector()) :
                                   _Assignment([d.source.n],[1],falses(1))
        return _presentation(d.field, n; common..., target=:declared,
                             order=_sparse_order(1), classifier=:table, assignments=[labels])
    end
    axes = [_CutAxis(QQ[],BitVector(),zero(QQ),1) for _ in d.source]
    return _presentation(d.field, n; common..., target=:cells,
                         order=_product_order(ones(Int,length(axes))), classifier=:cuts, axes)
end

function _coarsening_plan(enc,method=:auto)
    d = _original_model(enc)
    dimension = _constant_dimension(d)
    blocks = method === :auto && dimension === nothing ? _fringe_blocks(d) : nothing
    route = if dimension !== nothing
        d.target === :cells ? :constant_grid : :constant
    elseif blocks !== nothing
        blocks.labels isa _GridProjection ? :grid : :chain
    elseif method === :auto && _quotient_grid(d)
        :joins
    else
        enc.H !== nothing && !(enc.M isa _CompactDiagram) ? :fringe : :module
    end
    table_runs = route === :grid ? _grid_table_runs(d,blocks.labels) : nothing
    return (;route,dimension,blocks,table_runs)
end

function _reduce_diagram(enc,plan;max_cells=_DEFAULT_MAX_CELLS)
    d = _original_model(enc)
    if max_cells !== nothing && plan.table_runs !== nothing && plan.table_runs > max_cells
        _unsupported("the projected label table has $(plan.table_runs) runs, exceeding max_cells=$max_cells")
    end
    doc = plan.blocks === nothing ? _constant_model(d,plan.dimension) :
                                    _block_model(d,plan.blocks;max_cells)
    coarse = _encoding_result(doc;max_regions=enc.M.limit)
    return _with_link(coarse,_EncodingStep(enc,:coarsening,(;)))
end

# On a common chain, check the dimensions of each interval and the maps
# across adjacent intervals. Every other map is an identity or a composite.
function _chain_diagrams_equal(d,e,u,v,limit)
    _same_classifier(d,e,limit) || return false
    d.diagram === e.diagram && _same_diagram(d,e,limit) && return true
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
        _label_dimension(d,i) == _label_dimension(e,i) || return false
        k == n && continue
        j = chain.order[k+1]
        _same_map(_label_map(d,i,j),_label_map(e,i,j)) || return false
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
    left = u === nothing ? x : _block_model(x,u)
    if mode === :coarsening
        return _chain_diagrams_equal(left,y,_chain_blocks(left),v,limit),x,y
    end
    right = v === nothing ? y : _block_model(y,v)
    equal = _chain_diagrams_equal(left,right,_chain_blocks(left),_chain_blocks(right),limit)
    return equal,left,right
end

_quotient_grid(d) = d !== nothing && d.diagram === :quotient && d.classifier === :cuts

# A quotient is determined by the ordered generators, sparse relations,
# and the predicate at which each enters. Unused cuts affect none of them.
function _same_birth(d,p,e,q)
    for k in 1:2
        i,j = p[k]-1,q[k]-1
        if i == 0 || j == 0
            i == j || return false
        else
            a,b = d.axes[k],e.axes[k]
            _cut_value(a,i) == _cut_value(b,j) || return false
            (!isempty(a.strict) && a.strict[i]) == (!isempty(b.strict) && b.strict[j]) || return false
        end
    end
    return true
end

function _same_quotient(d,e)
    d !== nothing && e !== nothing && d.diagram === e.diagram === :quotient || return false
    _require_validated(d)
    _require_validated(e)
    d.field == e.field || return false
    _common_source(d,e)
    a,b = d.data,e.data
    a.columns == b.columns || return false
    return all(_same_birth(d,p,e,q) for (p,q) in zip(a.births,b.births)) &&
           all(_same_birth(d,p,e,q) for (p,q) in zip(a.relations,b.relations))
end

# Joins have the same active rows and columns as their cells. A collapse
# can change basis and needs the validated transport through its fiber.
function _quotient_factors(d,e)
    # On cells the collapse is a function of the old label exactly when
    # the new boundaries respect those cells. Equal axes suffice. Joins
    # depend only on the common activation predicates.
    return _quotient_grid(d) && (e.classifier === :joins ||
        all(_same_tests(x,y) for (x,y) in zip(d.axes,e.axes)))
end

function _quotient_identity(d,e,mode)
    mode in (:pullback,:coarsening) && _same_quotient(d,e) || return false
    (d.classifier === :collapse || e.classifier === :collapse) && return false
    return mode === :pullback || _quotient_factors(d,e)
end

function _quotient_encoding(d,cl,max_regions,contractions,max_cells)
    doc = _quotient_model(d.field,d.domain,d.parameters,d.source,d.axes,d.data,cl;
                          contractions,max_cells)
    return _encoding_result(doc;max_regions)
end

"""
    reclassify(enc; classifier, contractions=nothing, max_cells=250_000)

Change a planar quotient to `:cuts`, `:joins`, or `:collapse` directly
from its sparse presentation. For `:collapse`, give rectangles in the
original cell coordinates. The original domain, axes and quotient bases
are retained. Use `identification` to transport vectors between classifiers.
"""
function reclassify(enc::EncodingResult;classifier::Symbol,contractions=nothing,max_cells=_DEFAULT_MAX_CELLS)
    d = _original_model(enc)
    d !== nothing && d.diagram === :quotient ||
        _unsupported("reclassification requires a planar quotient presentation")
    result = _encoding_call(() -> _quotient_encoding(d,classifier,enc.M.limit,contractions,max_cells))
    return _with_link(result,_EncodingStep(enc,:quotient,(;)))
end
