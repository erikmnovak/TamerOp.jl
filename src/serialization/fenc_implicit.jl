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
    encoding_representative(enc, vertex; max_cells=250_000)

Return one original grade with this numerical label or `nothing` for an
empty fiber. Compact assignments are searched as intervals. Polynomial
cases use an exact real model. No other spaces or labels are required.
"""
function encoding_representative(enc::EncodingResult,vertex::Integer;kw...)
    return encoding_representative(encoding_fiber(enc,vertex;kw...))
end

"""
    encoding_requirements(enc; method=:auto, max_cells=250_000)

Inspect the size and available computation paths before expanding an encoding.
`source_cells` counts cells before assignment, when known. `max_regions`
is the active Fenc diagram limit. `within_limit` checks the vertex count.
The coarsening path is `:constant_grid`, `:constant`, `:chain`, `:grid`,
`:joins`, `:fringe` or `:module`. For constant, chain and grid reductions, `coarsened_vertices`
gives the resulting size. For grids, `coarsened_axes` lists the new widths.
`table_runs` counts the runs required for a finite identity classifier.
Cell classifiers need zero runs. When the number of runs in a composed
grid assignment is unknown, `table_runs` and, under a finite `max_cells`,
`coarsening_within_limit` are `nothing`. For a product of chains,
`local_betti` indicates that the local formula applies, subject to
the size of each predecessor cube.

Inspect `serialization.fenc` and `serialization.companion` for the original
generator coordinates and steps retained on reopening. These describe the
contents of successful writes. Field, classifier and size limits still apply.
"""
function encoding_requirements(enc::EncodingResult;method::Symbol=:auto,max_cells=_FENC_MAX_CELLS)
    _fenc_cell_budget(max_cells)
    method in (:auto,:uptight) || _fenc_error("expected method=:auto or :uptight")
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
    else
        order = _finite_identity_order(pi)
        order === nothing ? nothing : order.n
    end
    plan = _coarsening_plan(enc,method)
    coarsening = plan.route
    expanded = coarsening === :module ? n : 0
    coarsened_vertices = plan.dimension !== nothing ? 1 :
        plan.blocks !== nothing ? plan.blocks.vertices : nothing
    coarsened_axes = coarsening === :grid ? plan.blocks.labels.widths : nothing
    fits = if coarsening === :grid && max_cells !== nothing
        plan.table_runs === nothing ? nothing : plan.table_runs <= max_cells
    else
        limit === nothing || expanded <= limit
    end
    return (;source_cells=cells, target_vertices=n,max_regions=limit,max_cells,plan.table_runs,
        coarsening_expansion=expanded,coarsening_within_limit=fits,
        within_limit=limit === nothing || n <= limit,materialized=_module_materialized(enc.M),
        coarsening,coarsened_vertices,coarsened_axes,serialization=_saving_requirements(enc),
        local_betti=enc.P isa Union{ProductOfChainsPoset,GridPoset},
        original_fenc=_original_fenc(enc) !== nothing)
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
            _fenc_cut(a,i) == _fenc_cut(b,j) || return false
            (!isempty(a.strict) && a.strict[i]) == (!isempty(b.strict) && b.strict[j]) || return false
        end
    end
    return true
end

function _same_quotient(d,e)
    d !== nothing && e !== nothing && d.diagram === e.diagram === :quotient || return false
    _fenc_ready(d)
    _fenc_ready(e)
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
    _fenc_cell_budget(max_cells)
    cl in (:cuts,:joins,:collapse) || _fenc_error("expected :cuts, :joins or :collapse")
    (cl === :collapse) == (contractions !== nothing) ||
        _fenc_error("supply contractions exactly when classifier=:collapse")
    sizes = [a.size for a in d.axes]
    boxes = cl === :collapse ? _fenc_contractions(contractions,sizes) : _FencStepBox[]
    index = cl === :collapse ? _fenc_collapse(d.data,boxes,sizes,d.field,max_cells) :
            cl === :joins ? _fenc_joins(d.data) : nothing
    doc = FencDocument(d.field,d.domain,d.parameters,d.source,cl === :cuts ? :cells : :image,
        cl === :cuts ? _fenc_grid(sizes) : nothing,String[],cl,d.axes,_Assignment[],_FencCase[],
        boxes,:quotient,d.data,index,nothing,true)
    return _fenc_result(doc;max_regions)
end

"""
    reclassify(enc; classifier, contractions=nothing, max_cells=250_000)

Change a planar quotient to `:cuts`, `:joins`, or `:collapse` directly
from its sparse presentation. For `:collapse`, give rectangles in the
original cell coordinates. The original domain, axes and quotient bases
are retained. Use `identification` to transport vectors between classifiers.
"""
function reclassify(enc::EncodingResult;classifier::Symbol,contractions=nothing,max_cells=_FENC_MAX_CELLS)
    d = _original_fenc(enc)
    d !== nothing && d.diagram === :quotient ||
        _fenc_limit("reclassification requires a planar quotient presentation")
    result = _fenc_call(() -> _quotient_encoding(d,classifier,enc.M.limit,contractions,max_cells))
    return _with_link(result,_EncodingStep(enc,:quotient,(;)))
end

"""
    encoding_requirements(A,B; mode=:pullback, witness=(;),
                          max_regions=10_000, max_cells=250_000)

Inspect the route selected by comparison with these inputs and options.
Use `mode=:coarsening` for `check_coarsening`. The default `:pullback` reports
the route in both `route` and `pullback`. The cell and pair counts bound an
explicit refinement even when a retained identification or direct argument
avoids that computation. Stored comparison reads the records even when
the sources differ. Its refinement bounds are `nothing` and `lazy_joint`
is false. Inspection does not verify the identification.
"""
function encoding_requirements(A::EncodingResult,B::EncodingResult;mode=:pullback,witness=(;),
                               max_regions=10_000,max_cells=_FENC_MAX_CELLS)
    mode in (:pullback,:encoding,:coarsening,:stored) || _fenc_error("unknown comparison mode")
    witness isa NamedTuple || _fenc_error("a witness must be a named tuple")
    _fenc_cell_budget(max_cells)
    max_regions === nothing || (max_regions isa Int && max_regions>0) ||
        _fenc_error("expected a positive max_regions or nothing")
    route = _comparison_plan(A,B,mode,witness,max_cells).route
    if route === :stored
        return (;mode,route,pullback=nothing,cells_upper_bound=nothing,
                pairs_upper_bound=nothing,order_bits_upper_bound=nothing,
                max_regions,max_cells,lazy_joint=false)
    end
    a,b = _refinement_partition(A),_refinement_partition(B)
    _common_source(a,b)
    cells = if a.domain === :finite
        big(a.source.n)
    elseif a.classifier !== :regions && b.classifier !== :regions
        prod(big(x.size)+y.size-1 for (x,y) in zip(_partition_axes(a),_partition_axes(b)))
    end
    bound = big(nvertices(A.P))*nvertices(B.P)
    pairs = isnothing(cells) ? bound : min(bound,cells)
    return (;mode,route,pullback=mode === :pullback ? route : nothing,
            cells_upper_bound=cells,
            pairs_upper_bound=pairs, order_bits_upper_bound=pairs^2,
            max_regions,max_cells,lazy_joint=true)
end
