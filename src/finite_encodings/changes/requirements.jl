# Compute the costs of coarsening and comparing encodings before expansion.
function _computation_requirements(enc::EncodingResult, method, max_cells)
    _check_cell_budget(max_cells)
    method in (:auto,:uptight) || _encoding_error("expected method=:auto or :uptight")
    n = nvertices(enc.P)
    limit = enc.M isa _CompactDiagram ? enc.M.limit : nothing
    pi = _refinement_base(enc.pi)
    cells = if pi isa _PartitionMap
        d = pi.partition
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
        coarsening,coarsened_vertices,coarsened_axes,
        local_betti=enc.P isa Union{ProductOfChainsPoset,GridPoset})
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
function encoding_requirements(enc::EncodingResult; method::Symbol=:auto, max_cells=_DEFAULT_MAX_CELLS)
    computation = _computation_requirements(enc, method, max_cells)
    retained = _generator_retention(enc)
    fenc = (; generator_coordinates=retained.original, quotient=retained.quotient,
            cell_transport=retained.implicit_step, retains_steps=false)
    companion = (; generator_coordinates=retained.generators,
                 retains_steps=retained.steps || retained.implicit_step)
    serialization = (; generator_coordinates=retained.generators, fenc, companion,
                     companion_for_coordinates=retained.generators && !retained.original,
                     companion_for_steps=retained.steps)
    return (; computation..., serialization, original_fenc=retained.has_model)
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
                               max_regions=10_000,max_cells=_DEFAULT_MAX_CELLS)
    mode in (:pullback,:encoding,:coarsening,:stored) || _encoding_error("unknown comparison mode")
    witness isa NamedTuple || _encoding_error("a witness must be a named tuple")
    _check_cell_budget(max_cells)
    max_regions === nothing || (max_regions isa Int && max_regions>0) ||
        _encoding_error("expected a positive max_regions or nothing")
    if mode === :stored
        return (;mode,route=:stored,pullback=nothing,cells_upper_bound=nothing,
                pairs_upper_bound=nothing,order_bits_upper_bound=nothing,
                max_regions,max_cells,lazy_joint=false)
    end
    a,b = _joint_partitions(A,B,max_cells)
    route = _comparison_plan(A,B,mode,witness,max_cells).route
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
