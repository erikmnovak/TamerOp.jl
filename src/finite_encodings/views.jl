# Compact views for consumers that need the classifier independently
# of the diagram. Every table uses lexicographic cell order. Only an
# unchanged pairing can keep an image classifier and its original index.

# Native grids advance the first index first. This view visits native IDs
# in lexicographic order without allocating a permutation of the cells.
function _native_cell_ids(pi)
    directions = EncodingCore._grid_directions(pi)
    directions == pi.orientation && return _last_axis_order(pi.sizes)
    indices = map(pi.sizes, directions, pi.orientation) do n, direction, sign
        direction == sign ? (1:n) : (n:-1:1)
    end
    ids = view(LinearIndices(pi.sizes), indices...)
    return vec(PermutedDimsArray(ids, reverse(ntuple(identity,length(pi.sizes)))))
end

function _check_native_grid(pi, P)
    pi.P === P || _encoding_error("grid and encoding have different targets")
    EncodingCore.check_encoding_map(pi; throw=true)
end

function _has_cell_target(pi)
    if pi.P isa FinitePoset
        return FiniteFringe.poset_equal(pi.P,ProductOfChainsPoset(pi.sizes))
    end
    return pi.P isa Union{GridPoset,ProductOfChainsPoset} &&
        pi.P.sizes == pi.sizes && pi.P.strides == pi.strides &&
        (pi.P isa GridPoset || all(==(1), pi.P.orientation))
end

_grid_partition(grid) = (; _source_partition(grid)..., target=:cells, assignments=(), names=())

function _grid_view(grid)
    partition = _grid_partition(grid)
    return (; partition, ids=_native_cell_ids(grid), sizes=grid.sizes)
end

# The indices of a grid or image can be traversed as constant runs. The
# visitor is called once per run, even for a grid with billions of cells.
struct _ImplicitLabels{N,F}
    sizes::NTuple{N,Int}
    label::F
end

function _foreach_label_run(emit, table::_ImplicitLabels)
    previous = count = 0
    _visit_label_runs(table.label, one.(table.sizes), table.sizes) do value, n
        if previous != value
            count == 0 || emit(previous, count, false)
            previous, count = value, 0
        end
        count += n
    end
    count == 0 || emit(previous, count, false)
    return nothing
end

function _cell_labels(pi::Union{ZnEncoding.ZnEncodingMap,PLBackend.PLEncodingMapBoxes})
    sizes = Tuple(length(a)+1 for a in pi.coords)
    foldl(Base.checked_mul, sizes; init=1)
    pi.cell_to_region === nothing || return view(pi.cell_to_region, _last_axis_order(sizes))
    function label(cell)
        x = ntuple(i -> ZnEncoding._slab_rep(pi.coords[i], cell[i]-1), length(sizes))
        return locate(pi, x)
    end
    return _ImplicitLabels(sizes, label)
end

function _base_assignments(pi, d)
    pi isa Encoding.EncodingMap && return (pi.pi_of_q,)
    pi isa _FiniteFringeMap && return (_identity_assignment(d.source.n),)
    pi isa GridEncodingMap && return (_native_cell_ids(pi),)
    pi isa Union{ZnEncoding.ZnEncodingMap,PLBackend.PLEncodingMapBoxes} &&
        return (_cell_labels(pi),)
    if d.target === :image
        xs, ys = _image_cells(d)
        label(cell) = _label_id(d, _cell_representative(d.index, (xs[cell[1]], ys[cell[2]])))
        return (_ImplicitLabels((length(xs), length(ys)), label),)
    end
    return isempty(d.assignments) ? (_identity_assignment(_target_size(d)),) : d.assignments
end

# A classifier followed by finite assignments can be represented on a
# declared target. Preserve the intermediate sets, including unused labels.
function _classifier_view(classifier, n)
    pi, stages = _classifier_stages(classifier, n)
    pi isa GridEncodingMap && _check_native_grid(pi, pi.P)
    d = _source_partition(pi)
    finite = d.domain === :finite
    common = (; d.domain, d.source, parameters=finite ? () : d.parameters,
               target=:declared, names=())
    if !finite && d.classifier === :regions
        return (; common..., classifier=:regions, cases=_assigned_cases(d, stages, d.parameters))
    end
    assignments = Iterators.flatten((_base_assignments(pi, d), Iterators.filter(!isempty, stages)))
    return (; common..., classifier=finite ? :table : :cuts,
            axes=finite ? () : _partition_axes(d), assignments)
end

# Numerical views preserve the classifier but supply the diagram separately.
function _independent_classifier(enc)
    grid = _grid_classifier(enc.pi)
    if grid !== nothing && _has_cell_target(grid)
        _check_native_grid(grid, enc.P)
        return _grid_partition(grid)
    end
    if enc.pi isa CompiledEncoding && enc.pi.pi isa _PartitionMap
        d = enc.pi.pi.partition
        d.target === :image && _unsupported("a classifier on the image requires its quotient diagram")
        return d
    end
    return nothing
end

# Keep the original diagram lazy when its native vertices already correspond
# to cells. Only an explicit expansion of the grid is subject to max_cells.
function _native_diagram(enc, max_cells)
    pi = enc.pi
    pi === nothing && _unsupported("missing classifier. Write the finite module separately for the identity encoding")
    pi isa CompiledEncoding && pi.P !== enc.P && _encoding_error("classifier and diagram have different targets")
    raw = pi isa CompiledEncoding ? pi.pi : pi
    if raw isa Union{Encoding.EncodingMap, Encoding.PostcomposedEncodingMap, _PartitionMap}
        EncodingCore.check_encoding_map(raw; throw=true)
        FiniteFringe._result_posets_equal(EncodingCore.encoding_poset(raw), enc.P) ||
            _encoding_error("classifier and diagram have different targets")
    end
    grid = _grid_classifier(pi)
    if grid isa GridEncodingMap
        _check_native_grid(grid, enc.P)
        _result_payload_poset(enc.M) === enc.P || _encoding_error("module and encoding have different targets")
        if !_module_materialized(enc.M)
            max_cells === nothing || nvertices(enc.P) <= max_cells ||
                _unsupported("explicit grid export exceeds max_cells=$max_cells")
            if enc.M isa Modules._ImplicitDiagram && _has_cell_target(grid)
                return enc.M, _grid_view(grid)
            end
        end
    end
    M = materialize_module(enc.M)
    Modules._query_poset(M) === enc.P || _encoding_error("module and encoding have different targets")
    cells = grid isa GridEncodingMap && M isa PModule && _has_cell_target(grid)
    return M, cells ? _grid_view(grid) : nothing
end

function _cover_data(M, edges, ids)
    dims = M isa PModule ? view(M.dims, ids) : [dim_at(M, i) for i in ids]
    arrow(a,b) = Modules.structure_map(M; source=ids[a], target=ids[b])
    function identity_on_edge(edge)
        A = arrow(edge...)
        return size(A, 1) == first(dims) && _identity_arrow(A)
    end
    constant = !isempty(dims) && all(==(first(dims)), dims) && all(identity_on_edge, edges)
    return (; dims, arrow, constant)
end
