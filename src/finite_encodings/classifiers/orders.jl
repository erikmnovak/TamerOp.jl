function _native_order(P)
    n, widths, edges = _order_structure(P)
    if widths !== nothing && all(>(0), widths)
        return _product_order(reverse(widths))
    end
    order = _sparse_order(n)
    for (a,b) in edges
        _fringe_edge!(order,a,b)
    end
    return order
end

# Native vertex IDs in lexicographic order, without a table of all cells.
function _last_axis_order(sizes)
    permutation = reverse(ntuple(identity, length(sizes)))
    return vec(PermutedDimsArray(LinearIndices(sizes), permutation))
end
