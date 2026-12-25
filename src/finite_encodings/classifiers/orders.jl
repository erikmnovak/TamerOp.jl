# Describe products and sparse orders directly in the order of their labels.
_fringe_axes(::AbstractPoset) = nothing
_fringe_axes(P::GridPoset) = collect(P.sizes)
_fringe_axes(P::ProductOfChainsPoset) = collect(P.sizes .* P.orientation)
function _fringe_axes(P::ProductPoset)
    a, b = _fringe_axes(P.P1), _fringe_axes(P.P2)
    return isnothing(a) || isnothing(b) ? nothing : vcat(a, b)
end

# Iterate grid covers directly. The general cover cache includes an n by n
# adjacency matrix, even for a product with only one axis.
function _fringe_grid_edges(widths, n)
    strides = [1; cumprod(abs.(widths[1:end-1]))]
    return ((w > 0 ? (a, a+s) : (a+s, a))
            for (w,s) in zip(widths, strides) for a in 1:n
            if div(a-1,s) % abs(w) < abs(w)-1)
end

# An explicitly stored order can also be a grid. The covers of vertex 1
# determine the strides. Verify the entire cover set before using that form.
function _fringe_grid_widths(edges, n)
    n <= 1 && return [n]
    steps = sort!([b-1 for (a,b) in edges if a == 1])
    isempty(steps) && return nothing
    first(steps) == 1 || return nothing
    push!(steps, n)
    widths = Int[]
    bystep = Dict{Int,Int}()
    for i in 1:length(steps)-1
        w, r = divrem(steps[i+1], steps[i])
        r == 0 && w > 1 || return nothing
        push!(widths, w)
        bystep[steps[i]] = w
    end
    length(edges) == sum(n - div(n,w) for w in widths) || return nothing
    for (a,b) in edges
        s = b-a
        w = get(bystep, s, 0)
        w > 0 && div(a-1,s) % w < w-1 || return nothing
    end
    return widths
end

function _order_structure(P)
    n = nvertices(P)
    if P isa SignaturePoset
        ZnEncoding.check_signature_poset(P; throw=true)
        allunique(i -> (P.sig_y[i], P.sig_z[i]), 1:n) ||
            _fringe_error("repeated signatures do not define a partial order")
    else
        FiniteFringe.check_poset(P; throw=true)
    end
    widths = _fringe_axes(P)
    if isnothing(widths)
        edges = FiniteFringe.cover_edges(P; cached=false)
        widths = _fringe_grid_widths(edges, n)
    else
        filter!(w -> abs(w) != 1, widths)
        isempty(widths) && push!(widths, 1)
        edges = _fringe_grid_edges(widths, n)
    end
    return n, widths, edges
end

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
