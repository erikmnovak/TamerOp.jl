# Finite pages of a filtered cochain complex. Rows in a filtration step
# form a suffix for the vertical filtration and a prefix for the horizontal.
function _ss_low_range(first::Symbol, n::Int, high::UnitRange{Int})
    isempty(high) && return 1:n
    return first === :vertical ? (1:Base.first(high)-1) : (last(high)+1:n)
end

# An incoming boundary must land in F^p. Reduce its generators before
# solving for coordinates, since many columns may have the same image.
function _ss_boundaries(Tot::CochainComplex{K}, t, domain, low) where {K}
    isempty(domain) && return zeros(K, _dim_at(Tot, t), 0)
    incoming = view(_diff_at(Tot, t - 1), :, domain)
    preimage = FieldLinAlg.nullspace(view(incoming, low, :))
    return FieldLinAlg.colspace(incoming * preimage)
end

# ip and it index F^p and total degree t in the table of supported rows.
# The first row is the whole complex. Steps past the last row are zero.
function _ss_page_term(Tot::CochainComplex{K}, ranges, first, r, ip, it) where {K}
    t = Tot.tmin + it - 1
    n = Tot.dims[it]
    high = ranges[ip, it]
    isempty(high) && return _zero_subquotient(K, n)

    # Z consists of vectors in F^p whose differential lands in F^(p+r).
    next = get(ranges, (ip + r, it + 1), 1:0)
    low_next = _ss_low_range(first, _dim_at(Tot, t + 1), next)
    block = FieldLinAlg.nullspace(view(_diff_at(Tot, t), low_next, high))
    Z = _supported_subspace(n, high, block)

    # The kernel of restriction to rows outside F^(p+1) already gives
    # coordinates in Z. Only the incoming boundaries need a solve.
    low_deeper = _ss_low_range(first, n, ranges[ip + 1, it])
    intersection = FieldLinAlg.nullspace(view(Z.basis, low_deeper, :))
    domain = get(ranges, (max(1, ip - r + 1), it - 1), 1:0)
    B = _ss_boundaries(Tot, t, domain, _ss_low_range(first, n, high))
    # Keeping boundaries first preserves the order of independent columns.
    generators = isempty(B) ? intersection : hcat(_subspace_coordinates(Z, B), intersection)
    return _subquotient_from_coordinates(Z, generators)
end

# E2 dimensions are already determined by d1. Skip the known zero terms
# when explicit spaces are requested, and compute all other pages directly.
function _ss_compute_page_data(DC::DoubleComplex{K}, Tot, ranges, first, r;
                               known_dims=nothing) where {K}
    dims = known_dims === nothing ? similar(DC.dims) : known_dims
    spaces = Matrix{SubquotientData{K}}(undef, size(dims))
    for j in axes(dims, 2), i in axes(dims, 1)
        ip, it = _ss_indices(first, i, j)
        spaces[i, j] = if known_dims !== nothing && known_dims[i, j] == 0
            _zero_subquotient(K, Tot.dims[it])
        else
            _ss_page_term(Tot, ranges, first, r, ip, it)
        end
        known_dims === nothing && (dims[i, j] = spaces[i, j].dimH)
    end
    return SSPageData(r, dims, spaces)
end

function _ss_compute_differential(Tot::CochainComplex{K}, first, data::SSPageData{K}) where {K}
    spaces = data.spaces
    di, dj = _ss_dr_step(first, data.r)
    dr = Matrix{SparseMatrixCSC{K,Int}}(undef, size(spaces))
    for j in axes(spaces, 2), i in axes(spaces, 1)
        src = spaces[i, j]
        u, v = i + di, j + dj
        if !checkbounds(Bool, spaces, u, v)
            dr[i, j] = spzeros(K, 0, src.dimH)
            continue
        end
        dst = spaces[u, v]
        if src.dimH == 0 || dst.dimH == 0
            dr[i, j] = spzeros(K, dst.dimH, src.dimH)
            continue
        end
        # The filtration and d^2 = 0 certify descent on this page.
        F = _InducedMap(src, dst, _diff_at(Tot, Tot.tmin + i + j - 2))
        dr[i, j] = sparse(_induced_matrix(F; certified=true))
    end
    return dr
end

# E2 is the cohomology of E1 under d1.
function _ss_E2_dims_from_d1(first, dims, d1)
    di, dj = _ss_dr_step(first, 1)
    ranks = map(d -> nnz(d) == 0 ? 0 : FieldLinAlg.rank(d), d1)
    return [dims[i, j] - ranks[i, j] - get(ranks, (i - di, j - dj), 0)
            for i in axes(dims, 1), j in axes(dims, 2)]
end

# Dimension requests and differential requests can reuse a page without
# committing to retaining its terms. The caller decides what to cache.
function _ss_finite_page(ss::SpectralSequence, r::Int; retain::Bool=true)
    cached = get(ss.page_cache, r, nothing)
    cached === nothing || return cached
    data = _ss_compute_page_data(ss.DC, ss.Tot, ss.fp_ranges, ss.first, r;
                                 known_dims=r == 2 ? ss.E2_dims : nothing)
    retain && (ss.page_cache[r] = data)
    return data
end
