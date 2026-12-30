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
function _ss_page_ranges(Tot, ranges, first, r, ip, it)
    n = Tot.dims[it]
    high = ranges[ip, it]
    deeper = ranges[ip + 1, it]
    next = get(ranges, (ip + r, it + 1), 1:0)
    domain = get(ranges, (max(1, ip - r + 1), it - 1), 1:0)
    return (; high, deeper, domain, low=_ss_low_range(first, n, high),
            low_deeper=_ss_low_range(first, n, deeper),
            low_next=_ss_low_range(first, get(Tot.dims, it + 1, 0), next))
end

function _ss_page_term(Tot::CochainComplex{K}, ranges, first, r, ip, it) where {K}
    t = Tot.tmin + it - 1
    n = Tot.dims[it]
    (; high, domain, low, low_deeper, low_next) = _ss_page_ranges(Tot, ranges, first, r, ip, it)
    isempty(high) && return _zero_subquotient(K, n)

    # Z consists of vectors in F^p whose differential lands in F^(p+r).
    block = FieldLinAlg.nullspace(view(_diff_at(Tot, t), low_next, high))
    Z = _supported_subspace(n, high, block)

    # The kernel of restriction to rows outside F^(p+1) already gives
    # coordinates in Z. Only the incoming boundaries need a solve.
    intersection = FieldLinAlg.nullspace(view(Z.basis, low_deeper, :))
    B = _ss_boundaries(Tot, t, domain, low)
    # Keeping boundaries first preserves the order of independent columns.
    generators = isempty(B) ? intersection : hcat(_subspace_coordinates(Z, B), intersection)
    return _subquotient_from_coordinates(Z, generators)
end

# Project cycles and boundaries to F^p / F^(p+1). Each projected
# dimension is a difference of nullities, so no basis is needed.
function _ss_page_dims(DC, Tot, ranges, first, r)
    dims = copy(DC.dims)
    for j in axes(dims, 2), i in axes(dims, 1)
        iszero(dims[i, j]) && continue
        ip, it = _ss_indices(first, i, j)
        rows = _ss_page_ranges(Tot, ranges, first, r, ip, it)
        if !isempty(rows.low_next)
            d = Tot.d[it]
            # Only the cycles with a nonzero leading component survive.
            dims[i, j] -= FieldLinAlg.rank(view(d, rows.low_next, rows.high)) -
                          FieldLinAlg.rank(view(d, rows.low_next, rows.deeper))
        end
        if !isempty(rows.domain)
            d = Tot.d[it - 1]
            # Subtract boundaries landing in F^p modulo those in F^(p+1).
            dims[i, j] -= FieldLinAlg.rank(view(d, rows.low_deeper, rows.domain)) -
                          FieldLinAlg.rank(view(d, rows.low, rows.domain))
        end
    end
    return dims
end

# E2 dimensions are already determined by d1. Skip the known zero terms
# when explicit spaces are requested, and compute all other pages directly.
function _ss_compute_page_data(DC::DoubleComplex{K}, Tot, ranges, first, r;
                               known_dims=nothing) where {K}
    dims = known_dims === nothing ? similar(DC.dims) : known_dims
    spaces = Matrix{SubquotientData{K}}(undef, size(dims))
    for j in axes(dims, 2), i in axes(dims, 1)
        ip, it = _ss_indices(first, i, j)
        # The model for a zero term must not depend on whether the
        # caller previously inspected dimensions on a higher page.
        spaces[i, j] = if r == 2 && known_dims !== nothing && known_dims[i, j] == 0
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

# Dimensions can be cached on their own. An explicit term request upgrades
# the same page. A differential may use the terms without retaining them.
function _ss_finite_page(ss::SpectralSequence{K}, r::Int; terms=true, retain=true) where {K}
    cached = get(ss.page_cache, r, nothing)
    cached !== nothing && (!terms || cached.spaces !== nothing) && return cached
    if terms
        known_dims = cached !== nothing ? cached.dims : r == 2 ? ss.E2_dims : nothing
        data = _ss_compute_page_data(ss.DC, ss.Tot, ss.fp_ranges, ss.first, r; known_dims)
    else
        dims = _ss_page_dims(ss.DC, ss.Tot, ss.fp_ranges, ss.first, r)
        data = SSPageData{K}(r, dims, nothing)
    end
    retain && (ss.page_cache[r] = data)
    return data
end
