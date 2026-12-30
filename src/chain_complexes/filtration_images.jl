# Images of H^t(F^p) in total cohomology and their successive quotients.
function _ss_filtered_image(Tot::CochainComplex{K}, target, it, ranges) where {K}
    prev, rows, next = ranges
    n = length(rows)
    (n == 0 || target.dimH == 0) && return zeros(K, target.dimH, 0)
    incoming = it == 1 ? zeros(K, n, 0) : Tot.d[it - 1][rows, prev]
    outgoing = it == length(Tot.dims) ? zeros(K, 0, n) : Tot.d[it][next, rows]
    source = _differential_quotient(incoming, outgoing)
    source.dimH == 0 && return zeros(K, target.dimH, 0)

    inclusion = _InducedMap(source, target) do X
        Y = zeros(K, Tot.dims[it], size(X, 2))
        Y[rows, :] = X
        return Y
    end
    return FieldLinAlg.colspace(_induced_matrix(inclusion; certified=true))
end

function _ss_filtration_images(Tot::CochainComplex{K}, Htot, ranges) where {K}
    images = Matrix{Matrix{K}}(undef, size(ranges))
    for it in axes(ranges, 2)
        # At fixed t only the three adjacent degrees matter. Each range
        # shrinks with p, so equal triples always occur consecutively.
        previous = nothing
        for ip in axes(ranges, 1)
            triple = (get(ranges, (ip, it - 1), 1:0), ranges[ip, it],
                      get(ranges, (ip, it + 1), 1:0))
            images[ip, it] = triple == previous ? images[ip - 1, it] :
                             _ss_filtered_image(Tot, Htot[it].quotient, it, triple)
            previous = triple
        end
    end
    return images
end

function _ss_limit_dims(DC, first, images)
    dims = similar(DC.dims)
    for j in axes(dims, 2), i in axes(dims, 1)
        ip, it = _ss_indices(first, i, j)
        dims[i, j] = size(images[ip, it], 2) - size(images[ip + 1, it], 2)
    end
    return dims
end

function _ss_limit_spaces(first, dims, images::Matrix{Matrix{K}}) where {K}
    spaces = Matrix{SubquotientData{K}}(undef, size(dims))
    for j in axes(spaces, 2), i in axes(spaces, 1)
        ip, it = _ss_indices(first, i, j)
        spaces[i, j] = if dims[i, j] == 0
            _zero_subquotient(K, size(images[ip, it], 1))
        else
            # Both images already have ordered independent bases.
            _cycle_quotient(images[ip, it], images[ip + 1, it])
        end
    end
    return spaces
end

function _ss_einf_spaces!(ss::SpectralSequence)
    cached = ss.Einf_spaces.value
    cached === nothing || return cached
    return ss.Einf_spaces.value = _ss_limit_spaces(ss.first, ss.Einf_dims, ss.filt_img)
end
