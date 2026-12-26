_fringe_native_matrix(A::SparseMatrixCSC) = copy(A)
function _fringe_native_matrix(A::_FringeMatrix{K}) where K
    if A.form === :constant
        iszero(only(A.values)) && return spzeros(K, size(A)...)
        # An explicit nonzero constant block is dense. Avoid a second,
        # larger copy with a sparse index for every coefficient.
        return fill(only(A.values), size(A))
    end
    return spdiagm(size(A)..., 0 => (A.form === :identity ?
        fill(one(K), size(A,1)) : A.values))
end

# The native integer backend stores translations as machine integers.
# Reading, checking and direct queries retain arbitrary integer bounds.
function _fringe_summand(T, e, n)
    free = BitVector(isnothing(b) for b in e.bounds)
    translation = ntuple(n) do i
        b = e.bounds[i]
        isnothing(b) && return 0
        ZnEncoding._native_bound(b) ||
            _fringe_unsupported("lattice bound $b exceeds the native encoding range")
        return Int(b)
    end
    return T(Face(n, free), translation)
end

function _fringe_flange(d, spec)
    n = length(d.parameters)
    flats = IndFlat{n}[_fringe_summand(IndFlat, spec.exprs[i], n) for i in spec.cols]
    injectives = IndInj{n}[_fringe_summand(IndInj, spec.exprs[i], n) for i in spec.rows]
    return Flange(n, flats, injectives, d.matrix; field=d.field)
end

function _fringe_native(d, spec, P)
    order = spec.order
    masks = map(spec.exprs) do e
        e.kind === :all && return trues(order.n)
        e.kind === :empty && return falses(order.n)
        if isempty(order.sizes)
            mask = falses(order.n)
            edges = e.kind === :up ? order.succ : order.pred
            for i in _fringe_reachable(edges, e.generators)
                mask[i] = true
            end
            return mask
        end
        return BitVector(_fringe_contains(order, e, i) for i in 1:order.n)
    end
    U = FiniteFringe.Upset{typeof(P)}[FiniteFringe.Upset(P, masks[i]) for i in spec.cols]
    D = FiniteFringe.Downset{typeof(P)}[FiniteFringe.Downset(P, masks[i]) for i in spec.rows]
    return FringeModule{eltype(d.matrix)}(P, U, D, _fringe_native_matrix(d.matrix); field=d.field)
end
