# An edge T : u -> v restricts to X when B_v X = T B_u. For a quotient
# transpose q_v T = X q_u and run the same construction on the reversed
# edge. No dual module or second cover graph needs to be materialized.
function _restricted_map(T, src::_StalkBasis, dst::_StalkBasis)
    rows = dst.rows
    src.selector && return T[rows, src.rows]
    return FieldLinAlg._matmul(T[rows,:], src.basis)
end

# Without an identity minor, solve for all maps arriving at this stalk
# together. Naturality of the input morphism guarantees containment.
function _solve_incoming(dst::_StalkBasis{K}, sources, maps, stalks, dual) where {K}
    width = sum(u -> size(stalks[u].basis,2), sources; init=0)
    rhs = Matrix{K}(undef, size(dst.basis,1), width)
    offset = 0
    for (u, A) in zip(sources, maps)
        src = stalks[u]
        d = size(src.basis,2)
        d == 0 && continue
        T = dual ? transpose(A) : A
        block = view(rhs, :, offset+1:offset+d)
        if src.selector
            copyto!(block, view(T, :, src.rows))
        else
            FieldLinAlg._matmul!(block, T, src.basis)
        end
        offset += d
    end
    return FieldLinAlg.solve_fullcolumn(dst.basis, rhs; cache=false, check_rhs=false)
end

function _induced_module(M::PModule{K,MatT}, stalks, cc; dual::Bool=false) where {K,MatT}
    store = M.edge_maps
    dims = Int[size(S.basis,2) for S in stalks]
    Out = MatT <: SparseMatrixCSC ? SparseMatrixCSC{K,Int} : Matrix{K}
    sources = dual ? store.succs : store.preds
    maps = dual ? store.maps_to_succ : store.maps_from_pred
    induced = [Vector{Out}(undef, length(vertices)) for vertices in sources]

    for v in eachindex(stalks)
        isempty(sources[v]) && continue
        dst = stalks[v]
        solved = dst.rows === nothing ? _solve_incoming(dst, sources[v], maps[v], stalks, dual) : nothing
        offset = 0
        for (i, u) in enumerate(sources[v])
            d = dims[u]
            if d == 0 || dims[v] == 0
                m, n = dual ? (d, dims[v]) : (dims[v], d)
                edge = Modules._zero_edge_map(Out, K, m, n)
            else
                A = maps[v][i]
                X = if solved === nothing
                    _restricted_map(dual ? transpose(A) : A, stalks[u], dst)
                else
                    view(solved, :, offset+1:offset+d)
                end
                edge = convert(Out, dual ? transpose(X) : X)
            end
            induced[v][i] = edge
            offset += d
        end
    end
    return Modules._module_from_cover_maps(M, dims, induced, cc; outgoing=dual)
end

function _with_inclusion(M::PModule{K}, stalks, cc; cached::Bool=false) where {K}
    N = _induced_module(M, stalks, cc)
    # An inclusion exposes mutable matrices. Keep cached bases private.
    comps = Matrix{K}[cached ? copy(S.basis) : S.basis for S in stalks]
    return N, PMorphism(N, M, comps)
end
