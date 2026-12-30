# For a map of sums of principal projectives, column i is based at u_i
# and row j at v_j. A coefficient c[j,i] can be nonzero only for v_j <= u_i.
# Store the block positions *after* applying the functor. Repeated labels
# remain distinct summands even when their structure maps coincide.
struct _ProjectiveBlocks{K}
    rows::Vector{Int}
    cols::Vector{Int}
    scales::Vector{K}
    batch::MapLeqQueryBatch
end

# Hom(P_u, M) and R tensor P_u are the stalks M_u and R_u. In either
# case a summand occupies coordinates offsets[i]+1 through offsets[i+1].
function _block_offsets_for_gens(M::PModule, gens::Vector{Int})
    offsets = zeros(Int, length(gens) + 1)
    for i in eachindex(gens)
        offsets[i+1] = offsets[i] + M.dims[gens[i]]
    end
    return offsets
end

function _coefficient_entries(C::SparseMatrixCSC{K}, dom, cod) where {K}
    size(C) == (length(cod), length(dom)) ||
        throw(DimensionMismatch("expected one coefficient row per target and column per source summand"))
    # Explicit zeros may even sit at incomparable vertices. Discard them
    # before asking for maps, without changing the supplied coefficients.
    rows, cols, values = findnz(C)
    n = 0
    for k in eachindex(values)
        iszero(values[k]) && continue
        n += 1
        rows[n] = rows[k]
        cols[n] = cols[k]
        values[n] = values[k]
    end
    return convert(Vector{Int}, resize!(rows, n)),
           convert(Vector{Int}, resize!(cols, n)), resize!(values, n)
end

_coefficient_entries(C::AbstractMatrix, dom, cod) = _coefficient_entries(sparse(C), dom, cod)

function _projective_blocks(source, target, rows, cols, values)
    pairs = [(source[cols[k]], target[rows[k]]) for k in eachindex(values)]
    return _ProjectiveBlocks(rows, cols, values, _prepare_map_leq_batch_owned(pairs))
end

# Hom(-, N) reverses the map. The (i,j) block is c[j,i] N(v_j <= u_i).
function _hom_blocks(dom, cod, C)
    rows, cols, values = _coefficient_entries(C, dom, cod)
    return _projective_blocks(cod, dom, cols, rows, values)
end

# Tensor with a module on the opposite poset preserves the map. Its
# (j,i) block is c[j,i] R(u_i <=_op v_j).
function _tensor_blocks(dom, cod, C)
    rows, cols, values = _coefficient_entries(C, dom, cod)
    return _projective_blocks(dom, cod, rows, cols, values)
end

# Offsets can place the entries in a larger direct sum.
function _append_projective!(I, J, V, M, blocks, source, target; negate=false)
    isempty(blocks.scales) && return nothing
    scales = negate ? -blocks.scales : blocks.scales
    _append_map_leq_many_scaled_triplets!(I, J, V, M, blocks.batch,
        blocks.rows, blocks.cols, target, source, scales)
    return nothing
end

function _projective_matrix(M::PModule{K}, blocks::_ProjectiveBlocks{K}, source, target) where {K}
    I, J, V = Int[], Int[], K[]
    _append_projective!(I, J, V, M, blocks, source, target)
    return sparse(I, J, V, target[end], source[end])
end

# A single cocycle needs only the action on its concatenated stalks.
function _apply_blocks(M::PModule{K}, blocks::_ProjectiveBlocks{K}, source, target,
                       x::AbstractVector{K}) where {K}
    length(x) == source[end] || throw(DimensionMismatch("expected a source vector of length $(source[end])"))
    out = zeros(K, target[end])
    _accum_map_leq_many_scaled_sourcevec!(out, M, blocks.batch, blocks.rows, blocks.cols,
                                         target, source, x, blocks.scales)
    return out
end

# Evaluate the map once when several representatives share it.
function _apply_blocks(M::PModule{K}, blocks::_ProjectiveBlocks{K}, source, target,
                       X::AbstractMatrix{K}) where {K}
    size(X, 1) == source[end] || throw(DimensionMismatch("expected $(source[end]) source rows"))
    size(X, 2) == 0 && return zeros(K, target[end], 0)
    size(X, 2) == 1 && return reshape(_apply_blocks(M, blocks, source, target, view(X, :, 1)), :, 1)
    return _projective_matrix(M, blocks, source, target) * X
end

function _hom_on_projectives(N, dom, cod, dom_offsets, cod_offsets, C)
    return _projective_matrix(N, _hom_blocks(dom, cod, C), cod_offsets, dom_offsets)
end

# Hom(M, I_u) = M(u)*. For I_u -> I_v with v <= u the same
# coefficient now acts by M(v <= u)^T, from the u block to the v block.
function _hom_on_injectives(M, dom, cod, source, target, C)
    return _dual_stalk_matrix(M, _hom_blocks(dom, cod, C), source, target)
end

function _dual_stalk_matrix(M, blocks, source, target)
    return copy(transpose(_projective_matrix(M, blocks, target, source)))
end

function _tensor_on_projectives(R::PModule{K}, dom, cod, source, target, C::AbstractMatrix{K};
                                cache=nothing) where {K}
    # Hyper-Tor can request a component on its own and then in the whole
    # map. Reuse the evaluated matrix for that Hom system and those inputs.
    if cache === nothing
        return _projective_matrix(R, _tensor_blocks(dom, cod, C), source, target)
    end
    owners = (R, dom, cod, source, target, C)
    key = map(objectid, owners)
    result = _cache_lookup(cache, cache.tensor, key, owners)
    result === nothing || return result
    result = _projective_matrix(R, _tensor_blocks(dom, cod, C), source, target)
    return _cache_store_or_get!(cache, cache.tensor, key, result, owners)
end

# A resolution with L differentials contributes L+1 terms. Projective
# differentials run from i+1 to i and injective ones from i to i+1.
function _evaluate_resolution(apply, res::ProjectiveResolution{K}, M::PModule{K}, L::Int;
                              threads::Bool) where {K}
    0 <= L < length(res.Pmods) || throw(ArgumentError("maxlen exceeds the supplied projective resolution"))
    return _evaluate_resolution(res.gens, M, L; threads) do i, offsets
        apply(M, res.gens[i+1], res.gens[i], offsets[i+1], offsets[i], res.d_mat[i])
    end
end

function _evaluate_resolution(differential, gens, M::PModule{K}, L::Int; threads::Bool) where {K}
    offsets = [_block_offsets_for_gens(M, gens[i]) for i in 1:L+1]
    maps = Vector{SparseMatrixCSC{K,Int}}(undef, L)
    _foreach_workchunk(L; threads) do indices, _
        for i in indices
            maps[i] = differential(i, offsets)
        end
    end
    return last.(offsets), offsets, maps
end

# In the other argument, a module morphism acts separately at each
# generator. A total complex may attach a sign to the entire map.
function _append_summands!(I, J, V, f::PMorphism{K}, gens, source, target; scale=one(K)) where {K}
    for (i, u) in enumerate(gens)
        _append_scaled_triplets!(I, J, V, f.comps[u], target[i], source[i]; scale)
    end
    return nothing
end

function _map_on_summands(f::PMorphism{K}, gens, source, target; scale::K=one(K)) where {K}
    I, J, V = Int[], Int[], K[]
    _append_summands!(I, J, V, f, gens, source, target; scale)
    return sparse(I, J, V, target[end], source[end])
end

# Resolution degree q indexes the first axis here. The caller chooses its
# order: q increases for Hom and decreases for tensor. Precomposition on
# the complex reverses its terms and takes the transpose on each stalk.
_resolution_block(::ProjectiveResolution, M, blocks, source, target) =
    _projective_matrix(M, blocks, source, target)
_resolution_block(::InjectiveResolution, M, blocks, source, target) =
    _dual_stalk_matrix(M, blocks, source, target)

_complex_block(::ProjectiveResolution, f::PMorphism{K}, gens, source, target; scale=one(K)) where {K} =
    _map_on_summands(f, gens, source, target; scale)
_complex_block(::InjectiveResolution, f::PMorphism{K}, gens, source, target; scale=one(K)) where {K} =
    _precompose_injective(f, gens, target, source; scale)

function _precompose_injective(f::PMorphism{K}, gens, dom, cod; scale=one(K)) where {K}
    return copy(transpose(_map_on_summands(f, gens, dom, cod; scale)))
end

_resolution_offsets(res, degrees, terms) =
    [_block_offsets_for_gens(M, res.gens[q+1]) for q in degrees, M in terms]

# Prepare each resolution map once, then evaluate it on every complex term.
# The sign belongs to the complex differential in all three constructions.
function _resolution_grid!(prepare, dres, dterms, res, degrees, terms::AbstractVector{<:PModule{K}},
                           diffs; threads::Bool) where {K}
    offsets = _resolution_offsets(res, degrees, terms)
    _foreach_workchunk(length(degrees); threads) do indices, _
        for i in indices
            q = degrees[i]
            sign = isodd(q) ? -one(K) : one(K)
            for j in eachindex(diffs)
                dterms[i,j] = _complex_block(res, diffs[j], res.gens[q+1],
                    offsets[i,j], offsets[i,j+1]; scale=sign)
            end
            i == length(degrees) && continue
            blocks = prepare(q)
            for j in eachindex(terms)
                dres[i,j] = _resolution_block(res, terms[j], blocks, offsets[i,j], offsets[i+1,j])
            end
        end
    end
    return offsets
end

function _tensor_grid!(dv, dh, res::ProjectiveResolution, terms, diffs; threads::Bool)
    degrees = length(res.gens)-1:-1:0
    return _resolution_grid!(dh, dv, res, degrees, terms, diffs; threads) do q
        _tensor_blocks(res.gens[q+1], res.gens[q], res.d_mat[q])
    end
end
