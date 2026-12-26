# Along a cover, one stalk's generators form a subsequence of the other's.
# Match whole blocks, since a vertex can contribute several generators.
function _coordinate_inclusion(::Type{K}, plan, smaller, larger) where {K}
    m, n = plan.dims[larger], plan.dims[smaller]
    blocks = _block_vertices(plan.active_sources, larger)
    rows = Int[]
    sizehint!(rows, n)
    pos = row = 1
    for u in _block_vertices(plan.active_sources, smaller)
        while pos <= length(blocks) && blocks[pos] < u
            row += plan.counts[blocks[pos]]
            pos += 1
        end
        pos <= length(blocks) && blocks[pos] == u || error("Missing generator block at vertex $larger")
        next = row + plan.counts[u]
        append!(rows, row:next-1)
        row = next
        pos += 1
    end
    return SparseMatrixCSC{K,Int}(m, n, collect(1:n+1), rows, fill(one(K), n))
end

# Upsets include the generators at u into those at v. Downsets project
# onto the generators at v by transposing the reverse inclusion.
_generator_edge(K, plan::_ProjectiveGeneratorPlan, u, v) = _coordinate_inclusion(K, plan, u, v)
_generator_edge(K, plan::_InjectiveGeneratorPlan, u, v) =
    copy(transpose(_coordinate_inclusion(K, plan, v, u)))

function _generator_module(M::PModule{K}, plan, cc; threaded=false) where {K}
    edges = _outgoing_cover_maps(SparseMatrixCSC{K,Int}, M.edge_maps.succs; threaded) do u, v, _
        _generator_edge(K, plan, u, v)
    end
    return _module_from_cover_maps(M, plan.dims, edges, cc; outgoing=true)
end

# Each block at v uses exactly one structure map. A projective generator
# travels from its base u to v. An injective coordinate travels from v to u.
_generator_pair(::_ProjectiveGeneratorPlan, u, v) = (u, v)
_generator_pair(::_InjectiveGeneratorPlan, u, v) = (v, u)

function _generator_components(M::PModule{K}, plan, coordinates, cc, memo, workspace, threaded) where {K}
    n = nvertices(M.Q)
    components = Vector{Matrix{K}}(undef, n)
    projective = plan isa _ProjectiveGeneratorPlan
    _foreach_workchunk(n; threads=threaded) do indices, slot
        pairs = workspace === nothing ? Tuple{Int,Int}[] : workspace.pairs[slot]
        maps = workspace === nothing ? Matrix{K}[] : workspace.maps[slot]
        for v in indices
            m, d = M.dims[v], plan.dims[v]
            A = components[v] = projective ? zeros(K, m, d) : zeros(K, d, m)
            isempty(A) && continue
            blocks = _block_vertices(plan.active_sources, v)
            empty!(pairs)
            for u in blocks
                pair = _generator_pair(plan, u, v)
                memo === nothing || _indicator_memo_get(memo, n, pair...) === nothing || continue
                push!(pairs, pair)
            end
            resize!(maps, length(pairs))
            map_leq_many!(maps, M, pairs; cache=cc)
            # Within a term, distinct v always yield disjoint pairs. Only
            # an explicit memo needs to store values beyond this stalk.
            if memo !== nothing
                for (i, (a, b)) in enumerate(pairs)
                    _indicator_memo_set!(memo, n, a, b, maps[i])
                end
            end
            start = 1
            for (i, u) in enumerate(blocks)
                B = memo === nothing ? maps[i] :
                    _indicator_memo_get(memo, n, _generator_pair(plan, u, v)...)::Matrix{K}
                if projective
                    start = _gather_selected_columns!(A, start, B, coordinates[u])
                else
                    stop = start + plan.counts[u] - 1
                    mul!(view(A, start:stop, :), coordinates[u], B)
                    start = stop + 1
                end
            end
        end
    end
    return components
end

# Evaluate a map, or an entry of a composite, at a single stalk.
@inline _entry(f::PMorphism, v, i, j) = f.comps[v][i, j]

@inline function _entry(factors::Tuple, v, i, j)
    left, right = factors
    A, B = left.comps[v], right.comps[v]
    value = zero(eltype(A))
    @inbounds for k in axes(A, 2)
        value += A[i, k] * B[k, j]
    end
    return value
end

# Read a projective generator at its source and an injective generator at
# its target. This determines which index of the stalk map comes first.
@inline _generator_entry(::_ProjectiveGeneratorPlan, f, v, i, j) = _entry(f, v, j, i)
@inline _generator_entry(::_InjectiveGeneratorPlan, f, v, i, j) = _entry(f, v, i, j)

function _generator_rows!(I, J, V, rows, cols, f, v)
    sources = cols.active_sources
    first_col = 1
    @inbounds for u in _block_vertices(sources, v)
        for j in 0:cols.counts[u]-1, i in 0:rows.counts[v]-1
            value = _generator_entry(rows, f, v, rows.self_starts[v] + i, first_col + j)
            if !iszero(value)
                push!(I, rows.gid_starts[v] + i)
                push!(J, cols.gid_starts[u] + j)
                push!(V, value)
            end
        end
        first_col += cols.counts[u]
    end
end

# Indicator differentials index the new summands by rows. Ordinary
# projective and fringe matrices index the same source summands by columns.
function _generator_matrix(rows, cols, f, ws; threads=false, transpose_result=false)
    vertices = rows.active_vertices
    empty!(ws.I)
    empty!(ws.J)
    empty!(ws.V)
    if threads && Threads.nthreads() > 1 && length(vertices) > 1
        _foreach_workchunk(length(vertices); threads=true) do indices, slot
            I = empty!(ws.I_chunks[slot])
            J = empty!(ws.J_chunks[slot])
            V = empty!(ws.V_chunks[slot])
            for i in indices
                _generator_rows!(I, J, V, rows, cols, f, vertices[i])
            end
        end
        for slot in 1:min(length(vertices), Threads.nthreads())
            append!(ws.I, ws.I_chunks[slot])
            append!(ws.J, ws.J_chunks[slot])
            append!(ws.V, ws.V_chunks[slot])
        end
    else
        for v in vertices
            _generator_rows!(ws.I, ws.J, ws.V, rows, cols, f, v)
        end
    end
    return _sparse_from_workspace!(ws, _generator_total(rows), _generator_total(cols); transpose_result)
end

function _indicator_differential(previous, step, work)
    return _generator_matrix(step.plan, previous, (step.left, step.right), work.ws;
                             threads=work.threads)
end
