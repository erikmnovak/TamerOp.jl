struct _PackedIntLists
    ptr::Vector{Int}
    data::Vector{Int}
end


_block_vertices(p::_PackedIntLists, v) = view(p.data, p.ptr[v]:p.ptr[v+1]-1)

# Summands have one global order, by vertex and then by local generator.
# At a stalk we keep the subsequence of blocks whose supports contain it.
# Only projective generators need the original column indices of the cover.
struct _GeneratorPlan{C}
    counts::Vector{Int}
    gid_starts::Vector{Int}
    active_vertices::Vector{Int}
    active_sources::_PackedIntLists
    dims::Vector{Int}
    self_starts::Vector{Int}
    chosen_cols::C
end

const _ProjectiveGeneratorPlan = _GeneratorPlan{Vector{Vector{Int}}}
const _InjectiveGeneratorPlan = _GeneratorPlan{Nothing}

function _active_blocks(support, P, counts, vertices)
    n = length(counts)
    dims = zeros(Int, n)
    ptr = zeros(Int, n + 1)
    ptr[1] = 1
    for u in vertices
        for v in support(P, u)
            dims[v] += counts[u]
            ptr[v + 1] += 1
        end
    end
    cumsum!(ptr, ptr)

    # Accumulate local positions in the same order as the global blocks.
    pos = copy(ptr)
    data = Vector{Int}(undef, ptr[end] - 1)
    for u in vertices
        for v in support(P, u)
            data[pos[v]] = u
            pos[v] += 1
        end
    end
    return dims, _PackedIntLists(ptr, data)
end

_projective_plan(P, columns) = _generator_plan(upset_indices, P, length.(columns), columns)
_injective_plan(P, counts) = _generator_plan(downset_indices, P, counts, nothing)

function _generator_plan(support, P, counts, chosen_cols)
    vertices = _nonzero_dim_vertices(counts)
    starts = [1; counts]
    cumsum!(starts, starts)
    dims, sources = _active_blocks(support, P, counts, vertices)
    # Position of the distinguished block in its own stalk. Vertex numbers
    # need not follow the order on P, so the block can be in the middle.
    self = ones(Int, length(counts))
    for v in vertices
        for u in _block_vertices(sources, v)
            u == v && break
            self[v] += counts[u]
        end
    end
    return _GeneratorPlan(counts, starts, vertices, sources, dims, self, chosen_cols)
end

_generator_total(plan::_GeneratorPlan) = last(plan.gid_starts) - 1

# Expand each nonempty block once, whether the consumer needs a base vertex
# or the principal indicator it represents. Preserve the type for zero terms.
function _generator_labels(label, ::Type{T}, plan::_GeneratorPlan) where {T}
    result = Vector{T}(undef, _generator_total(plan))
    for v in plan.active_vertices
        ids = plan.gid_starts[v]:(plan.gid_starts[v+1] - 1)
        fill!(view(result, ids), label(v))
    end
    return result
end

_generator_bases(plan::_GeneratorPlan) = _generator_labels(identity, Int, plan)

_principal_upsets_from_plan(P::PT, plan::_ProjectiveGeneratorPlan) where {PT<:AbstractPoset} =
    _generator_labels(v -> principal_upset(P, v), Upset{PT}, plan)

_principal_downsets_from_plan(P::PT, plan::_InjectiveGeneratorPlan) where {PT<:AbstractPoset} =
    _generator_labels(v -> principal_downset(P, v), Downset{PT}, plan)

# Projective labels name the chosen columns of the original stalk.
# Injective labels count the socle generators at a vertex from one.
struct _GeneratorBlock{I<:AbstractVector{Int}} <: AbstractVector{Tuple{Int,Int}}
    vertex::Int
    indices::I
end

Base.IndexStyle(::Type{<:_GeneratorBlock}) = IndexLinear()
Base.size(block::_GeneratorBlock) = size(block.indices)
Base.getindex(block::_GeneratorBlock, i::Int) = (block.vertex, block.indices[i])

"""
    ProjectiveGenerators

The generator labels of a projective cover. For each vertex `v`, `gens[v]`
lists the pairs `(v, j)` for the columns chosen in the stalk at `v`.
Use [`generator_blocks`](@ref) for the multiplicities and
[`materialize_generators`](@ref) for a copy of all labels.
"""
struct ProjectiveGenerators <: AbstractVector{_GeneratorBlock{Vector{Int}}}
    plan::_ProjectiveGeneratorPlan
end

"""
    InjectiveGenerators

The generator labels of an injective hull. For each vertex `v`, `gens[v]`
lists `(v, j)` for each basis vector of the socle at `v`, in basis order.
Use [`generator_blocks`](@ref) for the multiplicities and
[`materialize_generators`](@ref) for a copy of all labels.
"""
struct InjectiveGenerators <: AbstractVector{_GeneratorBlock{Base.OneTo{Int}}}
    plan::_InjectiveGeneratorPlan
end

const _GeneratorViews = Union{ProjectiveGenerators,InjectiveGenerators}

Base.IndexStyle(::Type{<:_GeneratorViews}) = IndexLinear()
Base.size(gens::_GeneratorViews) = size(gens.plan.counts)
Base.getindex(gens::ProjectiveGenerators, v::Int) = _GeneratorBlock(v, gens.plan.chosen_cols[v])
Base.getindex(gens::InjectiveGenerators, v::Int) = _GeneratorBlock(v, Base.OneTo(gens.plan.counts[v]))
