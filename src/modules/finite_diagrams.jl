# Limits and colimits of finite diagrams of vector spaces. Vertices are
# positions in the diagram. Several positions may have the same ambient label.

# Write B = basis and let S select the indicated rows. Then S*B = I.
# For a limit, E = B and D = S. For a colimit, E = S' and D = B'.
# In both cases E gives representatives in the direct sum and D reads
# coordinates. The selector needs only one index per coordinate.
struct _DiagramCoordinates{K}
    offsets::Vector{Int}
    basis::Matrix{K}
    rows::Vector{Int}
end

_block_range(c::_DiagramCoordinates, i) = c.offsets[i]+1:c.offsets[i+1]

# For a limit impose A*x_u - x_v = 0. For a colimit use the dual
# arrow. The rows are then the transposed relations, up to sign.
_limit_arrow(u, v, A) = (u, v, A)
_colimit_arrow(u, v, A) = (v, u, transpose(A))

mutable struct _DiagramEquations{K}
    i::Vector{Int}
    j::Vector{Int}
    values::Vector{K}
    height::Int
end

function _append_arrow!(eq::_DiagramEquations{K}, offsets, u, v, A) where {K}
    _append_scaled_triplets!(eq.i, eq.j, eq.values, A, eq.height, offsets[u])
    for i in axes(A, 1)
        push!(eq.i, eq.height+i)
        push!(eq.j, offsets[v]+i)
        push!(eq.values, -one(K))
    end
    eq.height += size(A, 1)
end

function _diagram_kernel(offsets, equations)
    basis, rows = FieldLinAlg._kernel_with_free_rows(equations)
    return _DiagramCoordinates(offsets, basis, rows)
end

# Request one orientation for a Kan fiber or both for generalized rank.
# In particular a lazy diagram is queried only once per arrow.
function _diagram_coordinates(::Type{K}, offsets, arrows, orientations::Vararg{Any,N}) where {K,N}
    systems = map(_ -> _DiagramEquations(Int[], Int[], K[], 0), orientations)
    for (u, v, A) in arrows
        foreach(systems, orientations) do eq, orient
            _append_arrow!(eq, offsets, orient(u, v, A)...)
        end
    end
    return map(systems) do eq
        _diagram_kernel(offsets, sparse(eq.i, eq.j, eq.values, eq.height, last(offsets)))
    end
end
