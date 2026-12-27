# Space, map and rank queries in the label coordinates of the diagram.
function _fringe_diagram_rank(data,a,b)
    return _fringe_selected_rank(data, _fringe_selection(data.spec, a, b)...)
end

# Use the first independent columns in file order. In reduced echelon
# form the pivot columns are unit vectors, so the nonzero rows express
# every active column in this basis. The indices in free are global.
function _fringe_basis(data::_FringeDiagram{K}, a) where {K}
    spec,A = data.spec,data.matrix
    flags = _fringe_bits(spec,a)
    active = flags[spec.cols]
    rows = flags[spec.rows]
    if A isa _FringeMatrix
        if A.form === :constant
            nonzero = !iszero(only(A.values)) && any(rows) && any(active)
            free = nonzero ? Int[findfirst(active)] : Int[]
            # Every active column has the same image.
            return (;active,free,projection=ones(K,length(free),count(active)))
        end
        free = Int[i for i in 1:min(size(A)...) if active[i] && rows[i] && !iszero(A[i,i])]
        return (;active,free,projection=nothing)
    end
    cols = findall(active)
    if !any(rows) || isempty(cols)
        return (;active,free=Int[],projection=zeros(K,0,length(cols)))
    end
    R,pivots = FieldLinAlg.rref(Matrix(A[findall(rows),cols]))
    free = cols[collect(Int,pivots)]
    return (;active,free,projection=view(R,1:length(free),:))
end

# Projection sends a basis column to that same column in the destination
# presentation. Its coordinates are already available from row reduction.
function _fringe_map(data::_FringeDiagram{K}, a, b) where {K}
    A = data.matrix
    if A isa _FringeMatrix && A.form === :constant
        n = _fringe_diagram_rank(data,a,a)
        m = _fringe_diagram_rank(data,b,b)
        return _FringeMatrix((m,n),:constant,[one(K)])
    end
    src = _fringe_basis(data,a)
    dst = _fringe_basis(data,b)
    dst.projection === nothing && return _interval_arrow(K,src.free,dst.free)
    cols = findall(dst.active)
    return dst.projection[:,searchsortedfirst.(Ref(cols),src.free)]
end

# Dispatch on the diagram after resolving the label. Only a quotient needs
# the cell index to recover the space at a representative.
_label_dimension(d, a) = _diagram_dimension(d.data, d, a)
_diagram_dimension(C::_ConstantDiagram, d, a) = C.dimension
_diagram_dimension(C::_CoverDiagram, d, a) = C.dims[a]
_diagram_dimension(H::_FringeDiagram, d, a) = _fringe_diagram_rank(H, a, a)
function _diagram_dimension(q::_QuotientPresentation, d, a)
    cell = _label_cell(d, a)
    return _quotient_rank(q, cell, cell)
end

"""Dimension at a Fenc target label in the notation of the file."""
Modules.dim_at(d::_Presentation,a) = _encoding_call(() -> _label_dimension(_require_validated(d),_checked_label(d,a)))

function _path_product(adj,maps,a,b)
    haskey(maps,(a,b)) && return maps[(a,b)]
    parent=Dict(a=>a)
    todo=[a]
    for i in todo
        for j in adj[i]
            haskey(parent,j) && continue
            parent[j]=i
            if j==b
                C=maps[(i,j)]
                while i!=a
                    C=_multiply_maps(C,maps[(parent[i],i)])
                    i=parent[i]
                end
                return C
            end
            push!(todo,j)
        end
    end
    _encoding_error("no directed path between labels")
end
function _route_map(d,route)
    length(route) == 1 && return _identity_map(d.field,_quotient_rank(d.data,first(route),first(route)))
    C = nothing
    for k in 2:length(route)
        p,q = route[k-1],route[k]
        M = _cell_leq(p,q) ? _quotient_map(d.data,p,q) :
            _inverse_map(_quotient_map(d.data,q,p))
        C = C === nothing ? M : M*C
    end
    return C
end

function _label_map(d, a, b)
    a == b && return _identity_map(d.field, _label_dimension(d, a))
    # On a matched grid the search also supplies the zigzag needed for
    # transport. Reuse it instead of traversing the order twice.
    if d.index isa _MatchedGrid
        return _route_map(d, _collapse_route(d.index, a, b, true))
    end
    _label_leq(d, a, b) || _encoding_error("expected ordered target labels")
    return _diagram_map(d.data, d, a, b)
end

_diagram_map(C::_ConstantDiagram, d, a, b) = _identity_map(C.field, C.dimension)
_diagram_map(H::_FringeDiagram, d, a, b) = _fringe_map(H, a, b)
function _diagram_map(C::_CoverDiagram, d, a, b)
    m, n = C.dims[b], C.dims[a]
    min(m,n) == 0 && return zeros(coeff_type(d.field), m, n)
    return _path_product(C.adj, C.maps, a, b)
end
function _diagram_map(q::_QuotientPresentation, d, a, b)
    I = d.index
    if I isa _ComponentGrid
        return _path_product(I.graph.succ, I.maps, I.ids[a], I.ids[b])
    end
    return _quotient_map(q, _label_cell(d,a), _label_cell(d,b))
end

"""Map on target labels `source` and `target`, or on two ordered source grades `x, y`."""
function Modules.structure_map(d::_Presentation;source,target)
    return _encoding_call(() -> _label_map(_require_validated(d),_checked_label(d,source),_checked_label(d,target)))
end
function _source_rank(d,x,y)
    u,v = _ordered_grades(d,x,y)
    if d.diagram === :quotient
        # Transport within either fiber is invertible and preserves rank.
        cell(p) = ntuple(i -> _cell_index(d,i,p[i]),2)
        return _quotient_rank(d.data,cell(u),cell(v))
    end
    return _target_rank(d,_locate_label(d,u),_locate_label(d,v))
end
function _target_rank(d,a,b)
    a == b && return _label_dimension(d,a)
    if d.diagram === :fringe
        _label_leq(d,a,b) || _encoding_error("expected ordered target labels")
        return _fringe_diagram_rank(d.data,a,b)
    end
    if d.diagram === :quotient
        u,v = _label_cell(d,a),_label_cell(d,b)
        _cell_leq(u,v) && return _quotient_rank(d.data,u,v)
    end
    return _matrix_rank(_label_map(d,a,b))
end
Modules.structure_map(d::_Presentation,x,y) = _encoding_call(() -> _label_map(d,_label_pair(d,x,y)...))

function _matrix_rank(M)
    M isa _FringeMatrix && return M.form===:constant ? Int(!iszero(only(M.values)) && all(>(0),size(M))) :
        M.form===:identity ? size(M,1) : count(!iszero,M.values)
    return isempty(M) ? 0 : FieldLinAlg.rank(M)
end

function _vertex_rank(M::_CompactDiagram, a::Int, b::Int)
    return _target_rank(M.model, _endpoint_labels(M,a,b)...)
end

# A retained fringe can use different bases. Verify the dimensions and
# ranks on covers without materializing the encoded module.
function _check_retained_fringe(enc, data::_FringeDiagram)
    FiniteFringe._result_posets_equal(enc.P,_fringe_poset(data.spec.order)) ||
        throw(ArgumentError("the retained presentation and diagram have different labelled orders"))
    for v in 1:nvertices(enc.P)
        _fringe_diagram_rank(data,v,v) == Modules.dim_at(enc.M,v) ||
            throw(ArgumentError("retained presentation disagrees with the dimension at vertex $v"))
    end
    for (u,v) in FiniteFringe.cover_edges(enc.P)
        _fringe_diagram_rank(data,u,v) == _vertex_rank(enc.M, u, v) ||
            throw(ArgumentError("retained presentation disagrees with the rank on cover $u to $v"))
    end
    return nothing
end
