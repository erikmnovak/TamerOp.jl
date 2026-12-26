# Recover one identification in the quotient bases. The general validator
# has checked every step inside a fiber, including steps omitted from the file.
function _fiber_route(I::_ComponentGrid, p, root)
    label = I.cells[p...]
    parent = Dict(p => p)
    queue = _Cell[p]
    for u in queue
        u == root && break
        i,j = u
        for v in ((i-1,j),(i+1,j),(i,j-1),(i,j+1))
            checkbounds(Bool,I.cells,v...) && I.cells[v...] == label || continue
            haskey(parent,v) && continue
            parent[v] = u
            push!(queue,v)
        end
    end
    route = _Cell[root]
    while last(route) != p
        push!(route,parent[last(route)])
    end
    return reverse!(route)
end

"""
    cell_transport(doc, (i,j))
    cell_transport(enc, (i,j))

For a validated planar quotient, return `(representative, matrix)`. The
matrix takes column vectors in the quotient basis of cell `(i,j)` to the
basis of its representative. Cell indices start at one and follow the
coordinate orders of the file. The argument is a cell, not a grade.
Unlike a structure map on labels this identification can be nonidentity
inside a single fiber. No full target diagram is needed.
"""
function cell_transport(d::_Presentation, cell)
    _require_validated(d)
    d.diagram === :quotient || _unsupported("cell transport requires a planar quotient")
    cell isa Union{Tuple,AbstractVector} && length(cell)==2 &&
        all(i -> cell[i] isa Integer && !(cell[i] isa Bool) &&
            1 <= cell[i] <= d.axes[i].size, 1:2) || _encoding_error("invalid cell indices")
    p = (Int(cell[1]),Int(cell[2]))
    r = d.index === nothing ? p : _cell_representative(d.index,p)
    # In a convex fiber comparable endpoints suffice, even if the original
    # list of contractions connects them by a detour.
    route = if p == r
        _Cell[p]
    elseif _cell_leq(r,p)
        _Cell[p,r]
    elseif d.index isa _MatchedGrid
        _collapse_route(d.index,p,r,true)
    else
        _fiber_route(d.index,p,r)
    end
    return (representative=r, matrix=_route_map(d,route))
end
function cell_transport(enc::EncodingResult, cell)
    doc = _original_model(enc)
    doc === nothing && _unsupported("cell transport requires the original quotient encoding")
    return cell_transport(doc,cell)
end
