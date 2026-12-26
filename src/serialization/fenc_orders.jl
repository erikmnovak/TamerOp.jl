# Fenc target graphs, compact assignments and explicit diagrams.
function _fenc_declared(io, validation)
    decl, generated = _read_order_records(io; allow_generated=true)
    return _fringe_order(decl, validation), generated
end

function _fenc_declaration(vertices, P)
    name(i) = vertices isa Int ? string(i) : vertices[i]
    edges = String[]
    for a in sort!(collect(keys(P.succ))), b in sort!(unique(P.succ[a]))
        push!(edges,"$(name(a)) $(name(b))")
    end
    pushfirst!(edges,"relations $(length(edges))")
    return _FringeOrder(vertices,edges)
end

# A through count bounds the labels of this table and gives the size of
# the next one. The classifier checks the first table against its source.
function _fenc_assignments!(io, order, lists)
    expected = nothing
    while true
        line = _fenc_record(io)
        if first(split(line)) != "through"
            push!(lists, _fenc_assignment(line, "labels", expected, order))
            return
        end
        n = _fringe_nat(_fenc_tokens(line, 2)[2])
        n > 0 || _encoding_error("through requires a positive count")
        push!(lists, _fenc_assignment(_fenc_record(io), "labels", expected, _sparse_order(n)))
        expected = n
    end
end

function _fenc_cases!(io, order, params, cases)
    vars = _fringe_parameters(params)
    for i in 1:_fenc_count(io, "cases")
        m = match(r"^case[ \t]+([^ \t=]+)[ \t]*=[ \t]*(.+)$", _fenc_record(io))
        isnothing(m) && _encoding_error("invalid case record")
        push!(cases, _RegionCase(_fringe_vertex(order, m[1]), m[2],
                                 _fringe_formula(m[2], "case $i", vars, false)))
    end
end

function _fenc_matrices(io,F,P,strict)
    dims = _fenc_assignment(_fenc_record(io),"dimensions",P.n,nothing)
    maps = Dict{_Cell,AbstractMatrix{coeff_type(F)}}()
    for _ in 1:_fenc_count(io,"maps")
        tag,u,v = _fenc_tokens(_fenc_record(io),3)
        tag=="map" || _encoding_error("expected map")
        a,b = _fringe_vertex(P,u), _fringe_vertex(P,v)
        haskey(maps,(a,b)) && _encoding_error("repeated map")
        dims[a]>0 && dims[b]>0 || _encoding_error("omit maps incident to a zero space")
        words = _fringe_words(_fenc_record(io),"matrix")
        maps[(a,b)] = _fringe_matrix_body(io,F,dims[b],dims[a],words)
    end
    return _matrix_diagram(F, P, dims, maps; strict)
end

_fenc_field(F) = F isa QQField ? "field Q" : "field Fp $(F.p)"
function _fenc_write_order(io,o)
    vertices = o.vertices isa Int ? o.vertices : isempty(o.vertices) ? "()" : join(o.vertices,' ')
    println(io,"vertices ",vertices)
    for rel in o.relations
        println(io,rel)
    end
end

# Resolve the embedded Fringe on the classifier's actual target. Rebuilding
# a second graph from relation strings would duplicate validation and storage.
function _fenc_fringe(io, F, order, strict)
    d = _fringe_body(io, F, order.n, order.labels === nothing, _fringe_record(io))
    _fringe_check_matrix(d.matrix)
    spec = _fringe_finite_spec(d, order)
    strict && _fringe_discrete_checks(d, spec)
    return _fringe_diagram(d, spec)
end
