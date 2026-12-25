# Fenc target graphs, compact assignments and explicit diagrams.
function _fenc_declared(io, validation)
    line = _fenc_record(io)
    tokens = _fringe_words(line,"vertices")
    vertices = length(tokens)==1 && occursin(r"^[0-9]+$",only(tokens)) ?
        _fringe_nat(only(tokens)) : _fringe_list(line,"vertices")
    rel = _fenc_record(io)
    words = _fringe_words(rel,"relations")
    generated = words == ["generated"]
    records = String[generated ? "relations 0" : rel]
    if !generated && length(words)==1 && first(words)!="chain"
        for _ in 1:_fringe_nat(only(words))
            push!(records,_fenc_record(io))
        end
    end
    decl = _FringeOrder(vertices,records)
    return decl, _fringe_order(decl,validation), generated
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

function _fenc_assignments!(io,Q,P,generated,lists,strict)
    while true
        line = _fenc_record(io)
        stage = first(split(line)) == "through"
        if stage
            n = _fringe_nat(_fenc_tokens(line,2)[2])
            n > 0 || _encoding_error("through requires a positive count")
            T = _sparse_order(n)
            line = _fenc_record(io)
        else
            T = P
        end
        labels = _fenc_assignment(line,"labels",Q.n,T)
        push!(lists,labels)
        if strict
            _project_assignment!(T, Q, labels, stage || generated)
            stage && _fringe_acyclic(T)
        end
        stage || return
        Q = T
    end
end

function _fenc_cases!(io,P,generated,params,source,cases,strict)
    vars = _fringe_parameters(params)
    for i in 1:_fenc_count(io,"cases")
        m = match(r"^case[ \t]+([^ \t=]+)[ \t]*=[ \t]*(.+)$",_fenc_record(io))
        isnothing(m) && _encoding_error("invalid case record")
        push!(cases,_RegionCase(_fringe_vertex(P,m[1]),m[2],_fringe_formula(m[2],"case $i",vars,false)))
    end
    if strict
        predicates = [c.predicate for c in cases]
        labels = [c.label for c in cases]
        _project_regions!(P, source, predicates, labels, generated)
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
function _fenc_fringe(io,F,decl,validation)
    header = (; field=F, domain=:finite, parameters=String[], order=decl, language=:Finite)
    doc = _read_fringe_body(io, header, _fringe_record(io))
    spec = _fringe_checked(doc,validation)
    # Families and repetitions have been resolved to indices in the region
    # table. Only the matrix and this table participate in diagram queries.
    return _fringe_diagram(doc, spec)
end
