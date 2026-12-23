# Generator coordinates for a quotient or the image of a Fringe matrix.
# Use the input presentation first, then follow the retained basis changes.
const _PresentedEncoding = Union{FencDocument,EncodingResult,EncodingIdentification}

_has_generators(d) = d !== nothing && d.diagram in (:quotient,:fringe)

# A standalone file can recover the original columns after a canonical
# reduction. An arbitrary identification can mix or replace the generators.
function _keeps_generators(e)
    s = e.link
    s.mode === :quotient && return true
    a,b = _original_fenc(s.previous),_original_fenc(e)
    _has_generators(a) && _has_generators(b) || return false
    # Identical records retain the original columns only when transport
    # acts as the identity in those bases.
    matrices = get(s.witness,:grades,get(s.witness,:bases,()))
    all(_identity_arrow,matrices) || return false
    _same_records(a,b,_FENC_MAX_CELLS) && return true
    s.mode === :coarsening && isempty(s.witness) && a.diagram === b.diagram === :fringe ||
        return false
    x,y = s.reversed ? (b,a) : (a,b)
    blocks = _fringe_blocks(x)
    blocks !== nothing && blocks.vertices == _fenc_size(y) || return false
    # A verified coarsening can also lead to a different presentation
    # of the same diagram. Check the columns in file order without
    # regenerating the entire table or serializing either endpoint.
    p,q = x.data.spec,y.data.spec
    p.rows == q.rows && p.cols == q.cols &&
        _fenc_same_map(x.data.doc.matrix,y.data.doc.matrix) || return false
    return all(r.kind === t.kind && _block_generators(blocks.labels,r) == t.generators
               for (r,t) in zip(p.exprs,q.exprs))
end

function _saving_requirements(enc)
    d = _original_fenc(enc)
    root = enc
    canonical = true
    while root.link isa _EncodingStep
        canonical = canonical && _keeps_generators(root)
        root = root.link.previous
    end
    generators = _has_generators(_original_fenc(root))
    original = generators && canonical && _has_generators(d)
    steps = enc.link !== nothing
    quotient = d !== nothing && d.diagram === :quotient
    implicit_step = quotient && d.target === :image
    return (;generator_coordinates=generators,
        fenc=(;generator_coordinates=original,quotient,
              cell_transport=implicit_step,retains_steps=false),
        companion=(;generator_coordinates=generators,retains_steps=steps || implicit_step),
        companion_for_coordinates=generators && !original,companion_for_steps=steps)
end

function _generator_context(obj,x)
    t = if obj isa EncodingIdentification
        obj
    elseif obj isa EncodingResult && obj.link !== nothing
        identification(obj)
    end
    src = t === nothing ? obj : identification_source(t)
    d = _comparison_file(src)
    _has_generators(d) ||
        _fenc_limit("generator coordinates require a retained quotient or Fringe presentation")
    _fenc_ready(d)
    cell = _fenc_call() do
        d.diagram === :quotient ? _cell_coordinates(d,x) : _fenc_locate(d,_fenc_point(d,x))
    end
    return (;doc=d,cell,path=t)
end

"""
    active_generators(enc, x)

Return the original generator indices present at grade `x` in file order.
For a quotient, include generators eliminated by relations. For a Fringe
presentation, include all active columns, even those whose images vanish.
Accept a Fenc document, an encoding retaining the presentation, or an
identification starting at such an encoding.
"""
function active_generators(obj::_PresentedEncoding,x)
    c = _generator_context(obj,x)
    if c.doc.diagram === :fringe
        spec = c.doc.data.spec
        return findall(_fringe_bits(spec,c.cell)[spec.cols])
    end
    return findall(b -> _fenc_below(b,c.cell),c.doc.data.births)
end

"""
    active_relations(enc, x)

Return the indices of the original quotient relations present at grade `x`
in file order. This includes zero and dependent relations. A Fringe matrix
specifies its kernel implicitly and has no list of relations.
"""
function active_relations(obj::_PresentedEncoding,x)
    c = _generator_context(obj,x)
    c.doc.diagram === :quotient || _fenc_limit("only a quotient has explicit relations")
    return findall(b -> _fenc_below(b,c.cell),c.doc.data.relations)
end

function _generator_basis(obj,x)
    c = _generator_context(obj,x)
    d = c.doc
    b = if d.diagram === :fringe
        _fenc_fringe_basis(d.field,d.data,c.cell)
    else
        active = map(g -> _fenc_below(g,c.cell),d.data.births)
        (;active,_fenc_basis(d.data,c.cell)...)
    end
    B = d.classifier === :collapse ? cell_transport(d,c.cell).matrix :
        _fenc_identity(d.field,length(b.free))
    if c.path !== nothing
        B = _fenc_product(identification_matrix(c.path,x),B)
    end
    return (;field=d.field,b...,B)
end

function _generator_vector(F,v,n)
    length(v) == n || throw(DimensionMismatch("expected $n coordinates"))
    K = coeff_type(F)
    all(x -> x isa Union{Integer,Rational,K},v) ||
        _fenc_error("use exact coefficients in the presentation field")
    return K[_fenc_coefficient(F,x) for x in v]
end

function _apply_change(B,v)
    B isa _FringeMatrix && B.form === :identity && return v
    return B*v
end

"""
    coordinates(enc, x, v)

Express a linear combination of presentation generators at grade `x` in
the encoded basis. Use one entry per original generator. Entries for
generators absent at `x` must vanish in the field. For a Fringe presentation
compute the coordinates of the image of the combination in the first
independent columns. For a quotient reduce by the active relations.
Then apply all retained changes of basis.
"""
function coordinates(obj::_PresentedEncoding,x,v::AbstractVector)
    c = _generator_basis(obj,x)
    u = _generator_vector(c.field,v,length(c.active))
    for i in eachindex(u)
        c.active[i] || iszero(u[i]) || _fenc_error("generator $i is absent at this grade")
    end
    w = if haskey(c,:projection)
        c.projection === nothing ? u[c.free] : c.projection*u[c.active]
    else
        terms = Dict{Int,eltype(u)}(i=>u[i] for i in eachindex(u) if !iszero(u[i]))
        _fenc_reduce!(terms,c.pivots)
        eltype(u)[get(terms,i,zero(eltype(u))) for i in c.free]
    end
    return _apply_change(c.B,w)
end

"""
    representative(enc, x, w)

Lift coordinates in the encoded space at grade `x` to a vector in the
original generators. A quotient uses nonpivot generators. A Fringe
presentation uses the first independent active columns. Two lifts differ
by active relations or by a vector in the kernel of the active matrix.
"""
function representative(obj::_PresentedEncoding,x,w::AbstractVector)
    c = _generator_basis(obj,x)
    u = _generator_vector(c.field,w,length(c.free))
    v = zeros(eltype(u),length(c.active))
    v[c.free] = _apply_change(_transport_inverse(c.field,c.B),u)
    return v
end

"""
    basis(enc, x)

Return a matrix with one row per original generator and one column per
encoded basis vector at grade `x`. Each column is its chosen representative
in the original presentation. After a contraction the columns include the
inverse change of basis from the representative cell.
"""
function basis(obj::_PresentedEncoding,x)
    c = _generator_basis(obj,x)
    n = length(c.free)
    lift = sparse(c.free,1:n,ones(coeff_type(c.field),n),length(c.active),n)
    return _fenc_product(lift,_transport_inverse(c.field,c.B))
end
