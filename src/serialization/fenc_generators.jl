# Generator coordinates for a planar quotient. Projection first reduces
# modulo the active relations, then transports to the requested basis.
const _PresentedEncoding = Union{FencDocument,EncodingResult,EncodingIdentification}

_has_generators(d) = d !== nothing && d.diagram === :quotient

# A Fenc file keeps the last diagram. Only a quotient supplies the
# generator coordinates on its own. An arbitrary intervening change of
# basis needs the original endpoint and the maps in the companion.
function _saving_requirements(enc)
    d = _original_fenc(enc)
    root = enc
    canonical = true
    while root.link isa _EncodingStep
        canonical &= root.link.mode === :quotient
        root = root.link.previous
    end
    generators = _has_generators(_original_fenc(root))
    original = generators && canonical && _has_generators(d)
    steps = enc.link !== nothing
    implicit_step = _has_generators(d) && d.target === :image
    return (;generator_coordinates=generators,
        fenc=(;generator_coordinates=original,quotient=_has_generators(d),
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
        _fenc_limit("generator coordinates require a retained planar quotient presentation")
    return (;doc=_fenc_ready(d),cell=_cell_coordinates(d,x),path=t)
end

"""
    active_generators(enc, x)

Return the original generator indices present at grade `x`, including those
eliminated by a relation. Accept a Fenc quotient, an encoding retaining
that presentation, or an identification starting at such an encoding.
"""
function active_generators(obj::_PresentedEncoding,x)
    c = _generator_context(obj,x)
    return findall(b -> _fenc_below(b,c.cell),c.doc.data.births)
end

"""
    active_relations(enc, x)

Return the indices of the original relations present at grade `x` in file
order. This includes zero and dependent relations.
"""
function active_relations(obj::_PresentedEncoding,x)
    c = _generator_context(obj,x)
    return findall(b -> _fenc_below(b,c.cell),c.doc.data.relations)
end

function _generator_basis(obj,x)
    c = _generator_context(obj,x)
    d = c.doc
    b = _fenc_basis(d.data,c.cell)
    B = d.classifier === :collapse ? cell_transport(d,c.cell).matrix :
        _fenc_identity(d.field,length(b.free))
    if c.path !== nothing
        B = _fenc_product(identification_matrix(c.path,x),B)
    end
    return (;field=d.field, births=d.data.births, cell=c.cell, b.free, b.pivots, B)
end

function _generator_vector(F,v,n)
    length(v) == n || throw(DimensionMismatch("expected $n coordinates"))
    K = coeff_type(F)
    all(x -> x isa Union{Integer,Rational,K},v) ||
        _fenc_error("use exact coefficients in the presentation field")
    return K[coerce(F,x) for x in v]
end

function _apply_change(B,v)
    B isa _FringeMatrix && B.form === :identity && return v
    return B*v
end

"""
    coordinates(enc, x, v)

Express a linear combination of presentation generators at grade `x` in
the encoded basis. Use one entry per original generator. Entries for
generators absent at `x` must vanish in the field. Reduction uses just
the active relations and follows all retained changes of basis.
"""
function coordinates(obj::_PresentedEncoding,x,v::AbstractVector)
    c = _generator_basis(obj,x)
    u = _generator_vector(c.field,v,length(c.births))
    terms = Dict{Int,eltype(u)}()
    for i in eachindex(u)
        iszero(u[i]) && continue
        _fenc_below(c.births[i],c.cell) || _fenc_error("generator $i is absent at this grade")
        terms[i] = u[i]
    end
    _fenc_reduce!(terms,c.pivots)
    w = eltype(u)[get(terms,i,zero(eltype(u))) for i in c.free]
    return _apply_change(c.B,w)
end

"""
    representative(enc, x, w)

Lift coordinates in the encoded space at grade `x` to a vector in the
original generators. The lift uses nonpivot generators in the cell at
`x`. Other representatives differ by combinations of active relations.
"""
function representative(obj::_PresentedEncoding,x,w::AbstractVector)
    c = _generator_basis(obj,x)
    u = _generator_vector(c.field,w,length(c.free))
    v = zeros(eltype(u),length(c.births))
    v[c.free] = _apply_change(_transport_inverse(c.field,c.B),u)
    return v
end

"""
    basis(enc, x)

Return a matrix with one row per original generator and one column per
encoded basis vector at grade `x`. Each column is its chosen representative
modulo the active relations. After a contraction the columns include the
inverse change of basis from the representative cell.
"""
function basis(obj::_PresentedEncoding,x)
    c = _generator_basis(obj,x)
    n = length(c.free)
    lift = sparse(c.free,1:n,ones(coeff_type(c.field),n),length(c.births),n)
    return _fenc_product(lift,_transport_inverse(c.field,c.B))
end
