# A step records the original direction of a certificate even when the
# requested identification traverses that certificate backwards.
struct _EncodingStep <: Results._EncodingLink
    previous::EncodingResult
    mode::Symbol
    witness::NamedTuple
    reversed::Bool
    lookup::Union{Nothing,Dict{_Cell,Int},Dict{Int,Int}}
end
_EncodingStep(previous,mode,witness) = _EncodingStep(previous,mode,witness,false,nothing)

function _with_link(e,link)
    return EncodingResult(e.P,e.M,e.pi;H=e.H,presentation=e.presentation,opts=e.opts,
                          backend=e.backend,meta=e.meta,link)
end

function _same_endpoint(A,B,limit)
    A === B && return true
    A isa EncodingResult && B isa EncodingResult &&
        A.P === B.P && A.M === B.M && A.pi === B.pi && return true
    a,b = _comparison_model(A),_comparison_model(B)
    return a !== nothing && b !== nothing && _same_records(a,b,limit)
end

"""
    EncodingIdentification

An isomorphism between two modules on the same source. Each step stores
the label assignment and bases, or a rule for recovering them from the
quotient. Construct with `identification`, evaluate with
`identification_matrix` or `transport`, and reverse with `inv`.
"""
struct EncodingIdentification
    source::EncodingResult
    path::Vector{EncodingResult}
end

"""Return the encoding whose vectors are the inputs of this identification."""
identification_source(t::EncodingIdentification) = t.source
"""Return the encoding in whose bases the transported vectors are expressed."""
identification_target(t::EncodingIdentification) = isempty(t.path) ? t.source : last(t.path)
describe(t::EncodingIdentification) = (;kind=:encoding_identification,
    source_vertices=nvertices(t.source.P), target_vertices=nvertices(identification_target(t).P),
    steps=[(;mode=e.link.mode,reversed=e.link.reversed) for e in t.path])
Base.show(io::IO,t::EncodingIdentification) =
    print(io,"EncodingIdentification(",length(t.path)," steps)")

# A reclassification can reuse the preceding quotient when the two
# encodings use the same cells. A different subdivision needs its own
# endpoint even if the underlying modules are isomorphic.
function _step_target(e)
    e.link.mode === :quotient || return e
    a, b = _original_model(e.link.previous), _original_model(e)
    if a.parameters == b.parameters && a.domain === b.domain &&
            all(_same_tests(x, y) for (x, y) in zip(a.axes, b.axes))
        return (; b.classifier, b.contractions)
    end
    return e
end

function _identification_steps(t::EncodingIdentification)
    return ((; e.link.mode, e.link.reversed, e.link.witness, target=_step_target(e))
            for e in t.path)
end

# Resolve one endpoint at a time. Check each step in its original
# direction before the next step can use its target and chosen bases.
function _restore_identification(source, steps, max_regions, max_cells)
    previous = source
    path = EncodingResult[]
    for step in steps
        target = step.target
        if !(target isa EncodingResult)
            d = _original_model(previous)
            step.mode === :quotient && d !== nothing && d.diagram === :quotient ||
                _encoding_error("expected a quotient reclassification")
            target = _quotient_encoding(d, target.classifier, max_regions, target.contractions, max_cells)
        end
        previous = _checked_step(previous, target, step.mode, step.witness,
                                 step.reversed, max_regions, max_cells)
        push!(path, previous)
    end
    return EncodingIdentification(source, path)
end

function _verify_step(a,b,mode,witness,max_regions,max_cells;lookup=nothing)
    if mode === :quotient
        isempty(witness) && _same_quotient(_original_model(a),_original_model(b)) ||
            _encoding_error("the two quotient presentations disagree")
    else
        mode in (:coarsening,:pullback,:encoding) || _encoding_error("unknown identification mode")
        _check_comparison(a,b,mode,witness,max_regions,max_cells,true;lookup)
    end
end

function _checked_step(previous,next,mode,witness,reversed,max_regions,max_cells)
    a,b = reversed ? (next,previous) : (previous,next)
    # The classifier objects that prove a direct factorization are separate
    # after reopening. Keep the assignment together with the checked bases.
    if mode === :coarsening && !haskey(witness,:labels)
        labels = _direct_assignment(a,b)
        labels === nothing || (witness = (;witness...,labels))
    end
    keys = if mode === :pullback && haskey(witness,:bases)
        haskey(witness,:refinement) ? Dict{Int,Int}() : Dict{_Cell,Int}()
    end
    _verify_step(a,b,mode,witness,max_regions,max_cells;lookup=keys)
    # Own the small supplied arrays. Retain the classifier by reference,
    # just as for both endpoint encodings.
    F = Results._coefficient_field(a)
    canonical = map(witness) do x
        x isa Union{AbstractVector,Tuple} || return x
        return [v isa AbstractMatrix ? _basis_matrix(F,v) : Int(v) for v in x]
    end
    return _with_link(next,_EncodingStep(previous,mode,canonical,reversed,keys))
end

"""
    identification(enc)
    identification(left, right; mode=:pullback, witness=(;), max_regions=10_000, max_cells=250_000)

Recover the composed identification back to the input of a transformation.
A planar quotient starts in the cell bases before any contraction. A standalone
diagram with no supplied identification starts in its own coordinates.

For two encodings, check and retain a proposed identification. The witness
has the same meaning as in `check_encoding_equivalence` or `check_coarsening`.
For the same sparse quotient, the cell transports give a canonical choice.
"""
function identification(enc::EncodingResult)
    path = EncodingResult[]
    root = enc
    while root.link isa _EncodingStep
        push!(path,root)
        root = root.link.previous
    end
    d = _original_model(root)
    if d !== nothing && d.diagram === :quotient && d.target === :image
        cells = _quotient_encoding(d,:cuts,root.M.limit,nothing,_DEFAULT_MAX_CELLS)
        # This first step is implicit in a standalone image document.
        push!(path,_with_link(root,_EncodingStep(cells,:quotient,(;))))
        root = cells
    end
    return EncodingIdentification(root,reverse!(path))
end

function identification(left::EncodingResult,right::EncodingResult;
                        mode::Symbol=:pullback,witness::NamedTuple=(;),
                        max_regions=10_000,max_cells=_DEFAULT_MAX_CELLS)
    mode in (:pullback,:coarsening,:encoding) || _encoding_error("unknown identification mode")
    if isempty(witness)
        path = _automatic_identification(left,right,mode,max_regions,max_cells)
        path === nothing || return path.identification
    end
    step = _checked_step(left,right,mode,witness,false,max_regions,max_cells)
    return EncodingIdentification(left,EncodingResult[step])
end

"""
    check_identification(t; throw=false, max_regions=10_000, max_cells=250_000)

Recheck every step in its original direction, including invertibility,
naturality and classifier factorization. An insufficient budget raises
`UnsupportedFenc`. An invalid witness only refutes that witness.
"""
function check_identification(t::EncodingIdentification;throw::Bool=false,
                              max_regions=10_000,max_cells=_DEFAULT_MAX_CELLS)
    _check_cell_budget(max_cells)
    max_regions === nothing || (max_regions isa Int && max_regions>0) ||
        _encoding_error("expected a positive max_regions or nothing")
    try
        prev = t.source
        _check_refinement_input(prev)
        for e in t.path
            s = e.link
            s isa _EncodingStep && _same_endpoint(s.previous,prev,max_cells) ||
                _encoding_error("disconnected identification steps")
            a,b = s.reversed ? (e,prev) : (prev,e)
            index = s.lookup === nothing ? nothing : empty(s.lookup)
            _verify_step(a,b,s.mode,s.witness,max_regions,max_cells;lookup=index)
            index == s.lookup || _encoding_error("inconsistent witness index")
            prev = e
        end
        return _encoding_report(:identification,true)
    catch err
        (throw || !(err isa ArgumentError)) && rethrow()
        return _encoding_report(:identification,false;issues=[sprint(showerror,err)])
    end
end

function _extend_path!(path,root,next,s,reverse)
    previous = isempty(path) ? root : last(path)
    step = _EncodingStep(previous,s.mode,s.witness,xor(reverse,s.reversed),s.lookup)
    push!(path,_with_link(next,step))
end

"""Compose two identifications in traversal order, first `f` and then `g`."""
function compose_identifications(f::EncodingIdentification,g::EncodingIdentification)
    _same_endpoint(identification_target(f),g.source,_DEFAULT_MAX_CELLS) ||
        _encoding_error("the intermediate encodings must agree, including their bases")
    path = copy(f.path)
    for e in g.path
        _extend_path!(path,f.source,e,e.link,false)
    end
    return EncodingIdentification(f.source,path)
end

function Base.inv(t::EncodingIdentification)
    path = EncodingResult[]
    root = identification_target(t)
    for e in Iterators.reverse(t.path)
        _extend_path!(path,root,e.link.previous,e.link,true)
    end
    return EncodingIdentification(root,path)
end

function _transport_inverse(F,C)
    C isa _FringeMatrix && C.form === :identity && return C
    return _inverse_map(F,C)
end

function _cell_coordinates(d,x)
    p = _checked_grade(d,x)
    return ntuple(i -> _cell_index(d,i,p[i]),2)
end

function _step_matrix(a,b,s,x,F,field)
    w = s.witness
    if s.mode === :quotient
        d,e = _original_model(a),_original_model(b)
        lo = cell_transport(d,_cell_coordinates(d,x)).matrix
        hi = cell_transport(e,_cell_coordinates(e,x)).matrix
        return _multiply_maps(_certificate_matrix(F,hi),_transport_inverse(field,_certificate_matrix(F,lo)))
    end
    if haskey(w,:grades)
        return _certificate_matrix(F,w.grades[_fringe_grade(_refinement_partition(a).source,x)])
    end
    if !haskey(w,:bases)
        return _identity_map(field,Modules.dim_at(a,x))
    end
    if haskey(w,:refinement)
        R = _auxiliary(w,nothing)
        return _certificate_matrix(F,w.bases[s.lookup[EncodingCore.locate(R.pi,x)]])
    end
    i = EncodingCore.locate(a.pi,x)
    s.mode === :pullback && (i = s.lookup[(i,EncodingCore.locate(b.pi,x))])
    return _certificate_matrix(F,w.bases[i])
end

# Use the same field as the certificate. Round only the requested output.
# An intermediate matrix can exceed the range even if its action is finite.
function _apply_identification(t,x,F,C)
    field = F isa RealField ? QQField() : F
    for e in t.path
        s = e.link
        a,b = s.reversed ? (e,s.previous) : (s.previous,e)
        B = _step_matrix(a,b,s,x,F,field)
        s.reversed && (B = _transport_inverse(field,B))
        C = C isa AbstractVector ? _apply_change(B,C) : _multiply_maps(B,C)
    end
    return C
end

_transport_result(F::RealField,C) = map(v -> _checked_coefficient(F,v),C)
_transport_result(F::RealField,C::_FringeMatrix) =
    _FringeMatrix(C.shape,C.form,_transport_result(F,C.values))
_transport_result(::AbstractCoeffField,C) = C isa _FringeMatrix ? C : copy(C)

"""Return the matrix carrying coordinates at grade `x` from source to target."""
function identification_matrix(t::EncodingIdentification,x)
    F = Results._coefficient_field(t.source)
    C = _identity_map(F isa RealField ? QQField() : F,Modules.dim_at(t.source,x))
    return _transport_result(F,_apply_identification(t,x,F,C))
end

"""
Apply an identification to a column vector at grade `x`. Use `inv(t)` for
the reverse map. Entries must be finite. Over the rationals, floating
point entries retain their exact stored values.
"""
function transport(t::EncodingIdentification,x,v::AbstractVector)
    F = Results._coefficient_field(t.source)
    n = Modules.dim_at(t.source,x)
    length(v)==n || throw(DimensionMismatch("expected $n coordinates"))
    u = coeff_type(F)[_checked_coefficient(F,w) for w in v]
    result = _apply_identification(t,x,F,_certificate_matrix(F,u))
    return F isa RealField ? _transport_result(F,result) : result
end

function _retained_path(a,b,limit;records=true)
    path = EncodingResult[]
    a === b && return EncodingIdentification(b,path)
    while b.link isa _EncodingStep
        push!(path,b)
        b = b.link.previous
        # A later step can have identical records and a nontrivial
        # automorphism. Prefer the actual input object when available.
        a === b && return EncodingIdentification(b,reverse!(path))
    end
    records || return nothing
    for (i,e) in enumerate(path)
        prev = e.link.previous
        _same_endpoint(a,prev,limit) && return EncodingIdentification(prev,reverse!(resize!(path,i)))
    end
    return nothing
end

# Pullback identifications may be traversed in either direction. Two
# independent transformations of the same input also determine a path.
function _pullback_path(a,b,limit)
    from_left = a isa EncodingResult && a.link isa _EncodingStep
    from_right = b isa EncodingResult && b.link isa _EncodingStep
    if from_left && from_right
        # An automorphism leaves the records unchanged. Look for the actual
        # ancestor in either direction, then transport through the input.
        forward = _retained_path(a,b,limit;records=false)
        forward === nothing || return forward
        backward = _retained_path(b,a,limit;records=false)
        backward === nothing || return inv(backward)
        left,right = identification(a),identification(b)
        if _same_endpoint(left.source,right.source,limit)
            return compose_identifications(inv(left),right)
        end
    end
    if from_right
        forward = _retained_path(a,b,limit)
        forward === nothing || return forward
    end
    if from_left
        backward = _retained_path(b,a,limit)
        backward === nothing || return inv(backward)
    end
    return nothing
end

function _coarsening_step(e)
    s = e.link
    s.reversed && return false
    s.mode === :coarsening && return true
    s.mode === :quotient || return false
    a,b = _original_model(s.previous),_original_model(e)
    return a !== nothing && b !== nothing && _quotient_factors(a,b)
end

# Inspection and execution choose the same route. A retained path is a
# candidate until its steps have been checked. When verifying an individual
# step, never use the path itself or substitute a different basis for it.
function _comparison_plan(a,b,mode,witness,limit;automatic=true)
    plan(route,data=nothing) = (;route,data)
    mode === :stored && return plan(:stored)
    if witness === (;)
        if automatic
            path = if mode === :pullback
                _pullback_path(a,b,limit)
            elseif mode === :coarsening && b isa EncodingResult
                _retained_path(a,b,limit)
            end
            if path !== nothing && (mode === :pullback || all(_coarsening_step,path.path))
                return plan(:retained,path)
            end
        end
        x,y = _comparison_model(a),_comparison_model(b)
        if x !== nothing && y !== nothing
            if automatic && mode in (:pullback,:coarsening) && _same_quotient(x,y) &&
               (mode === :pullback || _quotient_factors(x,y))
                return plan(:quotient)
            end
            _same_records(x,y,limit) && return plan(:records)
            !automatic && _quotient_identity(x,y,mode) && return plan(:quotient)
            m,n = _constant_dimension(x),_constant_dimension(y)
            if m !== nothing && n !== nothing && (mode === :pullback ||
                    (mode === :coarsening && _target_size(y) == 1) || _same_classifier(x,y,limit))
                return plan(:constant,(m,n))
            end
            u,v = _fringe_blocks(x),_fringe_blocks(y)
            if (u !== nothing || v !== nothing) && x.field == y.field
                if mode === :pullback || (mode === :coarsening && u !== nothing) ||
                   _same_classifier(x,y,limit)
                    grid = any(b -> b !== nothing && b.labels isa _GridProjection,(u,v))
                    if grid && mode === :encoding && x.order.sizes != y.order.sizes
                        return plan(:partition)
                    end
                    return plan(grid ? :grid : :chain,(u,v))
                end
            end
        end
    end
    if mode === :coarsening && a isa EncodingResult && b isa EncodingResult && witness isa NamedTuple
        labels = _direct_assignment(a,b)
        if labels !== nothing && get(witness,:labels,labels) == labels
            return plan(:direct,labels)
        end
    end
    return plan(:partition)
end

function _automatic_identification(a,b,mode,max_regions,max_cells;
                                   plan=_comparison_plan(a,b,mode,(;),max_cells))
    mode in (:pullback,:coarsening) || return nothing
    t = if plan.route === :retained
        plan.data
    elseif plan.route === :quotient
        left,right = _comparison_encoding(a,max_regions),_comparison_encoding(b,max_regions)
        step = _with_link(right,_EncodingStep(left,:quotient,(;)))
        EncodingIdentification(left,EncodingResult[step])
    else
        return nothing
    end
    check_identification(t;throw=true,max_regions,max_cells)
    return (identification=t,method=plan.route)
end
