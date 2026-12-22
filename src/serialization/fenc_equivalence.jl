# Compare the records, a diagram with its classifier, or the pullbacks.
# The latter two comparisons verify supplied isomorphisms, never guess bases.
function _same_assignment(a,b)
    isempty(a.ends) && return isempty(b.ends)
    isempty(b.ends) && return false
    last(a.ends) == last(b.ends) || return false
    i = j = k = 1
    while i <= length(a.ends)
        stop = min(a.ends[i],b.ends[j])
        # Each list is affine on this run.
        _fenc_run_value(a,i,k) == _fenc_run_value(b,j,k) || return false
        k == stop || a.ranges[i] == b.ranges[j] || return false
        i += Int(stop == a.ends[i])
        j += Int(stop == b.ends[j])
        k = stop+1
    end
    return true
end

function _same_order(P,Q,limit)
    P.n == Q.n && P.labels == Q.labels || return false
    P.sizes == Q.sizes && P.succ == Q.succ && return true
    _refinement_limit(P.n,limit,"max_cells")
    for (A,B) in ((P,Q),(Q,P))
        valid = true
        _fenc_edges(A) do i,j
            valid && (valid = _fringe_leq(B,i,j))
        end
        valid || return false
    end
    return true
end

function _same_tests(a,b)
    a.size == b.size || return false
    if !iszero(a.step) && !iszero(b.step)
        return first(a.values) == first(b.values) && (a.size == 2 || a.step == b.step)
    end
    for i in 1:a.size-1
        _fenc_cut(a,i) == _fenc_cut(b,i) || return false
        (!isempty(a.written_strict) && a.written_strict[i]) ==
            (!isempty(b.written_strict) && b.written_strict[i]) || return false
    end
    return true
end

_same_expression(a,b) = a.op == b.op && a.value == b.value &&
    length(a.args) == length(b.args) && all(_same_expression(x,y) for (x,y) in zip(a.args,b.args))

# The same finite upset can have different lists of generators. Subset
# checks on generators suffice for two upsets or two downsets.
function _same_region(P,a,b,limit)
    if a.kind === b.kind
        a.generators == b.generators && return true
        return all(i -> _fringe_contains(P,b,i),a.generators) &&
               all(i -> _fringe_contains(P,a,i),b.generators)
    end
    _refinement_limit(P.n,limit,"max_cells")
    return all(_fringe_contains(P,a,i) == _fringe_contains(P,b,i) for i in 1:P.n)
end

function _same_fenc_diagram(d,e,limit)
    a,b = d.data,e.data
    if d.diagram === :constant
        return a == b
    elseif d.diagram === :quotient
        return a.births == b.births && a.relations == b.relations && a.columns == b.columns
    elseif d.diagram === :matrices
        return _same_assignment(a.dims,b.dims) && keys(a.maps)==keys(b.maps) &&
            all(_fenc_same_map(M,b.maps[k]) for (k,M) in a.maps)
    end
    a.doc.rows == b.doc.rows && a.doc.columns == b.doc.columns &&
        _fenc_same_map(a.doc.matrix,b.doc.matrix) || return false
    A,B = a.spec.definitions,b.spec.definitions
    keys(A)==keys(B) || return false
    return all(_same_region(a.spec.order,x,B[k],limit) for (k,x) in A)
end

function _same_records(d,e,limit)
    _fenc_ready(d)
    _fenc_ready(e)
    d.bytes !== nothing && d.bytes == e.bytes && return true
    d.field == e.field && d.domain == e.domain && d.parameters == e.parameters &&
        d.target == e.target && d.classifier == e.classifier && d.diagram == e.diagram || return false
    if d.domain === :finite
        _same_order(d.source,e.source,limit) || return false
    else
        map(_axis_description,d.source) == map(_axis_description,e.source) || return false
    end
    d.target !== :declared || _same_order(d.order,e.order,limit) || return false
    length(d.axes)==length(e.axes) && all(_same_tests(a,b) for (a,b) in zip(d.axes,e.axes)) &&
        d.contractions == e.contractions &&
        length(d.assignments)==length(e.assignments) &&
        all(_same_assignment(a,b) for (a,b) in zip(d.assignments,e.assignments)) &&
        length(d.cases)==length(e.cases) &&
        all(a.label == b.label && _same_expression(a.predicate,b.predicate) for (a,b) in zip(d.cases,e.cases)) ||
        return false
    return _same_fenc_diagram(d,e,limit)
end

# On pullbacks only arrows actually witnessed on the source impose equations.
# The induced product order on realized pairs can contain extra comparisons.
function _source_arrows(part,ids,limit)
    P = _fenc_order(length(ids))
    labels = [ids[p] for p in part.labels]
    if isempty(part.formulas)
        Q = part.finite ? part.source : _fenc_grid([a.size for a in part.axes])
        assignment = _Assignment(part.ends,labels,falses(length(labels)))
        if isempty(Q.sizes)
            _fenc_edges(Q) do i,j
                _fenc_project!(P,assignment[i],assignment[j],true)
            end
        else
            _fenc_project_runs!(P,Q,assignment,true)
        end
    else
        _refinement_limit(widen(length(labels))*length(labels),limit,"max_cells")
        _fringe_solver() do ctx
            _fringe_assert(ctx,_fringe_declarations(length(part.source),last.(part.formulas)))
            _fringe_assert(ctx,_fenc_interval_constraints(part.source))
            for (i,axis) in enumerate(part.source)
                op = axis.direction == 1 ? "<=" : ">="
                _fringe_assert(ctx,"(assert ($op x$i y$i))")
            end
            for (i,a) in enumerate(labels), (j,b) in enumerate(labels)
                a == b && continue
                _fringe_sat(ctx,"(and xr$i yr$j)") && _fenc_project!(P,a,b,true)
            end
        end
    end
    return ((a,b) for (a,bs) in P.succ for b in unique(bs))
end

function _comparison_pairs(A,B,part,mode,assignment,max_cells)
    if mode === :pullback
        assignment === nothing || _fenc_error("pullback witnesses use realized pairs, not a label assignment")
        keys = unique(part.labels)
        if eltype(keys) === _Cell
            sort!(keys)
        else
            sort!(keys;by=last)
            for i in 2:length(keys)
                keys[i-1][3] != keys[i][3] ||
                    _fenc_error("the supplied refinement does not determine both classifiers")
            end
        end
        pairs = _Cell[(k[1],k[2]) for k in keys]
        return pairs, _source_arrows(part,Dict(p=>i for (i,p) in enumerate(keys)),max_cells)
    end
    n,m = nvertices(A.P),nvertices(B.P)
    if assignment === nothing
        if mode === :coarsening
            pi = B.pi isa CompiledEncoding ? B.pi.pi : B.pi
            pi isa Encoding.PostcomposedEncodingMap && pi.pi0 === A.pi ||
                _fenc_error("supply the coarsening assignment in witness.labels")
            assignment = pi.pi_of_q
        else
            assignment = 1:n
        end
    end
    assignment isa Union{AbstractVector,Tuple} && length(assignment)==n &&
        all(i -> i isa Integer && !(i isa Bool) && 1<=i<=m,assignment) ||
        _fenc_error("witness.labels needs one target vertex for each original vertex")
    g = Int[x for x in assignment]
    all(g[i]==j for (i,j) in part.labels) || _fenc_error("the classifier does not factor through the assignment")
    if mode === :encoding
        n == m && isperm(g) || _fenc_error("the label assignment is not a bijection")
        inverse = invperm(g)
        all(FiniteFringe.leq(A.P,inverse[i],inverse[j]) for (i,j) in Encoding._assignment_checks(B.P)) ||
            _fenc_error("the inverse label assignment does not preserve the order")
    end
    return collect(zip(1:n,g)), Encoding._assignment_checks(A.P)
end

_basis_matrix(F,C) = coeff_type(F)[coerce(F,C[r,c]) for r in axes(C,1), c in axes(C,2)]

# A failed square only rejects its proposed bases. Different dimensions or
# ranks at grades, however, rule out every possible change of basis.
struct _ComparisonObstruction <: Exception
    reason::String
end

function _verify_squares(A,B,pairs,edges,bases,mode)
    F = Results._coefficient_field(A)
    F == Results._coefficient_field(B) || _fenc_error("different coefficient fields")
    left,right = Modules._query_diagram(A),Modules._query_diagram(B)
    bases === nothing || (bases isa Union{Tuple,AbstractVector} && length(bases)==length(pairs)) ||
        _fenc_error("witness.bases must give one matrix per comparison vertex")
    changes = Matrix{coeff_type(F)}[]
    for (i,(a,b)) in enumerate(pairs)
        n = Modules.dim_at(left,a)
        if n != Modules.dim_at(right,b)
            reason = "different dimensions at pair ($a,$b)"
            mode === :pullback && throw(_ComparisonObstruction(reason))
            _fenc_error(reason)
        end
        bases === nothing && continue
        C = bases[i]
        C isa AbstractMatrix && size(C)==(n,n) || _fenc_error("invalid basis matrix at vertex $i")
        X = _basis_matrix(F,C)
        _fenc_rank(F,X) == n || _fenc_error("singular basis matrix at vertex $i")
        push!(changes,X)
    end
    for (i,j) in edges
        a,b = pairs[i]
        c,d = pairs[j]
        FiniteFringe.leq(B.P,b,d) || _fenc_error("the assignment reverses or loses $i <= $j")
        L = Modules.structure_map(left;source=a,target=c)
        R = Modules.structure_map(right;source=b,target=d)
        ok = bases === nothing ? _fenc_same_map(L,R) :
            _fenc_same_map(_fenc_product(changes[j],L),_fenc_product(R,changes[i]))
        if !ok
            if mode === :pullback && _fenc_rank(F,L) != _fenc_rank(F,R)
                throw(_ComparisonObstruction("different ranks on realized pairs ($a,$b) <= ($c,$d)"))
            end
            _fenc_error("basis changes do not commute on $i <= $j")
        end
    end
end

_comparison_encoding(enc::EncodingResult,limit) = enc
_comparison_encoding(doc::FencDocument,limit) = _fenc_result(doc;max_regions=limit)
_comparison_file(d::FencDocument) = d
_comparison_file(enc::EncodingResult) = _original_fenc(enc)

function _auxiliary(witness,limit)
    if haskey(witness,:grades)
        return :grades
    elseif haskey(witness,:refinement)
        r = witness.refinement
        r isa FencDocument && return _comparison_encoding(r,limit)
        r isa Union{EncodingResult,_JointClassifier} ||
            _fenc_error("expected an auxiliary encoding or classifier")
        return _refinement_input(r)
    end
    return nothing
end

function _check_comparison(a,b,mode,witness,max_regions,max_cells,fail;lookup=nothing)
    _fenc_cell_budget(max_cells)
    max_regions === nothing || (max_regions isa Int && max_regions > 0) ||
        _fenc_error("expected a positive max_regions or nothing")
    try
        mode in (:stored,:encoding,:pullback,:coarsening) || _fenc_error("unknown comparison mode")
        witness isa NamedTuple || _fenc_error("a witness must be a named tuple")
        if mode === :pullback
            (keys(witness) == (:grades,) || all(k -> k in (:bases,:refinement),keys(witness))) ||
                _fenc_error("use grades, bases, or bases with a refinement")
        else
            all(k -> k in (:labels,:bases),keys(witness)) ||
                _fenc_error("expected only labels and/or bases")
        end
        any(isnothing,values(witness)) && _fenc_error("a witness cannot contain nothing")
        x,y = _comparison_file(a),_comparison_file(b)
        if mode === :stored
            isempty(witness) || _fenc_error("stored comparisons do not take witnesses")
            x !== nothing && y !== nothing || _fenc_error("stored comparison requires original Fenc documents")
            _same_records(x,y,max_cells) || throw(_ComparisonObstruction("the stored encoding data differ"))
        elseif isempty(witness) && x !== nothing && y !== nothing && _same_records(x,y,max_cells)
            # Identical records establish the identity witness even on huge targets.
        elseif isempty(witness) && _quotient_identity(x,y,mode)
            # The common presentation gives the same basis at every grade.
        elseif isempty(witness) && x !== nothing && y !== nothing &&
               x.diagram === y.diagram === :constant &&
               (mode === :pullback || (mode === :coarsening && _fenc_size(y) == 1))
            # Every arrow is the identity. For a singleton target the
            # assignment is unique, even when the original grid is huge.
            _fenc_ready(x)
            _fenc_ready(y)
            _common_source(x,y)
            x.domain === :finite && _finite_joint(x.source,y.source,max_cells)
            x.field == y.field || _fenc_error("different coefficient fields")
            if mode === :coarsening ? _fenc_size(x) > 0 : x.domain !== :finite || x.source.n > 0
                x.data == y.data || throw(_ComparisonObstruction("different constant dimensions"))
            end
        else
            A,B = _comparison_encoding(a,max_regions),_comparison_encoding(b,max_regions)
            if mode !== :pullback
                n,m = nvertices(A.P),nvertices(B.P)
                mode === :encoding && n != m &&
                    throw(_ComparisonObstruction("different numbers of target vertices"))
                _refinement_limit(max(n,m),max_regions,"max_regions")
            end
            if mode === :pullback && isempty(witness)
                # Even when the presentations differ, each cell and its
                # join have identical active generators and relations.
                _quotient_grid(x) && (A = reclassify(A;classifier=:joins,max_cells))
                _quotient_grid(y) && (B = reclassify(B;classifier=:joins,max_cells))
            end
            auxiliary = _auxiliary(witness,max_regions)
            pi = B.pi isa CompiledEncoding ? B.pi.pi : B.pi
            # A direct postcomposition proves factorization on every grade,
            # including when the classifier's domain has no finite subdivision.
            direct = mode === :coarsening && A.pi !== nothing && pi isa Encoding.PostcomposedEncodingMap &&
                     pi.pi0 === A.pi && get(witness,:labels,pi.pi_of_q) == pi.pi_of_q
            part = if direct
                _check_refinement_input(A)
                _check_refinement_input(B)
                (labels=_Cell[],)
            else
                _fenc_call(() -> _realized_partition(A,B;max_regions,max_cells,auxiliary))
            end
            pairs,edges = _fenc_call(() ->
                _comparison_pairs(A,B,part,mode,get(witness,:labels,nothing),max_cells))
            _verify_squares(A,B,pairs,edges,get(witness,:grades,get(witness,:bases,nothing)),mode)
            if lookup !== nothing
                ids = auxiliary === nothing ? pairs : sort!(unique(last.(part.labels)))
                for (i,key) in enumerate(ids)
                    lookup[key] = i
                end
            end
        end
        return _serialization_report(mode,true;status=:verified)
    catch err
        if err isa _ComparisonObstruction
            fail && _fenc_error(err.reason)
            return _serialization_report(mode,false;status=:obstruction,issues=[err.reason])
        end
        (fail || !(err isa ArgumentError)) && rethrow()
        return _serialization_report(mode,false;status=:rejected,issues=[sprint(showerror,err)])
    end
end

function _comparison_report(a,b,mode,witness,fail,max_regions,max_cells,on_limit)
    on_limit in (:throw,:report) || _fenc_error("expected on_limit=:throw or :report")
    _fenc_cell_budget(max_cells)
    max_regions === nothing || (max_regions isa Int && max_regions>0) ||
        _fenc_error("expected a positive max_regions or nothing")
    method = mode === :stored ? :stored : witness === (;) ? :identity : :supplied
    try
        if witness === (;)
            path = _automatic_identification(a,b,mode,max_regions,max_cells)
            path === nothing || return _serialization_report(mode,true;status=:verified,method=path.method)
        end
        report = _check_comparison(a,b,mode,witness,max_regions,max_cells,fail)
        return (;report...,method)
    catch err
        if err isa UnsupportedFenc && on_limit === :report && !fail
            return _serialization_report(mode,false;status=:inconclusive,method=:undetermined,
                                         issues=[sprint(showerror,err)])
        end
        (fail || !(err isa ArgumentError)) && rethrow()
        return _serialization_report(mode,false;status=:rejected,method,issues=[sprint(showerror,err)])
    end
end

"""
    check_encoding_equivalence(A,B; mode=:encoding, witness=(;), throw=false,
                               max_regions=10_000, max_cells=250_000, on_limit=:throw)

Verify a proposed identification of two finite encodings or Fenc documents.
In `:encoding` mode, `witness.labels[i]` is the vertex corresponding to i
and `witness.bases[i]` carries coordinates at i into that space. Omitting
either means identity. All labels, including unused labels, must correspond.
In `:pullback` mode supply only bases, in lexicographic order of realized
label pairs. Alternatively supply `(grades=W,)` in the original finite
source order, or `(refinement=R,bases=W)` with one matrix per attained
vertex of R in increasing numerical order. Each vertex of the refinement
must determine a label on both sides. Only source comparisons impose equations.
An omitted pullback witness uses a retained identification, then the transport
of a shared quotient, then identity coordinates. Explicit witnesses always
take precedence. Use `:stored` for records, including names and basis choices.

Read `.method` for the choice and `.status` for the conclusion. A verified
comparison has `:verified`. A failed candidate has `:rejected` unless there
is a proof of impossibility in the requested mode (`:obstruction`).
Unsupported operations and exhausted budgets raise `UnsupportedFenc`.
Use `on_limit=:report` to return `:inconclusive` instead with `throw=false`.
"""
function check_encoding_equivalence(A,B;mode=:encoding,witness=(;),throw::Bool=false,
                                    max_regions=10_000,max_cells=_FENC_MAX_CELLS,on_limit=:throw)
    mode === :coarsening && Base.throw(ArgumentError("use check_coarsening for a coarsening"))
    return _comparison_report(A,B,mode,witness,throw,max_regions,max_cells,on_limit)
end

"""
    check_coarsening(original,coarse; witness=(;), throw=false,
                     max_regions=10_000, max_cells=250_000, on_limit=:throw)

Verify classifier factorization and invertible, commuting coordinate maps
on the original target. Supply `witness=(labels=g, bases=B)`, where g maps
original vertices to coarse vertices and B carries the original bases to
the new ones. With no witness, use the retained identification when
available. A quotient on cells can also supply the assignment and transport
to joins or a contraction on the same grid. Otherwise a direct postcomposition
remembers g and omitted bases mean identity matrices. The status and
`on_limit` options follow `check_encoding_equivalence`. No minimality is claimed.
"""
function check_coarsening(A,B;witness=(;),throw::Bool=false,max_regions=10_000,
                          max_cells=_FENC_MAX_CELLS,on_limit=:throw)
    return _comparison_report(A,B,:coarsening,witness,throw,max_regions,max_cells,on_limit)
end
