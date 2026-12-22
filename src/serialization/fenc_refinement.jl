# Common subdivisions of finite sources, exact cuts and polynomial cases.
# Only the realized pairs need spaces and maps. The source partition can
# have many more cells than the common target.
function _refinement_base(pi)
    while pi isa Union{CompiledEncoding,Encoding.PostcomposedEncodingMap}
        pi = pi isa CompiledEncoding ? pi.pi : pi.pi0
    end
    return pi
end

function _refinement_partition(enc)
    pi = _refinement_base(enc.pi)
    pi isa _FencMap && return pi.doc
    if pi isa Encoding.EncodingMap
        return (;domain=:finite, source=_fringe_order(first(_fringe_export_order(pi.Q)),:strict))
    elseif pi isa GridEncodingMap
        source = collect(EncodingCore._grade_axes(pi))
        axes = map(eachindex(source)) do i
            reverse_order = source[i].direction != pi.orientation[i]
            values = _GradeValue[_grade_value(c) for c in Iterators.drop(pi.coords[i],1)]
            strict = reverse_order && !source[i].integer
            if reverse_order
                reverse!(values)
                map!(v -> -v + Int(source[i].integer),values,values)
            end
            _FencAxis(values,BitVector(fill(strict,length(values))),zero(QQ),length(values)+1)
        end
        return (;domain=:product,source,axes,classifier=:cuts)
    end
    # Other native representations already supply their exact definitions
    # to the classifier writer. Read just these definitions, without asking
    # for any space, diagram or order matrix on the target.
    n = EncodingCore._classifier_size(pi)
    n === nothing && (n = nvertices(enc.P))
    io = IOBuffer()
    _fenc_write_classifier(io,nothing,pi,enc.presentation,_FringeOrder(n,["relations 0"]))
    seekstart(io)
    return _fenc_read_classifier(io,_fenc_domain(io),false)
end

function _refinement_limit(n,limit,name)
    limit === nothing || n <= limit || _fenc_limit("joint refinement exceeds $name=$limit")
end

function _common_axis(a,b,limit)
    a.size == 1 && return b
    b.size == 1 && return a
    a.size == b.size && a.values == b.values && a.step == b.step && a.strict == b.strict &&
        return a
    _refinement_limit(max(a.size,b.size)-1,limit,"max_cells")
    tests = Tuple{_GradeValue,Bool}[]
    for axis in (a,b), i in 1:axis.size-1
        push!(tests,(_fenc_cut(axis,i), !isempty(axis.strict) && axis.strict[i]))
    end
    sort!(tests)
    # Do not hash thresholds. A rational and an algebraic root can coincide.
    values = _GradeValue[]
    strict = BitVector()
    for (t,s) in tests
        !isempty(values) && t == last(values) && s == last(strict) && continue
        push!(values,t)
        push!(strict,s)
    end
    return _FencAxis(values,strict,zero(QQ),length(values)+1)
end

function _common_source(a,b)
    (a.domain === :finite) == (b.domain === :finite) || _fenc_error("different source domains")
    if a.domain !== :finite
        length(a.source) == length(b.source) && all(zip(a.source,b.source)) do (u,v)
            u.direction == v.direction && u.integer == v.integer &&
                _oriented_bounds(u) == _oriented_bounds(v)
        end || _fenc_error("source intervals, types and directions must agree")
    end
    return a.source
end

function _finite_joint(Q,R,limit)
    Q.n == R.n && (Q.labels === nothing) == (R.labels === nothing) ||
        _fenc_error("different finite sources")
    Q.labels === nothing || _refinement_limit(Q.n,limit,"max_cells")
    names = Q.labels === nothing ? nothing : _fenc_finite_grades(Q,1:Q.n)
    if names !== nothing
        keys(Q.labels) == keys(R.labels) || _fenc_error("different finite grade names")
    end
    if Q.labels != R.labels || Q.sizes != R.sizes || Q.succ != R.succ
        _refinement_limit(Q.n,limit,"max_cells")
        for (P,S) in ((Q,R),(R,Q))
            ids = P.labels === nothing ? (1:P.n) :
                [S.labels[name] for name in _fenc_finite_grades(P,1:P.n)]
            _fenc_edges(P) do i,j
                _fringe_leq(S,ids[i],ids[j]) || _fenc_error("different finite source orders")
            end
        end
    end
    return names
end

# Normalize parameter names by index. The parsed expressions already refer
# to positions, and only the text for a subsequent export needs renaming.
function _joint_cases(enc,doc,params)
    subst = Dict(zip(doc.parameters,params))
    rename(s) = replace(s,r"[a-zA-Z_][a-zA-Z_0-9]*" => w -> get(subst,w,w))
    labels = [c.label for c in doc.cases]
    stages = Vector{Int}[]
    pi = enc.pi
    while pi isa Union{CompiledEncoding,Encoding.PostcomposedEncodingMap}
        if pi isa CompiledEncoding
            pi = pi.pi
        else
            pushfirst!(stages,pi.pi_of_q)
            pi = pi.pi0
        end
    end
    for stage in stages
        labels = stage[labels]
    end
    return [_FencCase(labels[i],rename(c.formula),c.predicate) for (i,c) in enumerate(doc.cases)]
end

# Inside an isolating interval a minimal polynomial changes sign only
# at the chosen root. Its sign to the right is the leading sign times
# (-1) to the number of remaining real roots. This keeps the combined
# region language over Q, even for a cut at an irrational threshold.
function _cut_predicate(variable,t,strict)
    op = strict ? ">" : ">="
    if t isa QQ || Nemo.is_rational(t.value)
        return "($variable $op $(_fenc_coordinate_text(t)))"
    end
    p,roots,k = _coordinate_root_data(t)
    lo,hi = _fenc_isolate(t,roots,k)
    sign = isodd(length(roots)-k) ? -1 : 1
    Nemo.leading_coefficient(p) < 0 && (sign = -sign)
    terms = ["$(sign*Nemo.coeff(p,i))*$variable^$i" for i in 0:Nemo.degree(p)
             if !iszero(Nemo.coeff(p,i))]
    l,h = _fringe_text(lo),_fringe_text(hi)
    return "($variable >= $h or ($variable > $l and $variable < $h and ($(join(terms," + "))) $op 0))"
end

function _region_cases(enc,d,params,limit)
    d.classifier === :regions && return _joint_cases(enc,d,params)
    sizes = Tuple(a.size for a in d.axes)
    _refinement_limit(prod(big,sizes),limit,"max_cells")
    vars = _fringe_parameters(params)
    tests = map(eachindex(d.axes)) do i
        axis = d.axes[i]
        name = d.source[i].direction == 1 ? params[i] : "(-$(params[i]))"
        [_cut_predicate(name,_fenc_cut(axis,k),!isempty(axis.strict) && axis.strict[k])
            for k in 1:axis.size-1]
    end
    cases = _FencCase[]
    for cell in CartesianIndices(sizes)
        conditions = String[]
        for i in eachindex(d.axes)
            j = cell[i]
            j > 1 && push!(conditions,tests[i][j-1])
            j < sizes[i] && push!(conditions,"not "*tests[i][j])
        end
        formula = isempty(conditions) ? "true" : join(conditions," and ")
        grade = ntuple(i -> _fenc_sample(d.source[i],d.axes[i],cell[i]),length(sizes))
        label = EncodingCore.locate(enc.pi,grade)
        push!(cases,_FencCase(label,formula,_fringe_formula(formula,"cell",vars,false)))
    end
    return cases
end

function _polynomial_joint(emit,left,right,source,limit)
    _refinement_limit(widen(length(left))*length(right),limit,"max_cells")
    _fringe_solver() do ctx
        exprs = [c.predicate for c in Iterators.flatten((left,right))]
        _fringe_assert(ctx,_fringe_declarations(length(source),exprs))
        _fringe_assert(ctx,_fenc_interval_constraints(source))
        for (i,a) in enumerate(left), (j,b) in enumerate(right)
            _fringe_sat(ctx,"(and xr$i xr$(length(left)+j))") || continue
            emit((a.label,b.label),("($(a.formula)) and ($(b.formula))",
                                     _fringe_node(:and,a.predicate,b.predicate)))
        end
    end
end

function _realized_partition(A,B;max_regions,max_cells)
    _fenc_cell_budget(max_cells)
    max_regions === nothing || (max_regions isa Int && max_regions > 0) ||
        _fenc_error("expected a positive max_regions or nothing")
    _check_refinement_input(A)
    _check_refinement_input(B)
    a,b = _refinement_partition(A),_refinement_partition(B)
    source = _common_source(a,b)
    finite = a.domain === :finite
    params = finite ? String[] : ["x$i" for i in eachindex(source)]
    labels = _Cell[]
    seen = Set{_Cell}()
    ends = Int[]
    axes = _FencAxis[]
    formulas = Tuple{String,_FringeExpr}[]
    function record(pair)
        push!(seen,pair)
        _refinement_limit(length(seen),max_regions,"max_regions")
        push!(labels,pair)
    end
    function emit(pair,count)
        if !isempty(labels) && pair == last(labels)
            ends[end] += count
        else
            _refinement_limit(length(ends)+1,max_cells,"max_cells")
            record(pair)
            push!(ends,isempty(ends) ? count : last(ends)+count)
        end
    end
    pair(x) = (EncodingCore.locate(A.pi,x),EncodingCore.locate(B.pi,x))
    if finite
        names = _finite_joint(source,b.source,max_cells)
        if names === nothing && !isempty(source.sizes) && source.n > 0
            widths = Tuple(source.sizes)
            _fenc_visit_runs(emit,p -> pair(_fenc_number(widths,p)),one.(widths),widths)
        else
            _refinement_limit(source.n,max_cells,"max_cells")
            for i in 1:source.n
                emit(pair(names === nothing ? i : names[i]),1)
            end
        end
    elseif a.classifier === :regions || b.classifier === :regions
        left = _region_cases(A,a,params,max_cells)
        right = _region_cases(B,b,params,max_cells)
        _polynomial_joint(left,right,source,max_cells) do p,f
            record(p)
            push!(formulas,f)
        end
    else
        for i in eachindex(source)
            push!(axes,_common_axis(a.axes[i],b.axes[i],max_cells))
        end
        sizes = Tuple(axis.size for axis in axes)
        foldl(Base.checked_mul,sizes;init=1)
        function at(cell)
            grade = ntuple(i -> _fenc_sample(source[i],axes[i],cell[i]),length(axes))
            return pair(grade)
        end
        _fenc_visit_runs(emit,at,ntuple(_ -> 1,length(axes)),sizes)
    end
    return (;labels,ends,formulas,params,axes,source,finite)
end

# The classifier uses the same query and serialization interface as a Fenc
# table, cut partition or region list, with the induced order on its image.
function _realized_map(part,P,ids,limit)
    labels = [ids[p] for p in part.labels]
    assignments = _Assignment[]
    cases = _FencCase[]
    regions = !isempty(part.formulas)
    if regions
        for (i,(s,f)) in enumerate(part.formulas)
            push!(cases,_FencCase(labels[i],s,f))
        end
    else
        push!(assignments,_Assignment(part.ends,labels,falses(length(labels))))
    end
    pairs = sort!(collect(keys(ids)))
    doc = (;domain=part.finite ? :finite : :product, parameters=part.params,source=part.source,
           classifier=regions ? :regions : part.finite ? :table : :cuts,axes=part.axes,
           target=:declared,order=(;n=nvertices(P)),index=nothing,assignments,cases,
           joint_pairs=pairs,validated=true)
    return _FencMap(doc,limit,P)
end

ChangeOfPosets._joint_source(pi::_FencMap) = pi.doc.source
ChangeOfPosets._joint_source_size(pi::_FencMap) = pi.doc.domain === :finite ? pi.doc.source.n : nothing
function ChangeOfPosets._check_joint_classifier!(issues,pi::_FencMap,pairs)
    hasproperty(pi.doc,:joint_pairs) && pi.doc.joint_pairs == pairs ||
        push!(issues,"the projections disagree with the realized pairs")
end

function _check_refinement_input(enc::EncodingResult)
    enc.pi === nothing && _fenc_error("missing source classifier")
    Results.check_encoding_result(enc;throw=true)
end

function _check_refinement_input(input::NamedTuple)
    issues = String[]
    Results._check_result_encoding!(issues,input.P,input.pi)
    isempty(issues) || _fenc_error(join(issues," "))
end

const _JointClassifier = Union{CompiledEncoding,GridEncodingMap,_FencMap,
    Encoding.PostcomposedEncodingMap,Encoding.EncodingMap}
_refinement_input(pi::_JointClassifier) = (;pi,P=EncodingCore.encoding_poset(pi),presentation=nothing)
_refinement_input(enc::EncodingResult) = enc

function ChangeOfPosets.joint_encoding(left::Union{EncodingResult,_JointClassifier},
                                       right::Union{EncodingResult,_JointClassifier};
                                       max_regions=10_000,max_cells=_FENC_MAX_CELLS)
    A,B = _refinement_input(left),_refinement_input(right)
    part = _fenc_call(() -> _realized_partition(A,B;max_regions,max_cells))
    return ChangeOfPosets._joint_image(A.P,B.P,part.labels) do P,ids
        _realized_map(part,P,ids,max_regions)
    end
end
