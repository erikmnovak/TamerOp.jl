# Common subdivisions of finite sources, exact cuts and polynomial cases.
function _refinement_limit(n,limit,name)
    limit === nothing || n <= limit || _unsupported("joint refinement exceeds $name=$limit")
end

function _common_axis(a,b,limit)
    a.size == 1 && return b
    b.size == 1 && return a
    a.size == b.size && a.values == b.values && a.step == b.step && a.strict == b.strict &&
        return a
    _refinement_limit(max(a.size,b.size)-1,limit,"max_cells")
    tests = Tuple{_GradeValue,Bool}[]
    for axis in (a,b), i in 1:axis.size-1
        push!(tests,(_cut_value(axis,i), !isempty(axis.strict) && axis.strict[i]))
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
    return _CutAxis(values,strict,zero(QQ),length(values)+1)
end

function _common_source(a,b)
    (a.domain === :finite) == (b.domain === :finite) || _encoding_error("different source domains")
    if a.domain !== :finite
        length(a.source) == length(b.source) && all(zip(a.source,b.source)) do (u,v)
            u.direction == v.direction && u.integer == v.integer &&
                _oriented_bounds(u) == _oriented_bounds(v)
        end || _encoding_error("source intervals, types and directions must agree")
    end
    return a.source
end

function _check_finite_source(Q,R,limit)
    Q.n == R.n && (Q.labels === nothing) == (R.labels === nothing) ||
        _encoding_error("different finite sources")
    if Q.labels !== nothing
        keys(Q.labels) == keys(R.labels) || _encoding_error("different finite grade names")
    end
    if Q.labels != R.labels || Q.sizes != R.sizes || Q.succ != R.succ
        _refinement_limit(Q.n,limit,"max_cells")
        for (P,S) in ((Q,R),(R,Q))
            ids = P.labels === nothing ? (1:P.n) :
                [S.labels[name] for name in _finite_grades(P,1:P.n)]
            _foreach_order_edge(P) do i,j
                _fringe_leq(S,ids[i],ids[j]) || _encoding_error("different finite source orders")
            end
        end
    end
    return nothing
end

# Normalize parameter names by index. The parsed expressions already refer
# to positions, and only the text for a subsequent export needs renaming.
function _joint_cases(enc, partition, params)
    _, stages = _classifier_stages(enc.pi, nvertices(enc.P))
    return map(partition.cases) do c
        label = foldl((i,stage) -> stage[i], stages; init=c.label)
        formula = partition.parameters == params ? c.formula : _predicate_text(c.predicate, params)
        _RegionCase(label, formula, c.predicate)
    end
end

function _region_cases(enc,d,params,limit;cell=nothing)
    d.classifier === :regions && return _joint_cases(enc,d,params)
    axes = _partition_axes(d)
    sizes = Tuple(a.size for a in axes)
    cell === nothing && _refinement_limit(prod(big,sizes),limit,"max_cells")
    function predicate(i,k)
        axis = axes[i]
        name = d.source[i].direction == 1 ? _variable(i) : _fringe_node(:neg,_variable(i))
        return _cut_predicate(name,_cut_value(axis,k),!isempty(axis.strict) && axis.strict[k])
    end
    tests = cell === nothing ? [[predicate(i,k) for k in 1:sizes[i]-1] for i in eachindex(axes)] : nothing
    test(i,k) = tests === nothing ? predicate(i,k) : tests[i][k]
    cases = _RegionCase[]
    for p in (cell === nothing ? CartesianIndices(sizes) : (cell,))
        conditions = _FringeExpr[]
        for i in eachindex(d.axes)
            j = p[i]
            j > 1 && push!(conditions,test(i,j-1))
            j < sizes[i] && push!(conditions,_fringe_node(:not,test(i,j)))
        end
        condition = _conjunction(conditions)
        grade = ntuple(i -> _sample_axis(d.source[i],axes[i],p[i]),length(sizes))
        label = EncodingCore.locate(enc.pi,grade)
        push!(cases,_region_case(label,condition,params))
    end
    return cases
end

function _polynomial_joint(emit,lists,source,limit)
    _refinement_limit(prod(big(length(l)) for l in lists),limit,"max_cells")
    offsets = cumsum([0; [length(l) for l in lists]])
    _fringe_solver() do ctx
        exprs = [c.predicate for c in Iterators.flatten(lists)]
        _fringe_assert(ctx,_fringe_declarations(length(source),exprs))
        _fringe_assert(ctx,_interval_constraints(source))
        for ids in Iterators.product(map(eachindex,lists)...)
            terms = join(("xr$(offsets[k]+ids[k])" for k in eachindex(ids)), " ")
            _fringe_sat(ctx,"(and $terms)") || continue
            cases = map(getindex,lists,ids)
            formula = join(("($(c.formula))" for c in cases)," and ")
            expr = reduce((x,y) -> _fringe_node(:and,x,y),map(c -> c.predicate,cases))
            emit(map(c -> c.label,cases),(formula,expr))
        end
    end
end

# The join only changes when a generator or a relation enters. Lookup
# still uses the original axes, so the numerical labels do not change.
function _partition_axes(d)
    hasproperty(d,:index) && d.index isa _JoinIndex || return d.axes
    return map(1:2) do k
        a = d.axes[k]
        coords = k == 1 ? d.index.x.coords : d.index.y.coords
        indices = [c-1 for c in coords if c>1]
        values = _GradeValue[_cut_value(a,i) for i in indices]
        flags = isempty(a.strict) ? falses(length(values)) : a.strict[indices]
        _CutAxis(values,flags,zero(QQ),length(coords))
    end
end

function _realized_partition(A,B;max_regions,max_cells,auxiliary=nothing)
    _check_cell_budget(max_cells)
    max_regions === nothing || (max_regions isa Int && max_regions > 0) ||
        _encoding_error("expected a positive max_regions or nothing")
    _check_refinement_input(A)
    _check_refinement_input(B)
    a,b = _refinement_partition(A),_refinement_partition(B)
    source = _common_source(a,b)
    finite = a.domain === :finite
    grades = auxiliary === :grades
    grades && !finite && _encoding_error("grade witnesses require a finite source")
    extra = auxiliary !== nothing && !grades
    if extra
        _check_refinement_input(auxiliary)
        c = _refinement_partition(auxiliary)
        _common_source(a,c)
        finite && _check_finite_source(source,c.source,max_cells)
    end
    inputs = extra ? (A,B,auxiliary) : (A,B)
    docs = extra ? (a,b,c) : (a,b)
    params = finite ? String[] : ["x$i" for i in eachindex(source)]
    T = auxiliary === nothing ? _Cell : NTuple{3,Int}
    labels = T[]
    seen = Set{T}()
    ends = Int[]
    axes = _CutAxis[]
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
    pair(x) = map(e -> EncodingCore.locate(e.pi,x),inputs)
    if finite
        _check_finite_source(source,b.source,max_cells)
        source.labels === nothing || _refinement_limit(source.n,max_cells,"max_cells")
        names = source.labels === nothing ? nothing : _finite_grades(source,1:source.n)
        if grades
            _refinement_limit(source.n,max_cells,"max_cells")
            _refinement_limit(source.n,max_regions,"max_regions")
            for i in 1:source.n
                emit((pair(names === nothing ? i : names[i])...,i),1)
            end
        elseif names === nothing && !isempty(source.sizes) && source.n > 0
            widths = Tuple(source.sizes)
            _visit_label_runs(emit,p -> pair(_cell_number(widths,p)),one.(widths),widths)
        else
            _refinement_limit(source.n,max_cells,"max_cells")
            for i in 1:source.n
                emit(pair(names === nothing ? i : names[i]),1)
            end
        end
    elseif any(d -> d.classifier === :regions,docs)
        lists = map((e,d) -> _region_cases(e,d,params,max_cells),inputs,docs)
        _polynomial_joint(lists,source,max_cells) do p,f
            record(p)
            push!(formulas,f)
        end
    else
        subdivisions = map(_partition_axes,docs)
        for i in eachindex(source)
            push!(axes,reduce((x,y) -> _common_axis(x,y,max_cells),
                              (s[i] for s in subdivisions)))
        end
        sizes = Tuple(axis.size for axis in axes)
        foldl(Base.checked_mul,sizes;init=1)
        function at(cell)
            grade = ntuple(i -> _sample_axis(source[i],axes[i],cell[i]),length(axes))
            return pair(grade)
        end
        _visit_label_runs(emit,at,ntuple(_ -> 1,length(axes)),sizes)
    end
    return (;labels,ends,formulas,params,axes,source,finite)
end

# The classifier uses the same query and serialization interface as a Fenc
# table, cut partition or region list, with the induced order on its image.
function _realized_map(part,P,ids,limit)
    labels = [ids[p] for p in part.labels]
    assignments = _Assignment[]
    cases = _RegionCase[]
    regions = !isempty(part.formulas)
    if regions
        for (i,(s,f)) in enumerate(part.formulas)
            push!(cases,_RegionCase(labels[i],s,f))
        end
    else
        push!(assignments,_Assignment(part.ends,labels,falses(length(labels))))
    end
    pairs = sort!(collect(keys(ids)))
    doc = (;domain=part.finite ? :finite : :product, parameters=part.params,source=part.source,
           classifier=regions ? :regions : part.finite ? :table : :cuts,axes=part.axes,
           target=:declared,order=(;n=nvertices(P)),index=nothing,assignments,cases,
           joint_pairs=pairs,validated=true)
    return _PartitionMap(doc,limit,P)
end

ChangeOfPosets._joint_source(pi::_PartitionMap) = pi.partition.source
ChangeOfPosets._joint_source_size(pi::_PartitionMap) = pi.partition.domain === :finite ? pi.partition.source.n : nothing
function ChangeOfPosets._check_joint_classifier!(issues,pi::_PartitionMap,pairs)
    hasproperty(pi.partition,:joint_pairs) && pi.partition.joint_pairs == pairs ||
        push!(issues,"the projections disagree with the realized pairs")
end

function _check_refinement_input(enc::EncodingResult)
    enc.pi === nothing && _encoding_error("missing source classifier")
    Results.check_encoding_result(enc;throw=true)
end

function _check_refinement_input(input::NamedTuple)
    issues = String[]
    Results._check_result_encoding!(issues,input.P,input.pi)
    isempty(issues) || _encoding_error(join(issues," "))
end

const _JointClassifier = Union{CompiledEncoding,GridEncodingMap,_PartitionMap,
    Encoding.PostcomposedEncodingMap,Encoding.EncodingMap}
_refinement_input(pi::_JointClassifier) = (;pi,P=EncodingCore.encoding_poset(pi),presentation=nothing)
_refinement_input(enc::EncodingResult) = enc

function ChangeOfPosets.joint_encoding(left::Union{EncodingResult,_JointClassifier},
                                       right::Union{EncodingResult,_JointClassifier};
                                       max_regions=10_000,max_cells=_DEFAULT_MAX_CELLS,lazy::Bool=false)
    A,B = _refinement_input(left),_refinement_input(right)
    lazy && return _lazy_joint(A,B,max_cells)
    part = _encoding_call(() -> _realized_partition(A,B;max_regions,max_cells))
    return ChangeOfPosets._joint_image(A.P,B.P,part.labels) do P,ids
        _realized_map(part,P,ids,max_regions)
    end
end

# Structural checks on a joint image alone cannot establish these equations.
function _check_factorization(A,B,joint;max_regions,max_cells)
    max_regions === nothing || (max_regions isa Int && max_regions>0) ||
        _encoding_error("expected a positive max_regions or nothing")
    _refinement_limit(nvertices(ChangeOfPosets.common_poset(joint)),max_regions,"max_regions")
    ChangeOfPosets.check_joint_encoding(joint;throw=true)
    A.P === joint.pi1.P && B.P === joint.pi2.P ||
        _encoding_error("the supplied joint classifier has different targets")
    part = _encoding_call(() -> _realized_partition(A,B;max_regions,max_cells,
        auxiliary=_refinement_input(joint.pi)))
    for (a,b,i) in part.labels
        joint.pi1.pi_of_q[i] == a && joint.pi2.pi_of_q[i] == b ||
            _encoding_error("joint projections at vertex $i disagree with the input classifiers")
    end
    length(unique(last.(part.labels))) == nvertices(ChangeOfPosets.common_poset(joint)) ||
        _encoding_error("the supplied joint classifier omits vertices")
end

function ChangeOfPosets.check_joint_encoding(joint::ChangeOfPosets.JointEncodingResult,
                                             A::EncodingResult,B::EncodingResult;
                                             throw::Bool=false,max_regions=10_000,
                                             max_cells=_DEFAULT_MAX_CELLS)
    issues = String[]
    try
        _check_factorization(A,B,joint;max_regions,max_cells)
    catch err
        (throw || !(err isa ArgumentError)) && rethrow()
        push!(issues,sprint(showerror,err))
    end
    return ChangeOfPosets.JointEncodingValidationSummary((;valid=isempty(issues),
        nsource=ChangeOfPosets._joint_source_size(joint.pi),
        nregions=nvertices(ChangeOfPosets.common_poset(joint)),issues))
end

"""
    translated_encodings(result)

Return the left and right encodings on the common classifier of a realized
refinement. Each can be queried by grade or written with `write_fenc`.
An abstract product has no such classifier.
"""
function translated_encodings(r::ChangeOfPosets.CommonRefinementTranslationResult)
    r.encodings === nothing && _encoding_error("use common_refinement with realized=true")
    return r.encodings
end

"""
    LazyJointEncoding

A joint classifier queried by grade. Its labels are pairs of numerical
vertices. Use `locate(encoding_map(view), x)` for a realized pair and
`translated_modules(view)` for the two diagrams queried at these pairs.
Use `is_realized(view, pair)` or `encoding_fiber(view, pair)` for a proposed
pair. An exhausted search budget raises `UnsupportedFenc`.
"""
struct LazyJointEncoding{L,R}
    left::L
    right::R
    max_cells::Union{Nothing,Int}
end
function _joint_partitions(A,B,max_cells)
    _check_refinement_input(A)
    _check_refinement_input(B)
    a,b = _refinement_partition(A),_refinement_partition(B)
    _common_source(a,b)
    if A isa EncodingResult && B isa EncodingResult
        Results._coefficient_field(A) == Results._coefficient_field(B) ||
            _encoding_error("different coefficient fields")
    end
    a.domain === :finite && _check_finite_source(a.source,b.source,max_cells)
    return a,b
end
function _lazy_joint(A,B,max_cells)
    _check_cell_budget(max_cells)
    _joint_partitions(A,B,max_cells)
    return LazyJointEncoding(A,B,max_cells)
end
EncodingCore.encoding_map(view::LazyJointEncoding) = view
_joint_pair(view,x) = (EncodingCore._rank_label(view.left.pi,x,true),
                       EncodingCore._rank_label(view.right.pi,x,true))
EncodingCore.locate(v::LazyJointEncoding,x) = _joint_pair(v,x)
EncodingCore.locate(v::LazyJointEncoding,x::NTuple{N,<:Real}) where N = _joint_pair(v,x)
EncodingCore.locate(v::LazyJointEncoding,x::AbstractVector) = _joint_pair(v,x)
describe(view::LazyJointEncoding) = (;kind=:lazy_joint_encoding,
    left_vertices=nvertices(view.left.P),right_vertices=nvertices(view.right.P),materialized=false)
Base.show(io::IO,::LazyJointEncoding) = print(io,"LazyJointEncoding(labels=vertex pairs)")
struct _PairProjection
    index::Int
end
EncodingCore.locate(p::_PairProjection,i::_Cell) = i[p.index]
ChangeOfPosets.projection_maps(::LazyJointEncoding) =
    (left=_PairProjection(1),right=_PairProjection(2))
struct _ProjectedDiagram{D,P,V}
    diagram::D
    posets::P
    index::Int
    view::V
end
function _pair_vertex(M,i)
    for k in 1:2
        Modules._diagram_vertex(M.posets[k],i[k])
    end
    M.view === nothing || is_realized(M.view,i) ||
        _encoding_error("the pair $i is not attained on the source")
    return i[M.index]
end
Modules.dim_at(M::_ProjectedDiagram,i::_Cell) = Modules.dim_at(M.diagram,_pair_vertex(M,i))
function Modules.structure_map(M::_ProjectedDiagram;source::_Cell,target::_Cell)
    i,j = _pair_vertex(M,source),_pair_vertex(M,target)
    all(k -> FiniteFringe.leq(M.posets[k],source[k],target[k]),1:2) ||
        _encoding_error("expected ordered pairs of labels")
    return Modules.structure_map(M.diagram;source=i,target=j)
end
"""
    translated_modules(view::LazyJointEncoding; check=true)

Check that each queried pair occurs before projecting it to the component
diagrams. For pairs already obtained from `locate(encoding_map(view), x)`,
use `check=false` to skip the search for a second witness.
"""
function ChangeOfPosets.translated_modules(v::LazyJointEncoding{<:EncodingResult,<:EncodingResult};check::Bool=true)
    posets = (v.left.P,v.right.P)
    view = check ? v : nothing
    return (left=_ProjectedDiagram(Modules._query_diagram(v.left),posets,1,view),
            right=_ProjectedDiagram(Modules._query_diagram(v.right),posets,2,view))
end
