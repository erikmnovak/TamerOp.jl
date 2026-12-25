# A classifier must respect the order. For a generated target, insert
# the necessary relations. For a fixed target, verify them in place.
function _project_assignment!(T, Q, labels, generated)
    project(a,b) = _project_edge!(T, labels[a],labels[b],generated)
    # Within a repetition all projected steps are loops. A range
    # in one chain is already monotone in a second numbered chain.
    if length(Q.sizes)==1 && length(T.sizes)==1
        for k in 1:length(labels.ends)-1
            project(labels.ends[k],labels.ends[k]+1)
        end
    elseif !isempty(Q.sizes)
        _project_runs!(T,Q,labels,generated)
    elseif length(labels.ends) != 1 || any(labels.ranges)
        _foreach_order_edge(project,Q)
    end
    return T
end

function _check_region_partition(ctx, n)
    n > 0 || _encoding_error("no case covers the source")
    outside = join(("(not xr$i)" for i in 1:n), " ")
    _fringe_sat(ctx, "(and $outside)") && _encoding_error("the cases leave a gap")
    for i in 1:n, j in 1:i-1
        _fringe_sat(ctx, "(and xr$i xr$j)") && _encoding_error("cases $i and $j overlap")
    end
end

# A comparison on the pullback needs exactly the arrows witnessed by
# ordered source grades. Joint regions already form a partition.
function _project_regions!(P, source, predicates, labels, generated; check_partition=true)
    _fringe_solver() do ctx
        _fringe_assert(ctx, _fringe_declarations(length(source), predicates))
        _fringe_assert(ctx, _interval_constraints(source))
        check_partition && _check_region_partition(ctx, length(labels))
        for (i, axis) in enumerate(source)
            op = axis.direction == 1 ? "<=" : ">="
            _fringe_assert(ctx, "(assert ($op x$i y$i))")
        end
        for (i,a) in enumerate(labels), (j,b) in enumerate(labels)
            a == b && continue
            !generated && _fringe_leq(P,a,b) && continue
            _fringe_sat(ctx, "(and xr$i yr$j)") && _project_edge!(P,a,b,generated)
        end
    end
    return P
end

function _check_axis_ends(axis, name, first_cut, first_strict, last_cut, last_strict)
    lo, hi, lc, rc = _oriented_bounds(axis)
    lo === nothing || first_cut > lo || (lc && first_strict && first_cut == lo) ||
        _encoding_error("empty first cell on $name")
    hi === nothing || last_cut < hi || (rc && !last_strict && last_cut == hi) ||
        _encoding_error("empty last cell on $name")
end

# Cut values arrive in the increasing orientation of the source. Keep
# strict comparisons for inspection even when integer lookup uses k+1.
function _cut_axis(axis, name, values, written)
    strict = written
    if axis.integer && any(written)
        values = copy(values)
        for i in eachindex(values)
            written[i] && (values[i] += 1)
        end
        strict = falses(length(values))
    end
    for i in 2:length(values)
        (values[i-1],strict[i-1]) < (values[i],strict[i]) ||
            _encoding_error("axis $name has an empty cell")
    end
    isempty(values) || _check_axis_ends(axis, name, first(values), first(strict), last(values), last(strict))
    return _CutAxis(values, strict, zero(QQ), length(values)+1, written)
end

function _range_axis(axis, name, start, step, n)
    step > 0 && n > 0 || _encoding_error("range requires a positive step and count")
    _check_axis_ends(axis, name, start, false, start + (n-1)*step, false)
    values = start isa QQ ? QQ[start] : _GradeValue[start]
    return _CutAxis(values, falses(0), step, Base.checked_add(n, 1))
end
