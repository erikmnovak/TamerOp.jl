# Store a table as runs. A run either repeats its first label or
# increases by one at each step. The end positions support random access.
struct _Assignment
    ends::Vector{Int}
    first::Vector{Int}
    ranges::BitVector
end
Base.length(a::_Assignment) = isempty(a.ends) ? 0 : last(a.ends)
function _assignment_value(a, k, i)
    a.first[k] + (a.ranges[k] ? i - (k == 1 ? 0 : a.ends[k-1]) - 1 : 0)
end
Base.getindex(a::_Assignment, i::Int) = _assignment_value(a,searchsortedfirst(a.ends,i),i)

_Assignment() = _Assignment(Int[], Int[], BitVector())
function _append_run!(a::_Assignment, first, count, increasing)
    0 < count <= typemax(Int) - length(a) || _encoding_error("invalid run length")
    push!(a.ends, length(a) + count)
    push!(a.first, first)
    push!(a.ranges, increasing)
    return a
end

function _Assignment(runs)
    a = _Assignment()
    for (value, count, increasing) in runs
        _append_run!(a, value, count, increasing)
    end
    return a
end

_identity_assignment(n) = n == 0 ? _Assignment() :
    _Assignment([n], [1], trues(1))

function _foreach_label_run(emit, table::_Assignment)
    offset = 0
    for k in eachindex(table.ends)
        emit(table.first[k], table.ends[k] - offset, table.ranges[k])
        offset = table.ends[k]
    end
    return nothing
end

# Project comparisons through a classifier without expanding a table.
function _project_edge!(P, a, b, generated)
    a==b && return
    if generated
        _fringe_edge!(P,a,b)
    else
        _fringe_leq(P,a,b) || _encoding_error("classifier reverses or loses a comparison")
    end
end

# Intersect the runs with a copy shifted back by one stride. Two constant
# runs contribute one pair. If either label varies, visit each such step.
# The final slab in each block has no successor along this coordinate.
function _project_runs!(T,Q,labels,generated)
    stride = 1
    for width in Iterators.reverse(Q.sizes)
        width == 1 && continue
        block = stride*width
        i = left = right = 1
        while i <= Q.n-stride
            offset = (i-1) % block
            if offset >= block-stride
                i += block-offset
                continue
            end
            while labels.ends[left] < i
                left += 1
            end
            while labels.ends[right] < i+stride
                right += 1
            end
            a = _assignment_value(labels,left,i)
            b = _assignment_value(labels,right,i+stride)
            _project_edge!(T,a,b,generated)
            if labels.ranges[left] || labels.ranges[right]
                i += 1
            else
                i = min(labels.ends[left],labels.ends[right]-stride)+1
            end
        end
        stride = block
    end
end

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
