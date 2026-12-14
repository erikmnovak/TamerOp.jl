# Exact searches on a product of circles and lines. The spatial tree is
# independent of the cutoffs and radii. Only its active representatives change.

function _component_number(x, name)
    x isa Union{Integer,Rational,AbstractFloat} && !(x isa Bool) && isfinite(x) ||
        throw(ArgumentError("$name must be a finite integer, rational or floating point number."))
    return QQ(x)
end

struct _ComponentMetric{T<:Integer}
    points::Matrix{T}       # each column is an observation
    periods::Vector{T}      # zero denotes a line
    radii::Vector{T}
end

# Use a common integer unit, including for binary floating point inputs. The
# bound covers the whole sum of squares and the intermediate differences.
function _component_metric(cloud, periods, radii)
    X = point_matrix(cloud)
    n, d = size(X)
    p = QQ[t === nothing ? 0 : _component_number(t, "period") for t in periods]
    all(k -> periods[k] === nothing || p[k] > 0, 1:d) ||
        throw(ArgumentError("Use a positive period or nothing for each coordinate."))
    x = Matrix{QQ}(undef, d, n)
    unit = foldl(lcm, denominator.(p); init=big(1))
    for r in radii
        unit = lcm(unit, denominator(r))
    end
    bound = max(maximum(p), maximum(radii))
    for k in 1:d
        for i in 1:n
            v = _component_number(X[i,k], "coordinate")
            x[k,i] = iszero(p[k]) ? v : mod(v, p[k])
            unit = lcm(unit, denominator(x[k,i]))
        end
        # Translate a linear coordinate so every stored value is nonnegative.
        if iszero(p[k])
            row = view(x,k,:)
            row .-= minimum(row)
            bound = max(bound, maximum(row))
        end
    end
    largest = numerator(bound * unit)
    limit = d * largest^2
    T = limit <= typemax(Int64) ? Int64 : limit <= typemax(Int128) ? Int128 : BigInt
    scale(v) = T(numerator(v) * div(unit, denominator(v)))
    return _ComponentMetric(map(scale, x), map(scale, p), map(scale, radii))
end

struct _ComponentTree{T}
    ids::Vector{Int}
    position::Vector{Int}
    low::Matrix{T}
    high::Matrix{T}
    active::Vector{Int}     # 0 empty, -1 mixed, otherwise a common representative
end

# A subtree with m leaves occupies 2m-1 consecutive nodes in preorder.
function _component_tree!(tree, x, node, first, last)
    ids = tree.ids
    axis = 1
    for k in axes(x,1)
        lo = hi = x[k,ids[first]]
        for j in first+1:last
            y = x[k,ids[j]]
            lo = min(lo, y)
            hi = max(hi, y)
        end
        tree.low[k,node] = lo
        tree.high[k,node] = hi
        if hi - lo > tree.high[axis,node] - tree.low[axis,node]
            axis = k
        end
    end
    if first == last
        tree.position[ids[first]] = first
        return
    end
    mid = div(first + last, 2)
    # A median at mid alone need not separate the two halves. Sorting the
    # IDs ensures the child boxes meet at most at a tie on the chosen axis.
    coords = view(x,axis,:)
    sort!(view(ids,first:last); by=i -> coords[i])
    _component_tree!(tree, x, node+1, first, mid)
    _component_tree!(tree, x, node+2*(mid-first+1), mid+1, last)
    return
end

function _component_tree(metric)
    x = metric.points
    d, n = size(x)
    tree = _ComponentTree(collect(1:n), zeros(Int,n), similar(x,d,2n-1),
                          similar(x,d,2n-1), zeros(Int,2n-1))
    _component_tree!(tree, x, 1, 1, n)
    return tree
end

# Distance to a closed interval on the circle can be attained through
# either end of the interval. At a leaf this tests the actual edge.
@inline function _component_near_box(metric, i, low, high, j, radius2)
    total = zero(radius2)
    for k in axes(metric.points,1)
        x, lo, hi = metric.points[k,i], low[k,j], high[k,j]
        lo <= x <= hi && continue
        p = metric.periods[k]
        delta = x < lo ? lo - x : x - hi
        if !iszero(p)
            delta = min(delta, x < lo ? p - (hi - x) : p - (x - lo))
        end
        total += delta * delta
        total > radius2 && return false
    end
    return true
end

function _component_edge!(s, i, j)
    length(s.edges) < s.edge_limit ||
        throw(ArgumentError("Component forest exceeds the construction budget."))
    _uf_union!(s.parent, s.sizes, i, j)
    push!(s.earlier[i], j)
    push!(s.edges, (i,j))
    push!(s.stages, s.stage)
end

# Insert i and join every active component meeting its closed ball. A node
# certified to be in one component stays so as further unions take place.
# A mixed node may become homogeneous later. Rechecking it is always safe.
function _component_insert!(s, i, node, first, last)
    tree = s.tree
    current = tree.active[node]
    inserting = first <= tree.position[i] <= last
    if !inserting
        current == 0 && return
        if current > 0 && _uf_find!(s.parent,current) == _uf_find!(s.parent,i)
            return
        end
        _component_near_box(s.metric,i,tree.low,tree.high,node,s.radius2) || return
    end
    if first == last
        if inserting
            tree.active[node] = i
        else
            _component_edge!(s,i,current)
        end
        return
    end
    mid = div(first + last, 2)
    left, right = node+1, node+2*(mid-first+1)
    _component_insert!(s, i, left, first, mid)
    _component_insert!(s, i, right, mid+1, last)
    a, b = tree.active[left], tree.active[right]
    tree.active[node] = if a == 0
        b
    elseif b == 0
        a
    elseif a > 0 && b > 0 && _uf_find!(s.parent,a) == _uf_find!(s.parent,b)
        a
    else
        -1
    end
    return
end

function _component_partition!(labels, parent, lookup, active)
    fill!(lookup, 0)
    reps = Int[]
    for i in eachindex(labels)
        active[i] || continue
        root = _uf_find!(parent,i)
        if lookup[root] == 0
            push!(reps, i)
            lookup[root] = length(reps)
        end
        labels[i] = lookup[root]
    end
    return reps
end

function _component_sweep(metric, sample, scores, edge_limit)
    n = length(scores)
    tree = _component_tree(metric)
    order = sortperm(scores; rev=true)
    edges = NTuple{2,Int}[]
    stages = Int[]
    earlier = [Int[] for _ in 1:n]
    parent, sizes, lookup = collect(1:n), ones(Int,n), zeros(Int,n)
    active = falses(n)
    labels = zeros(Int, n, length(sample.grades))
    reps = Vector{Vector{Int}}(undef, length(sample.grades))
    for (stage, radius) in enumerate(metric.radii)
        fill!(tree.active, 0)
        fill!(active, false)
        fill!(sizes, 1)
        parent .= 1:n
        s = (; metric, tree, parent, sizes, edges, stages, stage, earlier, edge_limit,
               radius2=radius^2)
        cursor = 1
        for g in sample.groups[stage]
            cutoff = sample.keys[g][1]
            while cursor <= n && scores[order[cursor]] >= cutoff
                i = order[cursor]
                active[i] = true
                # Insertion order is the same for all radii, so the other
                # endpoint of every earlier witness is already active.
                for j in earlier[i]
                    _uf_union!(parent, sizes, i, j)
                end
                _component_insert!(s, i, 1, 1, n)
                cursor += 1
            end
            reps[g] = _component_partition!(view(labels,:,g), parent, lookup, active)
        end
    end
    return (; labels, reps, edges, stages)
end
