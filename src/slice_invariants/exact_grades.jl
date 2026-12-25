# Sampling remains sampling, but evaluating the declared sample points must not
# round exact coordinates or merge distinct parameter values.
function _oriented_slice_direction(pi, direction)
    orientation = _source_directions(pi)
    length(direction) == length(orientation) || throw(ArgumentError("slice direction dimension mismatch"))
    oriented = [_orient(orientation[i],direction[i]) for i in eachindex(direction)]
    all(isfinite, oriented) && all(>=(0), oriented) && any(>(0), oriented) || throw(ArgumentError(
        "slice direction must be nonzero and monotone in the encoding's coordinate orientation"))
    return oriented
end

# Exact coordinates can also enter through a direction, an offset or a time.
_has_coordinate(T, x) = x isa T
function _has_coordinate(T, xs::Union{Tuple,AbstractArray})
    S = eltype(xs)
    S <: T && return true
    isconcretetype(S) && S <: Real && return false
    return any(x -> _has_coordinate(T, x), xs)
end

function _slice_scalar(pi, ts, dirs, offs, tmin, tmax, box, box2)
    T = _sample_type(pi)
    T === AlgebraicReal && return T
    inputs = (ts, dirs, offs, tmin, tmax, box, box2)
    _has_coordinate(AlgebraicReal, inputs) && return AlgebraicReal
    T !== nothing && return T
    _has_coordinate(Union{Rational,BigInt,BigFloat}, inputs) && return Rational{BigInt}
    # Retain integer sample times and large offsets even on a floating grid.
    _has_coordinate(Integer, ts) && return Rational{BigInt}
    any(_wide_slice_integer, inputs) && return Rational{BigInt}
    return nothing
end

_wide_slice_integer(x) = x isa Integer && (x <= -(Int64(1) << 53) || x >= (Int64(1) << 53))
_wide_slice_integer(x::Union{Tuple,AbstractArray}) = !(eltype(x) <: AbstractFloat) && any(_wide_slice_integer,x)

function _exact_box_scalar(box)
    _has_coordinate(AlgebraicReal, box) && return AlgebraicReal
    if all(a -> eltype(a) <: Union{Integer,Rational}, box) ||
       _has_coordinate(Union{Rational,BigInt,BigFloat}, box) || _wide_slice_integer(box)
        return Rational{BigInt}
    end
    return nothing
end

function _slice_arithmetic(pi, dirs, offs, box, kw)
    T = _slice_scalar(pi, get(kw,:ts,nothing), dirs, offs, get(kw,:tmin,nothing),
                      get(kw,:tmax,nothing), box, get(kw,:box2,nothing))
    # Interpolating integer corners can introduce rationals such as 1/3.
    # Account for them before choosing the direct or compiled calculation.
    if T === nothing && (offs === :auto || offs === nothing) && box isa Tuple
        return _exact_box_scalar(box)
    end
    return T
end

# Resolve lattice bounds before deciding whether a window has to be inferred.
function _slice_parameters(kw)
    lower, upper = get(kw,:kmin,nothing), get(kw,:kmax_param,nothing)
    params = Base.structdiff(NamedTuple(kw), (; kmin=nothing, kmax_param=nothing,
                                           default_weight=nothing, lengthscale=nothing))
    lower === nothing && upper === nothing && return params
    any(k -> get(params,k,nothing) !== nothing, (:ts,:tmin,:tmax)) &&
        throw(ArgumentError("use either lattice bounds or ts/tmin/tmax"))
    a, b = something(lower,0), something(upper,100)
    a isa Integer && b isa Integer && a <= b ||
        throw(ArgumentError("expected ordered integer lattice bounds"))
    return (; params..., ts=a:b)
end

_needs_slice_window(kw) = all(k -> get(kw,k,nothing) === nothing, (:ts,:tmin,:tmax))

function _sample_grade(axes,x)
    axes === nothing && return x
    any(a -> a.integer,axes) || return x
    return ntuple(length(x)) do i
        axes[i].integer || return x[i]
        isinteger(x[i]) || throw(ArgumentError("sample is not an integer on lattice axis $i"))
        BigInt(x[i])
    end
end

# The integer times admissible so far have the form r + step*k. On
# the next moving lattice axis, clear denominators in x + d*(r+step*k).
# The resulting linear congruence either fixes one residue of k or has
# no solution. A stationary lattice axis leaves the time unconstrained.
function _lattice_times(axes, x, d)
    axes === nothing && return nothing
    r,step = big(0),big(1)
    moving = false
    for i in eachindex(d)
        axes[i].integer && !iszero(d[i]) || continue
        moving = true
        a,v = try
            Rational{BigInt}(x[i]), Rational{BigInt}(d[i])
        catch err
            err isa InexactError || rethrow()
            # If x + t*d is integral for an integer t, its irrational part
            # vanishes. An irrational velocity determines at most one t.
            velocity = _irrational_part(AlgebraicReal(d[i]))
            if !iszero(velocity)
                t = -_irrational_part(AlgebraicReal(x[i])) / velocity
                if isinteger(t) && all(j -> !axes[j].integer || isinteger(x[j] + t*d[j]), eachindex(d))
                    return BigInt(t), big(0)
                end
            end
            throw(ArgumentError("no integer time gives a lattice point on this line"))
        end
        if iszero(r) && isinteger(a)
            step = lcm(step,denominator(v))
            continue
        end
        m = lcm(denominator(a),denominator(v))
        b = numerator(v)*div(m,denominator(v))
        rhs = -numerator(a)*div(m,denominator(a)) - b*r
        g,u,_ = gcdx(step*b,m)
        iszero(rem(rhs,g)) || throw(ArgumentError("no integer time gives a lattice point on this line"))
        period = div(m,g)
        r += step*mod(u*div(rhs,g),period)
        step *= period
    end
    return moving ? (r,step) : nothing
end

function _check_sample_bounds(nsteps, tmin, tmax)
    nsteps > 0 || throw(ArgumentError("nsteps must be positive"))
    (tmin === nothing || isfinite(tmin)) && (tmax === nothing || isfinite(tmax)) ||
        throw(ArgumentError("sample bounds must be finite"))
    return nothing
end

function _exact_sampled_chain(::Type{T}, pi, x0, dir, opts;
        ts=nothing, tmin=nothing, tmax=nothing, nsteps::Int=1001,
        box2=nothing, drop_unknown::Bool=true, dedup::Bool=true,
        check_chain::Bool=false, endpoints=false) where T
    all(isfinite,x0) || throw(ArgumentError("slice offsets must be finite"))
    x, d = _grade_convert.(T, x0), _grade_convert.(T, dir)
    axes = _grade_axes(pi)
    n = dimension(pi)
    length(x) == length(d) == n || throw(ArgumentError("slice coordinate dimension mismatch"))
    _oriented_slice_direction(pi, d)
    _check_sample_bounds(nsteps, tmin, tmax)
    if ts !== nothing
        # Invalid times must not disappear when the line misses a window.
        times = T[]
        for raw in ts
            isfinite(raw) || throw(ArgumentError("sample times must be finite"))
            t = _grade_convert(T, raw)
            isempty(times) || last(times) <= t ||
                throw(ArgumentError("sample times must be nondecreasing"))
            push!(times, t)
        end
    end
    lower = tmin === nothing ? nothing : _grade_convert(T, tmin)
    upper = tmax === nothing ? nothing : _grade_convert(T, tmax)
    boxes = (opts.box, box2)
    for raw in boxes
        raw === nothing && continue
        box = _resolve_box(pi, raw)
        length(box[1]) == length(box[2]) == n || throw(ArgumentError("slice window dimension mismatch"))
        all(box[1] .<= box[2]) || throw(ArgumentError("slice window endpoints must be ordered"))
        for i in 1:n
            a, b = _grade_convert(T, box[1][i]), _grade_convert(T, box[2][i])
            if iszero(d[i])
                a <= x[i] <= b || return Int[], T[]
            else
                u,v = minmax((a-x[i])/d[i], (b-x[i])/d[i])
                lower = lower === nothing ? u : max(lower,u)
                upper = upper === nothing ? v : min(upper,v)
            end
        end
    end
    lower !== nothing && upper !== nothing && lower > upper && return Int[], T[]
    if ts === nothing
        lower !== nothing && upper !== nothing || throw(ArgumentError("slice_chain needs finite tmin/tmax or a clipping box"))
        lattice = _lattice_times(axes,x,d)
        times = if lattice !== nothing
            r,step = lattice
            if iszero(step)
                lower <= r <= upper || return Int[], T[]
                T[r]
            else
                start,stop = ceil(BigInt,(lower-r)/step),floor(BigInt,(upper-r)/step)
                start > stop && return Int[], T[]
                count = Int(min(nsteps, stop-start+1))
                count == 1 ? T[r+step*start] :
                    T[r+step*(start+div((stop-start)*i,count-1)) for i in 0:count-1]
            end
        else
            nsteps == 1 ? [lower] : [lower+(upper-lower)*((i-1)//(nsteps-1)) for i in 1:nsteps]
        end
        all(isfinite, times) || throw(ArgumentError("sample times must be finite"))
    end
    chain = Int[]; values = T[]
    tail = _SampleTail(T)
    strict = opts.strict === nothing ? true : opts.strict
    for t in times
        lower !== nothing && t < lower && continue
        upper !== nothing && t > upper && continue
        p = x .+ t .* d
        grade = _sample_grade(axes,p)
        rid = _outside_window(pi,grade) ? 0 : locate(pi,grade)
        if rid == 0
            drop_unknown && continue
            strict && throw(ArgumentError("slice sample is outside the represented region"))
            endpoints && _unknown_barcode_sample()
        end
        repeated = dedup && !isempty(chain) && last(chain) == rid
        _record_time!(tail,t,repeated)
        repeated && continue
        push!(chain,rid); push!(values,t)
    end
    check_chain && !isempty(chain) && _check_chain_monotone(pi,x,d,chain,values;strict=strict)
    endpoints && tail.removed && push!(values,_sample_endpoint(tail))
    return chain,values
end

# Normalize in the chosen arithmetic, including for continuous H0 lines.
function _normalize_slice_direction(d, mode)
    mode === :none && return d
    scale = mode === :L1 ? sum(abs, d) :
            mode === :Linf ? maximum(abs, d) :
            throw(ArgumentError("normalize_dirs must be :none, :L1, or :Linf"))
    isfinite(scale) && scale > 0 || throw(ArgumentError("invalid slice direction norm"))
    return d ./ scale
end

function _compile_exact_slices(::Type{T}, pi, dirs, offs, opts, normalize_dirs,
        direction_weight, offset_weights, normalize_weights, drop_unknown, filtered) where T
    directions = map(collect(dirs)) do raw
        d = T[_grade_convert(T, v) for v in raw]
        _oriented_slice_direction(pi, d)
        _normalize_slice_direction(d, normalize_dirs)
    end
    offsets = [T[_grade_convert(T, v) for v in x] for x in offs]
    nd,no = length(directions),length(offsets)
    nd > 0 && no > 0 || throw(ArgumentError("directions and offsets must be nonempty"))
    wdir = Float64[SliceInvariants.direction_weight(_oriented_slice_direction(pi,d),direction_weight) for d in directions]
    weights = _slice_weight_matrix(wdir,_offset_sample_weights(offsets,offset_weights),normalize_weights)
    chains = Vector{Int}[]
    values = Vector{T}[]
    for d in directions, x in offsets
        chain, vals = _exact_sampled_chain(T,pi,x,d,opts;endpoints=true,drop_unknown=drop_unknown,filtered...)
        push!(chains,chain); push!(values,vals)
    end
    return _compiled_slice_plan_from_vectors(directions,offsets,weights,chains,values,nd,no)
end
