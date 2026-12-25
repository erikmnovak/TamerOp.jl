# Paired measurements for short, repeated queries with retained preparation.
# Warm the complete timed wrapper; keep collections and compilation in the data.
function _timed_query_batch(f::F, evals::Int) where F
    stats = @timed for _ in 1:evals
        f()
    end
    return (seconds=stats.time, bytes=stats.bytes, gc_seconds=stats.gctime,
            compile_seconds=stats.compile_time, recompile_seconds=stats.recompile_time)
end

function _paired_query_samples(left::F, right::G; reps::Int=9, evals::Int=16) where {F,G}
    left_warm = _timed_query_batch(left, evals)
    right_warm = _timed_query_batch(right, evals)
    left_samples = Vector{typeof(left_warm)}(undef, reps)
    right_samples = Vector{typeof(right_warm)}(undef, reps)
    for sample in 1:reps
        GC.gc()
        if isodd(sample)
            left_samples[sample] = _timed_query_batch(left, evals)
            right_samples[sample] = _timed_query_batch(right, evals)
        else
            right_samples[sample] = _timed_query_batch(right, evals)
            left_samples[sample] = _timed_query_batch(left, evals)
        end
    end
    return (; left=left_samples, right=right_samples, evals)
end

function _paired_query_ns(samples, npoints)
    function median_ns(side)
        @test all(s -> s.compile_seconds == 0 && s.recompile_seconds == 0, side)
        times = sort!([s.seconds for s in side])
        return 1.0e9 * times[cld(length(times), 2)] / (npoints * samples.evals)
    end
    return median_ns(samples.left), median_ns(samples.right)
end

# Both modes use the same box table. Alternate the order of the two scans
# and compare their labels outside the timed batches.
function _check_box_locate_budget(pi, xs; strict_ci::Bool)
    fast = Vector{Int}(undef, length(xs))
    verified = similar(fast)
    samples = _paired_query_samples(
        () -> map!(x -> EC.locate(pi, (x,); mode=:fast), fast, xs),
        () -> map!(x -> EC.locate(pi, (x,); mode=:verified), verified, xs))
    println("PL box locate timing guard (fast, verified) for ", length(xs), " points: ", samples)
    @test fast == verified
    @test all(>(0), fast)
    fast_ns, verified_ns = _paired_query_ns(samples, length(xs))
    if strict_ci
        @test fast_ns <= 1.15 * verified_ns + 10.0
    else
        @test fast_ns <= 1.3 * verified_ns + 20.0
    end
end
