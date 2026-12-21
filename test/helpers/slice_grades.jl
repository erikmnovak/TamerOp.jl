@testset "Grade arithmetic and slice requests" begin
    S = TamerOp.SliceInvariants
    K = Int64(1) << 53
    function chain_encoding(xs, first_map=1; sign=1)
        n = length(xs)
        P = FF.ProductOfChainsPoset((n,))
        pi = EC.GridEncodingMap(P, (xs,); orientation=(sign,))
        maps = Dict((i,i+1) => QQ[i == 1 ? first_map : 1;;] for i in 1:n-1)
        return RES.EncodingResult(P, MD.PModule{QQ}(P, ones(Int,n), maps), pi)
    end
    function reopen(e)
        io = IOBuffer()
        write_fenc(io, e)
        return encode(read_fenc(seekstart(io)))
    end
    line(e, ts; d=[1], x=[0], kw...) =
        only(slice_barcodes(e; directions=[d], offsets=[x], ts, threads=false, kw...).barcodes)
    interval(a,b) = encode([TOA.BoxUpset([a])], [TOA.BoxDownset([b])], ones(QQ,1,1),
        TOA.EncodingOptions(; backend=:pl_backend, field=CM.QQField()))

    @testset "A zero map splits the bar at exactly one third" begin
        a, b = (chain_encoding(QQ[0,1//3,1], m) for m in 0:1)
        for ts in ([0,1//3,1//2], QQ[0,1//3,1//2])
            @test line(a,ts) == Dict((0,1//3)=>1, (1//3,2//3)=>1)
            @test line(b,ts) == Dict((0,2//3)=>1)
            for cache in (nothing, S.SlicePlanCache())
                d = S.matching_distance_approx(a.M, b.M, encoding_map(a), OPT.InvariantOptions(threads=false);
                    directions=[[1]], offsets=[[0]], ts, weight=:none, normalize_dirs=:none, cache)
                @test isapprox(d, 1/3)
            end
        end
    end

    @testset "Equal parameter values can require different arithmetic" begin
        e = interval(1,1)
        h = big(1)//(big(2)^55)
        t = QQ[0,h,2h,1]
        # h is representable, but 1+h rounds to 1 in Float64.
        cases = ((t, Dict((0,h)=>1)), (Float64.(t), Dict((0,1)=>1)))
        for requests in (cases, reverse(cases))
            cache = CM.SessionCache()
            for (ts, expected) in requests
                @test line(e,ts; x=[1],cache) == expected
            end
        end
        @test line(interval(K,K), K:K+2) == Dict((K,K+1)=>1)
        clip = OPT.InvariantOptions(box=([1+h],[2]))
        @test line(interval(0,2), [0,1,2]; opts=clip) == Dict((2,3)=>1)
    end

    @testset "Floating samples retain the requested cuts and window" begin
        e = chain_encoding([0.,1.], 0)
        for n in (11,128), cache in (nothing, CM.SessionCache())
            ts = collect(range(0.,1.; length=n))
            answer = Dict((0.,1.)=>1, (1.,1.0+(1.0-ts[end-1]))=>1)
            @test line(e, ts; cache) == answer
            @test line(e, nothing; tmin=0., tmax=1., nsteps=n, cache) == answer
        end
        for T in (Float32, BigFloat)
            ts = T[0,0.5,1]
            answer = Dict((0.,1.)=>1, (1.,1.5)=>1)
            @test line(e, ts; cache=nothing) == answer
            @test line(e, ts; cache=CM.SessionCache()) == answer
            cache = CM.SessionCache()
            @test line(e, Float64.(ts); cache) == answer
            @test line(e, ts; cache) == answer
        end
        opts = OPT.InvariantOptions(box=([0.],[1.]))
        @test line(e, [0.,1e-12]; opts, d=[1e13]) == Dict((0.,1.)=>1)
        for ts in ([NaN], [0.,Inf], [-1.,-2.,1.])
            @test_throws ArgumentError line(e, ts; opts)
        end
        miss = OPT.InvariantOptions(box=([-3],[-2]))
        @test_throws ArgumentError line(chain_encoding([0,1]), [1,0]; opts=miss, tmin=0)
        @test_throws ArgumentError line(e, BigFloat[0,NaN]; opts=miss, tmin=0)
        for nsteps in (0,-1)
            @test_throws ArgumentError line(e, nothing; tmin=0., tmax=1., nsteps)
        end
        # The extrapolated endpoint fits in Int64 but the difference does not.
        m = Int64(1) << 62
        a = m//3
        @test slice_barcode(chain_encoding([0,1]), [1,2]; values=[-a,a]) == Dict((-a,m//1)=>1)
        r = typemax(Int)//1
        @test slice_barcode(e, [1]; values=[r]) == Dict((big(r),big(r)+1)=>1)
    end

    @testset "Automatic offsets retain the arithmetic of the window" begin
        # The stored point is just below 1//3. None of the four offsets in
        # [0,1] or their translates by one can land on it.
        e = interval(1/3,1/3)
        pi = encoding_map(e)
        @test TOA.dim_at(e,(1/3,)) == 1
        @test TOA.dim_at(e,(1//3,)) == 0
        z = MD.zero_pmodule(e.M.Q; field=e.M.field)
        opts = OPT.InvariantOptions(box=([0],[1]), threads=false)
        req = (; directions=[[1]], offsets=:auto, n_offsets=4, ts=[0.,1.], normalize_dirs=:none)
        for cache in (nothing, S.SlicePlanCache())
            @test S.matching_distance_approx(e.M,z,pi,opts; req...,cache,weight=:none) == 0.0
            @test all(isempty, S.slice_barcodes(e.M,pi; opts,req...,cache).barcodes)
        end
    end

    @testset "Lattice times and clipping" begin
        face = FZ.Face(2, [false,true])
        e = encode(FZ.Flange{QQ}(2, [FZ.IndFlat(face,[2,0])], [FZ.IndInj(face,[4,0])], ones(QQ,1,1)))
        for z in (e, coarsen(e), reopen(e))
            req = (; directions=[[1,0]], offsets=[[0,0]], threads=false)
            @test isempty(only(slice_barcodes(z; req..., kmin=0, kmax_param=1).barcodes))
            @test only(slice_barcodes(z; req..., kmin=2, kmax_param=3).barcodes) == Dict((2,4)=>1)
            @test_throws ArgumentError slice_barcodes(z; req..., kmin=0, ts=0:1)
            _, times = S.slice_chain(encoding_map(z), [0,0], [1,0], OPT.InvariantOptions();
                tmin=101, tmax=103, nsteps=3, dedup=false)
            @test times == 101:103
        end
        # A diagonal step stays on the lattice. The half-integer is only an
        # evaluation point of the tent for [2,5), not a persistence sample.
        for directions in (nothing, [[1,1]]), ts in (nothing, 2:4)
            L = mp_landscape(e; directions, offsets=[[0,0]], ts, tgrid=[2.,2.5,3.,4.],
                             kmax=1, threads=false)
            @test vec(L.values) == [0.,0.5,1.,1.]
        end
        for box in (:auto, S.window_box(encoding_map(e)))
            @test line(e, 0:4; d=[1,1], x=[0,0], opts=OPT.InvariantOptions(;box)) == Dict((2,3)=>1)
        end
        P = FF.ProductOfChainsPoset((2,2))
        pi = EC.GridEncodingMap(P, ([0,1],[0,1]); integer_axes=(true,true))
        x = only(S.default_offsets(pi, (1,1), OPT.InvariantOptions(); n_offsets=1))
        @test all(isinteger, x)
        @test !isempty(first(S.slice_chain(pi, x, [1,1], OPT.InvariantOptions(); ts=0:1)))
    end

    @testset "Exact thresholds and reversed axes" begin
        P = FF.ProductOfChainsPoset((2,2))
        p = EC.GridEncodingMap(P, ([0,1//10],[0.0,1.0]))
        @test TOA.locate(p, (1//10,0)) == 2
        q = EC.GridEncodingMap(P, ([0,K+1],[0.0,1.0]); integer_axes=(true,false))
        @test TOA.locate(q, (K,0)) == 1
        @test TOA.locate(q, (K+1,0)) == 2
        for xs in ([typemin(Int)//1,-3//1], [UInt(1)//UInt(2),UInt(3)//UInt(2)])
            pi = EC.GridEncodingMap(FF.ProductOfChainsPoset((2,)), (xs,); orientation=(-1,))
            @test collect(encoding_representatives(pi)) == [(-QQ(x),) for x in xs]
        end
        e = chain_encoding([0,1]; sign=-1)
        opts = OPT.InvariantOptions(threads=false, box=([-2],[0]))
        for z in (e, reopen(e))
            @test line(z, 0:2; d=[-1], opts) == Dict((0,3)=>1)
            landscape = mp_landscape(z; opts, ts=0:2, tgrid=[0.,1.,2.],
                directions=[[-1]], offsets=[[0]], kmax=1)
            @test vec(landscape.values) == [0.,1.,1.]
        end
    end

    @testset "A unit interval costs one half to delete" begin
        e = chain_encoding([0,1])
        empty_bars = Dict{Tuple{Int,Int},Int}()
        for distance in (S.bottleneck_distance, S.wasserstein_distance)
            @test_throws ArgumentError distance(Dict((0,1)=>-1), empty_bars)
            for k in (K,big(K))
                values = [k,k+1]
                @test distance(slice_barcode(e, [1]; values), empty_bars) == 0.5
                @test distance(S._slice_barcode_packed(e.M, [1]; values), empty_bars) == 0.5
                @test distance([(k,k+1)], empty_bars) == 0.5
            end
        end
    end

    @testset "Exact differences survive a floating comparison" begin
        # A one-bar matching costs delta even if one diagram uses Float64.
        delta = big(1)//(big(1)<<300)
        for death in (2.0, Inf)
            a = [(1+delta,death)]
            b = [(1.,death)]
            @test S.bottleneck_distance(a,b) == Float64(delta)
            for p in (1,2)
                @test S.wasserstein_distance(a,b; p) == Float64(delta)
                @test S.wasserstein_distance(b,a; p) == Float64(delta)
            end
        end
        l = S.persistence_landscape(Dict((1-delta,1+delta)=>1); kmax=1, tgrid=[0.,1.,2.])
        @test vec(l.values) == [0.,Float64(delta),0.]
    end

    @testset "Landscape support and exact endpoints" begin
        request = (; directions=[[1]], offsets=[[0]], kmax=1, threads=false)
        for k in (1,5)
            e = chain_encoding([0,k])
            for ts in (nothing, 3:5)
                L = mp_landscape(e; request..., ts, tgrid=[3.,4.,5.])
                @test vec(L.values) == [0.,1.,1.]
            end
            clipped = mp_landscape(e; request..., box=([0],[1]), ts=3:5, tgrid=[3.,4.,5.])
            @test all(iszero, clipped.values)
        end
        h = big(1)//(big(1)<<55)
        ts = QQ[1-h,1,1+h]
        e = chain_encoding(QQ[0,2])
        @test line(e,ts) == Dict((1-h,1+2h)=>1)
        for packed in (false,true)
            L = mp_landscape(e; request..., ts, packed, tgrid=[0.,1.,2.])
            @test vec(L.values) == [0.,Float64(h),0.]
        end
    end

    @testset "Query validation and required keywords" begin
        e = interval(0,2)
        for z in (e, coarsen(e), reopen(e)), point in ((Inf,), (NaN,))
            @test_throws ArgumentError TOA.dim_at(z, point)
            @test_throws ArgumentError rank_map(z, point, point)
        end
        by_dims(d::Vector{Int}, pi; opts,vertex,extra) = d[vertex] + extra
        by_dims(d::Vector{Int}; vertex) = d[vertex]
        by_module(e::EncodingResult; vertex,extra) = extra
        by_module(m::MD.PModule; vertex) = m.dims[vertex]
        for f in (by_dims, by_module)
            z = chain_encoding([0,1])
            @test invariant(z; which=f, vertex=1).value == 1
            @test invariant(z; which=f, vertex=1, extra=2).value == (f === by_dims ? 3 : 2)
        end
    end

    @testset "Automatic directions in many parameters" begin
        dirs = S.default_directions(10; n_dirs=16, max_den=8, integer=true)
        @test length(unique(dirs)) == length(dirs) == 16
        @test all(v -> all(x -> 1 <= x <= 8, v) && foldl(gcd,v) == 1, dirs)
        @test dirs == S.default_directions(10; n_dirs=16, max_den=8, integer=true)
    end
end
