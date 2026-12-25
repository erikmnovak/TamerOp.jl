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

    @testset "Automatic directions retain exact cuts" begin
        rectangle = encode(read_fenc(IOBuffer("""
            fenc
            field Q
            parameters x y
            target cells
            classifier cuts
            axis x >= 2 >= 3
            axis y >= 3 >= 4
            diagram matrices
            dimensions 0 0 0 0 1 0 0 0 0
            maps 0
            """)))
        empty_plane = encode(read_fenc(IOBuffer("""
            fenc
            field Q
            parameters x y
            target cells
            classifier cuts
            axis x
            axis y
            diagram constant 0
            """)))
        a,b = TOA.translated_encodings(common_refinement(rectangle,empty_plane;realized=true))
        req = (; directions=:auto, offsets=[(0,0)], max_den=3, ts=[0,5,10])
        # Only (2/5,3/5) meets [2,3) x [3,4) at t=5. The bar [5,10)
        # costs 5/2 to match to the diagonal and has weight 2/5.
        raw = S.default_directions(encoding_map(a);max_den=3,normalize=:none)
        @test TamerOp.matching_distance(a,b;req...,directions=raw) == 1
        for cache in (nothing, CM.SessionCache())
            @test TamerOp.matching_distance(a,b;req...,cache) == 1
            bars = slice_barcodes(rectangle;req...,cache,normalize_dirs=:L1).barcodes
            @test only(filter(!isempty,bars)) == Dict((5,10)=>1)
            L = mp_landscape(rectangle;req...,cache,kmax=1,tgrid=[0.,5.,7.5,10.])
            @test maximum(L.values) == 2.5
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

    @testset "Matching distance on lattice rectangles" begin
        face = FZ.face(2, [])
        rectangle(a) = FZ.Flange{QQ}(2, [FZ.IndFlat(face,[a,a])],
            [FZ.IndInj(face,[a+2,a+2])], ones(QQ,1,1))
        m, n = encode((rectangle(0), rectangle(1)); backend=:zn)
        # The maximum occurs on (3,4) and (4,3). From the origin the
        # samples at 0 and 7 give [0,7) for m and no bar for n.
        d = TamerOp.matching_distance(m,n)
        @test d == (7/2)*(3/7)
        @test TamerOp.matching_distance(n,m; method=:approx) == d
        @test TamerOp.matching_distance(m,m) == 0

        # On the L1 unit diagonal the bars are [0,6) and [2,8).
        # Matching the two bars costs 2 and the direction has weight 1/2.
        opts = OPT.InvariantOptions(box=([-1,-1],[4,4]), threads=false)
        req = (; directions=[(1,1)], offsets=[(0,0)], opts)
        for cache in (nothing, CM.SessionCache())
            @test TamerOp.matching_distance(m,n; req..., cache, weight=:none) == 2
            @test TamerOp.matching_distance(m,n; req..., cache) == 1
            @test TamerOp.matching_distance(m,n; req..., cache, ts=-2:2:8) == 1
            @test TamerOp.matching_distance(m,n; req..., cache, normalize_dirs=:none) == 1/2
            @test_throws ArgumentError TamerOp.matching_distance(m,n; req..., cache, ts=0:1)
        end
        @test TamerOp.matching_distance(m,n; req..., directions=[(2,2)]) == 1
        @test TamerOp.matching_distance(m,n; req..., directions=[(3,4)],
            normalize_dirs=:Linf, weight=:lesnick_linf) == d
        @test_throws ArgumentError TamerOp.matching_distance(m,n; req..., offsets=[(0,1//2)])

        # Both denominators constrain t. Clip and subsample in multiples of 6.
        for e in (m, reopen(m))
            _, ts = S.slice_chain(encoding_map(e), [0,0], [1//2,1//3], OPT.InvariantOptions();
                tmin=-7, tmax=13, nsteps=3, dedup=false)
            @test ts == [-6,0,12]
        end
    end

    @testset "Finite source bounds survive coarsening" begin
        for axis in ("integer [0,10]","integer (-1,11)","real [0,10]")
            e = encode(read_fenc(IOBuffer("fenc product\nfield Q\nparameter t $axis\n" *
                "target cells\nclassifier cuts\naxis t >= 2 >= 10\ndiagram constant 1\n")))
            for z in (e,coarsen(e),reopen(coarsen(e))), cache in (nothing,CM.SessionCache())
                @test line(z,nothing;nsteps=11,cache) == Dict((0,11)=>1)
                @test line(z,nothing;tmin=0,tmax=4,nsteps=5,cache) == Dict((0,5)=>1)
            end
        end
    end

    @testset "Translated lattice lines" begin
        e = encode(read_fenc(IOBuffer("fenc product\nfield Q\nparameter x integer\n" *
            "parameter y integer\ntarget cells\nclassifier cuts\naxis x >= 1\naxis y >= 1\ndiagram constant 1\n")))
        for z in (e,coarsen(e),reopen(e)), cache in (nothing,CM.SessionCache())
            req = (;x=[1//2,1//2],d=[1,1],normalize_dirs=:L1,cache)
            @test line(z,nothing;req...,tmin=0,tmax=4) == line(z,[1,3];req...) == Dict((1,5)=>1)
            @test_throws ArgumentError line(z,[0,1];req...)
            @test_throws ArgumentError line(z,nothing;req...,x=[0,1//2],tmin=0,tmax=4)
        end
        # The joint condition is t odd and t = 2 mod 3.
        samples(;kw...) = last(S.slice_chain(e.pi,[1//2,1//3],[1//2,1//3],
            OPT.InvariantOptions();dedup=false,kw...))
        @test samples(tmin=-9,tmax=11) == [-7,-1,5,11]
        @test samples(tmin=-9,tmax=11,nsteps=2) == [-7,11]
        @test isempty(samples(tmin=0,tmax=4))
    end

    @testset "Only moving lattice coordinates constrain the sample times" begin
        e = encode(read_fenc(IOBuffer("""
            fenc product
            field Q
            parameter x integer
            parameter y real
            target cells
            classifier cuts
            axis x
            axis y >= 1/2
            diagram constant 1
            """)))
        window = OPT.InvariantOptions(box=([0,1//4],[0,3//4]))
        for z in (e,coarsen(e),reopen(e)), cache in (nothing, CM.SessionCache())
            req = (;x=[0,0],d=[0,1],cache)
            @test line(z,nothing;req...,tmin=1//4,tmax=3//4,nsteps=3) ==
                  line(z,1//4:1//4:3//4;req...) == Dict((1//4,1)=>1)
            @test line(z,nothing;req...,tmin=0,tmax=1,nsteps=3,opts=window) == Dict((1//4,1)=>1)
            @test line(z,nothing;req...,tmin=0,tmax=1,nsteps=5) == Dict((0,5//4)=>1)
        end
        @test_throws ArgumentError line(e,nothing;x=[1//2,0],d=[0,1],tmin=0,tmax=1,nsteps=3)
        @test line(e,nothing;x=[0,0],d=[1,0],tmin=0,tmax=1,nsteps=5) == Dict((0,2)=>1)
        _, ts = S.slice_chain(encoding_map(e), [0,0], [1//2,1//3], OPT.InvariantOptions();
            tmin=0, tmax=5, dedup=false)
        @test ts == [0,2,4]
    end

    @testset "Direction checks at integer limits" begin
        e = chain_encoding([0,1],1;sign=-1)
        pi = encoding_map(e)
        @test !S.check_slice_direction(pi,[UInt(1)]).valid
        @test_throws ArgumentError line(e,0:1;d=[UInt(1)])
        @test S.check_slice_direction(pi,[typemin(Int)]).valid
        @test line(e,0:1;d=[typemin(Int)]) == Dict((0,2)=>1)
        @test S.offset_weight((Int8(-120),Int8(120)),:length) == 240.
        @test S.offset_weight((typemin(Int),typemax(Int)),:length) == Float64(big(typemax(Int))-typemin(Int))
    end

    @testset "Direction weights are invariant under rescaling" begin
        P = FF.ProductOfChainsPoset((2,2))
        pi = EC.GridEncodingMap(P,([0.,1.],[0.,1.]))
        maps = Dict(edge=>ones(QQ,1,1) for edge in ((1,2),(1,3),(2,4),(3,4)))
        e = RES.EncodingResult(P,MD.PModule{QQ}(P,ones(Int,4),maps),pi)
        for a in (1.,1e308), normalize_weights in (true,false)
            r = slice_barcodes(e; directions=[[a,a]],offsets=[[0.,0.]],ts=[0.,1.],
                               direction_weight=:lesnick_l1,normalize_weights)
            @test only(r.weights) == (normalize_weights ? 1.0 : 0.5)
        end
        @test isapprox(S.direction_weight([1e308,9e307],:lesnick_l1),9/19)
        @test S.direction_weight([1e308,5e307],:lesnick_linf) == 0.5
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

    @testset "Source coordinates determine membership in a closed box" begin
        e = chain_encoding([0.,2.14],0)
        opts = OPT.InvariantOptions(box=([2.14],[3.]))
        for cache in (nothing, CM.SessionCache())
            # The quotient (2.14+0.2)/1.3 rounds above the supplied time.
            @test line(e, [1.8]; x=[-0.2], d=[1.3], opts, cache) == Dict((1.8,2.8)=>1)
            @test isempty(line(e, [prevfloat(1.8)]; x=[-0.2], d=[1.3], opts, cache))
            @test line(e, [2.]; x=[-1e308], d=[9e307], cache) == Dict((2,3)=>1)
            for u in (Inf,-Inf,NaN)
                @test_throws ArgumentError line(e, [0.,1.]; x=[u], d=[1.], cache)
            end
        end
        for u in (Inf,-Inf,NaN)
            @test_throws ArgumentError S.compile_slices(e.pi, OPT.InvariantOptions();
                directions=[[1.]], offsets=[[u]], ts=[0.,1.], threads=false)
        end
    end

    @testset "Endpoint precision in diagrams and explicit batches" begin
        a = Dict((BigFloat(K),BigFloat(K+1))=>1)
        emptybar = Dict{Tuple{Float64,Float64},Int}()
        for f in (S.bottleneck_distance,S.wasserstein_distance)
            for bar in (a,collect(keys(a)),S.PackedBarcode{BigFloat}(a))
                @test f(bar,emptybar) == 0.5
            end
        end
        h = big(2.)^-70
        tent = S.persistence_landscape(Dict((1-h,1+h)=>1); tgrid=0:2,kmax=1)
        @test tent.values[1,2] == Float64(h)
        m = chain_encoding([0,1],0).M
        xs = [(chain=[1,2],values=[K,K+1,K+2]), (chain=[1,2],values=[0.,1.,2.])]
        asdict(b) = b isa AbstractDict ? b : S._barcode_from_packed(b)
        t = typemax(Int)
        v = BigInt[t,big(t)+1]
        @test IC.SliceSpec([1,2];values=v).values == v
        for packed in (false,true), threads in (false,true)
            bars = S.slice_barcodes(m,xs;packed,threads).barcodes
            @test asdict(first(bars)) == Dict((K,K+1)=>1,(K+1,K+2)=>1)
            @test asdict(last(bars)) == Dict((0,1)=>1,(1,2)=>1)
            for (vs,stop) in (([t-1,t],big(t)+1),([0//1,t//1],2*big(t)),(v,big(t)+2))
                spec = IC.SliceSpec([1,2];values=vs)
                bar = only(S.slice_barcodes(chain_encoding([0,1]).M,[spec];packed,threads).barcodes)
                @test asdict(bar) == Dict((big(first(vs)),stop)=>1)
            end
        end
    end

    @testset "Signed zeros and abstract endpoint types" begin
        P = FF.ProductOfChainsPoset((2,))
        M = MD.PModule{QQ}(P,[1,2],Dict((1,2)=>ones(QQ,2,1)))
        for times in ([-0.,0.],[0.,-0.],[-0.,-0.])
            @test S.slice_barcode(M,[1,2]; values=times) == Dict((0.,1.)=>2)
            @test S.check_slice_specs([(chain=[1,2],values=times)]).valid
        end
        n = typemax(Int)
        t = big(n)+1
        for vs in (Integer[n-1,n],Union{Int,BigInt}[n-1,n],Real[n-1,n],Rational[(n-1)//1,n//1])
            expected = Dict((big(n)-1,t)=>1,(big(n),t)=>1)
            @test S.slice_barcode(M,[1,2]; values=vs) == expected
            @test only(S.slice_barcodes(M,[IC.SliceSpec([1,2];values=vs)]).barcodes) == expected
        end
    end

    @testset "Packing preserves distances to the empty diagram" begin
        L = chain_encoding([0.,1.])
        R = RES.EncodingResult(L.P,MD.PModule{QQ}(L.P,[0,1],Dict((1,2)=>zeros(QQ,1,0))),L.pi)
        function bar(e,times,packed)
            r = slice_barcodes(e; directions=[[1.]], offsets=[[0.]],ts=[0.],values=times,packed)
            return r.barcodes[1,1]
        end
        for vs in (Float16[0,nextfloat(Float16(0))],Float32[0,nextfloat(0f0)],Float16[1/16,1024])
            radius = (Float64(last(vs))-Float64(first(vs)))/2
            for packed in (false,true)
                a,b = bar(L,vs,packed),bar(R,vs,packed)
                @test S.bottleneck_distance(a,b) == radius > 0
                @test S.bottleneck_matching(b,a).distance == radius
                @test S.wasserstein_distance(a,b;p=Inf) == radius
            end
        end
    end

    @testset "Mutable results leave the cached plan and barcodes intact" begin
        for axis in ([0,1],[0.,1.])
            e = chain_encoding(axis,0)
            sc = CM.SessionCache()
            getbars(cache; packed=false) = slice_barcodes(e; directions=[[1.]],
                offsets=[[0.],[1.]], ts=[0.,1.], cache, threads=false, packed)
            expected = getbars(CM.SessionCache())
            a = getbars(sc)
            S.slice_weights(a)[1,1] = 0.9
            S.slice_directions(a)[1][1] = 13
            S.slice_offsets(a)[1][1] = 50
            empty!(a.barcodes[1])
            b = getbars(sc)
            @test (b.weights,b.dirs,b.offs) == (expected.weights,expected.dirs,expected.offs)
            @test b.barcodes == expected.barcodes
            getbars(sc;packed=true).barcodes[1].mults[1] = 99
            @test getbars(sc).barcodes == expected.barcodes
        end
    end

    @testset "Landscape times, weights and corresponding lines" begin
        MI = TamerOp.MultiparameterImages
        dist = MI.mp_landscape_distance
        land(e; os=[[0]], ds=[[1]], t=0:1, tg=[0.,1.,2.],
             opt=OPT.InvariantOptions(threads=false),kw...) =
            mp_landscape(e; directions=ds, offsets=os, kmax=1, ts=t, tgrid=tg, opts=opt, kw...)
        split, joined = (chain_encoding([0,1],m) for m in 0:1)
        flat = encode(read_fenc(IOBuffer("""
            fenc
            field Q
            parameters t
            target cells
            classifier cuts
            axis t
            diagram constant 1
            """)))
        for (t,tg,expected) in (([-1e-200,0.],[0.,1e200],5e-201),
                                ([-1e160,0.],[0.,1e-160],1e160),
                                ([-1.,0.],[-1e308,1e308],0.))
            L = land(flat;t,tg)
            @test isapprox(MI.mp_landscape_inner_product(L,L), expected)
            @test isapprox(MI.mp_landscape_kernel(L,L;kind=:linear), expected)
        end
        # Each endpoint has weight half the adjacent width. The middle
        # node contributes on both sides of this nonuniform grid.
        L = land(flat;t=[-2.,0.],tg=[-1.,0.,2.])
        @test MI.mp_landscape_inner_product(L,L) == 6.5
        big_land = land(flat;t=[-1e160,0.],tg=[0.,1.])
        @test_throws ArgumentError MI.mp_landscape_inner_product(big_land,big_land)
        for n in (1,2,3)
            ds = fill([1],n)
            @test dist(land(split;ds),land(joined;ds);p=Inf) == 1.
        end
        a = land(split)
        @test_throws ArgumentError dist(a,a;p=-Inf)
        for (h,p) in ((0.125,400),(8.,400),(1e-120,2))
            t = [0.,h]
            tg = [0.,h,2h]
            a,b = (land(chain_encoding(t,m);t,tg) for m in 0:1)
            @test isapprox(dist(a,b;p), h*h^(1/p); rtol=1e-12, atol=0)
        end
        # A constant height on each slice contributes width * weight * height^2.
        # Here the small normalized height has the larger contribution.
        function from_zero(heights, weights, width; p=2)
            values = repeat(reshape(heights,1,:,1,1),1,1,1,2)
            offsets = [[Float64(i)] for i in eachindex(heights)]
            make(v) = MI.MPLandscape(1,[0.,width],v,reshape(weights,1,:),[[1.]],offsets)
            return dist(make(values),make(zero(values));p)
        end
        @test isapprox(from_zero([1e180,1.],[1e-300,1e200],1.), 1e100)
        @test isapprox(from_zero([1.],[4.],1e308), 2e154)
        @test isapprox(from_zero([1.],[1e-200],1e-200), 1e-200)
        @test isapprox(from_zero([1e200],[1e-160],1.;p=0.5), 1e-120)
        os = [[0],[1]]
        a = land(split;os)
        b = land(split;os=reverse(os))
        @test a.values == reverse(b.values;dims=2)
        # Positive multiples have the same direction after L1 normalization.
        @test MI.mp_landscape_kernel(a,a; sigma=1e-200) == 1.0
        @test dist(a,land(split;os,ds=[[2]])) == 0
        other = deepcopy(a)
        other.directions[1][1] = 2
        for f in (dist,MI.mp_landscape_inner_product)
            @test_throws ArgumentError f(a,b)
            @test_throws ArgumentError f(a,other)
        end
        @test land(split;os,offset_weights=[1e308,1e308]).weights == fill(0.5,1,2)
        s,j = (land(m;os,offset_weights=[0.,1.]) for m in (split,joined))
        @test dist(s,j;p=Inf) == 0
        for w in ([-1.,2.],[Inf,1.])
            @test_throws ArgumentError land(split;os,offset_weights=w)
        end
        e = chain_encoding([-10.,-2.],0)
        opt = OPT.InvariantOptions(box=([-10.],[-2.]),threads=false)
        for t in (nothing,-10.0:-2.0)
            z = land(e;t,tg=nothing,opt,n_t=13)
            @test extrema(z.tgrid) == (-10.,-2.)
            @test maximum(z.values) > 0
        end
        automatic = land(e;os=:auto,ds=:auto,opt,t=nothing,tg=nothing,n_offsets=3)
        @test size(automatic.weights) == (1,3)
        z = land(joined;os=[[-100]],t=100:101,tg=nothing)
        @test extrema(z.tgrid) == (100,101)
        @test maximum(z.values) > 0
        for specs in ([[1,2]],[(chain=[1,2],values=[0,1])])
            @test_throws ArgumentError MI.mp_landscape(split.M,specs;kmax=0,tgrid=0:2)
        end
        specs = [(chain=[1,2],values=[0,0,1])]
        z = MI.mp_landscape(split.M,specs;kmax=1,tgrid=[0.,.5,1.])
        @test vec(z.values) == [0.,.5,0.]
        # Explicit chains may use different vertex labels for the same module.
        larger = chain_encoding([-1,0,1])
        u = MI.mp_landscape(joined.M,[[1,2]]; kmax=1,tgrid=0:3)
        v = MI.mp_landscape(larger.M,[[2,3]]; kmax=1,tgrid=0:3)
        @test dist(u,v) == 0
    end

    @testset "Continuous H0, simultaneous events and window requests" begin
        function edge(a,b)
            B = sparse([1,2],[1,1],[-1,1],2,1)
            G = DT.GradedComplex([Int[1,2],Int[1]],[B],[(a,),(a,),(b,)])
            return encode(G,OPT.FiltrationSpec(kind=:graded);degree=0,
                          field=CM.QQField(),stage=:encoding_result)
        end
        # The edge reaches x(t) = -R + R*t at t=2 even if R+R overflows.
        R = 1e308
        @test line(edge(0.,R), nothing; x=[-R], d=[R]) == Dict((1.,2.)=>1, (1.,Inf)=>1)
        tied = line(edge(0,0),nothing)
        @test tied == Dict((0,0)=>1,(0,Inf)=>1)
        @test vec(S.persistence_landscape(tied;tgrid=0:2,kmax=1).values) == [0.,1.,2.]
        for a in (0.,0)
            e = edge(a,a+1)
            bc = line(e,nothing)
            @test get(bc,(0,Inf),0) == 1
            @test S.bottleneck_distance(bc,bc) == 0
            @test_throws ArgumentError S.barcode_summary(bc)
            @test_throws ArgumentError S.barcode_entropy(bc)
            @test_throws ArgumentError S.persistence_image(bc;xgrid=0:1,ygrid=0:1)
            @test_throws ArgumentError S.persistence_silhouette(bc;tgrid=0:1)
            for ts in (nothing,[0.,1.])
                window(box) = line(e,ts;d=[1.],x=[0.],opts=OPT.InvariantOptions(;box))
                @test window(:auto) == window(S.window_box(e.pi))
                @test all(p -> isfinite(last(p)),keys(window(:auto)))
            end
        end
    end

    @testset "A single landscape feature map for all module pairs" begin
        e = chain_encoding([0.,1.,1000.,1001.])
        dims = [1,0,1,0]
        M = MD.PModule{QQ}(e.M.Q, dims,
            Dict((i,i+1) => zeros(QQ,dims[i+1],dims[i]) for i in 1:3))
        specs = [(chain=[1,2,3,4], values=[0.,1.,1000.,1001.,2001.])]
        plan = S.compile_slices(e.pi, OPT.InvariantOptions(); directions=[[1.]], offsets=[[0.]],
            ts=[0.,1.,1000.,1001.,1501.], threads=false)
        @test only(S.slice_barcodes(M,specs; threads=false).barcodes) ==
            Dict((0,1)=>1,(1000,1001)=>1)
        # At t=1000.5 the two first layers are 0.5 and 1000.5.
        grid = range(0.,2001.; length=401)
        for slices in (specs,plan)
            gram(tg) = [S.slice_kernel(a,b,slices; kind=:landscape_linear,
                tgrid=tg, threads=false) for a in (M,e.M), b in (M,e.M)]
            g = gram(nothing)
            @test isapprox(g, gram(grid))
            @test isapprox(g[1,2], 500.25)
            @test det(g) >= 0
        end
    end

    @testset "Pushforwards along exact order isomorphisms" begin
        F = TamerOp.Fibered2D
        e = chain_encoding([0.,1.,2.])
        P = e.M.Q
        middle = IR.pmodule_from_fringe(FF.one_by_one_fringe(P,FF.principal_upset(P,2),
            FF.principal_downset(P,2), QQ(1); field=CM.QQField()))
        h = big(1)//big(2)^60
        for grades in (QQ[0,1,1+h], [0,K,K+1])
            direct = F.projected_arrangement(P,grades)
            geometric = F.projected_arrangement(chain_encoding(grades).pi; Q=P, dirs=[[1]])
            for ar in (direct,geometric), side in (:left,:right)
                c = F.projected_barcode_cache(middle,ar; side)
                bc = only(F.projected_barcodes(F.projected_barcodes(c; threads=false)))
                @test bc == Dict((grades[2],grades[3])=>1)
            end
        end
        @test_throws ArgumentError F.projected_arrangement(P,[0,2,1]; enforce_monotone=:bad)
        bad = F.projected_arrangement(P,[0,2,1]; enforce_monotone=:none)
        @test !F.check_projected_arrangement(bad).valid
        @test_throws ArgumentError F.projected_barcode_cache(middle,bad)
        @test F.check_projected_arrangement(F.projected_arrangement(P,[0,2,1])).valid

        dirs = [[1.],[4.]]
        ar = F.projected_arrangement(e.pi; Q=P,dirs)
        reversed = F.projected_arrangement(e.pi; Q=P,dirs=reverse(dirs))
        a = F.projected_barcode_cache(middle,ar)
        b = F.projected_barcode_cache(middle,reversed)
        z = F.projected_barcode_cache(MD.zero_pmodule(P; field=CM.QQField()),ar)
        different = F.projected_barcode_cache(MD.zero_pmodule(P; field=CM.F2()),ar)
        for f in (F.projected_distances,F.projected_distance,F.projected_kernel)
            @test_throws ArgumentError f(a,b)
            @test_throws ArgumentError f(a,different)
        end
        @test isapprox(F.projected_distance(a,z), 1.25)
        for f in (F.projected_distance,F.projected_kernel)
            @test isapprox(f(a,z; dir_weights=[1e308,1e308]), f(a,z))
            for w in ([2.,-1.],[Inf,1.],[0.,0.])
                @test_throws ArgumentError f(a,z; dir_weights=w)
            end
        end
        for out in (F.projected_barcodes(a), F.projected_distances(a,z))
            F.projection_directions(out)[1][1] = 0.
            @test F.projection_directions(F.projected_barcodes(a)) == dirs
            @test F.check_projected_barcode_cache(a).valid
        end
    end

    @testset "Algebraic lines on an integer plane" begin
        e = encode(read_fenc(IOBuffer("""
            fenc product
            field Q
            parameter x integer
            parameter y integer
            target cells
            classifier cuts
            axis x >= 1
            axis y >= 1
            diagram constant 1
            """)))
        r = sqrt(TamerOp.ExactReals.AlgebraicReal(2))
        a,b = r-1,2-r
        for cache in (nothing,CM.SessionCache())
            req = (; directions=[[a,b]],offsets=[[b,a]],tmin=0,tmax=2,nsteps=2,cache)
            # Neither endpoint is integral. Only t=1 visits (1,1).
            bars = only(slice_barcodes(e;req...).barcodes)
            @test bars == only(slice_barcodes(e;req...,ts=[1]).barcodes)
            @test only(bars) == ((1,2)=>1)
            @test isempty(only(slice_barcodes(e;req...,tmax=0).barcodes))
            @test_throws ArgumentError slice_barcodes(e;req...,ts=[0,1])
            @test_throws ArgumentError slice_barcodes(e;req...,offsets=[[b,a+1//2]])
        end
    end

    @testset "Typed slice batches accept mixed times and overrides" begin
        m = chain_encoding([0,1]).M
        specs = [IC.SliceSpec([1,2];values=[1,2]), IC.SliceSpec([1,2];values=[1.,2.])]
        for threaded in (false,true)
            result = S.slice_barcodes(m,specs;threads=threaded)
            @test result.barcodes == fill(Dict((1,3)=>1),2)
        end
        @test S.matching_distance_approx(m,m,specs) == 0
        one_spec = [first(specs)]
        @test only(S.collect_slices(one_spec;values_mode=:none)).values === nothing
        @test only(S.collect_slices(one_spec;values=[[10,20]])).values == [10,20]
        @test only(S.slice_barcodes(m,one_spec;values=[[10,20]]).barcodes) == Dict((10,30)=>1)
    end

    @testset "A positive slice survives normalization" begin
        P = FF.ProductOfChainsPoset((2,))
        pi = EC.GridEncodingMap(P,([0.,2.],))
        M = MD.PModule{QQ}(P,[1,0],Dict((1,2)=>zeros(QQ,0,1)))
        Z = MD.zero_pmodule(P;field=CM.QQField())
        # The deletion costs are 1 and 0. The first normalized weight is
        # about 10^-400, but the square root of the mean is representable.
        for cache in (nothing,S.SlicePlanCache()), threads in (false,true)
            opt = OPT.InvariantOptions(;threads)
            req = (; directions=[[1.]], offsets=[[0.],[10.]], ts=0:1,
                weight=:none, offset_weights=[1e-200,1e200], cache, agg=:pmean)
            @test isapprox(S.sliced_bottleneck_distance(M,Z,pi,opt;req...,agg_p=2), 1e-200)
            @test S.sliced_bottleneck_distance(M,Z,pi,opt;req...,agg_p=Inf) == 1
            @test S.sliced_bottleneck_distance(M,Z,pi,opt;req...,offset_weights=[0.,1.],agg_p=Inf) == 0
        end
        MI = TamerOp.MultiparameterImages
        req = (; directions=[[1.]],offsets=[[0.],[10.]],ts=0:1,offset_weights=[1e-200,1e200])
        land(m) = mp_landscape(RES.EncodingResult(P,m,pi);req...,kmax=1,tgrid=0:2)
        a,b = land(M),land(Z)
        @test MI.mp_landscape_distance(a,b;p=Inf) == 1
        @test isapprox(MI.mp_landscape_distance(a,b;p=2), 1e-200)
    end

    @testset "Sliced power means, maxima and raw weights" begin
        e = chain_encoding([0.,1.])
        Z = MD.zero_pmodule(e.M.Q; field=CM.QQField())
        req = (; directions=[[1.]], offsets=[[0.],[0.]], ts=[0.,2.],
            weight=:none, offset_weights=[1.,1.])
        for metric in (S.sliced_bottleneck_distance, S.sliced_wasserstein_distance)
            extra = metric === S.sliced_wasserstein_distance ? (;q=Inf) : (;)
            for threads in (false,true), cache in (nothing,S.SlicePlanCache())
                opt = OPT.InvariantOptions(;threads)
                dist(N; kw...) = metric(e.M,N,e.pi,opt; req...,extra...,cache,kw...)
                # Both copies of [0,4) cost two to delete.
                for p in (2,2048,Inf)
                    @test dist(e.M; agg=:pmean, agg_p=p) == 0.
                    @test isapprox(dist(Z; agg=:pmean, agg_p=p), 2.)
                end
                @test dist(Z; agg=:max) == 1.
                for agg in (:maximum,maximum,first)
                    @test dist(Z; agg) == 2.
                end
                @test dist(Z; normalize_weights=false) == 4.
                @test isapprox(dist(Z; agg=:pmean, normalize_weights=false), sqrt(8))
                raw = (; normalize_weights=false, offset_weights=[1e308,1e308])
                @test isapprox(dist(Z; raw...,agg=:pmean,agg_p=2), sqrt(8.) * 1e154)
                @test isapprox(dist(Z; raw...,agg=:mean,agg_norm=1e308), 4.)
                @test isapprox(dist(Z; raw...,agg=:max,agg_norm=1e308), 2.)
                for divisor in (-1.,0.,Inf)
                    @test_throws ArgumentError dist(Z; agg_norm=divisor)
                end
                @test_throws ArgumentError dist(Z; agg=:pmean,agg_p=-Inf)
            end
        end
        for w in (-1.,Inf,NaN)
            @test_throws ArgumentError S.matching_distance_approx(e.M,Z,[(chain=[1,2], weight=w)])
        end
        for field in (CM.QQField(),CM.F2(),CM.PrimeField(3),CM.RealField(Float64))
            z = MD.zero_pmodule(e.M.Q; field)
            for metric in (S.sliced_bottleneck_distance, S.sliced_wasserstein_distance)
                @test metric(z,z,e.pi,OPT.InvariantOptions(); req...,agg=:pmean,agg_p=Inf) == 0.
            end
        end
    end

    @testset "Exact times, repeated labels and plan ownership" begin
        h = big(1)//big(2)^300
        x = setprecision(BigFloat,512) do
            BigFloat(1) + BigFloat(2)^-300
        end
        e = chain_encoding(BigFloat[1,x],0)
        @test line(e,BigFloat[1,x]) == Dict((1,1+h)=>1,(1+h,1+2h)=>1)
        rev = chain_encoding([0,1],0; sign=-1)
        plan = S.compile_slices(rev.pi,OPT.InvariantOptions(); directions=[[-1]],
            offsets=[[0]],ts=QQ[0,1//2,1],dedup=false,threads=false)
        specs = S.collect_slices(plan)
        @test !S.check_slice_specs([S.SliceSpec([1,2,1])]).valid
        @test only(specs).chain == [1,1,2]
        @test S.check_slice_specs(specs).valid
        @test only(S.slice_barcodes(rev.M,specs).barcodes) == Dict((0,1)=>1,(1,3//2)=>1)

        e = chain_encoding([0.,1.])
        req = (; directions=[[1.]], offsets=[[0.],[1.]], ts=[0.,1.],
            offset_weights=[2.,3.], normalize_weights=false, cache=S.SlicePlanCache(), threads=false)
        p = S.compile_slices(e.pi,OPT.InvariantOptions();req...)
        S.plan_offsets(p)[1][1] = 9.
        S.plan_directions(p)[1][1] = 0.
        S.plan_weights(p)[1,1] = 0.
        fresh = S.compile_slices(e.pi,OPT.InvariantOptions();req...)
        @test S.plan_offsets(fresh) == req.offsets
        @test S.plan_directions(fresh) == req.directions
        @test S.slice_barcodes(e.M,e.pi;req...).weights == [2. 3.]
        for (normalize_weights,expected) in ((true,1.),(false,5.))
            v = S.slice_features(e.M,p; featurizer=bc->1.,aggregate=:sum,normalize_weights)
            @test isapprox(S.slice_features(v), expected)
        end
        @test S.plan_weights(p) == [2. 3.]
    end

    @testset "Image centers, signed zero and extreme scales" begin
        e = chain_encoding([0.,1.])
        specs = [(chain=[1],values=[K+1,K+2])]
        for xgrid in ([K+1,K+4],[K,K+1])
            img = S.persistence_image(Dict((K+1,K+2)=>1); xgrid,ygrid=[1],sigma=.1)
            r = S.slice_features(e.M,specs; featurizer=:image,img_xgrid=xgrid,
                img_ygrid=[1],img_sigma=.1,threads=false)
            @test isapprox(vec(S.slice_features(r)), vec(img.values))
        end
        r = S.slice_features(e.M,[(chain=[1],values=[100,101])]; featurizer=:image,
            img_coords=:birth_death,img_nbirth=5,img_npers=5,img_sigma=.1,threads=false)
        @test maximum(S.slice_features(r)) == 1.
        l = S.persistence_landscape(Dict((-1,1)=>1); tgrid=[0.,1.])
        @test S.landscape_value(l,1,-0.) == S.landscape_value(l,1,0.) == 1.
        b = Dict((0.,1.)=>1)
        @test S.wasserstein_kernel(b,b; sigma=1e-200) == 1.
        for h in (1e-200,1e200)
            bar = Dict((0.,h)=>1)
            @test isapprox(S.barcode_summary(bar).l2_persistence, h)
            @test isapprox(S.persistence_silhouette(bar; tgrid=[0.,h/2,h])[2], h/2)
            @test isapprox(S.barcode_entropy(Dict((0.,h)=>2);p=2), 1.)
            for differentiable in (false,true)
                img = S.persistence_image(bar; xgrid=[0.],ygrid=[h],sigma=h,
                                          normalize=:l2,differentiable)
                @test isapprox(only(img.values), 1.)
            end
        end
    end

    @testset "Automatic directions in many parameters" begin
        dirs = S.default_directions(10; n_dirs=16, max_den=8, integer=true)
        @test length(unique(dirs)) == length(dirs) == 16
        @test all(v -> all(x -> 1 <= x <= 8, v) && foldl(gcd,v) == 1, dirs)
        @test dirs == S.default_directions(10; n_dirs=16, max_den=8, integer=true)
    end
end
