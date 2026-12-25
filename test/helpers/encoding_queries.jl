# Source membership and order, including comparisons hidden by constant fibers.
@testset "Encoding queries across changes of representation" begin
    root = joinpath(@__DIR__, "..", "fixtures", "interop", "fenc")
    files = JSON3.read(read(joinpath(root,"examples.json"),String),Dict{String,String})
    from_text(t; options...) = encode(read_fenc(IOBuffer(t));options...)
    fixture(name; options...) = from_text(files[name*".fenc"];options...)
    function reopen(e)
        io = IOBuffer()
        write_fenc(io,e)
        return from_text(String(take!(io)))
    end
    slice(e,x,d,t; kwargs...) =
        only(slice_barcodes(e; offsets=[x],directions=[d],ts=t,kwargs...).barcodes)
    S = TamerOp.SliceInvariants
    square = """
        fenc product
        field Q
        parameter x real [0,inf)
        parameter y integer (-inf,7] descending
        target cells
        classifier cuts
        axis x >= 1
        axis y <= 5
        diagram matrices
        dimensions 1*4
        maps 4
        map 1 2
        matrix constant 2
        map 1 3
        matrix constant 3
        map 2 4
        matrix constant 3
        map 3 4
        matrix constant 2
        """
    @testset "Signed measures follow the source order" begin
        for sign in (-1,1), integer in (false,true)
            P = FF.ProductOfChainsPoset((2,); orientation=(-1,))
            pi = EC.GridEncodingMap(P,([0,3],); orientation=(sign,),integer_axes=(integer,))
            M = MD.PModule{QQ}(P,[1,2],Dict((2,1)=>QQ[1 1]))
            e = RES.EncodingResult(P,M,pi)
            xs = integer ? [-3,-2] : [-4,-3//2]
            for z in (e,reopen(e),coarsen(e),reopen(coarsen(e)))
                @test rank_map(z,(3sign,),(0,)) == 1
                pm = TamerOp.euler_signed_measure(z)
                @test pm.axes == (xs,)
                @test pm.wts == [2,-1]
                for method in (:local,:bulk)
                    rm = TamerOp.rank_signed_measure(z; method,threads=true)
                    @test rm.axes == (xs,[last(xs),Inf])
                    @test Dict(zip(rm.inds,rm.wts)) == Dict((1,1)=>1,(1,2)=>1)
                end
            end
        end
    end

    @testset "Sampling axes agree with direct grid queries" begin
        P = FF.ProductOfChainsPoset((2,1))
        pi = EC.GridEncodingMap(P,([0.,1.],[0.]);integer_axes=(true,false))
        m = MD.PModule{QQ}(P,[1,2],Dict((1,2)=>ones(QQ,2,1)))
        e = RES.EncodingResult(P,m,pi)
        given(ax) = OPT.InvariantOptions(axes=ax,axes_policy=:as_given)
        for f in (TamerOp.euler_signed_measure,TamerOp.rank_signed_measure)
            for x in (-0.,0.)
                @test sum(f(e;opts=given(([x],[0.]))).wts) == TOA.dim_at(e,(x,0)) == 1
            end
            for ax in (([1//2],[0]),([0],[NaN]),([0],[Inf]),([0,0],[0]),([0],),([0],[0],[0]))
                @test_throws ArgumentError f(e;opts=given(ax))
            end
        end
        P = FF.ProductOfChainsPoset((4,))
        pi = EC.GridEncodingMap(P,([0,1,2,3],))
        M = MD.PModule{QQ}(P,ones(Int,4),Dict((i,i+1)=>QQ[1;;] for i in 1:3))
        chain = RES.EncodingResult(P,M,pi)
        for f in (TamerOp.euler_signed_measure,TamerOp.rank_signed_measure),
            ax in (nothing,([0,1,2,3],),([0.,1.,2.,3.],),(QQ[0,1,2,3],))
            opt = OPT.InvariantOptions(axes=ax,axes_policy=:coarsen,max_axis_len=2)
            @test first(f(chain;opts=opt).axes) == [0,3]
            bad = OPT.InvariantOptions(axes=ax,axes_policy=:coarsen,max_axis_len=1)
            @test_throws ArgumentError f(chain;opts=bad)
        end
    end

    @testset "A reversed chain retains its boundary points" begin
        for n in (1,2), sign in (1,-1), integer in (true,false)
            P = FF.ProductOfChainsPoset((n,);orientation=(-1,))
            pi = EC.GridEncodingMap(P,(collect(0:n-1),);orientation=(sign,),integer_axes=(integer,))
            edges = Dict{Tuple{Int,Int},Matrix{QQ}}()
            n == 2 && (edges[2,1]=QQ[2;;])
            M = MD.PModule{QQ}(P,ones(Int,n),edges)
            e = RES.EncodingResult(P,M,pi)
            for z in (e,coarsen(e))
                restored = reopen(z)
                @test TOA.check_encoding_result(restored).valid
                for w in (z,restored)
                    @test rank_map(w,(sign,),(0,)) == 1
                    @test_throws ArgumentError rank_map(w,(0,),(sign,))
                    @test_throws ArgumentError TOA.dim_at(w,(-sign,))
                end
                for a in (0,1,2)
                    @test EC.locate(encoding_map(z),(sign*a,)) == EC.locate(encoding_map(restored),(sign*a,))
                end
            end
            expected = n == 1 ? 1 : 2
            @test TOA.structure_map(reopen(e),(sign,),(0,)) == [expected;;]
            if !integer
                @test TOA.structure_map(reopen(e),(sign,),(sign//2,)) == [expected;;]
            end
        end
    end
    @testset "Mixed chain orders preserve both matrix indices" begin
        P = FF.ProductOfChainsPoset((2,2); orientation=(-1,1))
        pi = EC.GridEncodingMap(P, ([0,1],[0,1]); orientation=(1,-1))
        edges = Dict((2,1)=>QQ[2;;], (4,3)=>QQ[2;;], (1,3)=>QQ[3;;], (2,4)=>QQ[3;;])
        e = RES.EncodingResult(P, MD.PModule{QQ}(P,ones(Int,4),edges), pi)
        for z in (e,coarsen(e))
            saved = reopen(z)
            for x in (0,1//2,1,2), y in (0,-1//2,-1,-2)
                @test EC.locate(encoding_map(saved),(x,y)) == EC.locate(encoding_map(z),(x,y))
            end
            @test TOA.structure_map(saved,(1,0),(0,-1)) == TOA.structure_map(z,(1,0),(0,-1))
            @test_throws ArgumentError rank_map(saved,(0,0),(1,-1))
        end
    end
    @testset "Pure finite assignments and validation" begin
        e = fixture("finite/bridge")
        P = encoding_poset(e)
        M = encoding_module(e)
        tab = EN.EncodingMap(P,P,[1,2,3])
        direct = RES.EncodingResult(P,M,tab)
        @test TOA.check_encoding_result(direct).valid
        @test TOA.dim_at(direct,2)==1
        @test TOA.structure_map(direct,1,3)==[6;;]
        @test rank_map(direct,1,3)==1
        @test_throws ArgumentError rank_map(direct,2,1)
        @test rank_map(reopen(coarsen(direct)),1,3)==1
        raw = EC.encoding_map(encoding_map(e))
        wrong = FF.FinitePoset(Bool[1 0 0;0 1 0;0 0 1])
        @test !EN.check_postcomposed_encoding(EN.PostcomposedEncodingMap(raw,EN.EncodingMap(wrong,P,[1,2,3]))).valid
        @test !EC.check_query_matrix(encoding_map(e),[1 2;3 4]).valid
        @test !EC.check_query_matrix(tab,[1 2]).valid
        @test EC.check_query_matrix(tab,[1 2]).parameter_dim === nothing
        @test_throws ArgumentError EC.locate(tab,[1])
        for g in (EN.EncodingMap(P,P,[3,2,1]),
                  EN.EncodingMap(FF.FinitePoset(Bool[1 0 0;0 1 0;0 0 1]),P,[1,2,3]))
            pi = EN.PostcomposedEncodingMap(encoding_map(e),g)
            @test !EN.check_postcomposed_encoding(pi).valid
            @test !TOA.check_encoding_result(RES.EncodingResult(P,M,EC.compile_encoding(P,pi))).valid
        end
        pair = from_text("""
            fenc finite
            field Q
            vertices 2
            relations chain
            target source
            classifier identity
            diagram constant 1
            """)
        post = EN.PostcomposedEncodingMap(encoding_map(e),tab)
        @test EN.source_poset(post) === EN.target_poset(post) === P
        @test !TOA.check_encoding_result(RES.EncodingResult(encoding_poset(pair),encoding_module(pair),post)).valid
    end
    @testset "Slice order, direction and terminal interval" begin
        e = from_text(square)
        P = encoding_poset(e)
        post = EN.PostcomposedEncodingMap(encoding_map(e), EN.EncodingMap(P,P,collect(1:4)))
        same = RES.EncodingResult(P,encoding_module(e),EC.compile_encoding(P,post))
        coarse = coarsen(e)
        loose = OPT.InvariantOptions(strict=false)
        for z in (e,same,reopen(same),coarse,reopen(coarse))
            pi = encoding_map(z)
            @test rank_map(z,(-1,7),(0,7);opts=loose)==0
            @test TOA.check_rank_query_points(pi,(-1,7),(0,7);opts=loose).valid
            @test all(d -> d[1]>0 && d[2]<0,S.default_directions(pi;n_dirs=2))
            @test length(S.default_directions(pi;n_dirs=1)) == 1
            @test S.window_box(pi;method=:coords,margin=0)==([0,5],[1,7])
            @test S.check_slice_direction(pi,[1,-1]).valid
            @test !S.check_slice_direction(pi,[1,1]).valid
            @test_throws ArgumentError S.slice_chain(pi,[0,6],[0,1],OPT.InvariantOptions();ts=[0,1],check_chain=true)
            @test_throws ArgumentError slice(z,[0,6],[1,1],[0,1])
            @test_throws ArgumentError slice(z,[0,7],[1,-1],[1,0])
            @test_throws ArgumentError slice(z,[0,7],[1,-1],[0,1//2])
            @test slice(z,[0,7],[1,-1],0:3) == Dict((0,4)=>1)
            @test slice(z,[0,7],[1,-1],0:3;dedup=false) == Dict((0,4)=>1)
            @test slice(z,[0,7],[1,-1],[0,1,2,5]) == Dict((0,8)=>1)
        end
        @test S.window_box(post;method=:coords,margin=0)==([0,5],[1,7])
        # An ordinary floating grid uses the streaming sampler.
        pi = EC.GridEncodingMap(P,([0.,1.],[0.,1.]))
        for threads in (true,false)
            plan = S.compile_slices(pi;directions=[[1.,1.]],offsets=[[0.,0.]],ts=0:3,threads)
            @test S.check_compiled_slice_plan(plan).valid
            @test S.slice_barcode(encoding_module(e),pi,[0.,0.],[1.,1.];ts=0:3) == Dict((0,4)=>1)
            @test only(S.slice_barcodes(encoding_module(e),plan;threads).barcodes) == Dict((0,4)=>1)
            @test only(S.slice_barcodes(encoding_module(e),pi;directions=[[1.,1.]],
                offsets=[[0.,0.]],ts=0:3,threads).barcodes) == Dict((0,4)=>1)
        end
    end
    @testset "Exact samples" begin
        step = """
            fenc
            field Q
            parameters x y
            target cells
            classifier cuts
            axis x > 1/10
            axis y
            diagram matrices
            dimensions 0 1
            maps 0
            """
        e = from_text(step)
        times = [0,1//10,1//5,3//10]
        @test first(S.slice_chain(encoding_map(e),[0,0],[1,1],OPT.InvariantOptions();
                                 ts=times,dedup=false)) == [1,1,2,2]
        @test slice(e,[0,0],[1,1],times) == Dict((1//5,2//5)=>1)
        @test !describe(e).materialized
        k = 2^53
        @test slice(from_text(replace(step,"> 1/10"=>">= $(k+1)")),[k,0],[1,1],0:3) == Dict((1,4)=>1)
        r = sqrt(TamerOp.ExactReals.AlgebraicReal(2))
        @test slice(fixture("product/roots"),[0],[1],[zero(r),r,r+1]) == Dict((r,r+1)=>1)
        @test slice(fixture("basic/lattice"),[0],[1],[0,1]) == Dict((0,2)=>2)
        strip = fixture("plane/strip")
        @test encoding_representatives(strip) === nothing
        @test length(S.default_directions(encoding_map(strip);n_dirs=2))==2
        @test slice(strip,[0,0],[1,1],0:2) == Dict((0,1)=>1)
    end
    @testset "An exact boundary belongs to its closed interval" begin
        # Rounding 1/3 down misses a birth. Rounding 1/10 up misses a death.
        for (a,b,t,bar) in (("1/3","1",[0,1//3,1,2],(1//3,2)),
                            ("0","1/10",[-1,0,1//10,1],(0,1)),
                            ("1/10","1/10",[0,1//10,1//5],(1//10,1//5)))
            e = encode(read_fringe(IOBuffer("""
                fringe
                field Q
                parameters x
                region U = x >= $a
                region D = x <= $b
                columns U
                rows D
                matrix identity
                """)))
            for z in (e,coarsen(e),reopen(e))
                @test slice(z,[0],[1],t) == Dict(bar=>1)
                pi = encoding_map(z)
                labels, times = S.slice_chain(pi,[0],[1],OPT.InvariantOptions(); ts=t, dedup=false)
                @test times == t
                @test labels == [EC.locate(pi,(x,)) for x in t]
            end
        end
        face = FZ.Face(2,[false,true])
        interval(a,b) = FZ.Flange{QQ}(2,[FZ.IndFlat(face,[a,0])],
            [FZ.IndInj(face,[b,0])],ones(QQ,1,1))
        k = 2^53
        lattice = encode(interval(k+1,k+1))
        for z in (lattice,coarsen(lattice),reopen(lattice))
            @test slice(z,[k,0],[1,0],0:2) == Dict((1,2)=>1)
            @test_throws ArgumentError slice(z,[k,0],[1,0],[0,1//4,1])
        end
        lo, hi = typemin(Int), typemax(Int)
        for (a,b) in ((lo,0),(0,hi),(lo,lo),(hi,hi))
            @test_throws ArgumentError encode(interval(a,b))
        end
        wide = encode(interval(lo+1,hi-1))
        @test rank_map(wide,(lo+1,0),(hi-1,0)) == 1
        @test TOA.dim_at(wide,(big(hi)+1,big(0))) == 0
        @test S.window_box(encoding_map(wide);margin=0) == ([lo,-1],[hi,1])
    end

    @testset "Geometric slices preserve endpoint types and the requested line" begin
        box(a,b) = encode([PLB.BoxUpset([a])],[PLB.BoxDownset([b])],ones(QQ,1,1),
                          OPT.EncodingOptions(backend=:pl_backend,field=CM.QQField()))
        delta = big(1)//(big(2)^60)
        @test slice(box(1,1),[0],[1],[1-delta,1,1+delta,2]) == Dict((1,1+delta)=>1)
        e = box(0,2)
        for z in (e,coarsen(e),reopen(e))
            for (values,death) in (([1,typemax(Int)],2*big(typemax(Int))-1),
                                   (Int8[2,3],Int8(4)),([1//10,1//5],3//10))
                expected = Dict((first(values),death)=>1)
                bar = slice(z,[0],[1],0:1;dedup=false,values)
                packed = slice(z,[0],[1],0:1;dedup=false,values,packed=true)
                @test bar == S._barcode_from_packed(packed) == expected
                @test last(only(keys(bar))) isa typeof(death)
                outside = slice(z,[3],[1],0:1;dedup=false,values,packed=true)
                @test isempty(S._barcode_from_packed(outside))
            end
            @test_throws ArgumentError S.slice_chain(encoding_map(z),[0,0],[1],OPT.InvariantOptions();ts=0:1)
            for (directions,offsets) in (([[0,0]],[[0]]),([[-7,-4]],[[0]]),
                                         ([[1],[1,0]],[[0]]),([[1]],[[0],[0,0]]))
                @test_throws ArgumentError slice_barcodes(z;directions,offsets,ts=0:1,threads=false)
                @test_throws ArgumentError S.compile_slices(encoding_map(z),OPT.InvariantOptions();
                                                           directions,offsets,ts=0:1,threads=false)
            end
        end
    end

    @testset "Grid order and reversed integer axes" begin
        for (m,n) in ((2,3),(3,2))
            e = from_text("""
                fenc finite
                field Q
                vertices 6
                relations grid $n $m
                target source
                classifier identity
                diagram constant 1
                """)
            pi = EC.GridEncodingMap(e.P,([0,1],[0,1,2]))
            z = RES.EncodingResult(e.P,encoding_module(e),EC.compile_encoding(e.P,pi))
            @test TOA.check_encoding_map(pi).valid == TOA.check_encoding_result(z).valid == (m==2)
            if m==3
                @test_throws ArgumentError TOA.check_encoding_map(pi;throw=true)
                @test_throws ArgumentError TOA.check_encoding_result(z;throw=true)
            end
        end
        # A total order extends the grid comparisons. An antichain loses them.
        for total in (false,true)
            order = FF.FinitePoset(BitMatrix([total ? i<=j : i==j for i in 1:4, j in 1:4]))
            grid = EC.GridEncodingMap(order,([0,1],[0,1]))
            @test TOA.check_encoding_map(grid).valid == total
        end
        P = FF.ProductOfChainsPoset((2,))
        for axis in ([-7,-5], UInt[1,3], [typemin(Int),-3])
            pi = EC.GridEncodingMap(P,(axis,);orientation=(-1,),integer_axes=(true,))
            expected = -big.(axis)
            reps = collect(encoding_representatives(pi))
            @test reps == [(x,) for x in expected]
            @test EC.locate.(Ref(pi),reps) == [1,2]
            @test S.window_box(pi;method=:coords,margin=0) == ([minimum(expected)],[maximum(expected)])
        end
    end

    @testset "Vector coordinates are checked by value in Fenc queries" begin
        doc = read_fenc(IOBuffer(files["basic/lattice.fenc"]))
        e = encode(doc)
        pi, M = encoding_map(e), encoding_module(e)
        x = Any[0]
        @test TOA.locate(doc,x) == TOA.locate(pi,x) == 2
        @test rank_map(e,x,x) == rank_map(M,pi,x,x) == 2
        @test TOA.check_rank_query_points(pi,x,x).valid
        for bad in (Any[false], Any[1//2], Any["0"])
            @test_throws ArgumentError TOA.locate(doc,bad)
            @test_throws ArgumentError TOA.locate(pi,bad)
            @test !TOA.check_rank_query_points(pi,bad,bad).valid
        end
    end

    @testset "Lattice grades and samples at the edge of a window" begin
        face = FZ.Face(2,[false,true])
        lattice = encode(FZ.Flange{QQ}(2,[FZ.IndFlat(face,[0,0])],
                         [FZ.IndInj(face,[0,0])],ones(QQ,1,1)))
        pi, M = encoding_map(lattice), encoding_module(lattice)
        rq = IC.RankQueryCache(pi)
        opts = OPT.InvariantOptions()
        wide = big(2)^64
        for p in ((Int32(0),0), (big(0),0), (0,UInt(0)), (wide,0), [-wide,big(0)])
            @test Inv.rank_query(M,pi,p,p,opts;rq_cache=rq) ==
                  Inv.rank_query(M,pi,p,p,opts) == Int(iszero(first(p)))
        end
        @test_throws ArgumentError Inv.rank_query(M,pi,(wide,0),(wide-1,0),opts;rq_cache=rq)
        @test IC.loc_cache_size(rq) == 1
        @test TOA.locate(pi,(0.25,0.0)) == TOA.locate(pi,(0,0))
        for e in (lattice,coarsen(lattice),reopen(lattice))
            classifier = encoding_map(e)
            v = TOA.locate(classifier,(0,0))
            f = TOA.encoding_fiber(e,v)
            joint = common_refinement(e,e;realized=true,lazy=true)
            both = intersect(f,f)
            for p in ((0,0), (Int32(0),0), (big(0),0), (0,UInt(0)))
                @test TOA.dim_at(e,p) == rank_map(e,p,p) == 1
                @test TOA.check_rank_query_points(classifier,p,p).valid
                @test p in f && p in both
                @test TOA.locate(encoding_map(joint),p) == (v,v)
            end
            for p in ((0.25,0.0),[0.25,0.0],(true,false))
                @test_throws ArgumentError p in f
                @test_throws ArgumentError p in both
                @test_throws ArgumentError TOA.locate(encoding_map(joint),p)
                @test_throws ArgumentError TOA.dim_at(e,p)
                @test_throws ArgumentError restricted_hilbert(encoding_module(e),encoding_map(e),p)
                @test_throws ArgumentError TOA.structure_map(e,p,p)
                @test_throws ArgumentError rank_map(e,p,p)
            end
        end
        grid = from_text(square)
        coarse = coarsen(grid)
        for e in (grid,coarse,reopen(coarse))
            loose = OPT.InvariantOptions(strict=false)
            @test slice(e,[0,7],[1,-1],-1:2;opts=loose) == Dict((0,3)=>1)
            @test isempty(slice(e,[0,7],[1,-1],-3:-1;opts=loose))
            pi, M = encoding_map(e), encoding_module(e)
            @test restricted_hilbert(M,pi,(-1,7);opts=loose) == 0
            for invalid in ((0,1//2),(NaN,7),(0,Inf),(-1,1//2))
                @test_throws ArgumentError restricted_hilbert(M,pi,invalid;opts=loose)
                @test_throws ArgumentError rank_map(e,invalid,invalid;opts=loose)
                @test_throws ArgumentError rank_map(e,(-1,7),invalid;opts=loose)
                @test !TOA.check_rank_query_points(pi,invalid,invalid;opts=loose).valid
            end
            chain, _ = S.slice_chain(pi,[0,7],[1,-1],loose;ts=-1:2,drop_unknown=false)
            @test first(chain) == 0
            @test_throws ArgumentError slice(e,[0,7],[1,-1],-1:2;opts=loose,drop_unknown=false)
            @test slice(e,[0,7],[1,-1],0:2;opts=loose,drop_unknown=false) == Dict((0,3)=>1)
            @test_throws ArgumentError slice(e,[0,7],[1,-1],-1:2;drop_unknown=false)
            @test_throws ArgumentError slice(e,[0,7],[1,-1],[0,1//2];opts=loose)
        end
    end

    @testset "Finite chain endpoints and workflow cache" begin
        W = TamerOp.Workflow
        e = from_text("""
            fenc finite
            field Q
            vertices 2
            relations chain
            target source
            classifier identity
            diagram constant 1
            """)
        chain = [1,2]
        for cache in (:auto,SessionCache())
            @test W.slice_barcode(e,chain;cache) == W.slice_barcode(e;chain,cache) == Dict((1,3)=>1)
        end
        @test_throws ArgumentError W.slice_barcode(e,chain;cache=:invalid)
        for m in (e,encoding_module(e))
            for values in ([2,1],[1,3,0],[0.0,NaN],[0.0,1.0,Inf])
                @test_throws ArgumentError W.slice_barcode(m,chain;values)
            end
            @test W.slice_barcode(m,chain;values=[0,0]) == Dict((0,1)=>1)
            @test W.slice_barcode(m,chain;values=[1,typemax(Int)]) ==
                Dict((1,2*big(typemax(Int))-1)=>1)
            @test W.slice_barcode(m,chain;values=[typemin(Int),-1]) ==
                Dict((typemin(Int),typemax(Int)-1)=>1)
            @test W.slice_barcode(m,chain;values=UInt8[1,250]) == Dict((1,499)=>1)
            @test W.slice_barcode(m,chain;values=[-1,2,3]) == Dict((-1,3)=>1)
        end
    end
    @testset "Selected computations agree with the explicit diagram" begin
        W = TamerOp.Workflow
        J = TamerOp.JordanInvariants
        C = TamerOp.ChangeOfPosets
        V = TamerOp.Visualization
        e = fixture("plane/diamond";max_regions=2)
        full = fixture("plane/diamond")
        M = encoding_module(full)
        probe = fixture("plane/diamond")
        for threads in (false,true), store_zeros in (false,true)
            opts = OPT.InvariantOptions(;threads)
            @test Dict(W.rank_invariant(probe;opts,store_zeros)) == Dict(W.rank_invariant(M;opts,store_zeros))
        end
        @test !describe(probe).materialized
        @test_throws TOA.UnsupportedFenc W.rank_invariant(e)
        # The joint image retains two occurrences of the same left label and a
        # non-cover comparison. Its two projections use different target objects.
        Q = FF.ProductOfChainsPoset((3,))
        left = EN.EncodingMap(Q,e.P,[1,1,4])
        right = EN.EncodingMap(Q,full.P,[1,2,4])
        joint = C.joint_encoding(left,right)
        # Use the diamond diagrams on the three grades that define this
        # joint image. The original classifiers on the plane cannot factor through it.
        @test_throws ArgumentError W.common_refinement(e,full,joint)
        first_input = RES.EncodingResult(e.P,e.M,left)
        second_input = RES.EncodingResult(full.P,full.M,right)
        for other in (second_input, RES.EncodingResult(full.P,M,right))
            pair = C.translated_modules(W.common_refinement(first_input,other,joint))
            @test MD.structure_map(pair.left;source=1,target=2)==[1;;]
            @test MD.structure_map(pair.left;source=2,target=3)==[1;1;;]
            @test MD.structure_map(pair.right;source=1,target=2)==[1;1;;]
            @test MD.structure_map(pair.right;source=1,target=3)==[1;1;;]
        end
        comparison = V.visual_spec(joint;sources=(first_input,second_input),pair=(2,3))
        @test V.check_visual_spec(comparison).valid
        @test first(comparison.metadata.selected_maps).matrix == [1;1;;]
        @test [t.label for t in comparison.panels[2].metadata.pick_targets] == [1,4]
        @test_throws ArgumentError W.common_refinement(e,e,joint)
        @test_throws ArgumentError restriction(EN.EncodingMap(Q,e.P,[1,4,2]),e)

        slices = ([1],[3,2],[4])
        @test J.check_jordan_query(e;slices).valid
        @test !J.check_jordan_query(e;slices=([1],[1])).valid
        j = W.jordan_type(e;slices,witness=true)
        reference = W.jordan_type(M;slices,witness=true)
        @test j.blocks == reference.blocks
        @test j.slices == [[1],[2,3],[4]]
        @test j.power_ranks == reference.power_ranks
        @test J.check_jordan_type(j;source=e).valid
        @test invariant(e;which=:jordan_type,slices).value.power_ranks == j.power_ranks
        @test multirank(e;sources=[3],targets=[2])==0
        @test_throws ArgumentError W.jordan_type(e;slices,budget=J.JordanBudget(max_vertices=3))

        family = [[1],[1,2],[2,3,4],1:4]
        summary = invariant(e;which=:interval_rank_summary,family).value
        expected = W.interval_rank_summary(M;family)
        @test Inv.source_poset(summary) === e.P
        @test summary.ranks == expected.ranks
        @test Inv.interval_coefficients(summary) == Inv.interval_coefficients(expected)
        @test_throws ArgumentError W.interval_rank_summary(e;family=[[1,4]])
        chain = [1,1,4]
        values = [0,2,5,9]
        @test W.slice_barcode(e,chain;values) == W.slice_barcode(M,chain;values)
        @test invariant(e;which=:slice_barcode,chain).value == W.slice_barcode(M,chain)
        @test W.slice_barcode(e;offsets=[[-1,-1]],directions=[[1,1]],ts=[0,2]) ==
            Dict((0,4)=>1,(2,4)=>1)
        @test_throws ErrorException W.slice_barcode(e,[2,3])

        view = V.visual_spec(e;kind=:generalized_rank,vertices=[2,4],witnesses=true)
        @test V.check_visual_spec(view).valid
        @test view.metadata.rank == 1
        @test first(view.panels).metadata.selected_only
        @test [t.vertex for t in first(view.panels).metadata.pick_targets] == [2,4]
        @test_throws ArgumentError V.visual_spec(e;kind=:generalized_rank,vertices=[2,4],max_vertices=1)
        atlas = V.parameter_atlas(e;parameters=[(-1,-1),(1,1)],witnesses=true)
        @test V.check_parameter_atlas(atlas).valid
        @test V.atlas_transition(atlas;source=1,target=2).matrix == [1;1;;]
        @test getproperty.(V.atlas_states(atlas),:label) == [1,4]
        @test first(atlas.states).view.metadata.display_ids == [1,4]
        @test V.check_visual_spec(V.visual_spec(atlas)).valid
        cmp = V.compare_visuals((first=e,second=full);vertices=(first=[1,4],second=[1,4]),
            correspondence="The same labels on the diamond")
        @test V.check_visual_spec(V.visual_spec(cmp;view=:rank,source=1,probe=2,matrix=true)).valid
        probes = V.compare_visuals((first=e,second=full);points=[(-1,-1),(1,1)],
            correspondence="Identical coordinates")
        @test V.check_visual_spec(V.visual_spec(probes;view=:rank,source=1,probe=2)).valid
        @test !V._inspection_has_geometry(e)
        @test !describe(e).materialized
        @test_throws TOA.UnsupportedFenc encoding_module(e)
    end

    @testset "Grid ranks keep the original labels under the expansion limit" begin
        grid = replace(square,"y integer (-inf,7] descending"=>"y real [0,inf)", "axis y <= 5"=>"axis y >= 1")
        e = from_text(grid;max_regions=2)
        @test Inv.check_gril_query(e;centers=[(1,1)]).valid
        @test Inv.worm_rank(e;center=(1,1),width=0)==1
        @test Inv.worm_rank(e;center=(1,1),width=1//2)==1
        @test Inv.worm_rank(e;center=(1,1),width=2)==0
        @test only(Inv.gril_values(invariant(e;which=:gril,centers=[(1,1)]).value))==1
        @test Inv.check_generalized_rank_region(e;vertices=[2,3,4]).valid
        cap = Inv.boundary_zigzag(e;vertices=[2,3,4])
        @test Inv.generalized_rank(cap)==1
        @test Inv.boundary_path(cap).vertices==[2,4,3,4]
        @test Inv.boundary_bars(cap)==[(1,4,1)]
        @test TamerOp.Workflow.jordan_type(e;slices=([1],[4]),witness=true).blocks==[[6;;]]
        @test !describe(e).materialized
        @test_throws TOA.UnsupportedFenc encoding_module(e)
    end

    @testset "Selected computations respect the request before expansion" begin
        V = TamerOp.Visualization
        at_grade(z::RES.EncodingResult;vertex) = TOA.dim_at(z;vertex)
        at_grade(d::Vector{Int}) = sum(d)
        selected(d::Vector{Int};vertex,extra) = d[vertex]+extra
        selected(z::RES.EncodingResult;vertex) = TOA.dim_at(z;vertex)
        scaled(d::Vector{Int};vertex,extra) = d[vertex]+extra
        scaled(z::RES.EncodingResult;vertex,scale=2) = scale*TOA.dim_at(z;vertex)
        with_options(d::Vector{Int},opts;vertex,extra) = d[vertex]+extra
        with_options(z::RES.EncodingResult,opts;vertex) = TOA.dim_at(z;vertex)
        first_dim(d::Vector{Int};extra) = first(d)+extra
        first_dim(z::RES.EncodingResult) = TOA.dim_at(z;vertex=1)
        generic(d;vertex) = d[vertex]
        broken(z::RES.EncodingResult;vertex,scale=1) = throw(UndefKeywordError(:scale))
        broken(d::Vector{Int};vertex) = d[vertex]
        for max_regions in (2,10)
            e = fixture("plane/diamond";max_regions)
            @test invariant(e;which=at_grade,vertex=1).value == 1
            @test invariant(e;which=selected,vertex=1).value == 1
            @test invariant(e;which=scaled,vertex=1).value == 2
            @test invariant(e;which=scaled,vertex=1,scale=3).value == 3
            @test invariant(e;which=with_options,vertex=1).value == 1
            @test invariant(e;which=first_dim).value == 1
            @test_throws UndefKeywordError invariant(e;which=broken,vertex=1)
            @test !describe(e).materialized
            panel = TOA.visual_spec(e;kind=:generalized_rank,vertices=[4],max_vertices=1).panels[1]
            @test panel.metadata.selected_only
            @test only(panel.metadata.pick_targets).vertex == 4
            params = [(-1,-1),(1,1)]
            @test length(V.parameter_atlas(e;parameters=params,max_cells=2).states) == 2
            @test_throws ArgumentError V.parameter_atlas(e;parameters=params,max_cells=1)
            @test_throws ArgumentError TOA.visual_spec(e;kind=:generalized_rank,vertices=[1,2],max_vertices=1)
            @test !describe(e).materialized
        end
        @test invariant(fixture("plane/diamond");which=at_grade).value == 7
        @test invariant(fixture("plane/diamond");which=selected,vertex=1,extra=2).value == 3
        @test invariant(fixture("plane/diamond");which=generic,vertex=1).value == 1

        # A chain on the same number of labels is not the diamond. If the
        # order cannot be recognized, respect the reader's expansion limit.
        capped = fixture("plane/diamond";max_regions=2)
        chain = FF.ProductOfChainsPoset((4,))
        point = EN.EncodingMap(FF.ProductOfChainsPoset((1,)),chain,[1])
        @test_throws TOA.UnsupportedFenc restriction(point,capped)
        mismatched = RES.EncodingResult(chain,capped.M,encoding_map(capped))
        @test !TOA.check_encoding_result(mismatched).valid
        @test_throws ArgumentError restriction(point,fixture("plane/diamond"))
    end

    @testset "An inspector retains a compact map and exact rank" begin
        for field in ("Q","Fp 3")
            e = from_text("""
                fenc finite
                field $field
                vertices 2
                relations chain
                target source
                classifier identity
                diagram constant 100000
                """)
            spec = TOA.visual_spec(e;kind=:module_inspector,pair=(1,2),matrix_limit=(1,1))
            info = spec.metadata.inspection
            @test info.rank == 100000 && info.truncated
            @test info.matrix isa SER._FringeMatrix
            @test size(info.matrix) == (100000,100000)
            @test info.displayed_rows == info.displayed_columns == 1:1
            stored = JSON3.write(SER.visual_data_to_json(info.matrix))
            @test sizeof(stored) < 2048
            payload = JSON3.read(stored,Dict{String,Any})
            matrix = SER.visual_data_from_json(payload)
            payload["size"] = [2,3]
            @test_throws ArgumentError SER.visual_data_from_json(payload)
            @test matrix isa SER._FringeMatrix
            @test size(matrix) == size(info.matrix)
            @test isone(matrix[100000,100000]) && iszero(matrix[1,2])
            @test !describe(e).materialized
        end
    end
    @testset "A sparse preview owns the entries outside the displayed block" begin
        e = from_text("""
            fenc finite
            field Q
            vertices 2
            relations chain
            target source
            classifier identity
            diagram matrices
            dimensions 64 64
            maps 1
            map 1 2
            matrix sparse 1
            1 2 1
            """; max_regions=1)
        arrow = TOA.structure_map(e;source=1,target=2)
        info = TOA.visual_spec(e;kind=:module_inspector,pair=(1,2),matrix_limit=(1,1)).metadata.inspection
        @test info.truncated && info.rank == 1
        @test info.matrix isa SparseMatrixCSC
        @test info.matrix == arrow && iszero(info.matrix[1,1])
        payload = JSON3.read(JSON3.write(SER.visual_data_to_json(info.matrix)),Dict{String,Any})
        restored = SER.visual_data_from_json(payload)
        @test restored isa SparseMatrixCSC && restored == arrow
        info.matrix[1,2] = 2
        @test arrow[1,2] == restored[1,2] == 1
        @test !describe(e).materialized
    end

    @testset "Diagonal composites through a narrower space" begin
        for field in ("Q","Fp 3"), (m,k,n) in ((4,4,4),(4,2,3),(2,4,3))
            e = from_text("""
                fenc finite
                field $field
                vertices 3
                relations chain
                target source
                classifier identity
                diagram matrices
                dimensions $n $k $m
                maps 2
                map 1 2
                matrix diagonal
                $(join(fill(2,min(n,k))," "))
                map 2 3
                matrix diagonal
                $(join(fill(2,min(k,m))," "))
                """; max_regions=1)
            A = TOA.structure_map(e;source=2,target=3)
            B = TOA.structure_map(e;source=1,target=2)
            C = TOA.structure_map(e;source=1,target=3)
            @test C isa SER._FringeMatrix && C.form === :diagonal
            @test C == Matrix(A)*Matrix(B)
            @test rank_map(e;source=1,target=3) == min(m,k,n)
            @test !describe(e).materialized
        end
    end

    @testset "Selected queries below the expansion limit" begin
        one_rank(e::RES.EncodingResult) = rank_map(e;source=1,target=2)
        e = fixture("plane/diamond";max_regions=2)
        pair = EN.EncodingMap(FF.FinitePoset(Bool[1 1;0 1]),encoding_poset(e),[1,4])
        M = translated_module(restriction(pair,e))
        @test MD.structure_map(M;source=1,target=2)==[1;1;;]
        @test generalized_rank(e;vertices=[2])==2
        @test generalized_rank(e;vertices=[1,2])==1
        @test_throws ArgumentError generalized_rank(e;vertices=[1,4])
        @test generalized_rank(e;vertices=[1,2],witnesses=true).vertices==[1,2]
        @test multirank(e;sources=[1],targets=[4])==1
        @test multirank(e;sources=[2,3],targets=[4])==2
        @test_throws ArgumentError multirank(e;sources=[4],targets=[4])
        @test invariant(e;which=one_rank).value==1
        @test invariant(e;which=:generalized_rank,vertices=[1,2]).value==1
        @test invariant(e;which=:multirank,sources=[2,3],targets=[4]).value==2
        @test slice(e,[-1,-1],[1,1],[0,2]) == Dict((0,4)=>1,(2,4)=>1)
        @test TOA.visual_spec(e;kind=:module_inspector,vertex=2).metadata.inspection.dimension==2
        info = TOA.visual_spec(e;kind=:module_inspector,pair=(1,4)).metadata.inspection
        @test info.rank==1 && info.matrix==[1;1;;]
        @test !TOA.visual_spec(e;kind=:module_inspector,pair=(2,3)).metadata.inspection.defined
        @test !describe(e).materialized
        @test_throws TOA.UnsupportedFenc encoding_module(e)
        full = fixture("plane/diamond")
        @test TOA.visual_spec(full;kind=:module_inspector,pair=(1,4)).metadata.inspection.rank==1
        overlay = TOA.visual_spec(full;kind=:rank_query_overlay,pair=((-1,-1),(1,1)),box=([-2,-2],[2,2]))
        @test only(overlay.metadata.query_results).rank == 1
        @test_throws ArgumentError TOA.visual_spec(full;kind=:rank_query_overlay,pair=((0,1),(1,0)))
        @test !describe(full).materialized
        g = from_text(square)
        a = euler_signed_measure(g)
        @test !describe(g).materialized
        b = SM.euler_signed_measure(encoding_module(g),encoding_map(g))
        @test (a.axes,a.inds,a.wts)==(b.axes,b.inds,b.wts)
        for name in ("large/grid","large/merge")
            doc = read_fenc(IOBuffer(files[name*".fenc"]))
            big = encode(doc; max_regions=2)
            # Separate parses share neither a document nor a poset cache.
            other = fixture(name;max_regions=3)
            g = EN.EncodingMap(FF.ProductOfChainsPoset((1,)),other.P,[1])
            @test translated_module(restriction(g,big)).dims == [1]
            @test TOA.check_encoding_result(RES.EncodingResult(big.P,big.M,encoding_map(other))).valid
            @test generalized_rank(big;vertices=[1])==1
            @test multirank(big;sources=[1],targets=[2])==rank_map(big;source=1,target=2)
            @test TOA.visual_spec(big;kind=:module_inspector,vertex=1).metadata.inspection.dimension==1
            @test !describe(big).materialized
        end
        big = fixture("large/grid";max_regions=2)
        reversed = FF.ProductOfChainsPoset(big.P.sizes; orientation=(-1,1))
        @test !TOA.check_encoding_result(RES.EncodingResult(reversed,big.M,big.pi)).valid
        @test generalized_rank(big; vertices=[1,2]) == 1
        last = FF.nvertices(big.P)
        @test last == 200_000_000_000
        @test_throws TOA.UnsupportedFenc TamerOp.Workflow.rank_invariant(big)
        j = TamerOp.Workflow.jordan_type(big;slices=([1],[last]),witness=true)
        @test j.source_vertices == last && only(j.blocks)==[1;;]
        @test TamerOp.JordanInvariants.check_jordan_type(j;source=big).valid
        s = TamerOp.Workflow.interval_rank_summary(big;family=[[last],[last-1,last]])
        @test Inv.interval_coefficients(s) == [0,1]
        @test TamerOp.Workflow.slice_barcode(big,[1,last,last]) == Dict((1,4)=>1)
        panel = TOA.visual_spec(big;kind=:generalized_rank,vertices=[last]).panels[1]
        @test only(panel.metadata.pick_targets).vertex == last
        @test_throws ArgumentError generalized_rank(big; vertices=[1,3])
        @test slice(big,[0,0],[1,1],[0,1,2]) == Dict((0,3)=>1)
        @test !describe(big).materialized
    end
end
