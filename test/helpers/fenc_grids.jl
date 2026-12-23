@testset "Fenc native grids" begin
    function saved_grid(enc)
        buf = IOBuffer()
        write_fenc(buf,enc)
        return read_fenc(seekstart(buf))
    end

    # Compare the same grades. Native and file vertex numbers generally differ.
    function compare_grid(enc)
        d = saved_grid(enc)
        pi = encoding_map(enc)
        reps = EC.representatives(pi)
        M = encoding_module(enc)
        @test d.domain == :product && d.classifier == :cuts
        @test describe(d).vertices == length(reps)
        @test sort([TOA.locate(d,x) for x in reps]) == collect(eachindex(reps))
        reloaded = encode(d)
        @test EC.encoding_axes(reloaded) == EC.encoding_axes(enc)
        @test EC.encoding_representatives(reloaded) == reps
        @test EC.locate_many(reloaded.pi,hcat(collect.(reps)...)) == collect(eachindex(reps))
        @test RES.module_dims(reloaded.M) == M.dims
        @test !describe(reloaded).materialized
        for (i,x) in enumerate(reps), (j,y) in enumerate(reps)
            FF.leq(enc.P,i,j) || continue
            @test TOA.structure_map(d,x,y) == TOA.structure_map(M;source=i,target=j)
            @test TOA.structure_map(reloaded,x,y) == TOA.structure_map(reloaded;source=i,target=j) ==
                  TOA.structure_map(M;source=i,target=j)
            @test rank_map(d,x,y) == rank_map(enc,x,y)
            @test rank_map(reloaded;source=i,target=j) == rank_map(d,x,y)
            @test TOA.structure_map(encoding_module(reloaded);source=i,target=j) ==
                TOA.structure_map(M;source=i,target=j)
        end
        return d
    end

    @testset "Stored cuts and queries survive a change in working precision" begin
        P = FF.ProductOfChainsPoset((2,))
        M = MD.PModule{QQ}(P,[1,2],Dict((1,2)=>ones(QQ,2,1)))
        grid(axis, sign=1) = RES.EncodingResult(P,M,EC.GridEncodingMap(P,(axis,);orientation=(sign,)))
        h = 1//(big(2)^400)
        # Compare the reversed coordinate to a stored value too. Comparing
        # BigFloat with a rational can round at the working precision.
        a,b,negative_a = setprecision(BigFloat,512) do
            BigFloat(1+h), BigFloat(1+2h), BigFloat(-(1+h))
        end
        L,R = grid([zero(a),a]),grid([zero(b),b])
        setprecision(BigFloat,256) do
            # At a the dimensions differ, so no isomorphism can exist.
            j = TOA.joint_encoding(L,R)
            lazy = TOA.joint_encoding(L,R;lazy=true)
            @test FF.nvertices(common_poset(j)) == 3
            @test TOA.check_joint_encoding(j,L,R).valid
            proj = projection_maps(j)
            l,r = encode(saved_grid(L)),encode(saved_grid(R))
            for (x,pair) in ((1,(1,1)),(a,(2,1)),(b,(2,2)))
                i = TOA.locate(encoding_map(j),(x,))
                @test (TOA.locate(proj.left,i),TOA.locate(proj.right,i)) == pair
                @test TOA.locate(encoding_map(lazy),(x,)) == pair
                @test (TOA.dim_at(L,(x,)),TOA.dim_at(R,(x,))) == pair
                @test (TOA.dim_at(l,(x,)),TOA.dim_at(r,(x,))) == pair
            end
            @test TOA.check_encoding_equivalence(L,R;mode=:pullback).status == :obstruction
            @test TOA.check_encoding_equivalence(L,R;mode=:encoding).status == :rejected
            for (left,right) in ((L,R),(R,L))
                @test !TOA.check_coarsening(left,right;witness=(labels=[1,2],)).valid
                @test_throws ArgumentError TOA.identification(left,right)
            end

            doc = read_fenc(IOBuffer("fenc\nfield Q\nparameters t\ntarget cells\nclassifier cuts\naxis t > 1\ndiagram matrices\ndimensions 0 1\nmaps 0\n"))
            e = encode(doc)
            @test TOA.locate(doc,(a,)) == 2
            @test TOA.dim_at(e,(a,)) == 1
            @test !TOA.check_rank_query_points(encoding_map(e),(a,),(1,)).valid
            @test_throws ArgumentError rank_map(doc,(a,),(1,))
            @test_throws ArgumentError rank_map(e,(a,),(1,))
            bars = slice_barcodes(e; directions=[[1]], offsets=[[0]], ts=[1,a])
            @test only(bars.barcodes) == Dict((1+h,1+2h)=>1)
            domain(s) = read_fenc(IOBuffer("fenc product\nfield Q\nparameter t $s\ntarget cells\nclassifier cuts\naxis t\ndiagram constant 1\n"))
            @test_throws ArgumentError TOA.locate(domain("integer"),(a,))
            @test_throws ArgumentError TOA.locate(domain("real [0,1]"),(a,))
            @test TOA.locate(domain("real (1,2]"),(a,)) == 1

            descending = grid([-2.,-1.],-1)
            @test (a,) in TOA.encoding_fiber(descending,1)
            @test TOA.dim_at(descending,(a,)) == 1
            @test rank_map(descending,(a,),(1,)) == 1
            @test EC.representatives(grid([zero(a),a],-1).pi)[2] == (negative_a,)
        end
    end

    @testset "Ingestion" begin
        pc = DT.PointCloud([[0.0],[1.0],[3.0]])
        graph = DT.GraphData(3,[(1,2),(2,3)])
        img = DT.ImageNd([0.0 1.0; 2.0 3.0])
        for (data,spec) in ((pc,OPT.FiltrationSpec(kind=:rips,max_dim=1)),
                            (pc,OPT.FiltrationSpec(kind=:degree_rips,max_dim=1)),
                            (graph,OPT.FiltrationSpec(kind=:graph_lower_star,
                                vertex_grades=[[0.0,1.0],[1.0,0.0],[2.0,1.0]])),
                            (img,OPT.FiltrationSpec(kind=:cubical)))
            enc = encode(data,spec; degree=0)
            d = compare_grid(enc)
            @test d.target == :cells
            @test isempty(d.assignments)
        end
        spec = OPT.FiltrationSpec(kind=:rips, max_dim=1, axes=([0,1,2,3],))
        for (kind, integer) in ((nothing,false), (:zn,true))
            enc = encode(pc,spec; pipeline=OPT.PipelineOptions(axis_kind=kind))
            d = saved_grid(enc)
            @test (EC.locate(enc.pi,(1//2,)) == 0) == integer
            if integer
                @test_throws ArgumentError TOA.locate(d,(1//2,))
            else
                @test TOA.locate(d,(1//2,)) == 1
            end
        end
    end

    @testset "Reversed integer coordinate and postcomposition" begin
        P = FF.ProductOfChainsPoset((2,4))
        pi = EC.GridEncodingMap(P, ([0,2],[-7,-5,-3,-1]); orientation=(1,-1), integer_axes=(false,true))
        # The ratios telescope. All maps have rank one, so comparing ranks
        # alone would miss an exchange of the two axes.
        maps = Dict((a,b) => fill(big(b)//big(a),1,1) for (a,b) in FF.cover_edges(P))
        M = TamerOp.Modules.PModule(P,ones(Int,8),maps)
        enc = RES.EncodingResult(P,M,pi)
        d = compare_grid(enc)
        @test occursin("axis x2 range 5 2 3",String(copy(d.bytes)))
        @test describe(d).parameters[2] == (name="x2",type=:integer,direction=:descending,
                                           lower=nothing,upper=7,left_closed=false,right_closed=true)
        @test TOA.locate(d,(1//2,6)) == 1
        @test TOA.locate(d,(100,-5)) == 8
        @test TOA.locate(d,(2,7)) == 5
        @test EC.locate(pi,(2,7)) == 2
        for x in ((-1,7),(0,8),(0,13//2))
            @test EC.locate(pi,x) == 0
            @test !EC.check_query_point(pi,collect(x)).valid
            @test_throws ArgumentError TOA.locate(d,x)
        end
        @test EC.locate(pi,(0,typemin(Int))) == 7
        @test EC.locate(pi,(0,UInt(5))) == 3
        @test EC.locate_many!(zeros(Int,3),pi,[0 0 2; 7 6.5 5]) == [1,0,4]
        @test_throws ArgumentError rank_map(enc,(0,6),(0,7))
        @test_throws ArgumentError rank_map(d,(0,6),(0,7))
        table = TamerOp.Encoding.EncodingMap(P,P,collect(1:8))
        post = TamerOp.Encoding.PostcomposedEncodingMap(pi,table)
        composed = RES.EncodingResult(P,M,post)
        staged = saved_grid(composed)
        @test length(staged.assignments) == 2
        @test TOA.locate(staged,(2,7)) == 2
        @test TOA.structure_map(staged,(2,7),(2,3)) == fill(3,1,1)
        @test rank_map(composed,(0,7),(1//2,6)) == 1
        @test_throws ArgumentError rank_map(composed,(0,6),(0,7))
        restored = encode(d)
        @test EC.locate(restored.pi,(0,13//2)) == 0
        loose = TOA.InvariantOptions(strict=false)
        for grid in (enc,restored,composed)
            classifier = encoding_map(grid)
            @test rank_map(grid,(-1,7),(1,7);opts=loose) == 0
            @test !TOA.check_rank_query_points(classifier,(-1,7),(1,7)).valid
            @test TOA.check_rank_query_points(classifier,(-1,7),(1,7);opts=loose).valid
            @test TOA.check_rank_query_points(classifier,(0,7),(0,6)).valid
            @test !TOA.check_rank_query_points(classifier,(0,6),(0,7);opts=loose).valid
            @test_throws ArgumentError rank_map(grid,(0,6),(0,7);opts=loose)
            @test_throws ArgumentError rank_map(M,classifier,(0,6),(0,7))
        end
        @test_throws ArgumentError rank_map(d,(-1,7),(1,7))
        @test_throws ArgumentError rank_map(restored,(-1,7),(1,7))
        @test !describe(restored).materialized
        @test_throws ArgumentError TOA.visual_spec(invariant(encode(d);which=:rank_invariant);
            kind=:rank_query_overlay,pair=((0,6),(0,7)),box=([0,0],[2,7]))
        capped = encode(d;max_regions=2)
        @test TOA.structure_map(capped,(0,7),(2,5)) ==
              TOA.structure_map(capped;source=1,target=4) == [4;;]
        @test TOA.structure_map(capped;source=1,target=2) == [2;;]
        @test TOA.structure_map(capped;source=2,target=4) == [2;;]
        @test_throws ArgumentError TOA.structure_map(capped,(0,6),(0,7))
        @test !describe(capped).materialized
        @test TOA.check_poset(capped.P).valid
        @test rank_map(capped,(0,7),(2,5)) == 1
        @test_throws TOA.UnsupportedFenc TOA.leq_matrix(capped.P)
        @test_throws TOA.UnsupportedFenc FF.cover_edges(capped.P;cached=false)
        @test size(TOA.leq_matrix(encode(d;max_regions=nothing).P)) == (8,8)
        @test describe(saved_grid(restored)).parameters == describe(d).parameters
        @test EC.encoding_representatives(restored) == EC.encoding_representatives(enc)
        view = SER.visual_source_from_json(SER.visual_source_to_json(enc))
        @test EC.locate(view.pi,(2,7)) == 2
        @test MD.map_leq(encoding_module(view),2,6) == MD.map_leq(encoding_module(enc),2,6)
        @test TamerOp.restricted_hilbert(restored) == TamerOp.restricted_hilbert(enc)
        mktempdir() do dir
            path = joinpath(dir,"grid.fenc")
            write_fenc(path,enc)
            ref = SER.visual_session_reference(;object=enc,object_path=path,base_dir=dir)
            opened = SER.visual_session_source(ref,dir)
            @test EC.locate(opened.pi,(2,7)) == 2
            @test MD.map_leq(encoding_module(opened),2,6) == fill(3//1,1,1)
        end
    end

    @testset "Grid invariants after reopening" begin
        P = FF.ProductOfChainsPoset((2,3))
        pi = EC.GridEncodingMap(P,([0,2],[0,3,5]))
        H = FF.one_by_one_fringe(P,FF.principal_upset(P,2),FF.principal_downset(P,6),one(QQ))
        enc = RES.EncodingResult(P,IR.pmodule_from_fringe(H),pi)
        restored = encode(saved_grid(enc))
        @test TamerOp.restricted_hilbert(restored) == TamerOp.restricted_hilbert(enc)
        a,b = TamerOp.rank_signed_measure(enc),TamerOp.rank_signed_measure(restored)
        @test a.axes == b.axes && a.inds == b.inds && a.wts == b.wts
    end

    @testset "A lazy presentation with more cells than the export guard" begin
        input = "scc2020\n2\n0 501\n" * join(("$i $i ;\n" for i in 0:500))
        enc = encode(read_scc(IOBuffer(input)))
        d = saved_grid(enc)
        @test describe(d).vertices == 501^2
        @test d.diagram == :quotient && isempty(d.assignments)
        lazy = encode(d)
        @test length.(EC.encoding_axes(lazy)) == (501,501)
        points = EC.encoding_representatives(lazy)
        @test length(points) == 501^2 && points[end] == (500,500)
        @test EC.locate(lazy.pi,points[123457]) == 123457
        @test rank_map(lazy;source=1,target=501^2) == 1
        @test !describe(lazy).materialized
        @test rank_map(d,(0,0),(500,500)) == 1
        @test !describe(enc).materialized
        @test occursin("axis x1 range 1 1 500",String(copy(d.bytes)))
    end

    @testset "Distinct exact thresholds with the same Float64 value" begin
        AR = TamerOp.ExactReals.AlgebraicReal
        a = sqrt(AR(2))
        b = sqrt(AR(2) + AR(1//big(2)^80))
        @test a < b && Float64(a) == Float64(b)
        coords = (AR[-a,a,b],AR[-b])
        P = FF.GridPoset(coords)
        pi = EC.GridEncodingMap(P, coords; orientation=(1,-1))
        H = FF.one_by_one_fringe(P,FF.principal_upset(P,1),FF.principal_downset(P,3),1;field=CM.QQField())
        d = compare_grid(RES.EncodingResult(P,IR.pmodule_from_fringe(H),pi))
        @test d.diagram === :constant
        @test TOA.locate(d,(-a,b)) == 1
        @test TOA.locate(d,(a,b)) == TOA.locate(d,((a+b)/2,b)) == 2
        @test TOA.locate(d,(b,b)) == 3
        @test_throws ArgumentError TOA.locate(d,(-b,b))
    end
end

@testset "Fenc classifier interfaces" begin
    d = read_fenc(IOBuffer("""
        fenc product
        field Q
        parameter x real (0,3]
        parameter y integer [1,5) descending
        target cells
        classifier cuts
        axis x >= 1 > 1 > 2
        axis y < 3
        diagram constant 1
        """))
    enc = encode(d)
    @test EC.encoding_axes(enc) == ([1,1,2],[-2])
    reps = EC.encoding_representatives(enc)
    @test all(EC.locate(enc.pi,p) == i for (i,p) in enumerate(reps))
    @test reps[3] == (1,4) && reps[4] == (1,2)
    @test EC.locate_many(enc.pi,hcat(collect.(reps)...)) == collect(1:8)
    @test !describe(enc).materialized

    # One threshold distinguishes regions. The other cuts refine the cell
    # decomposition without changing the classifier.
    face = FZ.Face(2,[false,true])
    native = encode(FZ.Flange{QQ}(2,[FZ.IndFlat(face,[0,0])],
                    [FZ.IndInj(face,[0,0])],ones(QQ,1,1)))
    pi = encoding_map(native).pi
    coords = (collect(-5000:4999),collect(1:10000))
    lattice = TamerOp.ZnEncoding.ZnEncodingMap(2,coords,pi.sig_y,pi.sig_z,pi.reps,
                                               pi.flats,pi.injectives,pi.sig_to_region)
    io = IOBuffer()
    write_fenc(io,RES.EncodingResult(native.P,native.M,lattice))
    @test position(io) < 2000
    doc = read_fenc(seekstart(io))
    loaded = encode(doc)
    @test length(only(doc.assignments).ends) == 3
    reps = EC.encoding_representatives(loaded)
    @test length(reps) == 3
    @test all(EC.locate(loaded.pi,x) == i for (i,x) in enumerate(reps))
    for x in (-5001,-1,0,1,5000), y in (0,10001)
        @test EC.locate(loaded.pi,(x,y)) == EC.locate(pi,(x,y))
        @test rank_map(loaded,(x,y),(x,y)) == Int(x==0)
    end
end

@testset "Fenc compact assignment validation" begin
    function table(nx,ny,labels)
        read_fenc(IOBuffer("""
            fenc
            field Q
            parameters x y
            target
            vertices 2
            relations chain
            classifier cuts
            axis x range 1 1 $(nx-1)
            axis y range 1 1 $(ny-1)
            labels $labels
            diagram constant 1
            """))
    end
    huge = encode(table(500000,400000,"1*100000000000 2*100000000000"))
    @test EC.locate(huge.pi,(249999,400000)) == 1
    @test EC.locate(huge.pi,(250000,0)) == 2
    @test EC.encoding_representatives(huge) == [(0,0),(250000,0)]
    @test !describe(huge).materialized
    # A row break need not give an order relation. Both coordinate steps do.
    @test TOA.locate(table(2,2,"1 2 1 2"), (1,0)) == 1
    @test_throws ArgumentError table(2,2,"2*2 1 2")
    @test_throws ArgumentError table(2,2,"2 1 2*2")
end
