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
        for (i,x) in enumerate(reps), (j,y) in enumerate(reps)
            FF.leq(enc.P,i,j) || continue
            @test TOA.structure_map(d,x,y) == TOA.structure_map(M;source=i,target=j)
            @test rank_map(d,x,y) == rank_map(enc,x,y)
        end
        return d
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
        mktemp() do path, io
            close(io)
            TamerOp.Serialization.save_encoding_json(path,enc)
            restored = TamerOp.Serialization.load_encoding_json(path)
            @test EC.locate(restored.pi,(0,13//2)) == 0
            @test describe(saved_grid(restored)).parameters == describe(d).parameters
        end
    end

    @testset "A lazy presentation with more cells than the export guard" begin
        input = "scc2020\n2\n0 501\n" * join(("$i $i ;\n" for i in 0:500))
        enc = encode(read_scc(IOBuffer(input)))
        d = saved_grid(enc)
        @test describe(d).vertices == 501^2
        @test d.diagram == :quotient && isempty(d.assignments)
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
