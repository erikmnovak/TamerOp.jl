# Release requirements for finite encodings. These examples have known maps,
# so ranks alone cannot make a broken coordinate change pass.
let
    workflow_encoding(text;limit=10_000) = encode(read_fenc(IOBuffer(text));max_regions=limit)
    function roundtrip(t)
        buf = IOBuffer()
        TOA.write_identification(buf,t)
        return TOA.read_identification(seekstart(buf))
    end
    function arrow(k;field="Q")
        workflow_encoding("""
        fenc finite
        field $field
        vertices 2
        relations chain
        target source
        classifier identity
        diagram matrices
        dimensions 1 1
        maps 1
        map 1 2
        matrix constant $k
        """)
    end

    @testset "Transport through a nonidentity arrow" begin
        for field in ("Q","Fp 3","Fp 5")
            a = arrow(2;field)
            b = coarsen(a)
            @test FF.nvertices(b.P)==1
            @test TOA.check_coarsening(a,b).valid
            t = TOA.identification(b)
            @test TOA.check_identification(t).valid
            @test TOA.identification_source(t) === a
            L,R = TOA.identification_matrix(t,1),TOA.identification_matrix(t,2)
            @test L != R
            @test R * TOA.structure_map(a,1,2) == TOA.structure_map(b,1,2) * L
            @test TOA.transport(inv(t),1,TOA.transport(t,1,[1])) == [one(eltype(L))]
            saved = roundtrip(t)
            @test TOA.identification_matrix(saved,1)==L
            @test TOA.check_coarsening(a,TOA.identification_target(saved)).valid
            @test_throws DimensionMismatch TOA.transport(t,1,[1,2])
        end
    end

    @testset "Successive transformations and inverse" begin
        a = arrow(2)
        b = coarsen(a)
        c = coarsen(b)
        m = TOA.identification_matrix
        f = TOA.identification(b)
        g = TOA.identification(b,c)
        h = TOA.compose_identifications(f,g)
        @test TOA.check_identification(h).valid
        @test TOA.check_encoding_equivalence(a,c;mode=:pullback).valid
        @test TOA.check_coarsening(a,c).valid
        @test TOA.check_encoding_equivalence(c,a;mode=:pullback).valid
        @test TOA.identification_matrix(TOA.identification(c,a),2) == m(inv(h),2)
        @test describe(c).has_identification_step
        @test !describe(a).has_identification_step
        @test length(describe(TOA.identification(a,c)).steps)==2
        @test_throws ArgumentError TOA.compose_identifications(g,f)
        for x in 1:2
            @test m(h,x) == m(g,x)*m(f,x) == m(TOA.identification(c),x)
            @test TOA.transport(inv(h),x,TOA.transport(h,x,[7])) == [7]
            @test m(roundtrip(inv(h)),x) == m(inv(h),x)
        end
        # File order and native grid order differ for this product.
        P = FF.ProductOfChainsPoset((2,3))
        pi = TamerOp.EncodingCore.GridEncodingMap(P,([0,2],[-7,-5,-3]);
            orientation=(1,-1),integer_axes=(false,true))
        maps = Dict((a,b) => fill(big(b)//big(a),1,1) for (a,b) in FF.cover_edges(P))
        native = TamerOp.EncodingResult(P,MD.PModule(P,ones(Int,6),maps),pi)
        grid = roundtrip(coarsen(native))
        @test TOA.check_identification(grid).valid
        @test TOA.transport(inv(grid),(2,3),TOA.transport(grid,(0,7),[1])) == [6]

        # A contraction reverses a map that multiplies by two.
        S = read_scc(IOBuffer("scc2020\n2\n1 2\n1 0 ; 1:-2 2\n1 0 ;\n0 0 ;\n");
                     field=TamerOp.CoreModules.QQField())
        cuts = encode(S;classifier=:cuts)
        joined = TOA.reclassify(cuts;classifier=:joins)
        collapsed = TOA.reclassify(joined;classifier=:collapse,
            contractions=[(:x,2:3,2:2),(:y,1:1,1:2)])
        t = roundtrip(collapsed)
        @test m(t,(1,0)) == [1//2;;]
        @test TOA.transport(t,(1,0),[6]) == [3]
        @test TOA.transport(inv(t),(1,0),[3]) == [6]
        back = TOA.reclassify(TOA.identification_target(t);classifier=:cuts)
        @test TOA.check_identification(TOA.identification(back)).valid
        @test m(TOA.identification(back),(1,0)) == [1;;]
        @test_throws ArgumentError TOA.reclassify(cuts;classifier=:collapse)
    end

    @testset "Corruption is detected" begin
        a,b = arrow(2),arrow(3)
        u = [[2;;],[3;;]]
        t = TOA.identification(a,b;witness=(bases=u,))
        u[1][1] = 0
        @test TOA.transport(t,1,[4]) == [8]
        @test_throws ArgumentError TOA.identification(a,b;witness=(bases=u,))
        @test_throws ArgumentError TOA.identification(a,b;witness=(bases=[[3;;],[2;;]],))
        buf = IOBuffer()
        TOA.write_identification(buf,t)
        text = String(take!(buf))
        for bad in (replace(text,"\"values\":[\"2\"]"=>"\"values\":[\"0\"]"),
                    replace(text,"matrix constant 3"=>"matrix constant 4"),
                    replace(text,"\"version\":1"=>"\"version\":2"))
            @test text != bad
            @test_throws ArgumentError TOA.read_identification(IOBuffer(bad))
        end
    end

    @testset "The supplied joint must factor both classifiers" begin
        Q = FF.FinitePoset(Bool[1 1 1;0 1 1;0 0 1])
        e = workflow_encoding("fenc finite\nfield Q\nvertices 3\nrelations chain\ntarget\nvertices 2\nrelations chain\n" *
            "classifier table\nlabels 1 1 2\ndiagram matrices\ndimensions 1 2\nmaps 1\nmap 1 2\nmatrix dense\n2\n3\n")
        enc(l) = TamerOp.EncodingResult(e.P,e.M,TamerOp.Encoding.EncodingMap(Q,e.P,l))
        a,b = enc([1,2,2]),enc([1,1,2])
        wrong = TOA.joint_encoding(a,a)
        @test TOA.check_joint_encoding(wrong).valid
        @test !TOA.check_joint_encoding(wrong,a,b).valid
        @test TOA.check_joint_encoding(TOA.joint_encoding(a,b),a,b).valid
        @test_throws ArgumentError common_refinement(a,b,wrong)
        @test_throws ArgumentError common_refinement(a,b,TOA.joint_encoding(b,a))
        good = common_refinement(a,b,TOA.joint_encoding(a,b))
        pair = TOA.translated_encodings(good)
        @test encoding_map(good) === encoding_map(pair.right)
        @test TOA.dim_at(pair.right,2) == 1
        @test TOA.dim_at(pair.left,2) == 2
        for (old,new) in ((a,pair.left),(b,pair.right))
            saved = TOA.identification_target(roundtrip(new))
            for i in 1:3, j in i:3
                @test TOA.structure_map(saved,i,j)==TOA.structure_map(old,i,j)
            end
        end
    end

    @testset "Different coordinates on disconnected components" begin
        prefix = "fenc finite\nfield Q\nvertices 4\nrelations 2\n1 2\n3 4\n"
        fork(row) = workflow_encoding(prefix *
            "target\nvertices 3\nrelations 2\n1 2\n1 3\nclassifier table\nlabels 1 2 1 3\n" *
            "diagram matrices\ndimensions 2 1 1\nmaps 2\nmap 1 2\nmatrix dense\n1 0\nmap 1 3\nmatrix dense\n$row\n")
        a,b = fork("1 0"),fork("0 1")
        for e in (a,b)
            coarse = coarsen(e)
            @test TOA.check_coarsening(e,coarse).valid
            t = roundtrip(coarse)
            @test TOA.transport(inv(t),1,TOA.transport(t,1,[2,5])) == [2,5]
        end
        R = workflow_encoding(prefix * "target source\nclassifier identity\ndiagram constant 0\n")
        W = ([1 0;0 1],[1;;],[0 1;1 0],[1;;])
        @test !TOA.check_encoding_equivalence(a,b;mode=:pullback,witness=(bases=W,)).valid
        for witness in ((grades=W,),(refinement=R,bases=W))
            @test TOA.check_encoding_equivalence(a,b;mode=:pullback,witness).valid
            t = roundtrip(TOA.identification(a,b;witness))
            @test TOA.check_identification(t).valid
            @test TOA.transport(t,1,[2,3]) == [2,3]
            @test TOA.transport(t,3,[2,3]) == [3,2]
        end
        flat = workflow_encoding(prefix * "target\nvertices 1\nrelations 0\nclassifier table\nlabels 1*4\ndiagram constant 0\n")
        @test !TOA.check_encoding_equivalence(a,b;mode=:pullback,witness=(refinement=flat,bases=W)).valid
        @test !TOA.check_encoding_equivalence(a,b;mode=:pullback,witness=(grades=(W[1],W[2],W[1],W[4]),)).valid
        # An implicit auxiliary classifier can distinguish regions without
        # a matrix for each of the 200 billion source grades.
        function compact(k)
            workflow_encoding("""
                fenc finite
                field Q
                vertices 200000000000
                relations chain
                target
                vertices 2
                relations chain
                classifier table
                labels 1*100000000000 2*100000000000
                diagram matrices
                dimensions 1 1
                maps 1
                map 1 2
                matrix constant $k
                """)
        end
        left,right = compact(2),compact(3)
        witness = (refinement=left,bases=([2;;],[3;;]))
        u = TOA.identification(left,right;witness,max_cells=4)
        @test TOA.transport(roundtrip(u),100_000_000_001,[4])==[12]
        @test !describe(left).materialized && !describe(right).materialized
        @test_throws TOA.UnsupportedFenc TOA.identification(left,right;witness=(grades=W,))
    end

    huge_text = """
        fenc
        field Q
        parameters x y
        target cells
        classifier cuts
        axis x range 1 1 999999
        axis y range 1 1 199999
        diagram quotient
        generators 2
        1 1
        2 1
        relations 1
        2 2 2
        1 1
        2 -1
        """
    large = workflow_encoding(huge_text;limit=3)
    small = workflow_encoding(replace(huge_text,"range 1 1 999999"=>">= 1","range 1 1 199999"=>">= 1"))
    joined = coarsen(large)

    @testset "Nonconstant quotient on 200 billion cells" begin
        req = TOA.encoding_requirements(large)
        @test req.target_vertices == 200_000_000_000
        @test !req.within_limit && req.coarsening_within_limit && req.coarsening === :joins
        @test FF.nvertices(joined.P)==3
        @test TOA.check_coarsening(large,joined).valid
        t = roundtrip(joined)
        for e in (large,joined,TOA.identification_source(t),TOA.identification_target(t))
            @test [TOA.dim_at(e,p) for p in ((0,0),(1,0),(1,1))] == [1,2,1]
            @test TOA.structure_map(e,(1,0),(1,1)) == [1 1]
            @test TOA.structure_map(e,(1,0),(999999,199999)) == [1 1]
            @test !describe(e).materialized
        end
        @test TOA.transport(t,(1,0),[2,3]) == [2,3]
        view = common_refinement(large,joined;realized=true,lazy=true,max_regions=1)
        u,v = map(x -> TOA.locate(encoding_map(view),x),((1,0),(1,1)))
        @test u != v
        @test TOA.locate(projection_maps(view).right,u)==TOA.locate(encoding_map(joined),(1,0))
        for diagram in translated_modules(view)
            @test TOA.dim_at(diagram,u)==2
            @test TOA.structure_map(diagram;source=u,target=v)==[1 1]
        end
        @test !describe(large).materialized && !describe(joined).materialized
        @test TOA.locate(encoding_map(view),[1,1]) == v
        @test_throws ArgumentError TOA.structure_map(translated_modules(view).right;source=v,target=u)
        @test_throws ArgumentError common_refinement(large,joined;lazy=true)
    end

    @testset "Different partitions of the same presentation" begin
        @test TOA.encoding_requirements(large,small).pullback === :quotient
        @test TOA.check_encoding_equivalence(large,small;mode=:pullback,max_cells=1,max_regions=1).valid
        @test TOA.check_encoding_equivalence(joined,small;mode=:pullback,max_cells=1).valid
        @test FF.nvertices(common_poset(TOA.joint_encoding(joined,small;max_cells=8)))==4
        other = workflow_encoding(replace(huge_text,"2 -1"=>"2 -2"))
        @test !TOA.check_encoding_equivalence(joined,coarsen(other);mode=:pullback).valid
        @test !TOA.check_encoding_equivalence(large,other;mode=:pullback,max_cells=8).valid
        shifted = workflow_encoding(replace(huge_text,"range 1 1 999999"=>"range 2 1 999999"))
        @test !TOA.check_encoding_equivalence(large,shifted;mode=:pullback,max_cells=10).valid
        @test TOA.encoding_requirements(large,shifted).pullback === :partition
        reversed = workflow_encoding(replace(huge_text,
            "fenc\n"=>"fenc product\n",
            "parameters x y"=>"parameter x integer descending\nparameter y real",
            "range 1 1 999999"=>"< 0", "range 1 1 199999"=>"> 1"))
        restored = roundtrip(coarsen(reversed))
        e = TOA.identification_target(restored)
        @test TOA.dim_at(e,(0,1)) == 1
        @test TOA.dim_at(e,(-1,1)) == 2
        @test TOA.structure_map(e,(-1,1),(-1,2)) == [1 1]
        @test TOA.check_encoding_equivalence(reversed,e;mode=:pullback).valid
        @test !describe(large).materialized
    end

    @testset "A resource limit is inconclusive" begin
        @test_throws TOA.UnsupportedFenc TOA.joint_encoding(large,joined;max_regions=8)
        @test_throws TOA.UnsupportedFenc TOA.check_encoding_equivalence(arrow(2),arrow(3);mode=:pullback,max_regions=1)
        @test_throws TOA.UnsupportedFenc TOA.check_identification(TOA.identification(coarsen(arrow(2)));max_regions=1)
        @test !describe(large).materialized
    end

    @testset "Reopen in an independent Julia process" begin
        mktempdir() do dir
            files = [joinpath(dir,"arrow.json"),joinpath(dir,"quotient.json")]
            TOA.write_identification(files[1],coarsen(coarsen(arrow(2))))
            TOA.write_identification(files[2],joined)
            @test filesize(files[2]) < 4096
            project = dirname(Base.active_project())
            script = joinpath(@__DIR__,"fenc_reopen.jl")
            run(`$(Base.julia_cmd()) --startup-file=no --project=$project $script $files`)
        end
    end
end
