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

    examples = JSON3.read(read(joinpath(@__DIR__,"..","fixtures","interop","fenc","examples.json"),String),
                          Dict{String,String})
    function independently_reopen(e)
        io = IOBuffer()
        write_fenc(io,e)
        return encode(read_fenc(seekstart(io)))
    end
    doc = read_fenc(IOBuffer(examples["plane/transport.fenc"]))
    contracted = encode(doc)
    cells = independently_reopen(TOA.reclassify(contracted;classifier=:cuts))
    x = (1,0)
    @testset "Presentation generators and encoded coordinates" begin
        # The active relation is e₂ = 2e₁. In the last cell the basis is
        # e₁ and in its representative it is e₂. The lift uses free rows.
        @test TOA.active_generators(doc,(0,0)) == [2]
        @test isempty(TOA.active_relations(doc,(0,0)))
        @test TOA.coordinates(cells,x,[3,4]) == [11]
        @test TOA.basis(cells,x) == [1;0;;]
        restored = roundtrip(contracted)
        for e in (doc,contracted,restored,TOA.identification_target(restored),independently_reopen(contracted))
            @test TOA.active_generators(e,x)==[1,2]
            @test TOA.active_relations(e,x)==[1]
            @test TOA.basis(e,x) == [2;0;;]
            @test TOA.coordinates(e,x,[-2,1]) == [0]
            w = TOA.coordinates(e,x,[3,4])
            @test w == [11//2]
            v = TOA.representative(e,x,w)
            @test v == TOA.basis(e,x)*w == [11,0]
            @test [3,4]-v == 4*[-2,1]
            @test TOA.coordinates(e,x,v) == w
            @test TOA.coordinates(e,(0,0),[0,4]) == [4]
            @test TOA.coordinates(e,x,[0,4]) == [4]
        end
        @test_throws ArgumentError TOA.coordinates(contracted,(0,0),[1,0])
        @test_throws DimensionMismatch TOA.coordinates(doc,x,[1])
        @test_throws DimensionMismatch TOA.representative(doc,x,[1,2])
        @test_throws TOA.UnsupportedFenc TOA.basis(arrow(2),1)
        S = read_scc(IOBuffer("scc2020\n2\n1 2\n1 0 ; 1:-2 2\n1 0 ;\n0 0 ;\n");
                     field=TamerOp.CoreModules.QQField())
        window = encode(S)
        saved = independently_reopen(window)
        @test !describe(window).materialized
        @test TOA.structure_map(encoding_module(window);source=1,target=2) == [2;;]
        @test describe(window).materialized
        for e in (window,saved,independently_reopen(window),TOA.identification_target(roundtrip(coarsen(window))))
            @test TOA.coordinates(e,x,[3,4]) == [11]
            @test TOA.basis(e,x) == [1;0;;]
            @test TOA.structure_map(e,(0,0),x) == [2;;]
            @test_throws ArgumentError TOA.coordinates(e,(-1,0),[0,0])
        end
        q = encode(S;classifier=:cuts)
        @test isempty(TOA.active_generators(q,(-1,-1)))
        @test isempty(TOA.coordinates(q,(-1,-1),[0,0]))
        @test size(TOA.basis(q,(-1,-1))) == (2,0)
        @test TOA.representative(q,(-1,-1),Int[]) == [0,0]
        for a in (q,coarsen(q),coarsen(coarsen(q)))
            b = TOA.identification_target(roundtrip(a))
            for e in (a,b)
                w = TOA.coordinates(e,x,[3,4])
                @test w == TOA.transport(TOA.identification(e),x,[11])
                @test TOA.coordinates(e,x,TOA.representative(e,x,w)) == w
                @test TOA.structure_map(e,(0,0),x)*TOA.coordinates(e,(0,0),[0,1]) ==
                      TOA.coordinates(e,x,[0,1])
            end
        end
        for field in ("Q","Fp 5")
            t = workflow_encoding("""
                fenc
                field $field
                parameters x y
                target cells
                classifier cuts
                axis x
                axis y
                diagram quotient
                generators 3
                1 1
                1 1
                1 1
                relations 4
                1 1 2
                3 1
                2 -3
                1 1 2
                2 1
                1 -2
                1 1 2
                3 1
                1 -6
                1 1 0
                """)
            @test TOA.active_relations(t,x)==[1,2,3,4]
            @test TOA.coordinates(t,x,[0,0,1]) == [6]
            @test TOA.coordinates(t,x,[-6,0,1]) == [0]
            @test TOA.representative(t,x,[2]) == [2,0,0]
        end
    end

    @testset "Automatic identification of independent files" begin
        for (l,r) in ((cells,contracted),(contracted,cells))
            result = TOA.check_encoding_equivalence(l,r;mode=:pullback)
            @test result.valid && result.status === :verified && result.method === :quotient
            @test TOA.encoding_requirements(l,r).pullback === :quotient
            @test TOA.check_identification(TOA.identification(l,r)).valid
            bad = TOA.check_encoding_equivalence(l,r;mode=:pullback,witness=(bases=fill([1;;],3),))
            @test !bad.valid && bad.status === :rejected && bad.method === :supplied
        end
        @test TOA.check_encoding_equivalence(doc,TOA.identification_source(TOA.identification(contracted));
            mode=:pullback).valid
        @test TOA.check_coarsening(cells,contracted).valid
        @test !TOA.check_coarsening(contracted,cells).valid
        @test TOA.identification_matrix(TOA.identification(cells,contracted;mode=:coarsening),x) == [1//2;;]
        @test !TOA.check_encoding_equivalence(cells,contracted).valid
        @test !TOA.check_encoding_equivalence(cells,contracted;mode=:stored).valid
        @test TOA.check_encoding_equivalence(arrow(2),arrow(3);mode=:pullback).status === :rejected
        @test TOA.check_encoding_equivalence(arrow(0),arrow(3);mode=:pullback).status === :obstruction
        other = workflow_encoding("fenc finite\nfield Q\nvertices 2\nrelations chain\ntarget source\nclassifier identity\ndiagram constant 2\n")
        @test TOA.check_encoding_equivalence(arrow(2),other;mode=:pullback).status === :obstruction
        limit = TOA.check_encoding_equivalence(arrow(2),arrow(3);mode=:pullback,max_regions=1,on_limit=:report)
        @test !limit.valid && limit.status === :inconclusive && !isempty(limit.issues)
        @test_throws TOA.UnsupportedFenc TOA.check_encoding_equivalence(arrow(2),arrow(3);
            mode=:pullback,max_regions=1,on_limit=:report,throw=true)
        @test_throws ArgumentError TOA.check_encoding_equivalence(cells,cells;on_limit=:skip)
    end

    huge_image = workflow_encoding(examples["large/merge.fenc"];limit=3)
    huge_cells = independently_reopen(TOA.reclassify(huge_image;classifier=:cuts))
    @testset "Both targets remain implicit after contraction" begin
        @test TOA.encoding_requirements(huge_cells).target_vertices == 250_000_000_000
        @test TOA.encoding_requirements(huge_image).target_vertices == 200_000_000_000
        @test TOA.check_encoding_equivalence(huge_cells,huge_image;mode=:pullback,
            max_regions=1,max_cells=1).valid
        @test TOA.check_coarsening(huge_cells,huge_image;max_regions=1,max_cells=1).valid
        for e in (huge_cells,huge_image)
            @test TOA.structure_map(e,(100000,0),(100000,250000)) == [1 1]
            @test TOA.coordinates(e,(100000,250000),[1,1]) == [0]
            @test !describe(e).materialized
        end
        @test TOA.check_coarsening(huge_image,huge_cells;max_regions=1,
            on_limit=:report).status === :inconclusive
    end

    @testset "Constant finite diagrams without expansion" begin
        N = 200_000_000_000
        s = "fenc finite\nfield Q\nvertices $N\nrelations chain\n"
        for records in ("target source\nclassifier identity",
                        "target\nvertices $N\nrelations chain\nclassifier table\nlabels 1..$N",
                        "target\nvertices 3\nrelations chain\nclassifier table\nthrough 2\nlabels 1*100000000000 2*100000000000\nlabels 1 3")
            a = workflow_encoding(s * records * "\ndiagram constant 2\n";limit=1)
            req = TOA.encoding_requirements(a)
            @test req.coarsening === :constant && req.coarsening_expansion == 0 && req.coarsening_within_limit
            b = coarsen(a)
            @test FF.nvertices(encoding_poset(b)) == 1
            @test TOA.check_coarsening(a,independently_reopen(a);max_regions=1,max_cells=1).valid
            @test TOA.check_coarsening(a,b;max_regions=1,max_cells=1).valid
            @test TOA.check_coarsening(a,independently_reopen(b);max_regions=1,max_cells=1).valid
            t = roundtrip(b)
            @test TOA.transport(t,N,[2,3]) == [2,3]
            @test rank_map(TOA.identification_target(t),1,N) == 2
            @test !describe(a).materialized && !describe(b).materialized
        end
        named = workflow_encoding("fenc finite\nfield Q\nvertices a b c\nrelations 1\na b\ntarget source\nclassifier identity\ndiagram constant 0\n")
        z = coarsen(named)
        @test rank_map(z,"a","b")==0
        @test_throws ArgumentError rank_map(z,"a","c")
        @test TOA.check_coarsening(named,z).valid
        poly = workflow_encoding("fenc product\nfield Q\nparameter s real (0,4] descending\ntarget\nvertices 2\nrelations chain\nclassifier regions\ncases 2\ncase 1 = s >= 2\ncase 2 = s < 2\ndiagram constant 1\n")
        b = independently_reopen(coarsen(poly))
        @test FF.nvertices(b.P) == 1 && rank_map(b,(4,),(1,))==1
        @test_throws ArgumentError TOA.dim_at(b,(0,))
        @test_throws ArgumentError rank_map(b,(1,),(4,))
    end

    @testset "Realized labels and disconnected intersections" begin
        a = workflow_encoding("fenc finite\nfield Q\nvertices 4\nrelations 0\ntarget\nvertices 3\nrelations 0\nclassifier table\nlabels 1 2 1 2\ndiagram constant 1\n")
        b = workflow_encoding("fenc finite\nfield Q\nvertices 4\nrelations 0\ntarget\nvertices 2\nrelations 0\nclassifier table\nlabels 1 1 2 2\ndiagram constant 1\n")
        f,g = TOA.encoding_fiber(a,1),TOA.encoding_fiber(b,2)
        @test describe(f).ranges == [1:1,3:3]
        @test collect(filter(i -> i in f,1:4)) == [1,3]
        @test isempty(TOA.encoding_fiber(a,3))
        @test !TOA.is_realized(a,3)
        @test TOA.encoding_representative(intersect(f,g)) == 3
        @test isempty(intersect(f,TOA.encoding_fiber(a,2)))
        @test_throws ArgumentError TOA.encoding_fiber(a,0)
        view = common_refinement(a,a;realized=true,lazy=true)
        @test TOA.is_realized(view,(1,1))
        @test !TOA.is_realized(view,(1,2))
        @test TOA.encoding_representative(view,(1,2)) === nothing
        @test TOA.dim_at(translated_modules(view).left,(1,1)) == 1
        @test_throws ArgumentError TOA.dim_at(translated_modules(view).left,(1,2))
        @test_throws ArgumentError TOA.structure_map(translated_modules(view).left;source=(1,2),target=(1,2))
        named = read_fenc(IOBuffer(examples["finite/extra.fenc"]))
        @test "v" in TOA.encoding_fiber(named,"b")
        @test !TOA.is_realized(named,"unused")
        big = common_refinement(large,joined;realized=true,lazy=true,max_cells=3)
        pair = TOA.locate(encoding_map(big),(1,0))
        @test TOA.is_realized(big,pair)
        @test !TOA.is_realized(big,(pair[1],1))
        @test !describe(large).materialized
        P = workflow_encoding(examples["product/regions.fenc"])
        rim = TOA.encoding_fiber(P,1)
        r = sqrt(TamerOp.ExactReals.AlgebraicReal(2))
        @test TOA.encoding_representative(rim) == (r,)
        @test (r,) in rim && !((1,) in rim)
        @test describe(rim).formulas == ["t^2 == 2"]
        @test isempty(intersect(rim,TOA.encoding_fiber(P,2)))
        @test (TOA.encoding_representative(P,2) in TOA.encoding_fiber(P,2))
        @test TOA.encoding_representative(TOA.encoding_fiber(coarsen(P),1)) !== nothing
        @test_throws TOA.UnsupportedFenc TOA.is_realized(common_refinement(P,P;realized=true,lazy=true),
                                                      (1,2);max_cells=1)
        R = workflow_encoding(examples["product/roots.fenc"])
        @test TOA.encoding_representative(R,2)==(r,)
        cut(k) = workflow_encoding("fenc\nfield Q\nparameters t\ntarget cells\nclassifier cuts\naxis t $k\ndiagram constant 1\n")
        X,Y = cut(">= 1"),cut("> 1")
        @test TOA.encoding_representative(intersect(TOA.encoding_fiber(X,2),TOA.encoding_fiber(Y,1))) == (1,)
        @test isempty(intersect(TOA.encoding_fiber(X,1),TOA.encoding_fiber(Y,2)))

        # Neither individual representative lies in the intersection.
        # Only the boundaries of the requested cells need to be merged.
        grid(a,b) = workflow_encoding("""
            fenc
            field Q
            parameters x y
            target cells
            classifier cuts
            axis x range $a 10 499999
            axis y range $b 10 499999
            diagram constant 1
            """;limit=1)
        G,H = grid(1,6),grid(4,2)
        huge = common_refinement(G,H;realized=true,lazy=true,max_regions=1,max_cells=1)
        i,j = TOA.locate(encoding_map(huge),(4,6))
        @test TOA.encoding_representative(huge,(i,j)) == (4,6)
        @test !TOA.is_realized(huge,(i,TOA.locate(encoding_map(H),(14,6))))
        @test !describe(G).materialized && !describe(H).materialized
        fine = workflow_encoding("""
            fenc product
            field Q
            parameter t real [0,root[2](-2,0,1)] descending
            target cells
            classifier cuts
            axis t range 13/10 1/1000000 100000
            diagram constant 1
            """;limit=1)
        mixed = common_refinement(P,fine;realized=true,lazy=true,max_cells=2)
        @test TOA.encoding_representative(mixed,(1,1)) == (r,)
        @test !TOA.is_realized(mixed,(1,2))
    end

    chain(n) = "fenc finite\nfield Q\nvertices $n\nrelations chain\ntarget source\nclassifier identity\n"
    constant = workflow_encoding(chain(20000)*"diagram constant 20000\n";limit=1)
    fixed = workflow_encoding(chain(20000)*"""
        diagram fringe
        region everywhere = true
        columns everywhere*20000
        rows everywhere*20000
        matrix identity
        """;limit=1)
    identities = workflow_encoding(chain(3)*"""
        diagram matrices
        dimensions 20000*3
        maps 2
        map 1 2
        matrix identity
        map 2 3
        matrix identity
        """;limit=1)
    lastgrade = 200_000_000_000
    body = """
        diagram fringe
        region a = up(2)
        region b = up(100000000000)
        region c = down(150000000000)
        region everywhere = true
        columns a b
        rows c everywhere
        matrix dense
        1 0
        2 1
        """
    intervals = workflow_encoding(chain(lastgrade)*body;limit=1)
    reduced = coarsen(intervals)
    tight = (;max_regions=1,max_cells=1)

    @testset "Equivalent diagrams and changes on a chain" begin
        for (a,b,n) in ((fixed,constant,20000),
                        (identities,workflow_encoding(chain(3)*"diagram constant 20000\n"),3))
            @test rank_map(a,1,n) == rank_map(b,1,n) == 20000
            @test !TOA.check_encoding_equivalence(a,b;mode=:stored).valid
            for mode in (:encoding,:pullback)
                @test TOA.check_encoding_equivalence(a,b;mode,tight...).valid
            end
            for original in (a,b)
                e = coarsen(original)
                @test FF.nvertices(e.P) == 1
                @test TOA.check_coarsening(original,e;tight...).valid
                for q in (independently_reopen(e),TOA.identification_target(roundtrip(e)))
                    @test TOA.check_coarsening(a,q;tight...).valid
                    @test TOA.check_encoding_equivalence(b,q;mode=:pullback,tight...).valid
                    @test rank_map(q,1,n) == 20000
                    @test !describe(q).materialized
                end
                @test !describe(original).materialized && !describe(e).materialized
            end
        end
        # On an arbitrary order these supports are full because their
        # generators include all minimal and all maximal vertices.
        fork = workflow_encoding("""
            fenc finite
            field Fp 5
            vertices a b c
            relations 2
            a c
            b c
            target source
            classifier identity
            diagram fringe
            region u = up(a,b)
            region v = down(c)
            columns u u
            rows v v
            matrix dense
            1 2
            2 4
            """;limit=1)
        @test TOA.encoding_requirements(fork).coarsening === :constant
        @test rank_map(coarsen(fork),"a","c") == 1
        @test TOA.check_coarsening(fork,independently_reopen(coarsen(fork));tight...).valid
        # In the first family member the two generators coincide. It
        # misses the other minimal vertex, so this diagram is not constant.
        partial = workflow_encoding("""
            fenc finite
            field Q
            vertices 3
            relations 2
            1 3
            2 3
            target source
            classifier identity
            diagram fringe
            region active[i in vertices] = up(1,i)
            region alive = true
            columns active[1]
            rows alive
            matrix identity
            """;limit=1)
        @test TOA.encoding_requirements(partial).coarsening === :module
        @test TOA.dim_at(partial,1) == 1 && TOA.dim_at(partial,2) == 0
        full(u,v) = workflow_encoding(chain(lastgrade)*"""
            diagram fringe
            region born = $u
            region alive = $v
            columns born
            rows alive
            matrix identity
            """;limit=1)
        @test TOA.check_encoding_equivalence(full("up(1)","down($lastgrade)"),
            full("true","true");mode=:pullback,tight...).valid
        @test TOA.encoding_requirements(arrow(0)).coarsening === :module
        @test TOA.encoding_requirements(arrow(2)).coarsening === :module
        @test TOA.encoding_requirements(arrow(1)).coarsening === :constant
        @test TOA.check_encoding_equivalence(arrow(0),arrow(1);mode=:pullback).status === :obstruction

        @test FF.nvertices(reduced.P) == 4
        # At the final change the first column is the new basis [2].
        # The second column therefore contributes one half.
        explicit = workflow_encoding("""
            fenc finite
            field Q
            vertices $lastgrade
            relations chain
            target
            vertices 4
            relations chain
            classifier table
            labels 1 2*99999999998 3*50000000001 4*50000000000
            diagram matrices
            dimensions 0 1 2 1
            maps 2
            map 2 3
            matrix dense
            1
            0
            map 3 4
            matrix dense
            1 1/2
            """;limit=1)
        t = roundtrip(reduced)
        for e in (reduced,explicit,independently_reopen(reduced),TOA.identification_target(t))
            @test TOA.check_coarsening(intervals,e;tight...).valid
            @test TOA.check_encoding_equivalence(e,intervals;mode=:pullback,tight...).valid
            @test TOA.check_encoding_equivalence(intervals,e;mode=:pullback,tight...).valid
            @test [TOA.dim_at(e,i) for i in (1,2,99999999999,100000000000,150000000000,
                                             150000000001,lastgrade)] == [0,1,1,2,2,1,1]
            @test TOA.structure_map(e,100000000000,lastgrade) == [1 1//2]
            @test TOA.structure_map(e,2,lastgrade) == TOA.structure_map(intervals,2,lastgrade) == [1;;]
            @test !describe(e).materialized
        end
        @test TOA.transport(t,100000000000,[2,3]) == [2,3]
        @test !describe(intervals).materialized
        changed = workflow_encoding(chain(lastgrade)*replace(body,"2 1\n"=>"3 1\n");limit=1)
        @test !TOA.check_encoding_equivalence(intervals,changed;mode=:pullback,max_regions=8,max_cells=8).valid

        # The two labels have the same dimension but different surviving
        # columns. The map at the boundary is zero.
        swap = workflow_encoding(chain(6)*"""
            diagram fringe
            region left = down(3)
            region right = up(4)
            region allgrades = true
            columns allgrades right
            rows left allgrades
            matrix identity
            """;limit=1)
        @test FF.nvertices(coarsen(swap).P) == 2
        @test rank_map(coarsen(swap),3,4) == 0

        # File positions need not increase in the order of the chain.
        named = workflow_encoding("""
            fenc finite
            field Q
            vertices c d b a
            relations 4
            a b
            b c
            c d
            a d
            target source
            classifier identity
            diagram fringe
            region born = up(c,b)
            region alive = down(b,c)
            columns born
            rows alive
            matrix identity
            """;limit=1)
        compressed = independently_reopen(coarsen(named))
        @test FF.nvertices(compressed.P) == 3
        @test TOA.check_coarsening(named,compressed;max_regions=1).valid
        @test [TOA.locate(encoding_map(compressed),v) for v in ("a","b","c","d")] == [1,2,2,3]
        @test rank_map(compressed,"b","c") == 1
        @test rank_map(compressed,"c","d") == 0

        # The boundaries are on the target. Compose back through both
        # a repeated range and a list of polynomial cases on the source.
        for (classifier,grades) in (("""
            classifier cuts
            axis t range 1 1 7
            through 6
            labels 1*2 2..5 6*2
            labels 1..6
            """,0:7),("""
            classifier regions
            cases 3
            case 1 = t < 0
            case 2 = t >= 0 and t < 1
            case 6 = t >= 1
            """,-1:1))
            src = workflow_encoding("""
                fenc
                field Q
                parameters t
                target
                vertices 6
                relations chain
                $(classifier)
                diagram fringe
                region start = up(2)
                region finish = down(4)
                columns start
                rows finish
                matrix identity
                """;limit=1)
            dest = independently_reopen(coarsen(src))
            @test FF.nvertices(dest.P) == 3
            @test TOA.check_coarsening(src,dest;tight...).valid
            for i in grades, j in i:last(grades)
                @test TOA.structure_map(src,(i,),(j,)) == TOA.structure_map(dest,(i,),(j,))
            end
            @test !describe(src).materialized
        end
    end

    @testset "Inspection predicts the comparison route" begin
        function route(a,b,expected;mode=:pullback,witness=(;),opts...)
            plan = TOA.encoding_requirements(a,b;mode,witness,opts...)
            report = mode === :coarsening ?
                TOA.check_coarsening(a,b;witness,on_limit=:report,opts...) :
                TOA.check_encoding_equivalence(a,b;mode,witness,on_limit=:report,opts...)
            @test plan.route === report.route === expected
            mode === :pullback && @test plan.pullback === expected
            return report
        end
        for e in (fixed,constant,identities,intervals)
            plan = TOA.encoding_requirements(e)
            @test plan.coarsening_expansion == 0 && plan.coarsening_within_limit
            @test plan.coarsened_vertices == FF.nvertices(coarsen(e).P)
            @test plan.coarsening === (e === intervals ? :chain : :constant)
            @test !describe(e).materialized
        end
        @test TOA.encoding_requirements(intervals;method=:uptight).coarsening === :module
        @test_throws ArgumentError TOA.encoding_requirements(fixed;method=:other)
        @test_throws ArgumentError TOA.encoding_requirements(fixed,constant;mode=:other)
        for e in (fixed,intervals)
            t = roundtrip(coarsen(e))
            a,b = TOA.identification_source(t),TOA.identification_target(t)
            @test route(a,b,:retained;tight...).valid
            @test route(b,a,:retained;tight...).valid
            @test route(a,b,:retained;mode=:coarsening,tight...).valid
            independent = independently_reopen(b)
            @test route(a,independent,e === fixed ? :constant : :chain;tight...).valid
            @test route(a,independent,e === fixed ? :constant : :chain;mode=:coarsening,tight...).valid
        end
        @test route(fixed,constant,:constant;tight...).valid
        @test route(huge_cells,huge_image,:quotient;tight...).valid
        @test route(arrow(2),arrow(2),:records;tight...).valid
        @test route(arrow(2),arrow(2),:stored;mode=:stored).valid
        @test route(arrow(2),arrow(3),:partition).status === :rejected
        @test route(arrow(2),arrow(3),:partition;tight...).status === :inconclusive
        @test route(arrow(2),arrow(3),:partition;witness=(bases=([2;;],[3;;]),)).valid
        source = arrow(2)
        dest = coarsen(source)
        t = TOA.identification(dest)
        bases = [TOA.identification_matrix(t,i) for i in 1:2]
        @test route(source,dest,:direct;mode=:coarsening,witness=(;bases),max_cells=1).valid
        # Even a known identification must yield to an explicit bad witness.
        @test !route(cells,contracted,:partition;witness=(bases=fill([1;;],3),)).valid
    end

    @testset "What survives each saving method" begin
        function inspect_save(e,coords,steps)
            prediction = TOA.encoding_requirements(e).serialization
            plain = independently_reopen(e)
            saved = TOA.identification_target(roundtrip(e))
            @test prediction.generator_coordinates === coords
            @test prediction.companion_for_steps === steps
            @test !prediction.fenc.retains_steps && !describe(plain).has_identification_step
            @test prediction.companion.retains_steps === describe(saved).has_identification_step
            @test prediction.companion_for_coordinates === (coords && !prediction.fenc.generator_coordinates)
            for (target,info) in ((plain,prediction.fenc),(saved,prediction.companion))
                if info.generator_coordinates
                    @test TOA.coordinates(target,(1,0),[3,4]) == TOA.coordinates(e,(1,0),[3,4])
                    @test TOA.basis(target,(1,0)) == TOA.basis(e,(1,0))
                else
                    @test_throws TOA.UnsupportedFenc TOA.basis(target,(1,0))
                end
            end
            return prediction
        end
        @test inspect_save(cells,true,false).fenc.quotient
        @test inspect_save(contracted,true,false).fenc.cell_transport
        via_joins = coarsen(cells)
        @test !inspect_save(via_joins,true,true).companion_for_coordinates
        via_matrices = coarsen(via_joins)
        @test inspect_save(via_matrices,true,true).companion_for_coordinates
        @test !inspect_save(arrow(2),false,false).fenc.quotient
        @test inspect_save(coarsen(arrow(2)),false,true).companion_for_steps
        @test !inspect_save(reduced,false,true).companion_for_coordinates
        @test !describe(intervals).materialized && !describe(reduced).materialized
    end

    @testset "Reopen in an independent Julia process" begin
        mktempdir() do dir
            files = [joinpath(dir,file) for file in ("arrow.json","quotient.json","large.json","contracted.json","chain.json","coordinates.json")]
            TOA.write_identification(files[1],coarsen(coarsen(arrow(2))))
            TOA.write_identification(files[2],joined)
            TOA.write_identification(files[3],TOA.identification(huge_cells,huge_image))
            TOA.write_identification(files[4],contracted)
            TOA.write_identification(files[5],reduced;tight...)
            TOA.write_identification(files[6],coarsen(coarsen(cells)))
            @test all(filesize(f)<4096 for f in files[2:6])
            project = dirname(Base.active_project())
            script = joinpath(@__DIR__,"fenc_reopen.jl")
            run(`$(Base.julia_cmd()) --startup-file=no --project=$project $script $files`)
        end
    end
end
