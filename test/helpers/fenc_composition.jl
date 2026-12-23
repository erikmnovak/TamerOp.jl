@testset "Fenc classifier composition and serialization" begin
    root = joinpath(@__DIR__,"..","fixtures","interop","fenc")
    inputs = JSON3.read(read(joinpath(root,"examples.json"),String),Dict{String,String})
    load(text) = encode(read_fenc(IOBuffer(text)))
    example(name) = load(inputs[name*".fenc"])
    function reopen(e,grades)
        @test TOA.check_encoding_result(e).valid
        buf = IOBuffer()
        write_fenc(buf,e)
        text = String(take!(buf))
        saved = load(text)
        @test TOA.check_encoding_result(saved).valid
        for x in grades
            @test TOA.locate(encoding_map(saved),x) == TOA.locate(encoding_map(e),x)
            @test TOA.dim_at(saved,x) == TOA.dim_at(e,x)
        end
        # Compare in the bases of the new diagram. Coarsening itself may
        # choose other bases or number the vertices differently.
        dims = dimensions(e)
        @test dimensions(saved) == dims
        for i in eachindex(dims), j in eachindex(dims)
            related = FF.leq(e.P,i,j)
            @test FF.leq(saved.P,i,j) == related
            if related
                @test TOA.structure_map(saved;source=i,target=j) == TOA.structure_map(e;source=i,target=j)
            end
        end
        return saved,text
    end

    @testset "A case names a label independently of its position" begin
        e = coarsen(load("""
            fenc
            field Q
            parameters t
            target
            vertices a b
            relations generated
            classifier regions
            cases 3
            case b = t > 0
            case a = t < 0
            case b = t == 0
            diagram matrices
            dimensions 0 1
            maps 0
            """))
        saved,text = reopen(e,[(-1,),(0,),(1,)])
        @test occursin("cases 3",text)
        @test TOA.dim_at(saved,(-1,)) == 0
        @test rank_map(saved,(0,),(1,)) == 1
    end

    @testset "A compact source with a small target" begin
        function compact(labels)
            load("""
                fenc
                field Q
                parameters t
                target
                vertices 2
                relations chain
                classifier cuts
                axis t range 1 1 199999999999
                $labels
                diagram matrices
                dimensions 0 1
                maps 0
                """)
        end
        grades = [(0,),(99999999999,),(100000000000,)]
        first_stage = "through 3\nlabels 1*100000000000 2*100000000000"
        coarse = coarsen(compact("$first_stage\nlabels 1..2 2"))
        saved,text = reopen(coarse,grades)
        @test occursin("axis t range 1 1 199999999999",text)
        @test occursin("$first_stage\nthrough 2\nlabels 1..2 2",text)
        @test encoding_representatives(saved) == encoding_representatives(coarse)

        # Checking the projected order must skip repetitions even beside a range.
        mixed = "labels 1*99999999999 1..2 2*99999999999"
        saved,text = reopen(coarsen(compact(mixed)),grades)
        @test occursin(mixed,text)
        @test TOA.dim_at(saved,(100000000000,)) == 1

        # Every row has the same two labels. None of the x cuts affects a join.
        joined = load("""
            fenc
            field Q
            parameters x y
            target image
            classifier joins
            axis x range 1 1 99999999999
            axis y > 0
            diagram quotient
            generators 1
              1 2
            relations 0
            """)
        saved,text = reopen(coarsen(joined),[(0,0),(0,1),(99999999999,1)])
        @test occursin("axis x\naxis y > 0",text)
        @test TOA.dim_at(saved,(0,0)) == 0
        @test TOA.dim_at(saved,(0,1)) == 1
    end

    @testset "Fibers of finite Fringe classifiers" begin
        for (order,grades) in (("vertices p q r\nrelations 2\np q\nq r", ["p","q","r"]),
                               ("vertices 3\nrelations chain", 1:3))
            e = encode(read_fringe(IOBuffer("fringe finite\nfield Q\n$order\n" *
                "region A = true\ncolumns A\nrows A\nmatrix identity\n")))
            saved,_ = reopen(e,grades)
            @test TOA.encoding_requirements(e).source_cells == 3
            for (i,x) in enumerate(grades)
                f = TOA.encoding_fiber(e,i)
                @test TOA.encoding_representative(f) == x
                @test x in f
                @test describe(f).order === :grades && describe(f).ranges == [i:i]
            end
            for other in (e,saved)
                view = TOA.joint_encoding(e,other;lazy=true)
                @test TOA.is_realized(view,(2,2))
                @test !TOA.is_realized(view,(2,3))
                @test TOA.encoding_representative(TOA.encoding_fiber(view,(2,2))) == grades[2]
            end
            coarse = coarsen(e)
            @test TOA.encoding_representative(coarse,1) == first(grades)
            @test describe(TOA.encoding_fiber(coarse,1)).ranges == [1:3]
            joint = TOA.joint_encoding(coarse,e;lazy=true)
            @test TOA.encoding_representative(TOA.encoding_fiber(joint,(1,3))) == last(grades)
        end
    end

    @testset "Named grades and empty fibers" begin
        e = coarsen(example("finite/bridge"))
        saved,text = reopen(e,["p","q","r","s"])
        @test occursin("through 3",text)
        for z in (e,saved)
            @test eltype(encoding_representatives(z)) === String
            for (i,x) in enumerate(encoding_representatives(z))
                @test TOA.locate(encoding_map(z),x) == i
            end
            @test rank_map(z,"p","q") == 1
            @test_throws ArgumentError rank_map(z,"q","r")
            @test_throws ArgumentError rank_map(z,"p","s")
            @test !TOA.check_rank_query_points(encoding_map(z),"p","unknown").valid
        end
        extra = example("finite/extra")
        @test encoding_representatives(extra) === nothing
        reopen(coarsen(extra),["u","v"])
        # Label 3 is unused. Merging it with label 2 makes both new fibers nonempty.
        target = load("""
            fenc finite
            field Q
            vertices 2
            relations chain
            target source
            classifier identity
            diagram constant 1
            """)
        g = TOA.EncodingMap(extra.P,target.P,[1,2,2])
        pi = TOA.PostcomposedEncodingMap(encoding_map(extra),g)
        @test encoding_representatives(pi) == ["u","v"]
        e = TamerOp.EncodingResult(target.P,encoding_module(target),EC.compile_encoding(target.P,pi))
        saved,_ = reopen(e,["u","v"])
        @test encoding_representatives(saved) == ["u","v"]
        @test_throws ArgumentError rank_map(saved,"u","v")
        wrong = TamerOp.EncodingResult(extra.P,encoding_module(extra),pi)
        @test_throws ArgumentError write_fenc(IOBuffer(),wrong)
        pi.pi_of_q[3] = 3
        io = IOBuffer()
        @test_throws ArgumentError write_fenc(io,e)
        @test position(io) == 0
    end

    r = sqrt(TamerOp.ExactReals.AlgebraicReal(2))
    @testset "$name" for (name,grades) in (
        ("finite/identity",1:6), ("finite/empty",Int[]),
        ("basic/lattice",[(-2,),(-1,),(2,),(3,)]),
        ("basic/singleton",[(0,),(1//2,),(1,)]),
        ("plane/diamond",[(-1,-1),(0,-1),(-1,0),(0,0)]),
        ("plane/compressed",[(i,j) for i in -1:1 for j in -1:0]),
        ("plane/strip",[(-1,0),(0,0),(1,1)]),
        ("plane/joins",[(i,j) for i in -1:1 for j in -1:1]),
        ("product/collapse",[(0,5),(1,5),(0,4),(1,4)]),
        ("product/levels",[(i,0) for i in 1:6]),
        ("product/roots",[(0,),(r,),(14142135623730951//10000000000000000,)]),
        ("product/regions",[(r,),(5//4,),(0,)]),
        ("product/radius",[(0,100),(0,50),(r,100),(r,50)]))
        original = example(name)
        e = coarsen(original)
        saved,text = reopen(e,grades)
        for x in grades
            @test TOA.dim_at(e,x) == TOA.dim_at(original,x)
        end
        if name == "plane/compressed"
            @test count("through ",text) == 3
            reopen(coarsen(e),grades)
        elseif name == "finite/identity"
            @test eltype(encoding_representatives(e)) === Int
        elseif name == "plane/strip" || name == "product/regions"
            @test encoding_representatives(e) === nothing
            @test !occursin("through ",text)
        elseif name == "product/radius"
            for z in (e,saved)
                @test_throws ArgumentError TOA.dim_at(z,(0,101))
                @test_throws ArgumentError TOA.dim_at(z,(0,1//2))
                @test_throws ArgumentError rank_map(z,(r,25),(r,50))
            end
        end
    end
end
