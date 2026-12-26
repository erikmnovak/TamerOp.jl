# The mathematical objects must work independently of file records.
let FE = TamerOp.FiniteEncodings
    @testset "Presentation dependencies and quotient invariants" begin
        @test !isdefined(FE, :Serialization)
        @test !isdefined(TamerOp.FringePresentations, :Serialization)
        @test !isdefined(TamerOp.FringePresentations, :FiniteEncodings)
        @test_throws DimensionMismatch FE._QuotientPresentation(
            [(1,1)], [(1,1)], spzeros(CM.QQ, 1, 2))
        @test_throws ArgumentError FE._QuotientPresentation(
            [(2,1)], [(1,1)], sparse(reshape(CM.QQ[1], 1, 1)))
        axis = FE._GradeAxis()
        cut = FE._cut_axis(axis, "x", CM.QQ[0], falses(1))
        outside = FE._QuotientPresentation([(3,1)], [(3,1)], spzeros(CM.QQ, 1, 1))
        @test_throws ArgumentError FE._quotient_model(CM.QQField(), :real,
            ["x","y"], [axis,axis], [cut,cut], outside, :joins)
    end

    @testset "Run lengths stay compact and within the index range" begin
        n = typemax(Int)
        table = FE._Assignment(((3, n-2, false), (1, 2, true)))
        @test length(table) == n
        @test (table[1], table[n-2], table[n-1], table[n]) == (3,3,1,2)
        @test_throws ArgumentError FE._Assignment(((1, n, false), (2, 1, false)))
        @test_throws ArgumentError FE._Assignment(((1, 0, false),))
    end

    @testset "One quotient, two classifiers and a change of basis" begin
        source = fill(FE._GradeAxis(), 2)
        cuts = [FE._cut_axis(axis, "x$i", CM.QQ[0,1], falses(2))
                for (i,axis) in enumerate(source)]
        q = FE._QuotientPresentation([(3,2),(2,2)], [(3,2)], sparse(reshape(CM.QQ[-2,1],2,1)))
        model = FE._quotient_model(CM.QQField(), :real, ["x","y"], source, cuts, q, :cuts)
        cells = encode(model; max_regions=1)
        @test which(TOA.encoding_requirements, (typeof(cells),)).module === FE
        joins = TOA.reclassify(cells; classifier=:joins)
        @test cells.M.model.data === joins.M.model.data === q
        @test cells.pi.pi.partition !== joins.pi.pi.partition
        @test !hasproperty(cells.pi.pi.partition, :data)
        @test !hasproperty(joins.presentation, :bytes)
        @test TOA.check_identification(TOA.identification(joins)).valid
        for enc in (cells, joins)
            @test TOA.dim_at(enc,(-1,0)) == 0
            @test TOA.dim_at(enc,(0,0)) == TOA.dim_at(enc,(1,0)) == 1
            @test rank_map(enc,(0,0),(1,0)) == 1
            @test !describe(enc).materialized
        end
        # At (3,2) the old generator e2 becomes 2e1. Transport in the
        # reverse direction therefore sends e1 to (1/2)e2.
        collapsed = TOA.reclassify(cells; classifier=:collapse, contractions=[(:x,2:3,2:2)])
        @test TOA.structure_map(cells,(0,0),(1,0)) == fill(2,1,1)
        @test TOA.cell_transport(collapsed,(3,2)).matrix == fill(1//2,1,1)
        @test !describe(collapsed).materialized
    end

    @testset "Equal targets with different classifiers" begin
        function halfline(strict)
            axis = FE._GradeAxis()
            cut = FE._cut_axis(axis, "t", CM.QQ[0], BitVector([strict]))
            model = FE._presentation(CM.QQField(), 1; domain=:real, parameters=["t"],
                source=[axis], target=:cells, order=FE._product_order([2]),
                classifier=:cuts, axes=[cut])
            return encode(model)
        end

        closed, open = halfline(false), halfline(true)
        realized = common_refinement(closed, open; realized=true)
        @test FF.nvertices(common_poset(realized)) == 3
        @test !describe(closed).materialized && !describe(open).materialized
        left, right = projection_maps(realized)
        pi = encoding_map(realized)
        for (t,pair) in ((-1,(1,1)), (0,(2,1)), (1,(2,2)))
            i = TOA.locate(pi,(t,))
            @test (TOA.locate(left,i),TOA.locate(right,i)) == pair
        end
        for e in TOA.translated_encodings(realized)
            out = IOBuffer()
            write_fenc(out, e)
            saved = encode(read_fenc(seekstart(out)))
            for x in -1:1, y in x:1
                @test TOA.structure_map(saved,(x,),(y,)) == fill(1,1,1)
                @test TOA.locate(saved.pi,(x,)) == TOA.locate(pi,(x,))
            end
        end
        # Translation of the abstract diagrams needs only the common chain.
        abstract_result = common_refinement(closed, open)
        @test FF.nvertices(common_poset(abstract_result)) == 2
        @test_throws ArgumentError TOA.translated_encodings(abstract_result)
    end

    @testset "File bytes stay with the original diagram" begin
        text = """
            # Preserve this comment only when rewriting the same document.
            fenc finite
            field Q
            vertices 4
            relations chain
            target source
            classifier identity
            diagram fringe
            region U[i in vertices] = up(i)
            region V = true
            columns U[2]*2
            rows V
            matrix constant 1
            """
        doc = read_fenc(IOBuffer(text))
        enc = encode(doc; max_regions=1)
        @test enc.presentation === doc
        @test !hasproperty(enc.M.model, :bytes)
        @test enc.pi.pi.partition === enc.M.model.partition
        io = IOBuffer()
        write_fenc(io, enc)
        @test String(take!(io)) == text
        smaller = coarsen(enc)
        @test FF.nvertices(smaller.P) == 2
        @test smaller.presentation isa FE._Model
        @test !hasproperty(smaller.presentation, :bytes)
        @test smaller.M.model.data.doc.matrix === enc.M.model.data.doc.matrix
        write_fenc(io, smaller)
        saved = String(take!(io))
        @test !occursin("Preserve this comment", saved)
        reopened = encode(read_fenc(IOBuffer(saved)); max_regions=1)
        for e in (smaller, reopened)
            @test [TOA.dim_at(e,i) for i in 1:4] == [0,1,1,1]
            @test TOA.active_generators(e,2) == [1,2]
            @test TOA.structure_map(e,2,4) == fill(1,1,1)
            @test !describe(e).materialized
        end
    end

    @testset "A Fringe diagram uses the order generated by the classifier" begin
        text = """
            fenc finite
            field Q
            vertices 4
            relations chain
            target
            vertices a b
            relations generated
            classifier table
            through 3
            labels 1..3 3
            labels a b*2
            diagram fringe
            region U = up(b)
            region V = true
            columns U
            rows V
            matrix constant 1
            """
        doc = read_fenc(IOBuffer(text))
        io = IOBuffer()
        write_fenc(io, FE._model(doc))
        for d in (doc, read_fenc(seekstart(io)))
            @test d.data.spec.order === d.order
            enc = encode(d; max_regions=1)
            @test [TOA.dim_at(enc,i) for i in 1:4] == [0,1,1,1]
            @test rank_map(enc,2,4) == 1
            @test !describe(enc).materialized
        end
        cycle = replace(text, "labels a b*2" => "labels a b a")
        @test_throws ArgumentError read_fenc(IOBuffer(cycle))
        unchecked = read_fenc(IOBuffer(cycle); validation=:syntax)
        @test !TOA.check_fenc(unchecked).valid
        @test_throws TOA.UnsupportedFenc encode(unchecked)
    end

    @testset "Named labels and intermediate assignments without original bytes" begin
        doc = read_fenc(IOBuffer("""
            fenc finite
            field Q
            vertices 4
            relations chain
            target
            vertices a b
            relations 1
            a b
            classifier table
            through 3
            labels 1..3 3
            labels a b*2
            diagram matrices
            dimensions 1 1
            maps 1
            map a b
            matrix constant 3
            """))
        model = FE._model(doc)
        out = IOBuffer()
        write_fenc(out, model)
        reopened = read_fenc(seekstart(out))
        for d in (model, reopened)
            @test [TOA.locate(d,i) for i in 1:4] == ["a","b","b","b"]
            @test TOA.structure_map(d; source="a",target="b") == fill(3,1,1)
            @test TOA.structure_map(d,1,4) == fill(3,1,1)
            @test TOA.check_fenc(d).valid
        end
    end
end
