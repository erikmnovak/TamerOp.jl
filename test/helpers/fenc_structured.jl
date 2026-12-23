@testset "Fenc structured maps" begin
    big = read_fenc(IOBuffer("""
        fenc finite
        field Q
        vertices 3
        relations chain
        target source
        classifier identity
        diagram matrices
        dimensions 200000*3
        maps 2
        map 1 2
        matrix identity
        map 2 3
        matrix identity
        """))
    @test rank_map(big,1,3) == 200000
    enc = encode(big)
    @test TOA.dim_at(enc,1) == 200000
    C = TOA.structure_map(enc,1,3)
    @test size(C) == (200000,200000)
    @test C[1,1] == C[end,end] == 1 && C[1,end] == 0
    @test !describe(enc).materialized
    @test_throws TOA.UnsupportedFenc betti_table(enc;vertices=[2])
    @test_throws TOA.UnsupportedFenc encoding_module(enc)

    @testset "Compact maps with more entries than fit in Int" begin
        prefix(n,order) = "fenc finite\nfield Q\nvertices $n\nrelations $order\n" *
            "target source\nclassifier identity\ndiagram matrices\n"
        # Squaring this dimension would wrap the entry count to zero.
        for n in (2, 1 << div(Sys.WORD_SIZE, 2))
            arrow(form) = encode(read_fenc(IOBuffer(prefix(2,"chain") *
                "dimensions $n*2\nmaps 1\nmap 1 2\nmatrix $form\n")))
            a,b = arrow("constant 0"),arrow("constant 1")
            A,B = TOA.structure_map(a,1,2),TOA.structure_map(b,1,2)
            @test !isempty(A) && !isempty(B) && A != B
            @test rank_map(a,1,2) == 0 && rank_map(b,1,2) == 1
            @test B != TOA.structure_map(arrow("identity"),1,2)
            for mode in (:stored,:encoding,:pullback)
                report = TOA.check_encoding_equivalence(a,b;mode)
                @test !report.valid
                @test report.status === (mode === :encoding ? :rejected : :obstruction)
                @test TOA.check_encoding_equivalence(b,arrow("constant 1");mode).valid
            end
            square(k) = IOBuffer(prefix(4,"grid 2 2") * """
                dimensions $n*4
                maps 4
                map 1 2
                matrix identity
                map 1 3
                matrix identity
                map 2 4
                matrix constant 0
                map 3 4
                matrix constant $k
                """)
            @test_throws ArgumentError read_fenc(square(1))
            @test TOA.check_fenc(read_fenc(square(0))).valid
            @test !describe(a).materialized && !describe(b).materialized
        end
    end

    repeated = read_fenc(IOBuffer("""
        fenc finite
        field Q
        vertices 20000
        relations chain
        target source
        classifier identity
        diagram fringe
        region everywhere = true
        columns everywhere*20000
        rows everywhere*20000
        matrix identity
        """))
    @test rank_map(repeated,1,20000) == 20000
    B = TOA.structure_map(repeated,1,20000)
    @test size(B) == (20000,20000)
    @test B[1,1] == B[20000,20000] == 1 && B[1,20000] == 0
    @test TamerOp.Serialization._fringe_nnz(B) == 20000

    changing = read_fenc(IOBuffer("""
        fenc finite
        field Fp 3
        vertices 3
        relations chain
        target source
        classifier identity
        diagram matrices
        dimensions 1 3 1
        maps 2
        map 1 2
        matrix constant 1
        map 2 3
        matrix constant 1
        """))
    @test rank_map(changing,1,3) == 0
end
