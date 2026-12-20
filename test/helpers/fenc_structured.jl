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
