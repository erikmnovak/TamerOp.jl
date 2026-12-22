# Check the same spaces and maps through the source, the target and a
# restriction. A restriction can have a cover that skips original vertices.
@testset "Fenc diagram queries" begin
    root = joinpath(@__DIR__, "..", "fixtures", "interop", "fenc")
    inputs = JSON3.read(read(joinpath(root,"examples.json"),String),Dict{String,String})
    document(name) = read_fenc(IOBuffer(inputs[name*".fenc"]))

    @testset "Grades and target vertices" begin
        e = encode(read_fenc(IOBuffer("""
            fenc finite
            field Q
            vertices 3
            relations chain
            target
            vertices 2
            relations chain
            classifier table
            labels 1 1 2
            diagram matrices
            dimensions 1 2
            maps 1
            map 1 2
            matrix dense
              2
              3
            """)))
        @test TOA.dim_at(e,2) == 1
        @test TOA.dim_at(e;vertex=2) == 2
        @test TOA.structure_map(e,1,2) == [1;;]
        @test TOA.structure_map(e,2,3) == TOA.structure_map(e;source=1,target=2) == [2;3;;]
        @test_throws ArgumentError TOA.structure_map(e,2,1)
        # The same diagram can also be used over a different source.
        # Both classifiers are compiled and have the same target.
        pi = EC.compile_encoding(e.P,EC.GridEncodingMap(e.P,([0,1],)))
        other = TamerOp.EncodingResult(e.P,e.M,pi)
        @test TOA.dim_at(other,(1,)) == rank_map(other,(1,),(1,)) == 2
        @test TOA.structure_map(other,(0,),(1,)) == [2;3;;]
        @test_throws ArgumentError TOA.structure_map(other,(1,),(0,))
        @test !describe(e).materialized
        target = TamerOp.EncodingResult(e.P,e.M,nothing)
        @test TOA.dim_at(target;vertex=2) == 2
        @test TOA.structure_map(target;source=1,target=2) == [2;3;;]
        @test_throws ArgumentError TOA.dim_at(target,2)
        @test_throws ArgumentError TOA.structure_map(target,1,2)
        @test_throws ArgumentError rank_map(target,1,2)
        for v in (0,3,true)
            @test_throws ArgumentError TOA.dim_at(e;vertex=v)
            @test_throws ArgumentError TOA.structure_map(e;source=1,target=v)
        end
        bridge = encode(document("finite/bridge");max_regions=2)
        @test TOA.dim_at(bridge,"q") == 1
        @test_throws ArgumentError TOA.structure_map(bridge,"p","s")
        @test TOA.structure_map(bridge;source=1,target=3) == [6;;]
        @test !describe(bridge).materialized
    end

    @testset "Restriction of the diamond" begin
        d = document("plane/diamond")
        e = encode(d;max_regions=2)
        p, q = (-1,-1), (1,1)
        composite = TOA.structure_map(e,p,q)
        @test composite == [1;1;;]
        for middle in ((0,-1),(-1,0))
            @test TOA.structure_map(e,middle,q) * TOA.structure_map(e,p,middle) == composite
        end
        @test_throws ArgumentError TOA.structure_map(e,(0,1),(1,0))
        @test_throws ArgumentError TOA.structure_map(e;source=2,target=3)
        @test TOA.structure_map(e;source=4,target=4) == [1 0;0 1]
        part, ids = MD._query_module(e.M,[4,1])
        @test FF.nvertices(part.Q) == 2
        @test TOA.structure_map(part;source=ids[2],target=ids[1]) == composite
        # No product structure is declared for this order.
        @test_throws TOA.UnsupportedFenc betti_table(e;vertices=[1])
        @test !describe(e).materialized
        @test betti_table(encode(d);vertices=[4,1,4]) ==
              betti_table(encoding_module(encode(d));vertices=[4,1,4])
    end

    @testset "Implicit orders with 200 billion vertices" begin
        for (name,p,q,A) in (("large/grid",(0,0),(999999,199999),[1;;]),
                             ("large/merge",(100000,0),(100000,250000),[1 1]))
            e = encode(document(name);max_regions=2)
            @test FF.nvertices(encoding_poset(e)) == 200_000_000_000
            @test TOA.structure_map(e,p,q) == A
            i,j = TOA.locate(encoding_map(e),p), TOA.locate(encoding_map(e),q)
            @test TOA.dim_at(e,p) == TOA.dim_at(e;vertex=i) == size(A,2)
            @test TOA.dim_at(e,q) == TOA.dim_at(e;vertex=j) == size(A,1)
            @test TOA.structure_map(e;source=i,target=j) == A
            @test rank_map(e,p,q) == 1
            @test !describe(e).materialized
            @test describe(e).module_dims === nothing
            @test_throws TOA.UnsupportedFenc encoding_module(e)
        end
        grid = encode(document("large/grid");max_regions=5)
        @test betti_table(grid;vertices=[1,200_000_000_000,1]) == [1 0 1]
        @test !describe(grid).materialized
    end

    @testset "Rips components before and after saving" begin
        e = encode(DT.PointCloud([[0.0],[1.0],[3.0]]),
                   OPT.FiltrationSpec(kind=:rips,max_dim=1);degree=0)
        function check_components(enc)
            @test TOA.dim_at(enc,(0,)) == 3
            @test TOA.dim_at(enc;vertex=2) == 2
            a = TOA.structure_map(enc,(0,),(1,))
            b = TOA.structure_map(enc;source=2,target=3)
            @test a == [1 1 0;0 0 1] && b == [1 1]
            @test b*a == TOA.structure_map(enc,(0,),(2,)) == [1 1 1]
            @test TOA.structure_map(enc,(1,),(1,)) == [1 0;0 1]
            @test_throws ArgumentError TOA.dim_at(enc,(-1,))
            @test_throws ArgumentError TOA.structure_map(enc,(-1,),(1,))
            @test betti_table(enc;vertices=[1,2]) == [3 0;0 1]
            @test !describe(enc).materialized
            @test describe(enc).module_dims === nothing
        end
        check_components(e)
        io = IOBuffer()
        @test_throws TOA.UnsupportedFenc write_fenc(io,e;max_cells=1)
        @test position(io) == 0
        write_fenc(io,e)
        @test !describe(e).materialized
        @test describe(e).module_dims === nothing
        d = read_fenc(seekstart(io))
        f = encode(d;max_regions=2)
        @test TOA.check_encoding_equivalence(e,f;mode=:pullback).valid
        check_components(f)
        @test betti_table(f;vertices=[2,1,2],pad_to=2) == [0 3 0;1 0 1;0 0 0]
        @test size(betti_table(f;vertices=Int[])) == (1,0)
        @test_throws ArgumentError betti_table(f;vertices=[0])
        @test_throws TOA.UnsupportedFenc dimensions(f)
        @test_throws TOA.UnsupportedFenc betti_table(f;vertices=1:FF.nvertices(f.P))
        @test !describe(f).materialized
        g = encode(d)
        M = encoding_module(g)
        @test betti_table(g;vertices=[1,2]) == betti_table(M;vertices=[1,2]) == [3 0;0 1]
    end
end
