# Snapshot of the Fenc conformance queries and rejections.
@testset "Fenc conformance" begin
    root = joinpath(@__DIR__, "..", "fixtures", "interop", "fenc")
    fixture(name) = JSON3.read(read(joinpath(root, name * ".json"), String), Dict{String,Any})
    inputs = fixture("examples")
    expected = merge((fixture(name) for name in ("basic","finite","plane","large","product"))...)
    @test Set(keys(inputs)) == Set(name*".fenc" for name in keys(expected))
    AR = TamerOp.ExactReals.AlgebraicReal
    roots = Dict("root[1](-2,0,1)" => -sqrt(AR(2)), "root[2](-2,0,1)" => sqrt(AR(2)),
                 "root[2](4,0,-4,0,1)" => sqrt(AR(2)), "root[2](-8,0,1)" => sqrt(AR(8)),
                 "root[1](-1,0,0,1)" => AR(1))
    scalar(x) = x isa AbstractString ? (haskey(roots,x) ? roots[x] : prodparse(split(x,'/'))) : x
    prodparse(t) = parse(BigInt,t[1]) // parse(BigInt,t[2])
    grade(x) = x isa AbstractVector ? Tuple(scalar.(x)) : x
    for name in sort!(collect(keys(expected)))
        @testset "$name" begin
            e = expected[name]
            doc = read_fenc(IOBuffer(inputs[name*".fenc"]))
            @test describe(doc).vertices == e["size"]
            @test TOA.check_fenc(doc).valid
            # Force the writer to reconstruct the records from the components.
            # Writing the document itself would only replay the original bytes.
            records = IOBuffer()
            write_fenc(records, TamerOp.FiniteEncodings._model(doc))
            reopened = read_fenc(seekstart(records))
            @test describe(reopened) == describe(doc)
            enc = encode(doc)
            @test !describe(enc).materialized
            @test TOA.check_encoding_result(enc).valid
            pi = encoding_map(enc)
            P = encoding_poset(enc)
            report = TOA.check_poset(P; throw=true)
            @test report.valid && report.nvertices == e["size"]
            for (cell,rows) in get(e,"transport",[])
                a = TOA.cell_transport(doc,cell)
                @test a == TOA.cell_transport(enc,Tuple(cell))
                @test size(a.matrix) == (length(rows), length(rows))
                @test all(a.matrix[i,j] == CM.coerce(TOA.field(doc),scalar(rows[i][j]))
                          for i in axes(a.matrix,1), j in axes(a.matrix,2))
                @test TOA.cell_transport(doc,a.representative).matrix ==
                    TOA.structure_map(doc;source=a.representative,target=a.representative)
            end
            for (x,v,n) in e["at"]
                p = grade(x)
                @test TOA.locate(doc,p) == grade(v)
                @test TOA.locate(reopened,p) == grade(v)
                @test TOA.dim_at(doc,grade(v)) == n
                @test TOA.dim_at(reopened,grade(v)) == n
                @test TOA.dim_at(enc,p) == TOA.dim_at(enc;vertex=TOA.locate(pi,p)) == n
                @test rank_map(enc,p,p) == n
            end
            for (u,v,r,rows) in e["maps"]
                a,b = grade(u),grade(v)
                M = TOA.structure_map(doc; source=a, target=b)
                @test TOA.structure_map(reopened; source=a, target=b) == M
                @test size(M) == (TOA.dim_at(doc,b),TOA.dim_at(doc,a))
                @test all(M[i,j] == CM.coerce(TOA.field(doc),scalar(rows[i][j])) for i in axes(M,1), j in axes(M,2))
                @test rank_map(doc; source=a,target=b) == r
            end
            for (a,b) in get(e,"incomparable",[])
                @test_throws ArgumentError rank_map(doc; source=grade(a),target=grade(b))
                @test_throws ArgumentError rank_map(doc; source=grade(b),target=grade(a))
            end
            for x in get(e,"outside",[])
                p = grade(x)
                @test_throws ArgumentError TOA.locate(doc,p)
                @test_throws ArgumentError rank_map(enc,p,p)
                @test_throws ArgumentError TOA.dim_at(enc,p)
                @test_throws ArgumentError TOA.structure_map(enc,p,p)
                @test !TamerOp.EncodingCore.check_query_point(encoding_map(enc),p).valid
                @test !TOA.check_rank_query_points(pi,p,p).valid
            end
            for (x,y,ordered) in get(e,"order",[])
                p,q = grade(x),grade(y)
                @test TOA.check_rank_query_points(pi,p,q).valid == ordered
                if ordered
                    r = rank_map(doc; source=TOA.locate(doc,p),target=TOA.locate(doc,q))
                    @test rank_map(doc,p,q) == rank_map(enc,p,q) == r
                    @test TOA.structure_map(enc,p,q) == TOA.structure_map(doc,p,q)
                else
                    @test_throws ArgumentError rank_map(doc,p,q)
                    @test_throws ArgumentError rank_map(enc,p,q)
                    @test_throws ArgumentError TOA.structure_map(enc,p,q)
                end
            end
            @test !describe(enc).materialized
            if e["size"] < 100
                selected = Dict((i,j) => TOA.structure_map(enc;source=i,target=j)
                    for i in 1:e["size"] for j in 1:e["size"] if FF.leq(P,i,j))
                @test !describe(enc).materialized
                M=encoding_module(enc)
                @test describe(enc).materialized
                for ((i,j),A) in selected
                    @test A == TOA.structure_map(M;source=i,target=j)
                end
                @test dimensions(enc) == [TOA.dim_at(M,i) for i in 1:e["size"]]
                for (x,v,n) in e["at"]
                    i = TOA.locate(encoding_map(enc),grade(x))
                    @test TOA.dim_at(M,i) == n
                end
            else
                @test_throws TOA.UnsupportedFenc encoding_module(enc)
                @test_throws TOA.UnsupportedFenc dimensions(enc)
                @test_throws TOA.UnsupportedFenc TOA.leq_matrix(P)
                @test_throws TOA.UnsupportedFenc FF.cover_edges(P)
                @test !describe(enc).materialized
            end
            buf=IOBuffer()
            write_fenc(buf,doc)
            @test String(take!(buf)) == inputs[name*".fenc"]
        end
    end
    invalid=fixture("conformance")
    for (kind,files) in fixture("rejections"), file in keys(files)
        text=invalid[file]
        if kind=="unsupported"
            @test_throws TOA.UnsupportedFenc read_fenc(IOBuffer(text))
        else
            @test_throws ArgumentError read_fenc(IOBuffer(text))
        end
    end
end

@testset "Fenc exact endpoints and large ranges" begin
    AR = TamerOp.ExactReals.AlgebraicReal
    r = sqrt(AR(2))
    function product(axis, cuts)
        read_fenc(IOBuffer("fenc product\nfield Q\nparameter t $axis\ntarget cells\n" *
                           "classifier cuts\naxis t $cuts\ndiagram constant 1\n"))
    end
    d = product("real (-inf,3] descending", "range root[2](-2,0,1) root[2](-2,0,1) 1000000000")
    @test describe(d).vertices == 1_000_000_001
    @test length(only(d.axes).values) == 1
    @test TOA.locate(d,(r,)) == 2
    @test TOA.locate(d,(0,)) == 3
    @test TOA.locate(d,(-999_999_998*r,)) == 1_000_000_001
    @test TOA.locate(d,(-999_999_998*r + 1//100,)) == 1_000_000_000
    @test rank_map(d,(3,),(-10^12,)) == 1
    d = product("real [0,1]", "(\n > 0\n >= root[1](-1,2)\n > 1/2\n >= 1\n)")
    @test [TOA.locate(d,(x,)) for x in (0,1//4,1//2,3//4,1)] == 1:5
    @test_throws ArgumentError product("real (0,1]", "> 0")
    @test_throws ArgumentError product("real [0,1)", ">= 1")
    @test_throws ArgumentError product("real", ">= 1/2 >= root[1](-1,2)")
    @test_throws ArgumentError product("integer", ">= root[1](-1,1)")
    @test_throws ArgumentError product("integer", ">= 1/1")
    @test_throws ArgumentError product("real", ">= root[1](1,0,1)")
end

@testset "Fenc grid squares" begin
    text = """
    fenc product
    field Q
    parameter x real [0,inf)
    parameter y real (-inf,1] descending
    target cells
    classifier cuts
    axis x >= 1
    axis y <= 0
    diagram matrices
    dimensions 1*4
    maps 4
    map 1 2
    matrix constant 2
    map 1 3
    matrix constant 3
    map 2 4
    matrix constant 9
    map 3 4
    matrix constant 6
    """
    @test TOA.structure_map(read_fenc(IOBuffer(text)),(0,1),(1,0)) == fill(18,1,1)
    @test_throws ArgumentError read_fenc(IOBuffer(replace(text,"constant 9"=>"constant 8")))
end
