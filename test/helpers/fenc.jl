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
            enc = encode(doc)
            @test !describe(enc).materialized
            @test TOA.check_encoding_result(enc).valid
            for (x,v,n) in e["at"]
                p = grade(x)
                @test TOA.locate(doc,p) == grade(v)
                @test TOA.dim_at(doc,grade(v)) == n
                @test rank_map(enc,p,p) == n
            end
            for (u,v,r,rows) in e["maps"]
                a,b = grade(u),grade(v)
                M = TOA.structure_map(doc; source=a, target=b)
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
                @test !TamerOp.EncodingCore.check_query_point(encoding_map(enc),p).valid
            end
            for (x,y,ordered) in get(e,"order",[])
                p,q = grade(x),grade(y)
                if ordered
                    r = rank_map(doc; source=TOA.locate(doc,p),target=TOA.locate(doc,q))
                    @test rank_map(doc,p,q) == rank_map(enc,p,q) == r
                else
                    @test_throws ArgumentError rank_map(doc,p,q)
                    @test_throws ArgumentError rank_map(enc,p,q)
                end
            end
            @test !describe(enc).materialized
            if e["size"] < 100
                M=encoding_module(enc)
                @test describe(enc).materialized
                @test dimensions(enc) == [TOA.dim_at(M,i) for i in 1:e["size"]]
                for (x,v,n) in e["at"]
                    i = TOA.locate(encoding_map(enc),grade(x))
                    @test TOA.dim_at(M,i) == n
                end
            else
                @test_throws TOA.UnsupportedFenc encoding_module(enc)
                @test_throws TOA.UnsupportedFenc dimensions(enc)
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
