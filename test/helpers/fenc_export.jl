@testset "Fenc source and target comparisons" begin
    root = joinpath(@__DIR__, "..", "fixtures", "interop", "fenc")
    inputs = JSON3.read(read(joinpath(root, "examples.json"), String), Dict{String,String})
    bridge = read_fenc(IOBuffer(inputs["finite/bridge.fenc"]))
    @test TOA.structure_map(bridge; source="a", target="c") == fill(6,1,1)
    @test_throws ArgumentError rank_map(bridge,"p","s")
    @test_throws ArgumentError rank_map(encode(bridge),"p","s")
    @test TOA.locate(bridge,"q") == TOA.locate(bridge,"r") == "b"
    @test_throws TOA.UnsupportedFenc read_fenc(IOBuffer(inputs["plane/detour.fenc"]); max_cells=1)
    syntax = read_fenc(IOBuffer(inputs["finite/bridge.fenc"]); validation=:syntax)
    @test !describe(syntax).validated
    @test check_fenc(syntax).valid
    @test_throws TOA.UnsupportedFenc encode(syntax)
    @test_throws TOA.UnsupportedFenc rank_map(syntax,"p","q")
    mktempdir() do dir
        file = joinpath(dir,"bridge.fenc")
        write_fenc(file,encode(bridge))
        @test read(file,String) == inputs["finite/bridge.fenc"]
        info = inspect_data_file(file)
        @test DFI.format(info) == DFI.resolved_kind(info) == :fenc
        @test DFI.detail(info).domain == :finite && DFI.detail(info).field == CM.QQField()
        @test DFI.ok(DFI.check_load_data(file))
        @test rank_map(load_data(file),"p","q") == 1
        @test_throws ArgumentError load_data(file; kind=:point_cloud)
        @test_throws ArgumentError load_data(file; field=CM.F3())
        renamed = joinpath(dir,"bridge.txt")
        write_fenc(renamed,syntax)
        @test describe(load_data(renamed; opts=DataFileOptions(format=:fenc,kind=:fenc))) == describe(bridge)
    end
end

@testset "Fenc quotient on the plane" begin
    S = read_scc(IOBuffer("scc2020\n2\n2 2 0\n2 1 ; 1 2\n3 1 ; 1\n0 1 ;\n1 0 ;\n"))
    window = encode(S)
    @test_throws TOA.UnsupportedFenc write_fenc(IOBuffer(),window)
    @test !describe(window).materialized
    @test_throws ArgumentError encode(S; classifier=:joins,degree=0)
    @test_throws ArgumentError encode(S; classifier=:other)
    cuts = encode(S; classifier=:cuts)
    joins = encode(S; classifier=:joins)
    @test describe(cuts.presentation).vertices == 15
    @test describe(joins.presentation).vertices == 6
    @test TOA.locate(joins.presentation,(1,1)) == (3,3)
    @test TOA.structure_map(joins.presentation,(1,1),(2,1)) == [1 1]
    for x in -1:3, y in -1:1, a in x:3, b in y:1
        p,q = (x,y),(a,b)
        expected = min(x,y)<0 ? 0 : rank_map(window,p,q)
        @test rank_map(joins,p,q) == rank_map(cuts,p,q) == expected
    end
    @test !describe(joins).materialized && !describe(cuts).materialized
    @test TOA.check_encoding_result(joins).valid
    for classifier in (:cuts,:joins)
        io = IOBuffer()
        write_fenc(io,S; classifier)
        d = read_fenc(IOBuffer(take!(io)))
        @test describe(d).classifier == classifier
        @test rank_map(d,(1,1),(2,1)) == 1
        @test rank_map(d,(1,1),(3,1)) == 0
        @test !describe(encode(d; max_regions=1)).materialized
        @test_throws TOA.UnsupportedFenc encoding_module(encode(d; max_regions=1))
        M = encoding_module(encode(d))
        @test M.dims == dimensions(encode(d))
    end
end

@testset "Fenc export of native presentations and diagrams" begin
    root = joinpath(@__DIR__, "..", "fixtures", "interop", "fringe")
    files = JSON3.read(read(joinpath(root, "examples.json"), String), Dict{String,String})
    exported(obj) = begin
        buf = IOBuffer()
        write_fenc(buf,obj)
        read_fenc(IOBuffer(take!(buf)))
    end
    for name in ("basic/interval","lattice/interval","finite/diamond")
        f = read_fringe(IOBuffer(files[name*".fringe"]))
        enc = encode(f)
        d = exported(enc)
        @test d.domain == f.domain && TOA.field(d) == TOA.field(f)
        grades = f.domain === :finite ? ["s","left","right","t"] : [(x,) for x in -1:3]
        for (i,p) in enumerate(grades), (j,q) in enumerate(grades)
            (i>j || (f.domain === :finite && (i,j)==(2,3))) && continue
            @test rank_map(d,p,q) == rank_map(f,p,q)
            @test TOA.locate(d,p) == TOA.locate(encoding_map(enc),p)
        end
        M = encoding_module(enc)
        a = exported(M)
        b = exported(TOA.fringe_presentation(enc))
        @test a.classifier == b.classifier == :identity
        @test b.diagram == :fringe
        for i in eachindex(M.dims), j in eachindex(M.dims)
            TamerOp.FiniteFringe.leq(enc.P,i,j) || continue
            @test TOA.structure_map(a; source=i,target=j) == TOA.structure_map(M; source=i,target=j)
            @test rank_map(a,i,j) == rank_map(b,i,j)
        end
    end
end
