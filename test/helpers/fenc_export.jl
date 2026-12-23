@testset "Fenc source and target comparisons" begin
    root = joinpath(@__DIR__, "..", "fixtures", "interop", "fenc")
    inputs = JSON3.read(read(joinpath(root, "examples.json"), String), Dict{String,String})
    bridge = read_fenc(IOBuffer(inputs["finite/bridge.fenc"]))
    @test TOA.structure_map(bridge; source="a", target="c") == fill(6,1,1)
    @test_throws ArgumentError rank_map(bridge,"p","s")
    @test_throws ArgumentError rank_map(encode(bridge),"p","s")
    @test TOA.locate(bridge,"q") == TOA.locate(bridge,"r") == "b"
    # p and s lie on different chains. Their labels have a composite map.
    for (file,x,y,r) in (("finite/bridge","p","s",1),
                         ("plane/diamond",[0,1],[1,0],2),
                         ("product/radius",[2,25],[3,50],2))
        d = read_fenc(IOBuffer(inputs[file*".fenc"]))
        e = encode(d)
        pi = encoding_map(e)
        report = TOA.check_rank_query_points(pi,x,y)
        @test !report.valid && report.x_valid && report.y_valid
        @test report.parameter_dim == (d.domain === :finite ? nothing : 2)
        @test_throws ArgumentError TOA.check_rank_query_points(pi,x,y;throw=true)
        @test_throws ArgumentError rank_map(d,x,y)
        @test_throws ArgumentError rank_map(e,x,y)
        @test rank_map(e;source=report.x_region,target=report.y_region) == r
        @test !describe(e).materialized
        M = encoding_module(e)
        @test_throws ArgumentError rank_map(M,pi,x,y)
        @test rank_map(M,pi,x,x) == rank_map(d,x,x)
    end
    e = encode(bridge)
    @test TOA.check_rank_query_points(encoding_map(e),"p","q").valid
    @test !TOA.check_rank_query_points(encoding_map(e),"p","unknown").valid
    limited = encoding_poset(encode(bridge;max_regions=2))
    @test TOA.check_poset(limited).valid
    @test first(FF.upset_indices(limited,1)) == 1
    @test limited.cache.upsets === nothing
    @test_throws TOA.UnsupportedFenc FF._build_updown_indices(limited)
    @test_throws TOA.UnsupportedFenc TOA.leq_matrix(FF.opposite_poset(limited))
    diamond = encode(read_fenc(IOBuffer(inputs["plane/diamond.fenc"])))
    @test TOA.check_rank_query_points(encoding_map(diamond),[-1,-1],[1,1]).valid
    inv = invariant(diamond;which=:rank_invariant)
    panel = TOA.visual_spec(inv;kind=:rank_query_overlay,pair=((-1,-1),(1,1)),box=([-2,-2],[2,2]))
    @test only(panel.metadata.query_results).rank == 1
    @test_throws ArgumentError TOA.visual_spec(inv;kind=:rank_query_overlay,
        pair=((0,1),(1,0)),box=([-2,-2],[2,2]))
    detour = read_fenc(IOBuffer(inputs["plane/detour.fenc"]);max_cells=1)
    @test TOA.cell_transport(detour,(3,1)).representative == (1,2)
    syntax = read_fenc(IOBuffer(inputs["finite/bridge.fenc"]); validation=:syntax)
    @test !describe(syntax).validated
    @test TOA.check_fenc(syntax).valid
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
    saved = IOBuffer()
    write_fenc(saved,window)
    bounded = read_fenc(seekstart(saved))
    @test bounded.domain == :product && bounded.target == :cells && bounded.diagram == :quotient
    @test describe(bounded).vertices == 8
    @test_throws ArgumentError TOA.locate(bounded,(-1,0))
    @test !describe(window).materialized
    @test_throws ArgumentError encode(S; classifier=:joins,degree=0)
    @test_throws ArgumentError encode(S; classifier=:other)
    cuts = encode(S; classifier=:cuts)
    joins = encode(S; classifier=:joins)
    @test describe(cuts.presentation).vertices == 15
    @test describe(joins.presentation).vertices == 6
    @test TOA.locate(joins.presentation,(1,1)) == (3,3)
    @test TOA.structure_map(joins.presentation,(1,1),(2,1)) == [1 1]
    for x in 0:3, y in 0:1, a in x:3, b in y:1
        @test TOA.structure_map(bounded,(x,y),(a,b)) == TOA.structure_map(cuts.presentation,(x,y),(a,b))
        @test rank_map(bounded,(x,y),(a,b)) == rank_map(window,(x,y),(a,b))
    end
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
        records = take!(io)
        d = read_fenc(IOBuffer(records))
        result = classifier === :joins ? joins : cuts
        @test TOA.check_fenc(result.presentation).valid
        write_fenc(io,result)
        @test take!(io) == records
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
            @test TOA.dim_at(enc,p) == rank_map(f,p,p)
            @test TOA.structure_map(enc,p,q) == TOA.structure_map(d,p,q)
        end
        if f.domain === :lattice
            @test_throws ArgumentError TOA.dim_at(enc,(1//2,))
            @test_throws ArgumentError TOA.structure_map(enc,(0,),(1//2,))
        end
        M = encoding_module(enc)
        if f.domain === :finite
            pi = encoding_map(enc)
            coarse = coarsen(enc)
            @test TOA.check_encoding_result(coarse).valid
            @test eltype(encoding_representatives(coarse)) === String
            @test rank_map(exported(coarse),"s","t") == rank_map(enc,"s","t")
            @test TOA.check_rank_query_points(pi,"s","left").valid
            @test !TOA.check_rank_query_points(pi,"left","right").valid
            @test_throws ArgumentError TOA.structure_map(enc,"left","right")
            @test_throws ArgumentError rank_map(M,pi,"left","right")
        end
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

@testset "Fenc cut boundaries and successive assignments" begin
    B = TamerOp.PLBackend
    E = TamerOp.Encoding
    U = [B.BoxUpset([0.0,0.0])]
    D = [B.BoxDownset([0.0,1.0])]
    boxes = encode(U,D; backend=:pl_backend)
    n = TamerOp.FiniteFringe.nvertices(boxes.P)
    table = E.EncodingMap(boxes.P,boxes.P,collect(1:n))
    composed = E.PostcomposedEncodingMap(encoding_map(boxes).pi,table)
    io = IOBuffer()
    write_fenc(io, TamerOp.EncodingResult(boxes.P,boxes.M,composed))
    d = read_fenc(IOBuffer(take!(io)))
    @test d.classifier === :cuts && length(d.assignments)==2
    V = TamerOp.Visualization
    restored = encode(d)
    for enc in (boxes,restored)
        @test TOA.locate(encoding_map(enc),(0,1)) == TOA.locate(encoding_map(enc),(0,0))
        @test_throws ArgumentError rank_map(enc,(0,1),(0,0))
        @test !TOA.check_rank_query_points(encoding_map(enc),[0,1],[0,0]).valid
    end
    samples = [(-1,0),(0,0),(0,1),(0,2)]
    panel = V.visual_spec(restored;kind=:query_overlay,points=samples)
    @test [q.region_id for q in panel.metadata.query_readout] ==
          [EC.locate(boxes.pi,p) for p in samples]
    @test !describe(restored).materialized
    @test V.visual_spec(restored;kind=:module_inspector,point=(0,1)).metadata.inspection.dimension == 1
    for x in -1:1, y in -1:2
        point = (x,y)
        @test TOA.locate(d,point) == TOA.locate(encoding_map(boxes),point)
        @test rank_map(d,point,point) == Int(x==0 && 0<=y<=1)
    end
    write_fenc(io, TamerOp.EncodingResult(boxes.P,boxes.M,table))
    finite = read_fenc(IOBuffer(take!(io)))
    @test finite.classifier === :table
    @test [TOA.locate(finite,i) for i in 1:n] == collect(1:n)
end

@testset "Fenc quotient with an empty or redundant relation" begin
    # A zero column contributes a grade even when the module is unchanged.
    input = "scc2020\n2\n1 1\n3 1 ;\n0 0 ;\n"
    for field in (CM.QQField(), CM.F3())
        S = read_scc(IOBuffer(input); field)
        enc = encode(S; classifier=:joins)
        @test describe(enc.presentation).vertices == 3
        @test rank_map(enc,(0,0),(3,1)) == 1
        io = IOBuffer()
        write_fenc(io,enc)
        doc = read_fenc(IOBuffer(take!(io)))
        @test TOA.field(doc) == field
        @test TOA.locate(doc,(3,1)) != TOA.locate(doc,(0,0))
        @test rank_map(doc,(0,0),(3,1)) == 1
    end
end

include("fenc_grids.jl")
