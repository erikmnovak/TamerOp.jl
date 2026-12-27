# A change of basis visible even though both spaces have dimension one.
@testset "Contractions supplied in cell coordinates" begin
    S = read_scc(IOBuffer("scc2020\n2\n1 2\n1 0 ; 1:-2 2\n1 0 ;\n0 0 ;\n");field=CM.QQField())
    steps = [(:x,2:3,2:2),(:y,1:1,1:2)]
    enc = encode(S; classifier=:collapse, contractions=steps, max_regions=1)
    empty!(steps)
    @test describe(enc.presentation).vertices == 4
    @test TOA.check_fenc(enc.presentation).valid
    @test TOA.cell_transport(enc,(3,2)) == (representative=(2,2), matrix=fill(1//2,1,1))
    @test TOA.structure_map(enc,(0,0),(1,0)) == fill(1,1,1)
    @test !describe(enc).materialized
    io = IOBuffer()
    write_fenc(io,enc)
    bytes = take!(io)
    write_fenc(io,S;classifier=:collapse,contractions=[(:x,2:3,2:2),(:y,1:1,1:2)])
    @test take!(io) == bytes
    doc = read_fenc(IOBuffer(bytes))
    @test TOA.cell_transport(doc,(3,2)) == TOA.cell_transport(enc,(3,2))
    @test TOA.cell_transport(doc,(1,2)).representative == (1,1)
    @test_throws ArgumentError TOA.cell_transport(doc,(0,2))
    @test_throws ArgumentError TOA.cell_transport(doc,(2,true))
    @test_throws ArgumentError encode(S;classifier=:collapse)
    @test_throws ArgumentError encode(S;classifier=:cuts,contractions=[])
    @test_throws ArgumentError encode(S;contractions=[])
    for invalid in ((:x,1:2,2:2),(:y,1:1,2:1),(:x,0:1,1:1),(:z,1:2,1:1))
        @test_throws ArgumentError write_fenc(io,S;classifier=:collapse,contractions=[invalid])
        @test position(io) == 0
    end
end

@testset "Realized joint partitions" begin
    files = JSON3.read(read(joinpath(@__DIR__,"..","fixtures","interop","fenc","examples.json"),String),Dict{String,String})
    saved(t) = encode(read_fenc(IOBuffer(t)))
    example(k) = saved(files[k*".fenc"])
    function check_pair(A,B,grades,n)
        joint = TOA.joint_encoding(A,B)
        @test TOA.check_joint_encoding(joint).valid
        @test FF.nvertices(common_poset(joint)) == n
        projections = projection_maps(joint)
        pi = encoding_map(joint)
        @test FF.nvertices(common_poset(common_refinement(A,B; realized=true))) == n
        translated = translated_modules(common_refinement(A,B,joint))
        for (original,projection,M) in ((A,projections.left,translated.left),(B,projections.right,translated.right))
            refined = TamerOp.EncodingResult(common_poset(joint),M,pi)
            io = IOBuffer()
            write_fenc(io,refined)
            reloaded = saved(String(take!(io)))
            for x in grades
                i = TOA.locate(pi,x)
                @test TOA.locate(projection,i) == TOA.locate(encoding_map(original),x)
                @test TOA.dim_at(original,x) == TOA.dim_at(M,i)
                @test TOA.locate(encoding_map(reloaded),x) == i
            end
        end
        return joint
    end
    cut(op) = saved("fenc\nfield Q\nparameters t\ntarget cells\nclassifier cuts\naxis t $op 0\ndiagram constant 1\n")
    a,b = cut(">="),cut(">")
    j = check_pair(a,b,[(-1,),(0,),(1,)],3)
    raw_joint = TOA.joint_encoding(encoding_map(a),encoding_map(b))
    @test TOA.check_joint_encoding(raw_joint).valid
    @test FF.nvertices(common_poset(raw_joint)) == 3
    @test [TOA.locate(encoding_map(j),(x,)) for x=-1:1] == [1,2,3]
    @test !describe(a).materialized && !describe(b).materialized
    @test_throws TOA.UnsupportedFenc TOA.joint_encoding(a,b;max_regions=2)
    @test_throws ArgumentError TOA.joint_encoding(a,example("basic/lattice"))
    p = example("product/regions")
    other = saved(replace(files["product/regions.fenc"], r"\bt\b"=>"z"))
    root = sqrt(TamerOp.ExactReals.AlgebraicReal(2))
    check_pair(p,other,[(0,),(6//5,),(root,)],3)
    mixed = saved("fenc product\nfield Q\nparameter t real [0,root[2](-2,0,1)] descending\ntarget cells\nclassifier cuts\naxis t < root[2](-2,0,1) <= 1\ndiagram constant 1\n")
    check_pair(p,mixed,[(0,),(1,),(6//5,),(root,)],3)
    q = example("finite/bridge")
    check_pair(q,coarsen(q),["p","q","r","s"],3)
    large = example("large/grid")
    @test_throws TOA.UnsupportedFenc TOA.joint_encoding(large,large;max_regions=3)
    @test !describe(large).materialized
end

@testset "Exact grades across box and Fenc classifiers" begin
    options = TOA.EncodingOptions(;backend=:pl_backend,field=CM.QQField())
    function boxes(us,d)
        encode(TOA.BoxUpset.(us),[TOA.BoxDownset(d)],ones(QQ,1,length(us)),options)
    end
    function reopened_box(b)
        io = IOBuffer()
        write_fenc(io,b)
        return encode(read_fenc(seekstart(io)))
    end
    for b in (boxes([[0.],[1.]],[3.]), boxes([[-0.],[0.],[1.]],[3.]),
              boxes([[-0.]],[0.]))
        for z in (b,reopened_box(b)), x in (-0.,0.,BigFloat(-0.0))
            @test rank_map(z,(x,),(x,)) == 1
        end
    end
    for stop in (0.,2.)
        b = boxes([[0.]],[stop])
        saved = reopened_box(b)
        @test EC.encoding_axes(b) == EC.encoding_axes(saved) == ([0.,stop],)
        for z in (b,saved,coarsen(saved))
            m = TamerOp.euler_signed_measure(z)
            @test only(m.axes) == [-1.,0.,stop+1]
            @test SM.surface_from_point_signed_measure(m) == [0,1,0]
        end
    end
    square = boxes([[0.,0.]],[1.,1.])
    cut = encode(read_fenc(IOBuffer("fenc\nfield Q\nparameters x y\ntarget cells\n" *
        "classifier cuts\naxis x >= root[2](-2,0,1)\naxis y\ndiagram constant 1\n")))
    for z in (square,reopened_box(square))
        @test TOA.dim_at(z,(0//1,0)) == 1
        @test rank_map(z,(0,0.),(1.,1)) == 1
        @test TOA.dim_at(z,(1+1//big(2)^60,0.)) == 0
        r = common_refinement(z,cut;realized=true)
        @test TOA.dim_at(TOA.translated_encodings(r).left,(0,0)) == 1
        @test TOA.check_encoding_equivalence(z,cut;mode=:pullback).status === :obstruction
    end
    interval = encode(read_fenc(IOBuffer("fenc product\nfield Q\nparameter t real (1,2)\n" *
        "target cells\nclassifier cuts\naxis t\ndiagram constant 1\n")))
    x = setprecision(BigFloat,384) do
        BigFloat(1)+BigFloat(2)^-300
    end
    setprecision(BigFloat,128) do
        for z in (interval,coarsen(interval))
            @test rank_map(z,(x,),(x,)) == rank_map(z,(x,),(x,);opts=OPT.InvariantOptions(strict=false)) == 1
            @test rank_map(z,(1,),(x,);opts=OPT.InvariantOptions(strict=false)) == 0
        end
    end
end

@testset "Rational diagrams with floating point witnesses" begin
    function rational_arrow(X)
        P = FF.ProductOfChainsPoset((2,))
        pi = EC.GridEncodingMap(P,([0.,1.],))
        M = MD.PModule{QQ}(P,[2,2],Dict((1,2)=>QQ.(X)))
        return RES.EncodingResult(P,M,pi)
    end
    equiv = TOA.check_encoding_equivalence
    a = rational_arrow([2. 2.; 2. 2.])
    b = rational_arrow([2. 2.; 2. 3.])
    # The exact products exceed the range of the supplied witness type.
    X = [1e308 0.; 0. 1e308]
    w = (bases=(X,X),)
    @test equiv(a,b;mode=:pullback,witness=w).status === :obstruction
    @test !equiv(a,b;witness=w).valid
    @test !TOA.check_coarsening(a,b;witness=(;w...,labels=[1,2])).valid
    @test_throws ArgumentError TOA.identification(a,b;witness=w)
    @test equiv(a,a;mode=:pullback,witness=w).valid
    # Products below the smallest Float64 must still distinguish unequal maps.
    Y = [1e-200 0.; 0. 1e-200]
    @test equiv(rational_arrow(Y),rational_arrow(2Y);mode=:pullback,witness=(bases=(Y,Y),)).status === :rejected

    s = 2.0^-14
    left = rational_arrow([1. 0.; 0. s^2])
    right = rational_arrow([1. 0.; 0. 1.])
    @test equiv(left,right;mode=:pullback).status === :rejected
    witness = (bases=([1. 0.; 0. s],[1. 0.; 0. inv(s)]),)
    @test equiv(left,right;mode=:pullback,witness).valid
    @test TOA.check_identification(TOA.identification(left,right;witness)).valid
end

@testset "Encoding and coarsening witnesses" begin
    source = "fenc finite\nfield Q\nvertices 2\nrelations chain\n"
    matrix(t) = "diagram matrices\ndimensions 1 1\nmaps 1\nmap 1 2\nmatrix constant $t\n"
    tab(t) = source * "target source\nclassifier identity\n" * matrix(t)
    doc(t) = read_fenc(IOBuffer(t))
    A,B = doc(tab(2)),doc(tab(3))
    equiv = TOA.check_encoding_equivalence
    basis(a,b) = (bases=[fill(a,1,1),fill(b,1,1)],)
    @test !equiv(A,B).valid
    @test equiv(A,B;witness=basis(2,3)).valid
    @test !equiv(A,B;witness=basis(3,2)).valid
    @test !equiv(A,B;witness=basis(0,0)).valid
    @test_throws ArgumentError equiv(A,B;throw=true)
    @test equiv(A,doc(replace(tab(2),"\n"=>"\r\n"));mode=:stored).valid
    @test !equiv(A,B;mode=:stored).valid
    reversed = doc(source * "target\nvertices 2\nrelations 1\n2 1\nclassifier table\nlabels 2 1\n" *
        replace(matrix(2),"map 1 2"=>"map 2 1"))
    @test equiv(A,reversed;witness=(labels=[2,1],)).valid
    @test !equiv(A,reversed).valid
    @test equiv(A,reversed;mode=:pullback).valid
    point = doc(source * "target\nvertices 1\nrelations 0\nclassifier table\nlabels 1 1\ndiagram constant 1\n")
    @test !equiv(A,point;mode=:pullback).valid
    @test equiv(A,point;mode=:pullback,witness=basis(2,1)).valid
    collapse = (;labels=[1,1],basis(2,1)...)
    @test TOA.check_coarsening(A,point;witness=collapse).valid
    @test !TOA.check_coarsening(A,point;witness=(labels=[1,1],)).valid
    @test !equiv(A,point;witness=collapse).valid
    original = encode(doc(tab(1)))
    @test TOA.check_coarsening(original,coarsen(original)).valid
    # No source comparison witnesses the target arrow between a and b.
    # Its scalar matters for the encoding, but is invisible on the source.
    left = doc(replace(source,"relations chain"=>"relations 0") *
        "target\nvertices 2\nrelations chain\nclassifier table\nlabels 1 2\n" * matrix(2))
    right = doc(replace(source,"relations chain"=>"relations 0") *
        "target\nvertices 2\nrelations chain\nclassifier table\nlabels 1 2\n" * matrix(3))
    @test !equiv(left,right).valid
    @test equiv(left,right;mode=:pullback).valid
    @test_throws TOA.UnsupportedFenc equiv(A,B;max_regions=1)
    files = JSON3.read(read(joinpath(@__DIR__,"..","fixtures","interop","fenc","examples.json"),String),Dict{String,String})
    lattice = files["basic/lattice.fenc"]
    c,d = doc(lattice),doc(replace(lattice,"> 2"=>">= 3"))
    @test !equiv(c,d;mode=:stored).valid
    @test equiv(c,d).valid
    @test !equiv(c,doc(replace(lattice,"Fp 3"=>"Fp 5"))).valid
    fringe = files["basic/fringe.fenc"]
    @test equiv(doc(fringe),doc(replace(fringe,"up(inside)"=>"up(inside,after)"));mode=:stored).valid
    @test !equiv(doc(fringe),doc(replace(fringe,"up(inside)"=>"up(before)"));mode=:stored).valid
    joins,explicit = doc(files["plane/joins.fenc"]),doc(files["plane/explicit.fenc"])
    @test equiv(joins,explicit;witness=(labels=[1,3,2,4,5],)).valid
    @test equiv(joins,explicit;mode=:pullback).valid
    regional = files["product/regions.fenc"]
    renamed = replace(regional,r"\bt\b"=>"z")
    @test equiv(doc(regional),doc(renamed);mode=:pullback).valid
    @test !equiv(doc(regional),doc(replace(renamed,"constant 2"=>"constant 1"));mode=:pullback).valid
    extra = files["finite/extra.fenc"]
    e,f = doc(extra),doc(replace(extra,"1 1 2"=>"1 1 3"))
    @test !equiv(e,f).valid
    @test equiv(e,f;mode=:pullback).valid
end

@testset "Queries on implicit encodings" begin
    files = JSON3.read(read(joinpath(@__DIR__,"..","fixtures","interop","fenc","examples.json"),String),Dict{String,String})
    saved(t) = encode(read_fenc(IOBuffer(t));max_regions=3)
    grid = saved(files["large/grid.fenc"])
    req = TOA.encoding_requirements(grid)
    @test req.source_cells == req.target_vertices == 200_000_000_000
    @test !req.within_limit && req.local_betti && req.coarsening == :constant_grid
    for v in (1,99999,200_000_000_000)
        x = TOA.encoding_representative(grid,v)
        @test TOA.locate(encoding_map(grid),x) == v
    end
    @test_throws ArgumentError TOA.encoding_representative(grid,false)
    @test betti_table(grid;vertices=[1,200_000_000_000],cache=SessionCache()) == [1 0]
    coarse = coarsen(grid)
    @test FF.nvertices(encoding_poset(coarse)) == 1
    @test TOA.check_coarsening(grid,coarse).valid
    @test TOA.check_encoding_equivalence(grid,coarse;mode=:pullback).valid
    @test !describe(grid).materialized
    io = IOBuffer()
    write_fenc(io,coarse)
    @test position(io) < 200
    @test rank_map(saved(String(take!(io))),(0,0),(999999,199999)) == 1
    extra = saved(files["finite/extra.fenc"])
    @test TOA.encoding_representative(extra,1) == "u"
    @test TOA.encoding_representative(extra,3) === nothing
    composed = saved("fenc finite\nfield Q\nvertices 100000000000\nrelations chain\ntarget\nvertices 3\nrelations chain\nclassifier table\nthrough 4\nlabels 1*99999999997 2..4\nlabels 1..3 3\ndiagram constant 1\n")
    @test TOA.encoding_representative(composed,3) == 99_999_999_999
    @test TOA.encoding_representative(composed,1) == 1
    finite_grid = saved("""
        fenc finite
        field Q
        vertices 200000000000
        relations grid 1000000 200000
        target
        vertices 2
        relations chain
        classifier table
        labels 1*100000000000 2*100000000000
        diagram constant 1
        """)
    tiny = TOA.joint_encoding(finite_grid,finite_grid;max_regions=2,max_cells=2)
    @test TOA.locate(encoding_map(tiny),100_000_000_001) == 2
    @test !describe(finite_grid).materialized
    many = saved("fenc lattice\nfield Q\nparameters t\ntarget cells\nclassifier cuts\naxis t range 1 1 20000\ndiagram constant 1\n")
    @test betti_table(many;vertices=1:300) == [1 zeros(Int,1,299)]
    @test !describe(many).materialized
end

@testset "Contracting a small rectangle" begin
    function rectangle(nx,ny,steps;limit=6)
        axis(n) = join((" >= $i" for i in 1:n-1))
        records = join(steps,"\n")
        read_fenc(IOBuffer("fenc\nfield Q\nparameters x y\ntarget image\nclassifier collapse\naxis x$(axis(nx))\naxis y$(axis(ny))\ncontracts $(length(steps))\n$records\ndiagram quotient\ngenerators 1\n1 1\nrelations 0\n");max_cells=limit)
    end
    # An independent graph calculation for every subset of the seven steps.
    cells = [(i,j) for i in 1:2 for j in 1:3]
    edges = [(i,j) for i in 1:6 for j in 1:6 if cells[j].-cells[i] in ((0,1),(1,0))]
    @test length(edges)==7
    for mask in 0:127
        steps = String[]
        labels = collect(1:6)
        reach = Matrix{Bool}(I,6,6)
        for (k,(i,j)) in enumerate(edges)
            reach[i,j] = true
            iszero(mask & (1 << (k-1))) && continue
            reach[j,i] = true
            a,b = cells[i]
            c,d = cells[j]
            push!(steps,(a==c ? "y" : "x")*" $a..$c $b..$d")
            lo,hi = minmax(labels[i],labels[j])
            replace!(labels,hi=>lo)
        end
        for k in 1:6, i in 1:6, j in 1:6
            reach[i,j] |= reach[i,k] && reach[k,j]
        end
        if any(reach[i,j] && reach[j,i] && labels[i]!=labels[j] for i in 1:6, j in 1:6)
            @test_throws ArgumentError rectangle(2,3,steps)
        else
            d = rectangle(2,3,steps)
            @test describe(d).vertices == length(unique(labels))
            @test all(TOA.cell_transport(d,cells[i]).representative == cells[labels[i]] for i in 1:6)
        end
    end
    tree = ["x 1..2 1..3","x 2..3 1..1","x 2..3 3..3","y 1..1 1..3","y 3..3 1..2"]
    @test_throws TOA.UnsupportedFenc rectangle(3,3,tree;limit=8)
    @test describe(rectangle(3,3,tree;limit=9)).vertices == 1
end
