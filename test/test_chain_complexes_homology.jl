using Test
using SparseArrays
using LinearAlgebra
import Base.Threads

# Included from test/runtests.jl; uses shared aliases (TO, FF, IR, DF, MD, QQ, ...).
const MCM = TamerOp.ModuleComplexes

with_fields(FIELDS_FULL) do field
Kc = CM.coeff_type(field)
@inline c(x) = CM.coerce(field, x)
@inline zmat(m, n) = CM.zeros(field, m, n)
@inline eye_mat(n) = CM.eye(field, n)

# helper: simple 1 times 1 fringe module on interval [a,b]
function interval_module(P::FF.FinitePoset, a::Int, b::Int)
    if !FF.leq(P, a, b)
        error("interval_module expects a <= b in the given poset; got a=$a, b=$b")
    end
    U = FF.principal_upset(P, a)
    D = FF.principal_downset(P, b)
    return FF.one_by_one_fringe(P, U, D, c(1); field=field)
# end interval_module
end
# A tiny helper: one-vertex poset module = just a vector space.
function one_vertex_module(dim::Int)
    P = chain_poset(1)
    return MD.PModule{Kc}(P, [dim], Dict{Tuple{Int,Int}, Matrix{Kc}}())
end

function scalar_morphism(M::MD.PModule{K}, a::Int) where {K}
    comps = Vector{Matrix{K}}(undef, M.Q.n)
    for v in 1:M.Q.n
        dv = M.dims[v]
        comps[v] = dv == 0 ? zmat(0, 0) : c(a) * eye_mat(dv)
    end
    return MD.PMorphism(M, M, comps)
end

function compose_morphism(g::MD.PMorphism{K}, f::MD.PMorphism{K}) where {K}
    @assert f.cod === g.dom
    n = f.dom.Q.n
    comps = [g.comps[v] * f.comps[v] for v in 1:n]
    return MD.PMorphism(f.dom, g.cod, comps)
end

@testset "Complex coefficient inference without differentials" begin
    d = SparseMatrixCSC{Kc,Int}[]
    dd = fill(spzeros(Kc, 0, 2), 1, 1)
    C = CC.CochainComplex(0, 0, [2], d)
    D = CC.DoubleComplex(0, 0, 0, 0, fill(2, 1, 1), dd, dd)
    for X in (C, D, CC.subquotient_data(zeros(Kc, 2, 0), zeros(Kc, 2, 0)))
        @test hasproperty(X, :field)
        @test !(:field in fieldnames(typeof(X)))
        @test FF.field(X) == X.field == field
    end
    @test_throws MethodError CC.CochainComplex(0, 0, [2], d; field)
    @test_throws MethodError CC.DoubleComplex(0, 0, 0, 0, fill(2, 1, 1), dd, dd; field)
end

@testset "Homological algebra edge cases on finite posets" begin
    # One-point poset: incidence algebra is just the base field.
    P1 = chain_poset(1)
    S = IR.pmodule_from_fringe(one_by_one_fringe(
        P1,
        FF.principal_upset(P1, 1),
        FF.principal_downset(P1, 1);
        field=field,
    ))

    E = DF.Ext(S, S, TO.DerivedFunctorOptions(maxdeg=3))
    @test TO.dim(E, 0) == 1
    @test all(TO.dim(E, t) == 0 for t in 1:3)

    T = DF.Tor(S, S, TO.DerivedFunctorOptions(maxdeg=3))
    @test TO.dim(T, 0) == 1
    @test all(TO.dim(T, t) == 0 for t in 1:3)

    # Zero module: Ext and Tor should vanish in all degrees.
    Z = MD.PModule{Kc}(P1, [0], Dict{Tuple{Int,Int}, Matrix{Kc}}())

    EZS = DF.Ext(Z, S, TO.DerivedFunctorOptions(maxdeg=2))
    ESZ = DF.Ext(S, Z, TO.DerivedFunctorOptions(maxdeg=2))
    EZZ = DF.Ext(Z, Z, TO.DerivedFunctorOptions(maxdeg=2))
    @test all(TO.dim(EZS, t) == 0 for t in 0:2)
    @test all(TO.dim(ESZ, t) == 0 for t in 0:2)
    @test all(TO.dim(EZZ, t) == 0 for t in 0:2)

    TZS = DF.Tor(Z, S, TO.DerivedFunctorOptions(maxdeg=2))
    TSZ = DF.Tor(S, Z, TO.DerivedFunctorOptions(maxdeg=2))
    TZZ = DF.Tor(Z, Z, TO.DerivedFunctorOptions(maxdeg=2))
    @test all(TO.dim(TZS, t) == 0 for t in 0:2)
    @test all(TO.dim(TSZ, t) == 0 for t in 0:2)
    @test all(TO.dim(TZZ, t) == 0 for t in 0:2)

    # Disconnected poset: Ext between components should vanish.
    P = disjoint_two_chains_poset(2, 2)  # vertices {1,2} and {3,4} are separate components
    S1 = IR.pmodule_from_fringe(one_by_one_fringe(
        P,
        FF.principal_upset(P, 1),
        FF.principal_downset(P, 1);
        field=field,
    ))
    S3 = IR.pmodule_from_fringe(one_by_one_fringe(
        P,
        FF.principal_upset(P, 3),
        FF.principal_downset(P, 3);
        field=field,
    ))
    E13 = DF.Ext(S1, S3, TO.DerivedFunctorOptions(maxdeg=2))
    @test all(TO.dim(E13, t) == 0 for t in 0:2)

    # Cross-check: Ext computed via projectives vs via injectives agree on dimensions.
    Pd = diamond_poset()
    A = IR.pmodule_from_fringe(one_by_one_fringe(
        Pd,
        FF.principal_upset(Pd, 1),
        FF.principal_downset(Pd, 1);
        field=field,
    ))
    B = IR.pmodule_from_fringe(one_by_one_fringe(
        Pd,
        FF.principal_upset(Pd, 4),
        FF.principal_downset(Pd, 4);
        field=field,
    ))

    Eproj = DF.Ext(A, B, TO.DerivedFunctorOptions(maxdeg=2))
    resBinj = DF.injective_resolution(B, TO.ResolutionOptions(maxlen=3))
    Einj = TO.ExtInjective(A, resBinj)

    @test [TO.dim(Eproj, t) for t in 0:2] == [TO.dim(Einj, t) for t in 0:2]
end

@testset "ChainComplexes homology_data and homology_coordinates by hand" begin
    # ----------------
    # Circle: C1=k, C0=k, d1=0
    # ----------------
    d1 = zeros(Kc, 1, 1)      # C1 -> C0
    d0 = zeros(Kc, 0, 1)      # C0 -> 0
    d2 = zeros(Kc, 1, 0)      # 0  -> C1

    H1 = CC.homology_data(d2, d1, 1)
    @test H1.dimH == 1

    H0 = CC.homology_data(d1, d0, 0)
    @test H0.dimH == 1

    # coordinate sanity on the chosen basis representative
    coords = CC.homology_coordinates(H1, H1.Hrep[:, 1])
    @test coords == reshape(Kc[1], 1, 1)

    # ----------------
    # Interval: C1=k, C0=k^2, d1 = [ -1; 1 ]
    # ----------------
    d1_int = reshape(Kc[-1, 1], 2, 1)
    d0_int = zeros(Kc, 0, 2)
    d2_int = zeros(Kc, 1, 0)

    H1_int = CC.homology_data(d2_int, d1_int, 1)
    @test H1_int.dimH == 0

    H0_int = CC.homology_data(d1_int, d0_int, 0)
    @test H0_int.dimH == 1

    # any nonzero vector in C1 is not a cycle since d1_int is injective
    @test_throws ErrorException CC.homology_coordinates(H1_int, reshape(Kc[1], 1, 1))

    # boundary class should map to 0 in H0
    b = H0_int.B[:, 1]
    c0 = CC.homology_coordinates(H0_int, b)
    zero_class = zeros(Kc, H0_int.dimH, 1)
    @test c0 == zero_class

    # ----------------
    # Filled triangle: C2=k, C1=k^3, C0=k^3
    # edge basis: e01,e02,e12; vertex basis: v0,v1,v2; face basis: f012
    # d2(f) = e12 - e02 + e01 => column [1,-1,1]
    # d1 columns are boundary of edges:
    #   e01 -> v1 - v0  => [-1, 1, 0]
    #   e02 -> v2 - v0  => [-1, 0, 1]
    #   e12 -> v2 - v1  => [ 0,-1, 1]
    # ----------------
    d2_tri = reshape(Kc[1, -1, 1], 3, 1)
    d1_tri = Kc[
        -1  -1   0;
         1   0  -1;
         0   1   1
    ]
    d0_tri = zeros(Kc, 0, 3)

    H2_tri = CC.homology_data(zeros(Kc, 1, 0), d2_tri, 2)
    @test H2_tri.dimH == 0

    H1_tri = CC.homology_data(d2_tri, d1_tri, 1)
    @test H1_tri.dimH == 0

    H0_tri = CC.homology_data(d1_tri, d0_tri, 0)
    @test H0_tri.dimH == 1
end

@testset "ChainComplexes: shift and extend_range" begin
    # Cochain complex C: degrees 0..1, zero differential, dims 1 in each degree.
    d0 = spzeros(Kc, 1, 1)
    C = CC.CochainComplex{Kc}(0, 1, [1, 1], [d0])

    @test CC.cohomology_data(C, 0).dimH == 1
    @test CC.cohomology_data(C, 1).dimH == 1
    H_all = CC.cohomology_data(C)
    @test length(H_all) == 2
    @test [h.dimH for h in H_all] == [1, 1]

    # Shift by +2: (C[2])^t = C^{t+2}
    Cs = CC.shift(C, 2)
    @test Cs.tmin == -2
    @test Cs.tmax == -1
    @test CC.cohomology_data(Cs, -2).dimH == 1
    @test CC.cohomology_data(Cs, -1).dimH == 1

    # Extend range should not change cohomology in the original degrees.
    Ce = CC.extend_range(C, -3, 4)
    @test CC.cohomology_data(Ce, 0).dimH == 1
    @test CC.cohomology_data(Ce, 1).dimH == 1
end

@testset "ChainComplexes: zero-boundary and full-boundary fast paths" begin
    # Zero differential: H^t = Z^t with identity coordinate basis.
    d0 = spzeros(Kc, 2, 2)
    C0 = CC.CochainComplex{Kc}(0, 1, [2, 2], [d0])
    H0 = CC.cohomology_data(C0, 0)
    @test H0.dimB == 0
    @test H0.dimH == 2
    @test H0.Hrep == H0.K
    @test H0.Bfull == Matrix{Kc}(I, 2, 2)

    # Full boundaries: H^1 = 0 and the returned basis data stays square/consistent.
    d1 = sparse(Matrix{Kc}(I, 2, 2))
    C1 = CC.CochainComplex{Kc}(0, 1, [2, 2], [d1])
    H1 = CC.cohomology_data(C1, 1)
    @test H1.dimZ == 2
    @test H1.dimB == 2
    @test H1.dimH == 0
    @test size(H1.Bfull) == (2, 2)
    @test size(H1.Hrep) == (2, 0)

    Hh = CC.homology_data(spzeros(Kc, 2, 0), Matrix{Kc}(I, 2, 2), 0)
    @test Hh.dimB == 0
    @test Hh.dimH == 0
    @test size(Hh.Bfull) == (0, 0)
end

@testset "ChainComplexes: extend_to_basis yields invertible completion" begin
    C = Kc[
        c(1)  c(0)  c(1);
        c(0)  c(1)  c(1);
        c(1)  c(1)  c(2);
        c(0)  c(0)  c(0);
        c(1)  c(0)  c(1)
    ]
    B = FL.extend_to_basis(C)
    @test size(B) == (5, 5)
    @test FL.rank(B) == 5
    @test FL.rank(B[:, 1:FL.rank(C)]) == FL.rank(C)
end

@testset "A58 pivot-only basis completion and right inverse oracles" begin
    s = one(Kc)
    C = Kc[s 0; 0 s; s s; 0 0]
    for complete in (FL.extend_to_basis, FL.extend_to_basis_from_basis)
        B = complete(C)
        @test size(B) == (4, 4)
        @test FL.rank(B) == 4
        @test FL.rank(hcat(B[:, 1:2], C)) == 2
        @test B * FL.solve_fullcolumn(B, C) == C
    end
    @test FL.extend_to_basis_from_basis(C)[:, 1:2] == C

    Q = Kc[s 0 1; 0 1 0]
    abelian = TamerOp.AbelianCategories
    for storage in (identity, sparse)
        @test abelian._unit_columns(storage(Kc[1 0; 0 0])) == [1, 0]
        @test abelian._unit_columns(storage(Kc[1 0; 1 0])) === nothing
    end
    for A in (Q, sparse(Q))
        R = FL.right_inverse(A)
        @test size(R) == (3, 2)
        @test A * R == CM.eye(field, 2)
    end
    @test size(FL.right_inverse(zeros(Kc, 0, 3))) == (3, 0)
    @test_throws ErrorException FL.right_inverse(Kc[1 0; 0 0])

    # Augmented solve rows must be normalized.
    A = Kc[s 0; s s; 0 0]
    X = Kc[1 -1; -1 1]
    Y = A * X
    @test FL.solve_particular(A, Y) == X
    bad = copy(Y)
    bad[3, 2] = one(Kc)
    @test_throws FL.InconsistentSystem FL.solve_particular(A, bad)
end

@testset "ChainComplexes: fused diff summary and lazy cohomology representatives" begin
    A_dense = Kc[
        c(1) c(2) c(0);
        c(0) c(1) c(1)
    ]
    A_sparse = sparse(A_dense)

    sum_dense = FL._kernel_image_summary(A_dense)
    @test sum_dense.rank == size(FL.colspace(A_dense), 2)
    @test sum_dense.ker == Matrix{Kc}(FL.nullspace(A_dense))
    @test sum_dense.img == Matrix{Kc}(FL.colspace(A_dense))

    sum_sparse = FL._kernel_image_summary(A_sparse)
    @test sum_sparse.rank == size(FL.colspace(A_sparse), 2)
    @test sum_sparse.ker == Matrix{Kc}(FL.nullspace(A_sparse))
    @test sum_sparse.img == Matrix{Kc}(FL.colspace(A_sparse))

    Azero = spzeros(Kc, 3, 4)
    szero = CC._diff_summary(Azero)
    @test szero.rank == 0
    @test szero.ker == Matrix{Kc}(I, 4, 4)
    @test szero.img == zeros(Kc, 3, 0)

    d0 = sparse(reshape(Kc[c(1), c(0)], 2, 1))
    d1 = spzeros(Kc, 1, 2)
    Ccoh = CC.CochainComplex{Kc}(0, 2, [1, 2, 1], [d0, d1])
    H1deg = CC.cohomology_data(Ccoh, 1)

    @test H1deg.dimZ == 2
    @test H1deg.dimB == 1
    @test H1deg.dimH == 1
    @test H1deg.K * H1deg.Cx == H1deg.B
    @test size(H1deg.Cx, 2) == H1deg.dimB
    @test FL.rank(H1deg.Cx) == H1deg.dimB
    @test H1deg.quotient.choice.completion === nothing
    @test H1deg.quotient.choice.representatives === nothing

    Hall = CC.cohomology_data(Ccoh)
    H1 = Hall[2]
    @test H1.quotient.choice.completion === nothing
    @test H1.quotient.choice.representatives === nothing

    reps = CC.basis(H1)
    @test size(reps) == (2, 1)
    @test H1.quotient.choice.selection !== nothing
    @test H1.quotient.choice.completion === nothing
    @test H1.quotient.choice.representatives !== nothing
    @test CC.representatives(H1) == reps
    @test H1deg.Hrep == reps

    bd_next = sparse(reshape(Kc[c(1), c(0)], 2, 1))
    bd_curr = spzeros(Kc, 1, 2)
    Hh = CC.homology_data(bd_next, bd_curr, 1)
    @test Hh.dimZ == 2
    @test Hh.dimB == 1
    @test Hh.dimH == 1
    @test Hh.Z * Hh.Cx == Hh.B
    @test size(Hh.Cx, 2) == Hh.dimB
    @test FL.rank(Hh.Cx) == Hh.dimB
    @test Hh.quotient.choice.completion === nothing
    @test Hh.quotient.choice.representatives === nothing

    hrep = CC.basis(Hh)
    @test size(hrep) == (2, 1)
    @test Hh.quotient.choice.selection !== nothing
    @test Hh.quotient.choice.completion === nothing
    @test Hh.quotient.choice.representatives !== nothing
    @test CC.representatives(Hh) == hrep
end

@testset "maxdeg_of_complex helpers" begin
    C = CC.CochainComplex{Kc}(-1, 2, [1, 1, 1, 1], [spzeros(Kc, 1, 1), spzeros(Kc, 1, 1), spzeros(Kc, 1, 1)])
    @test CC.maxdeg_of_complex(C) == 2

    dims = ones(Int, 2, 4)
    dv = Array{SparseMatrixCSC{Kc,Int},2}(undef, 2, 4)
    dh = Array{SparseMatrixCSC{Kc,Int},2}(undef, 2, 4)
    for i in 1:2, j in 1:4
        dv[i, j] = spzeros(Kc, 1, 1)
        dh[i, j] = spzeros(Kc, 1, 1)
    end
    DC = CC.DoubleComplex{Kc}(0, 1, -1, 2, dims, dv, dh)
    @test CC.maxdeg_of_complex(DC) == 3
end

@testset "ChainComplexes: induced_map_on_cohomology for zero-differential complexes" begin
    # Complexes concentrated in degree 0.
    C = CC.CochainComplex{Kc}(0, 0, [2], SparseMatrixCSC{Kc,Int}[])
    D = CC.CochainComplex{Kc}(0, 0, [3], SparseMatrixCSC{Kc,Int}[])

    HC = CC.cohomology_data(C, 0)
    HD = CC.cohomology_data(D, 0)

    # A concrete linear map f: C^0 -> D^0
    f = sparse([1,2], [1,2], [c(1), c(1)], 3, 2)
    fH = CC.induced_map_on_cohomology(HC, HD, f)

    # Since differentials are zero, cohomology equals the underlying vector space.
    @test Matrix(fH) == Matrix(f)

    z = spzeros(Kc, 3, 2)
    zH = CC.induced_map_on_cohomology(HC, HD, z)
    
    @test count(!iszero, zH) == 0

    # Batched coordinates preserve the chosen representative basis.
    @test CC.cohomology_coordinates(HC, HC.Hrep) == Matrix{Kc}(I, HC.dimH, HC.dimH)
end

@testset "ChainComplexes: homology_coordinates and induced_map_on_homology batch over columns" begin
    d1 = reshape(Kc[-1, 1], 2, 1)
    d0 = zeros(Kc, 0, 2)
    H0 = CC.homology_data(d1, d0, 0)
    @test H0.dimH == 1

    reps = H0.Hrep
    coords = CC.homology_coordinates(H0, reps)
    @test coords == Matrix{Kc}(I, H0.dimH, H0.dimH)

    id0 = sparse([1, 2], [1, 2], [one(Kc), one(Kc)], 2, 2)
    Hid = CC.induced_map_on_homology(H0, H0, id0)
    @test Hid == Matrix{Kc}(I, H0.dimH, H0.dimH)
end

@testset "ModuleCochainComplex accepts FringeModule inputs (auto-convert via pmodule_from_fringe)" begin
    # Use a chain poset so the interval-style up/down sets intersect in a predictable way.
    P = chain_poset(5)
    n = P.n
    a, b = 2, 4

    # These are the same style as the helper interval_module in this file.
    U = BitVector([i <= b for i in 1:n])
    D = BitVector([i >= a for i in 1:n])

    H = TO.one_by_one_fringe(P, U, D, c(1); field=field)
    M = IR.pmodule_from_fringe(H)

    C_from_fringe = TO.ModuleCochainComplex([H], TO.PMorphism[]; tmin = 0)
    C_from_pmodule = TO.ModuleCochainComplex([M], TO.PMorphism[]; tmin = 0)

    @test C_from_fringe.tmin == 0
    @test C_from_fringe.tmax == 0
    @test length(C_from_fringe.terms) == 1
    @test CM.coeff_type(C_from_fringe.terms[1].field) == Kc

    # The internal converted term should match explicit conversion.
    @test C_from_fringe.terms[1].dims == C_from_pmodule.terms[1].dims
    @test C_from_fringe.terms[1].edge_maps == C_from_pmodule.terms[1].edge_maps
end

@testset "RHom stalk coordinates agree with explicit Hom maps in both orders" begin
    P = chain_poset(2)
    module_with_arrow(D) = MD.PModule{Kc}(P, [size(D,2), size(D,1)], Dict((1,2) => D))
    # Both resolutions have two copies of the same summand in each degree.
    M = module_with_arrow(zmat(0,2))
    N = module_with_arrow(zmat(2,0))
    D = Kc[1 1; 0 0]
    A, B = module_with_arrow(D), module_with_arrow(eye_mat(3))
    W = Kc[1 1; 0 1; 1 2]
    f = MD.PMorphism(A, B, [W*D, W])
    C = MCM.ModuleCochainComplex([A, B], [f]; tmin=-1)
    Ires = DF.injective_resolution(N, TO.ResolutionOptions(maxlen=1))
    Pres = DF.projective_resolution(M, TO.ResolutionOptions(maxlen=1))
    R = MCM.RHomComplex(C, N; maxlen=1, resN=Ires, threads=false)
    S = MCM.RHomComplex(M, C; maxlen=1, resM=Pres, threads=true)
    @test MCM.source_module(S) === M && MCM.target_module(S) === C
    @test CC.describe(S).provenance.model == :projective_rhom
    @test R.tot.tmin == 0 && S.tot.tmin == -1
    for model in (R,S)
        @test MCM.check_rhom_complex(model; throw=true).valid
        @test CC.check_bicomplex(model.DC; throw=true).valid
    end
    # Recover coordinates independently from the basis of the naturality
    # equations. Columns record images of generators, rows record functionals.
    evaluate(H, v, dual) = hcat([vec(dual ? transpose(h.comps[v]) : h.comps[v])
                                for h in DF.basis(H)]...)
    U = [DF.Hom(X,Y) for X in (B,A), Y in Ires.Emods]
    V = [DF.Hom(X,Y) for X in Pres.Pmods, Y in (A,B)]
    J = [evaluate(U[i,j], 3-j, true) for i in 1:2, j in 1:2]
    L = [evaluate(V[i,j], i, false) for i in 1:2, j in 1:2]
    for T in (J..., L...)
        @test size(T,1) == size(T,2) == TamerOp.FieldLinAlg.rank(T)
    end
    for i in 1:2
        sign = i == 1 ? c(1) : c(-1)
        @test R.DC.dv[i,1]*J[i,1] == J[i,2]*DF._postcompose_matrix(U[i,2], U[i,1], only(Ires.d_mor))
        @test R.DC.dh[1,i]*J[1,i] == sign*J[2,i]*DF._precompose_matrix(U[2,i], U[1,i], f)
        @test S.DC.dh[1,i]*L[1,i] == L[2,i]*DF._precompose_matrix(V[2,i], V[1,i], only(Pres.d_mor))
        @test S.DC.dv[i,1]*L[i,1] == sign*L[i,2]*DF._postcompose_matrix(V[i,2], V[i,1], f)
    end
    @test CC.cohomology_dims(R.tot) == [0,2,2]
    @test CC.cohomology_dims(S.tot) == [2,2,0]
    # Compare the injective calculation with the dual of derived tensor.
    T = MCM.DerivedTensorComplex(MD.pointwise_dual(N), C; maxlen=1)
    @test T.tot.dims == reverse(R.tot.dims)
    @test all(R.tot.d[i] == transpose(T.tot.d[3-i]) for i in 1:2)
    @test S.tot.d == MCM.RHom(M,C; maxlen=1, threads=false).d
    @test_throws ArgumentError MCM.RHomComplex(M, C; maxlen=0, resM=Pres)
    @test_throws ArgumentError MCM.RHomComplex(N, C; maxlen=1, resM=Pres)
    @test_throws ArgumentError MCM.RHomComplex(M, C; maxlen=-1)
    # The stalk differential and its coefficient matrix must agree.
    bad = DF.projective_resolution(M, TO.ResolutionOptions(maxlen=1))
    fill!(nonzeros(only(bad.d_mat)), c(0))
    @test_throws ArgumentError MCM.RHomComplex(M, C; maxlen=1, resM=bad)

    # The coefficient of I3 -> I2 is read at 2. Changing just the
    # component at 1 preserves the augmentation equation but breaks naturality.
    S3 = IR.pmodule_from_fringe(interval_module(chain_poset(3),3,3))
    badI = DF.injective_resolution(S3, TO.ResolutionOptions(maxlen=1))
    d = only(badI.d_mor)
    badI.d_mor[1] = MD.PMorphism(d.dom, d.cod, [zmat(1,1),eye_mat(1),zmat(0,1)])
    C3 = MCM.ModuleCochainComplex([S3], MD.PMorphism[])
    @test_throws ErrorException MCM.RHomComplex(C3, S3; maxlen=1, resN=badI)
end

@testset "RHom maps in positive Ext degree with repeated summands" begin
    P = chain_poset(2)
    simple_copies(a,b) = MD.PModule{Kc}(P, [a,b], Dict((1,2) => zmat(b,a)))
    M2, M3 = simple_copies(2,0), simple_copies(3,0)
    N2, N3 = simple_copies(0,2), simple_copies(0,3)
    W = Kc[1 1; 0 1; 1 2]
    f = MD.PMorphism(M2,M3,[W,zmat(0,0)])
    g = MD.PMorphism(N2,N3,[zmat(0,0),W])
    concentrate(X) = MCM.ModuleCochainComplex([X], MD.PMorphism[]; tmin=-2)
    A2, A3 = concentrate(M2), concentrate(M3)
    B2, B3 = concentrate(N2), concentrate(N3)
    F = MCM.ModuleCochainMap(A2,A3,[f])
    G = MCM.ModuleCochainMap(B2,B3,[g])

    # Ext^1(S_1, S_2) has dimension one. Repeating the simples gives
    # matrices with one column per projective or one row per injective.
    hc = DF.HomSystemCache{Kc}()
    ext(X,Y) = MCM.hyperExt(X,Y; maxlen=1, cache=hc)
    p22, p32, p23 = ext(M2,B2), ext(M3,B2), ext(M2,B3)
    i22, i32, i23 = ext(A2,N2), ext(A3,N2), ext(A2,N3)
    E = eye_mat(2)
    @test MCM.hyperExt_map_first(f,p22,p32; t=-1,cache=hc) == kron(transpose(W),E)
    @test MCM.hyperExt_map_second(G,p22,p23; t=-1,cache=hc) == kron(E,W)
    @test MCM.hyperExt_map_first(F,i22,i32; t=3,cache=hc) == kron(E,transpose(W))
    @test MCM.hyperExt_map_second(g,i22,i23; t=3,cache=hc) == kron(W,E)
    @test MCM.rhom_map_second(G,M2; maxlen=1,threads=false).maps ==
          MCM.rhom_map_second(G,p22.R,p23.R; threads=true).maps
    @test_throws ArgumentError MCM.rhom_map_first(f,p22.R,p32.R)
    @test_throws ArgumentError MCM.rhom_map_second(G,p23.R,p22.R)
    @test isempty(hc.hom)
    @test ext(M2,B2) === p22
    @test ext(A2,N2) === i22
    copyres = DF.projective_resolution(simple_copies(2,0), TO.ResolutionOptions(maxlen=1))
    copy22 = MCM.RHomComplex(M2,B2; maxlen=1,resM=copyres)
    @test MCM.rhom_map_first(f,p32.R,copy22).maps == MCM.rhom_map_first(f,p32.R,p22.R).maps
    for (H,t) in ((p22,-1), (i22,3))
        x = Kc[1,0,1,2]
        @test MCM.coordinates(H,t,MCM.representative(H,t,x)) == x
    end
    DF.clear_hom_system_cache!(hc)
    @test isempty(hc.derived)
    results = fetch.([Threads.@spawn ext(M2,B2) for _ in 1:4])
    @test all(H -> H === first(results), results)
    @test first(results).R.res !== p22.R.res
    truncated = MCM.hyperExt(M2,B2; maxlen=0)
    @test isempty(MCM.degree_range(truncated))
    @test_throws ArgumentError MCM.dim(truncated,-2)

    sc = CM.SessionCache()
    enc = TO.Results.EncodedComplexResult(P,B2,nothing)
    total = TO.rhom(M2,B2; maxlen=1,cache=sc)
    @test TO.hyperext(M2,B2; maxlen=1,cache=sc).R.tot === total
    @test TO.rhom(M2,enc; maxlen=1,cache=sc).d == total.d
    @test MCM.dim(TO.hyperext(M2,enc; maxlen=1,cache=sc),-1) == 4
    @test MCM.dim(TO.hyperext(interval_module(P,1,1),B2; maxlen=1),-1) == 2
end

@testset "Module complexes / hyperExt / hyperTor" begin
    same_blocks(A, B) = size(A) == size(B) && all(a == b for (a, b) in zip(A, B))

    # --------------------------
    # 1) hyperExt agrees with Ext for degree-0 complex
    # --------------------------

    # Build the 3-element chain poset: 1 <= 2 <= 3.
    P = FF.FinitePoset([i <= j for i in 1:3, j in 1:3])
    Mf = interval_module(P,1,2)
    Nf = interval_module(P,2,3)
    M = IR.pmodule_from_fringe(Mf)
    N = IR.pmodule_from_fringe(Nf)

    C0 = TO.ModuleCochainComplex([M], TO.PMorphism[]; tmin=0)
    maxdeg = 2
    E = DF.Ext(M, N, TO.DerivedFunctorOptions(maxdeg=maxdeg, model=:injective))
    H = TO.hyperExt(C0, Nf; maxlen=maxdeg)
    Hp = TO.hyperExt(M, TO.ModuleCochainComplex([N], TO.PMorphism[]); maxlen=maxdeg)
    # 0 -> P_3 -> P_1 -> I[1,2] -> 0 and Hom(P_i,N)=N(i)
    # give Hom=0, Ext^1=k, and no higher Ext, over every field.
    @test [DF.dim(E, t) for t in 0:maxdeg] == [0, 1, 0]
    @test [MCM.dim(H, t) for t in 0:maxdeg] == [0, 1, 0]

    # Graded-space interface sanity checks: HyperExtSpace
    rH = MCM.degree_range(H)
    if !isempty(rH)
        @test MCM.dim(H, first(rH) - 1) == 0
        @test MCM.dim(H, last(rH) + 1) == 0
        for t in rH
            d = MCM.dim(H, t)
            B = MCM.basis(H, t)
            @test length(B) == d
            if d > 0
                coords = zeros(Kc, d)
                coords[1] = c(1)
                z = MCM.representative(H, t, coords)
                coords2 = MCM.coordinates(H, t, z)
                @test coords2 == coords
            end
        end
    end


    for t in 0:maxdeg
        @test DF.dim(E,t) == MCM.dim(H,t) == MCM.dim(Hp,t)
    end

    if Threads.nthreads() > 1
        H_serial = TO.hyperExt(C0, Nf; maxlen = maxdeg, threads = false)
        H_thread = TO.hyperExt(C0, Nf; maxlen = maxdeg, threads = true)
        @test MCM.dim(H_serial, 0) == MCM.dim(H_thread, 0)
        @test MCM.dim(H_serial, 1) == MCM.dim(H_thread, 1)
        @test MCM.dim(H_serial, 2) == MCM.dim(H_thread, 2)
    end

    # --------------------------
    # 2) mapping cone of id is acyclic in module cohomology
    # --------------------------
    idM = IR.id_morphism(M)
    f = TO.ModuleCochainMap(C0,C0,[idM]; tmin=0, tmax=0)
    Cone = TO.mapping_cone(f)

    for t in Cone.tmin:Cone.tmax
        Ht = TO.cohomology_module(Cone,t)
        @test all(d == 0 for d in Ht.dims)
    end

    # --------------------------
    # 3) RHom functoriality: (g circ f)^* = f^* circ g^*
    # --------------------------
    # scaling endomorphisms
    function scale(M::MD.PModule{K}, a::Int) where {K}
        comps = Matrix{K}[]
        for u in 1:M.Q.n
            d = M.dims[u]
            push!(comps, c(a) * eye_mat(d))
        end
        return MD.PMorphism(M,M,comps)
    end
    scale(H::FF.FringeModule{K}, a::Int) where {K} = scale(IR.pmodule_from_fringe(H), a)

    fM = scale(M,2)
    gM = scale(M,3)
    gfM = scale(M,6)

    C1 = TO.ModuleCochainComplex([M], TO.PMorphism[]; tmin=0)
    C2 = TO.ModuleCochainComplex([M], TO.PMorphism[]; tmin=0)

    fmap = TO.ModuleCochainMap(C0,C1,[fM]; tmin=0, tmax=0)
    gmap = TO.ModuleCochainMap(C1,C2,[gM]; tmin=0, tmax=0)
    gfmap = TO.ModuleCochainMap(C0,C2,[gfM]; tmin=0, tmax=0)

    resN = DF.injective_resolution(N, TO.ResolutionOptions(maxlen=maxdeg))
    R0 = TO.RHomComplex(C0,N; maxlen=maxdeg, resN=resN)
    R1 = TO.RHomComplex(C1,N; maxlen=maxdeg, resN=resN)
    R2 = TO.RHomComplex(C2,N; maxlen=maxdeg, resN=resN)

    # Every summand contributes one dual stalk, in the resolution's order.
    @test size(R0.offsets) == (1, maxdeg + 1)
    for j in eachindex(resN.gens)
        @test R0.offsets[1, j] == cumsum([0; M.dims[resN.gens[j]]])
    end

    # Cache parity for Hom-system reuse in RHom builders.
    hcache = DF.HomSystemCache{Kc}()
    R0_cached1 = TO.RHomComplex(C0, N; maxlen=maxdeg, resN=resN, cache=hcache, threads=false)
    R0_cached2 = TO.RHomComplex(C0, N; maxlen=maxdeg, resN=resN, cache=hcache, threads=false)
    @test R0_cached1.tot.dims == R0.tot.dims
    @test same_blocks(R0_cached1.tot.d, R0.tot.d)
    @test same_blocks(R0_cached2.tot.d, R0.tot.d)
    @test R0_cached1 === R0_cached2

    Hc1 = DF.hom_with_cache(M, resN.Emods[1]; cache=hcache)
    Hc2 = DF.hom_with_cache(M, resN.Emods[1]; cache=hcache)
    @test Hc1 === Hc2
    DF.clear_hom_system_cache!(hcache)
    Hc3 = DF.hom_with_cache(M, resN.Emods[1]; cache=hcache)
    @test Hc3 !== Hc1

    rf_uncached = TO.rhom_map_first(fmap, N; maxlen=maxdeg, resN=resN, threads=false)
    rf_cached = TO.rhom_map_first(fmap, N; maxlen=maxdeg, resN=resN, cache=hcache, threads=false)
    @test same_blocks(rf_cached.maps, rf_uncached.maps)

    if Threads.nthreads() > 1
        R0_cached_thread = TO.RHomComplex(C0, N; maxlen=maxdeg, resN=resN, cache=hcache, threads=true)
        @test R0_cached_thread.tot.dims == R0_cached1.tot.dims
        @test same_blocks(R0_cached_thread.tot.d, R0_cached1.tot.d)

        rf_cached_thread = TO.rhom_map_first(fmap, N; maxlen=maxdeg, resN=resN, cache=hcache, threads=true)
        @test same_blocks(rf_cached_thread.maps, rf_cached.maps)
    end

    # We test cone-level functoriality indirectly: induced cohomology maps compose.
    hf = TO.induced_map_on_cohomology_modules(fmap,0)
    hg = TO.induced_map_on_cohomology_modules(gmap,0)
    hgf = TO.induced_map_on_cohomology_modules(gfmap,0)

    for u in 1:M.Q.n
        @test hf.comps[u] == c(2) * eye_mat(M.dims[u])
        @test hg.comps[u] == c(3) * eye_mat(M.dims[u])
        @test hgf.comps[u] == c(6) * eye_mat(M.dims[u])
        @test hgf.comps[u] == hg.comps[u]*hf.comps[u]
    end

    # --------------------------
    # 4) hyperTor agrees with Tor for degree-0 complex
    # --------------------------
    Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)))

    # The right representable at 2 evaluates a left module at vertex 2.
    # Consequently Tor_0(Rop,M)=M(2)=k and all higher Tor vanishes.
    Rop = interval_module(Pop, 2, 1)

    RopP = IR.pmodule_from_fringe(Rop)
    Tplain = DF.Tor(RopP, M, TO.DerivedFunctorOptions(maxdeg=maxdeg))
    HT = TO.hyperTor(Rop,C0; maxlen=maxdeg)
    @test [DF.dim(Tplain, s) for s in 0:maxdeg] == [1, 0, 0]
    @test [MCM.dim(HT, s) for s in 0:maxdeg] == [1, 0, 0]
    # Preserve the original vanishing fixture as an independent evaluation at
    # vertex 3, where M(3)=0, rather than using it for vacuous coordinate tests.
    Rfull = interval_module(Pop, 3, 1)
    HTzero = TO.hyperTor(Rfull, C0; maxlen=maxdeg)
    @test [MCM.dim(HTzero, s) for s in 0:maxdeg] == [0, 0, 0]

    for s in 0:maxdeg
        @test DF.dim(Tplain,s) == MCM.dim(HT,s)
    end

    # Graded-space interface sanity checks: HyperTorSpace
    @test MCM.dim(HT, -1) == 0
    rT = MCM.degree_range(HT)
    if !isempty(rT)
        @test first(rT) >= 0
        if first(rT) > 0
            @test MCM.dim(HT, first(rT) - 1) == 0
        end
        @test MCM.dim(HT, last(rT) + 1) == 0
        for n in rT
            d = MCM.dim(HT, n)
            B = MCM.basis(HT, n)
            @test length(B) == d
            if d > 0
                coords = zeros(Kc, d)
                coords[1] = c(1)
                z = MCM.representative(HT, n, coords)
                coords2 = MCM.coordinates(HT, n, z)
                @test coords2 == coords
            end
        end
    end

    if Threads.nthreads() > 1
        T_serial = TO.hyperTor(Rop, C0; maxlen = maxdeg, threads = false)
        T_thread = TO.hyperTor(Rop, C0; maxlen = maxdeg, threads = true)
        @test MCM.dim(T_serial, 0) == MCM.dim(T_thread, 0)
        @test MCM.dim(T_serial, 1) == MCM.dim(T_thread, 1)
        @test MCM.dim(T_serial, 2) == MCM.dim(T_thread, 2)
    end

    # FringeModule wrappers for RHom/RHomComplex and rhom_map_first/second.
    R0_fr = TO.RHomComplex(C0, Nf; maxlen=maxdeg)
    R0_fr2 = TO.RHomComplex(C0, Nf; maxlen=maxdeg)
    @test MCM.target_module(R0_fr).dims == MCM.target_module(R0_fr2).dims

    Rtot_fr = TO.RHom(C0, Nf; maxlen=maxdeg)
    @test Rtot_fr.tmin == R0_fr.tot.tmin
    @test Rtot_fr.tmax == R0_fr.tot.tmax

    rf = TO.rhom_map_first(fmap, Nf; maxlen=maxdeg)
    @test size(rf.maps, 1) == rf.tmax - rf.tmin + 1

    gN = IR.id_morphism(Nf)
    rs = TO.rhom_map_second(gN, C0, Nf, Nf; maxlen=maxdeg)
    @test size(rs.maps, 1) == rs.tmax - rs.tmin + 1
    rs_cached = TO.rhom_map_second(gN, C0, Nf, Nf; maxlen=maxdeg, cache=hcache)
    @test same_blocks(rs_cached.maps, rs.maps)

    # --------------------------
    # 5) RHom spectral sequence degenerates at E2 if horizontal differential=0
    # --------------------------
    # build a 2-term complex with zero differential
    Ctwo = TO.ModuleCochainComplex([M,M],[IR.zero_morphism(M,M)]; tmin=0)

    R = TO.RHomComplex(Ctwo,N; maxlen=maxdeg, resN=resN)
    ss = CC.spectral_sequence(R.DC; output=:full, first=:horizontal)
    E2 = CC.page(ss,2)

    # E2(A,B) should equal Ext^B(C^{-A},N) since d_h=0
    for A in (-1):0
        for B in 0:maxdeg
            Mp = (A==0) ? M : M
            Eab = DF.Ext(Mp,N, TO.DerivedFunctorOptions(maxdeg=maxdeg, model=:injective))
            a = A
            b = B
            E2ab = CC.term(ss, 2, (a, b)).dimH
            @test E2ab == DF.dim(Eab, B) == (B == 1 ? 1 : 0)
        end
    end

end

@testset "A60 cohomological shifts and canonical module cone triangles" begin
    P = chain_poset(1)
    vector_space(n) = MD.PModule{Kc}(P, [n], Dict{Tuple{Int,Int}, Matrix{Kc}}())
    function module_complex(tmin, dims, matrices)
        terms = vector_space.(dims)
        diffs = [MD.PMorphism(terms[j], terms[j + 1], [matrices[j]])
                 for j in eachindex(matrices)]
        return MCM.ModuleCochainComplex(terms, diffs; tmin=tmin)
    end
    function module_map(C, D, matrices; tmin)
        comps = [MD.PMorphism(MCM.component(C, t), MCM.component(D, t), [A])
                 for (t, A) in zip(tmin:(tmin + length(matrices) - 1), matrices)]
        return MCM.ModuleCochainMap(C, D, comps; tmin=tmin, tmax=tmin + length(comps) - 1)
    end

    # C: k -> k^3 -> k^2 in degrees -2:0, with cohomology dimensions 0,1,1.
    # D: k^2 -> k^3 -> k in degrees -1:1, with cohomology dimensions 1,1,0.
    c_diffs = [reshape(Kc[1, 0, 0], 3, 1), Kc[0 1 0; 0 0 0]]
    d_diffs = [Kc[0 1; 0 0; 0 0], reshape(Kc[0, 0, 1], 1, 3)]
    C = module_complex(-2, [1, 3, 2], c_diffs)
    D = module_complex(-1, [2, 3, 1], d_diffs)
    scalarC = CC.CochainComplex{Kc}(-2, 0, [1, 3, 2], sparse.(c_diffs))
    scalarD = CC.CochainComplex{Kc}(-1, 1, [2, 3, 1], sparse.(d_diffs))
    f_matrices = [zeros(Kc, 0, 1), Kc[0 0 1; 0 1 0], Kc[1 0; 0 0; 0 0]]
    f = module_map(C, D, f_matrices; tmin=-2)
    scalarf = CC.CochainMap(scalarC, scalarD, f_matrices; tmin=-2, tmax=0)

    @test MCM.check_module_complex_map(f).valid
    @test CC.is_cochain_map(scalarf)
    @test [only(MCM.cohomology_module(C, t).dims) for t in -2:0] == [0, 1, 1]
    @test [only(MCM.cohomology_module(D, t).dims) for t in -1:1] == [1, 1, 0]
    for k in -3:3
        shifted = MCM.shift(C, k)
        scalar_shifted = CC.shift(scalarC, k)
        @test MCM.degree_range(shifted) == (-2-k):(0-k)
        @test MCM.degree_range(shifted) == CC.degree_range(scalar_shifted)
        @test MCM.check_module_complex(shifted).valid
        @test [only(MCM.cohomology_module(shifted, t).dims)
               for t in MCM.degree_range(shifted)] == [0, 1, 1]
        for t in MCM.degree_range(shifted)
            @test MCM.component(shifted, t) === MCM.component(C, t + k)
            @test MCM.differential(shifted, t).comps[1] ==(
                      (isodd(k) ? -one(Kc) : one(Kc)) * MCM.differential(C, t + k).comps[1])
            @test MCM.differential(shifted, t).comps[1] == CC.differential(scalar_shifted, t)
        end
        inverse_shift = MCM.shift(shifted, -k)
        @test MCM.degree_range(inverse_shift) == -2:0
        @test inverse_shift.terms == C.terms
        @test all(a.comps[1] == b for (a, b) in zip(inverse_shift.diffs, c_diffs))
        for ell in (-1, 2)
            composed = MCM.shift(shifted, ell)
            combined = MCM.shift(C, k + ell)
            @test MCM.degree_range(composed) == MCM.degree_range(combined)
            @test composed.terms == combined.terms
            @test all(a.comps[1] == b.comps[1] for (a, b) in zip(composed.diffs, combined.diffs))
        end
    end
    @test MCM.shift(C, 0) === C
    @test all(a.comps[1] == b for (a, b) in zip(C.diffs, c_diffs))

    # Explicit unshifted oracle, independent of the other cone implementation.
    expected_diffs = [reshape(Kc[-1, 0, 0], 3, 1),
                      Kc[0 0 1; 0 1 0; 0 -1 0; 0 0 0],
                      Kc[0 1 1 0; 0 0 0 0; 0 0 0 0],
                      reshape(Kc[0, 0, 1], 1, 3)]
    cone = MCM.mapping_cone(f)
    @test MCM.degree_range(cone) == -3:1
    @test [only(M.dims) for M in cone.terms] == [1, 3, 4, 3, 1]
    @test all(d.comps[1] == A for (d, A) in zip(cone.diffs, expected_diffs))
    @test [only(MCM.cohomology_module(cone, t).dims) for t in -3:1] == [0, 0, 1, 1, 0]

    for k in (-2, -1, 0, 1, 2)
        Cs, Ds = MCM.shift(C, k), MCM.shift(D, k)
        fs = module_map(Cs, Ds, f_matrices; tmin=-2-k)
        scalarfs = CC.CochainMap(CC.shift(scalarC, k), CC.shift(scalarD, k),
                                f_matrices; tmin=-2-k, tmax=-k)
        tri = MCM.mapping_cone_triangle(fs)
        scalartri = CC.mapping_cone_triangle(scalarfs)
        objects, maps = MCM.triangle_objects(tri), MCM.triangle_maps(tri)
        @test objects.source === Cs
        @test objects.target === Ds
        @test maps.morphism === fs
        @test MCM.connecting_map(tri) === maps.projection
        @test MCM.degree_range(objects.cone) == (-3-k):(1-k)
        @test MCM.degree_range(MCM.target(maps.projection)) == (-3-k):(-1-k)
        @test MCM.check_module_triangle(tri).valid
        @test MCM.check_module_triangle(tri; throw=true).valid
        @test MCM.check_module_complex(objects.cone).valid
        @test MCM.check_module_complex_map(maps.inclusion).valid
        @test MCM.check_module_complex_map(maps.projection).valid
        @test [only(MCM.cohomology_module(objects.cone, t).dims)
               for t in MCM.degree_range(objects.cone)] == [0, 0, 1, 1, 0]
        for t in MCM.degree_range(objects.cone)
            a = only(MCM.component(Ds, t).dims)
            b = only(MCM.component(Cs, t + 1).dims)
            a_next = only(MCM.component(Ds, t + 1).dims)
            b_next = only(MCM.component(Cs, t + 2).dims)
            inclusion = [eye_mat(a); zeros(Kc, b, a)]
            projection = [zeros(Kc, b, a) eye_mat(b)]
            block = [MCM.differential(Ds, t).comps[1] MCM.component(fs, t + 1).comps[1];
                     zeros(Kc, b_next, a) -MCM.differential(Cs, t + 1).comps[1]]
            dt = MCM.differential(objects.cone, t).comps[1]
            it = MCM.component(maps.inclusion, t).comps[1]
            pt = MCM.component(maps.projection, t).comps[1]
            @test size(dt) == (a_next + b_next, a + b)
            @test dt == block
            @test dt == CC.differential(scalartri.cone, t)
            @test it == inclusion
            @test pt == projection
            @test it == CC.component(scalartri.i, t)
            @test pt == CC.component(scalartri.p, t)
            @test pt * it == zeros(Kc, b, a)
            @test dt * it ==
                      MCM.component(maps.inclusion, t + 1).comps[1] * MCM.differential(Ds, t).comps[1]
            @test MCM.differential(MCM.target(maps.projection), t).comps[1] * pt ==
                      MCM.component(maps.projection, t + 1).comps[1] * dt
        end

        # The cone of the identity is contractible. The zero-map cone is the
        # direct sum D + C[1], so its cohomology dimensions add degreewise.
        idcone = MCM.mapping_cone(MCM.idmap(Cs))
        @test all(iszero(only(MCM.cohomology_module(idcone, t).dims))
                  for t in MCM.degree_range(idcone))
        zero_maps = [zeros(Kc, size(A)) for A in f_matrices]
        zero_tri = MCM.mapping_cone_triangle(module_map(Cs, Ds, zero_maps; tmin=-2-k))
        @test MCM.check_module_triangle(zero_tri).valid
        for t in MCM.degree_range(zero_tri.Cone)
            @test only(MCM.cohomology_module(zero_tri.Cone, t).dims) ==
                  only(MCM.cohomology_module(Ds, t).dims) + only(MCM.cohomology_module(Cs, t + 1).dims)
        end
    end

    tri = MCM.mapping_cone_triangle(f)
    function scaled_map(g, scale)
        comps = [MD.PMorphism(a.dom, a.cod, [scale * a.comps[1]]) for a in g.comps]
        return MCM.ModuleCochainMap(MCM.source(g), MCM.target(g), comps;
                                   tmin=g.tmin, tmax=g.tmax)
    end
    # Correct endpoints and chain-map identities do not certify the canonical
    # triangle: even zero maps and the negated canonical maps must be rejected.
    for (inclusion, projection) in ((scaled_map(tri.i, zero(Kc)), tri.p),
                                    (tri.i, scaled_map(tri.p, zero(Kc))))
        @test MCM.check_module_complex_map(inclusion).valid
        @test MCM.check_module_complex_map(projection).valid
        bad = MCM.ModuleDistinguishedTriangle(C, D, tri.Cone, f, inclusion, projection)
        @test !MCM.check_module_triangle(bad; throw=false).valid
        @test_throws ArgumentError MCM.check_module_triangle(bad; throw=true)
    end
    for (inclusion, projection) in ((scaled_map(tri.i, -one(Kc)), tri.p),
                                    (tri.i, scaled_map(tri.p, -one(Kc))))
        bad = MCM.ModuleDistinguishedTriangle(C, D, tri.Cone, f, inclusion, projection)
        if -one(Kc) == one(Kc)
            @test MCM.check_module_triangle(bad).valid
        else
            @test !MCM.check_module_triangle(bad; throw=false).valid
            @test_throws ArgumentError MCM.check_module_triangle(bad; throw=true)
        end
    end

    shift_target = MCM.target(tri.p)
    wrong_sign = MCM.ModuleCochainComplex(shift_target.terms,
        [MD.PMorphism(d.dom, d.cod, [-d.comps[1]]) for d in shift_target.diffs]; tmin=shift_target.tmin)
    wrong_projection = MCM.ModuleCochainMap(tri.Cone, wrong_sign, tri.p.comps;
                                          tmin=tri.p.tmin, tmax=tri.p.tmax, check=false)
    bad_sign = MCM.ModuleDistinguishedTriangle(C, D, tri.Cone, f, tri.i, wrong_projection)
    if -one(Kc) == one(Kc)
        @test MCM.check_module_triangle(bad_sign).valid
    else
        @test !MCM.check_module_complex_map(wrong_projection).valid
        @test !MCM.check_module_triangle(bad_sign; throw=false).valid
        @test_throws ArgumentError MCM.check_module_triangle(bad_sign; throw=true)
    end
    # Raw hand-built storage should produce a validation report, not BoundsError.
    short_inclusion = MCM.ModuleCochainMap{Kc}(D, tri.Cone, tri.i.tmin, tri.i.tmax,
                                              MD.PMorphism{Kc}[])
    bad_storage = MCM.ModuleDistinguishedTriangle(C, D, tri.Cone, f, short_inclusion, tri.p)
    @test !MCM.check_module_triangle(bad_storage; throw=false).valid
    @test_throws ArgumentError MCM.check_module_triangle(bad_storage; throw=true)
end

@testset "A60 shifts preserve hyperderived degrees and differentials" begin
    # k -> k^2 by the first coordinate has H^1 = k. Over one vertex,
    # both resolutions terminate in degree zero, so these are exact oracles.
    M = one_vertex_module(1)
    N = MD.PModule{Kc}(M.Q, [1], Dict{Tuple{Int,Int},Matrix{Kc}}())
    M2 = MD.PModule{Kc}(M.Q, [2], Dict{Tuple{Int,Int},Matrix{Kc}}())
    inc = MD.PMorphism(M, M2, [reshape(Kc[c(1), c(0)], 2, 1)])
    C = MCM.ModuleCochainComplex([M, M2], [inc]; tmin=0)
    resN = DF.injective_resolution(N, TO.ResolutionOptions(maxlen=0))
    R = MCM.RHomComplex(C, N; maxlen=0, resN=resN, threads=false)
    T = MCM.DerivedTensorComplex(N, C; maxlen=0, threads=false)
    for k in (-2, -1, 0, 1, 2)
        Cs = MCM.shift(C, k)
        HX = MCM.hyperExt(Cs, N; maxlen=0, resN=resN, threads=false)
        HT = MCM.hyperTor(N, Cs; maxlen=0, threads=false)
        @test MCM.degree_dimensions(HX) == Dict(k - 1 => 1)
        @test MCM.degree_dimensions(HT) == Dict(k - 1 => 1)
        @test MCM.check_rhom_complex(HX.R).valid
        @test MCM.check_derived_tensor_complex(HT.T).valid
        # The Hom argument is contravariant; the tensor argument is covariant.
        expected_r = CC.shift(R.tot, -k)
        expected_t = CC.shift(T.tot, k)
        @test CC.degree_range(HX.R.tot) == CC.degree_range(expected_r)
        @test HX.R.tot.dims == expected_r.dims
        @test all(a == b for (a, b) in zip(HX.R.tot.d, expected_r.d))
        @test CC.degree_range(HT.T.tot) == CC.degree_range(expected_t)
        @test HT.T.tot.dims == expected_t.dims
        @test all(a == b for (a, b) in zip(HT.T.tot.d, expected_t.d))
        scalar = MCM.ModuleCochainMap(Cs, Cs,
            [scalar_morphism(M, 2), scalar_morphism(M2, 2)])
        @test MCM.hyperExt_map_first(scalar, HX, HX; t=k-1) == reshape(Kc[c(2)], 1, 1)
        @test MCM.hyperTor_map_second(scalar, HT, HT; n=k-1) == reshape(Kc[c(2)], 1, 1)
    end

    # Both bicomplex directions nonzero: shifting the input changes just
    # its own differential. In positive resolution degree, the total shift
    # isomorphism also has a Koszul sign on each resolution-degree block.
    P = chain_poset(2)
    P1 = IR.pmodule_from_fringe(interval_module(P, 1, 2))
    S2 = IR.pmodule_from_fringe(interval_module(P, 2, 2))
    Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)))
    R2 = IR.pmodule_from_fringe(interval_module(Pop, 2, 2))
    contractible = MCM.ModuleCochainComplex([P1, P1], [MD.id_morphism(P1)]; tmin=-1)
    resN = DF.injective_resolution(S2, TO.ResolutionOptions(maxlen=1))
    R = MCM.RHomComplex(contractible, S2; maxlen=1, resN=resN, threads=false)
    T = MCM.DerivedTensorComplex(R2, contractible; maxlen=1, threads=false)
    @test any(A -> !iszero(A), R.DC.dv)
    @test any(A -> !iszero(A), R.DC.dh)
    @test any(A -> !iszero(A), T.DC.dv)
    @test any(A -> !iszero(A), T.DC.dh)
    for k in (-2, -1, 1, 2)
        Cs = MCM.shift(contractible, k)
        Rs = MCM.RHomComplex(Cs, S2; maxlen=1, resN=resN, threads=false)
        Ts = MCM.DerivedTensorComplex(R2, Cs; maxlen=1, threads=false)
        sgn = isodd(k) ? -one(Kc) : one(Kc)
        @test Rs.DC.dims == R.DC.dims
        @test Rs.DC.dv == R.DC.dv
        @test Rs.DC.dh == map(A -> sgn * A, R.DC.dh)
        @test Ts.DC.dims == T.DC.dims
        @test Ts.DC.dv == map(A -> sgn * A, T.DC.dv)
        @test Ts.DC.dh == T.DC.dh
        @test CC.check_bicomplex(Rs.DC).valid
        @test CC.check_bicomplex(Ts.DC).valid
        @test all(iszero, CC.cohomology_dims(Rs.tot))
        @test all(iszero, CC.cohomology_dims(Ts.tot))
    end
end

@testset "A60 triangle validation checks omitted degrees and module maps" begin
    M = one_vertex_module(1)
    C = MCM.ModuleCochainComplex([M], MD.PMorphism[]; tmin=0)
    fzero = MCM.ModuleCochainMap(C, C, [MD.zero_morphism(M, M)])
    tri = MCM.mapping_cone_triangle(fzero)
    @test MCM.check_module_triangle(tri).valid

    # Each shortened map is a valid zero cochain map. Its storage count and
    # stored component are correct, but it omits a required identity component.
    short_i = MCM.ModuleCochainMap(C, tri.Cone, [MCM.component(tri.i, -1)]; tmin=-1, tmax=-1)
    short_p = MCM.ModuleCochainMap(tri.Cone, MCM.target(tri.p), [MCM.component(tri.p, 0)]; tmin=0, tmax=0)
    for (inclusion, projection) in ((short_i, tri.p), (tri.i, short_p))
        @test MCM.check_module_complex_map(inclusion).valid
        @test MCM.check_module_complex_map(projection).valid
        bad = MCM.ModuleDistinguishedTriangle(C, C, tri.Cone, fzero, inclusion, projection)
        report = MCM.check_module_triangle(bad; throw=false)
        @test report.chain_maps_valid
        @test !report.valid
        @test_throws ArgumentError MCM.check_module_triangle(bad; throw=true)
    end

    # The fully parameterized inner PMorphism constructor intentionally permits
    # raw storage. The triangle validator must catch its shape before products.
    i0 = MCM.component(tri.i, 0)
    malformed = MD.PMorphism{Kc,Matrix{Kc}}(i0.dom, i0.cod, [zeros(Kc, 0, 1)])
    comps = copy(tri.i.comps)
    comps[1 - tri.i.tmin] = malformed
    bad_i = MCM.ModuleCochainMap{Kc}(C, tri.Cone, tri.i.tmin, tri.i.tmax, comps)
    bad_shape = MCM.ModuleDistinguishedTriangle(C, C, tri.Cone, fzero, bad_i, tri.p)
    @test !MCM.check_module_triangle(bad_shape; throw=false).valid
    @test_throws ArgumentError MCM.check_module_triangle(bad_shape; throw=true)

    # Cochain identities alone are insufficient over a nontrivial poset.
    # On the constant chain-two module, vertex scalars 1 and 0 do not commute
    # with the identity structure map, although every complex differential is 0.
    P2 = chain_poset(2)
    constant = MD.PModule{Kc}(P2, [1, 1], Dict((1, 2) => eye_mat(1)))
    C2 = MCM.ModuleCochainComplex([constant], MD.PMorphism[]; tmin=0)
    @test MCM.check_module_triangle(MCM.mapping_cone_triangle(MCM.idmap(C2))).valid
    nonnatural = MD.PMorphism(constant, constant, [eye_mat(1), zeros(Kc, 1, 1)])
    bad_f = MCM.ModuleCochainMap(C2, C2, [nonnatural])
    @test MCM.check_module_complex_map(bad_f).valid
    bad_naturality = MCM.mapping_cone_triangle(bad_f)
    @test !MCM.check_module_triangle(bad_naturality; throw=false).valid
    @test_throws ArgumentError MCM.check_module_triangle(bad_naturality; throw=true)

end

@testset "ModuleComplexes: negative degrees encode covariant cellular homology" begin
    # An edge included in a filled triangle. Assemble the chain modules directly,
    # independently of DataIngestion, with C^{-k}=C_k and d^{-k}=boundary_k.
    P = chain_poset(2)
    B1 = Kc[c(-1) c(-1) c(0); c(1) c(0) c(-1); c(0) c(1) c(1)]
    B2 = reshape(Kc[c(1), c(-1), c(1)], 3, 1)
    edge_boundary = reshape(Kc[c(-1), c(1)], 2, 1)
    vertex_inclusion = Kc[c(1) c(0); c(0) c(1); c(0) c(0)]
    edge_inclusion = reshape(Kc[c(1), c(0), c(0)], 3, 1)
    C0 = MD.PModule{Kc}(P, [2, 3],
        Dict((1, 2) => vertex_inclusion))
    C1 = MD.PModule{Kc}(P, [1, 3],
        Dict((1, 2) => edge_inclusion))
    C2 = MD.PModule{Kc}(P, [0, 1],
        Dict((1, 2) => zmat(1, 0)))
    boundary1 = MD.PMorphism(C1, C0, [edge_boundary, B1])
    boundary2 = MD.PMorphism(C2, C1, [zmat(1, 0), B2])
    @test MD.check_morphism(boundary1; throw=true).valid
    @test MD.check_morphism(boundary2; throw=true).valid
    C = MCM.ModuleCochainComplex([C2, C1, C0], [boundary2, boundary1]; tmin=-2)
    @test MCM.degree_range(C) == -2:0
    @test MCM.component(C, -1) === C1
    @test MCM.differential(C, -1) === boundary1
    @test MCM.check_module_complex(C; throw=true).valid
    H0 = MCM.cohomology_module(C, 0)
    @test H0.dims == [1, 1]
    @test FL.rank(MD.structure_map(H0; source=1, target=2)) == 1
    @test MCM.cohomology_module(C, -1).dims == [0, 0]
    @test MCM.cohomology_module(C, -2).dims == [0, 0]

    # Transposing only the boundary while keeping covariant inclusions is not a
    # natural transformation, despite giving the same pointwise Betti numbers.
    false_coboundary = MD.PMorphism(C0, C1,
        [Matrix(transpose(edge_boundary)), Matrix(transpose(B1))])
    @test !MD.check_morphism(false_coboundary).valid
    @test_throws ErrorException MD.check_morphism(false_coboundary; throw=true)
end

@testset "ModuleComplexes UX surface" begin
    M = one_vertex_module(1)
    N = MD.PModule{Kc}(M.Q, [1], Dict{Tuple{Int,Int},Matrix{Kc}}())
    idM = MD.id_morphism(M)
    zM = TO.zero_morphism(M, M)
    Z = TO.zero_pmodule(M.Q; field=field)

    C0 = TO.ModuleCochainComplex([M], TO.PMorphism[]; tmin=0, check=true)
    C = TO.ModuleCochainComplex([M, M], [zM]; tmin=0, check=true)
    Ch = TO.ModuleCochainComplex([M, M], [idM]; tmin=0, check=true)
    Dh = Ch
    f = TO.ModuleCochainMap(Ch, Dh, [idM, idM]; tmin=0, tmax=1, check=true)
    g = TO.ModuleCochainMap(Ch, Dh, [zM, zM]; tmin=0, tmax=1, check=true)
    h0 = TO.zero_morphism(M, Z)
    h1 = idM
    Hhom = TO.ModuleCochainHomotopy(f, g, [h0, h1]; tmin=0, tmax=1, check=true)
    tri = TO.mapping_cone_triangle(f)

    RH = TO.RHomComplex(C0, N; maxlen=1, threads=false)
    HX = TO.hyperExt(C0, N; maxlen=1, threads=false)
    DT = TO.DerivedTensorComplex(M, C0; maxlen=1, threads=false)
    HT = TO.hyperTor(M, C0; maxlen=1, threads=false)

    @test DF.degree_range(C) == 0:1
    @test CC.component(C, 0) === M
    @test CC.component(C, -1).dims == [0]
    @test CC.differential(C, 0) === zM

    @test CC.source(f) === Ch
    @test CC.target(f) === Dh
    @test DF.degree_range(f) == 0:1
    @test CC.component(f, 0) === idM

    @test MCM.source_map(Hhom) === f
    @test MCM.target_map(Hhom) === g
    @test DF.degree_range(Hhom) == 0:1
    @test CC.component(Hhom, 1) === h1

    objs = MCM.triangle_objects(tri)
    maps = MCM.triangle_maps(tri)
    @test objs.source === Ch
    @test objs.target === Dh
    @test objs.cone === tri.Cone
    @test maps.morphism === f
    @test maps.inclusion === tri.i
    @test maps.projection === tri.p
    @test MCM.connecting_map(tri) === tri.p

    @test DF.source_module(RH) === C0
    @test DF.target_module(RH) === N
    @test MCM.underlying_complex(RH) === RH.tot

    @test DF.source_module(DT) === M
    @test DF.target_module(DT) === C0
    @test MCM.underlying_complex(DT) === DT.tot

    @test DF.source_module(HX) === C0
    @test DF.target_module(HX) === N
    @test sort(DF.nonzero_degrees(HX)) == sort(collect(keys(DF.degree_dimensions(HX))))
    @test DF.total_dimension(HX) == sum(values(DF.degree_dimensions(HX)))

    @test DF.source_module(HT) === M
    @test DF.target_module(HT) === C0
    @test sort(DF.nonzero_degrees(HT)) == sort(collect(keys(DF.degree_dimensions(HT))))
    @test DF.total_dimension(HT) == sum(values(DF.degree_dimensions(HT)))

    @test CC.describe(C).kind == :module_cochain_complex
    @test CC.describe(f).kind == :module_cochain_map
    @test CC.describe(Hhom).kind == :module_cochain_homotopy
    @test CC.describe(tri).kind == :module_distinguished_triangle
    @test CC.describe(RH).kind == :rhom_complex
    @test CC.describe(HX).kind == :hyperext_space
    @test CC.describe(DT).kind == :derived_tensor_complex
    @test CC.describe(HT).kind == :hypertor_space

    @test MCM.module_complex_summary(C) == CC.describe(C)
    @test MCM.module_map_summary(f) == CC.describe(f)
    @test MCM.module_homotopy_summary(Hhom) == CC.describe(Hhom)
    @test MCM.triangle_summary(tri) == CC.describe(tri)
    @test MCM.rhom_summary(RH) == CC.describe(RH)
    @test MCM.hyperext_summary(HX) == CC.describe(HX)
    @test MCM.derived_tensor_summary(DT) == CC.describe(DT)
    @test MCM.hypertor_summary(HT) == CC.describe(HT)

    shown = (
        ("ModuleCochainComplex", C),
        ("ModuleCochainMap", f),
        ("ModuleCochainHomotopy", Hhom),
        ("ModuleDistinguishedTriangle", tri),
        ("RHomComplex", RH),
        ("HyperExtSpace", HX),
        ("DerivedTensorComplex", DT),
        ("HyperTorSpace", HT),
    )
    for (name, obj) in shown
        @test occursin(name, sprint(show, obj))
        @test occursin(name, sprint(show, MIME"text/plain"(), obj))
    end

    complex_report = MCM.check_module_complex(C)
    map_report = MCM.check_module_complex_map(f)
    homotopy_report = MCM.check_module_homotopy(Hhom)
    triangle_report = MCM.check_module_triangle(tri)
    rhom_report = MCM.check_rhom_complex(RH)
    dtensor_report = MCM.check_derived_tensor_complex(DT)

    @test complex_report.valid
    @test map_report.valid
    @test homotopy_report.valid
    @test triangle_report.valid
    @test rhom_report.valid
    @test dtensor_report.valid

    summary = MCM.module_complex_validation_summary(complex_report)
    @test summary isa MCM.ModuleComplexValidationSummary
    @test occursin("ModuleComplexValidationSummary", sprint(show, summary))
    @test occursin("ModuleComplexValidationSummary", sprint(show, MIME"text/plain"(), summary))

    Cbad = TO.ModuleCochainComplex([M, M, M], [idM, idM]; tmin=0, check=false)
    fbad = TO.ModuleCochainMap(Ch, Dh, [idM, zM]; tmin=0, tmax=1, check=false)
    Hbad = TO.ModuleCochainHomotopy(f, g, [h0, h0]; tmin=0, tmax=1, check=false)
    tri_bad = MCM.ModuleDistinguishedTriangle(tri.C, tri.D, tri.Cone, tri.f, tri.i, f)
    RHbad = MCM.RHomComplex(C0, N, RH.res, RH.offsets, RH.DC, CC.shift(RH.tot, 1))
    DTbad = MCM.DerivedTensorComplex(M, C0, DT.resR, DT.DC, CC.shift(DT.tot, 1))

    @test !MCM.check_module_complex(Cbad).valid
    @test !MCM.check_module_complex_map(fbad).valid
    @test !MCM.check_module_homotopy(Hbad).valid
    @test !MCM.check_module_triangle(tri_bad).valid
    @test !MCM.check_rhom_complex(RHbad).valid
    @test !MCM.check_derived_tensor_complex(DTbad).valid

    @test_throws ArgumentError MCM.check_module_complex(Cbad; throw=true)
    @test_throws ArgumentError MCM.check_module_complex_map(fbad; throw=true)
    @test_throws ArgumentError MCM.check_module_homotopy(Hbad; throw=true)
    @test_throws ArgumentError MCM.check_module_triangle(tri_bad; throw=true)
    @test_throws ArgumentError MCM.check_rhom_complex(RHbad; throw=true)
    @test_throws ArgumentError MCM.check_derived_tensor_complex(DTbad; throw=true)

    @test TOA.source_map === MCM.source_map
    @test TOA.target_map === MCM.target_map
    @test TOA.triangle_objects === MCM.triangle_objects
    @test TOA.triangle_maps === MCM.triangle_maps
    @test TOA.underlying_complex === MCM.underlying_complex
    @test TOA.module_complex_summary === MCM.module_complex_summary
    @test TOA.module_map_summary === MCM.module_map_summary
    @test TOA.module_homotopy_summary === MCM.module_homotopy_summary
    @test TOA.triangle_summary === MCM.triangle_summary
    @test TOA.rhom_summary === MCM.rhom_summary
    @test TOA.hyperext_summary === MCM.hyperext_summary
    @test TOA.derived_tensor_summary === MCM.derived_tensor_summary
    @test TOA.hypertor_summary === MCM.hypertor_summary
    @test TOA.check_module_complex === MCM.check_module_complex
    @test TOA.check_module_complex_map === MCM.check_module_complex_map
    @test TOA.check_module_homotopy === MCM.check_module_homotopy
    @test TOA.check_module_triangle === MCM.check_module_triangle
    @test TOA.check_rhom_complex === MCM.check_rhom_complex
    @test TOA.check_derived_tensor_complex === MCM.check_derived_tensor_complex
    @test TOA.ModuleComplexValidationSummary === MCM.ModuleComplexValidationSummary
    @test TOA.module_complex_validation_summary === MCM.module_complex_validation_summary
end

@testset "ModuleCochainComplex check d^2=0" begin
    M = one_vertex_module(1)
    id = MD.id_morphism(M)
    z  = TO.zero_morphism(M, M)

    terms = [M, M, M]

    # Invalid: d1*d0 = id != 0
    @test_throws ErrorException TO.ModuleCochainComplex(terms, [id, id]; tmin=0, check=true)

    # Valid
    C = TO.ModuleCochainComplex(terms, [id, z]; tmin=0, check=true)
    @test C.tmin == 0
    @test C.tmax == 2

    # check=false should allow
    Cbad = TO.ModuleCochainComplex(terms, [id, id]; tmin=0, check=false)
    @test Cbad.tmax == 2
end

@testset "ModuleCochainComplex keyword tmin (positional endpoints removed)" begin
    P = chain_poset(1)
    M = MD.PModule{Kc}(P, [1], Dict{Tuple{Int,Int}, Matrix{Kc}}())
    id = scalar_morphism(M, 1)

    terms = [M, M]
    diffs = [id]

    C_kw = TO.ModuleCochainComplex(terms, diffs; tmin=-1, check=true)

    @test C_kw.tmin == -1
    @test C_kw.tmax == 0
    @test length(C_kw.terms) == 2
    @test length(C_kw.diffs) == 1

    # The old positional-endpoint signature is intentionally removed.
    @test_throws MethodError TO.ModuleCochainComplex(terms, diffs, -1, 0; check=true)

    # Sanity: diff-length mismatch should fail fast (constructor invariant).
    @test_throws AssertionError TO.ModuleCochainComplex(terms, TO.PMorphism[]; tmin=-1, check=false)
end

@testset "Cochain map boundaries with implicit zero components" begin
    I = eye_mat(1)
    X = CC.CochainComplex(-1, 0, [1,1], [sparse(I)])
    # d F^(-1) = F^0 d compares zero with the identity in either truncation.
    for t in (-1, 0)
        @test_throws ErrorException CC.CochainMap(X, X, [I]; tmin=t, tmax=t)
        f = CC.CochainMap(X, X, [I]; tmin=t, tmax=t, check=false)
        @test !CC.is_cochain_map(f)
        @test CC.is_cochain_map(CC.CochainMap(X, X, [zero(I)]; tmin=t, tmax=t))
    end
    @test CC.is_cochain_map(CC.CochainMap(X, X, [I, I]))
end

@testset "Tensor maps at truncations of the complex and resolution" begin
    M = one_vertex_module(1)
    id = MD.id_morphism(M)
    C = MCM.ModuleCochainComplex([M,M], [id])
    short = MCM.DerivedTensorComplex(M, C; maxlen=0, maxdeg=0)
    full = MCM.DerivedTensorComplex(M, C; maxlen=0)
    # Projection onto degree zero commutes with d. Inclusion by zero does not.
    @test_throws ErrorException MCM.derived_tensor_map_first(id, short, full)
    @test !CC.is_cochain_map(MCM.derived_tensor_map_first(id, short, full; check=false))
    projection = MCM.derived_tensor_map_first(id, full, short)
    @test CC.is_cochain_map(projection)
    @test CC.component(projection, 0) == eye_mat(1)
    @test size(CC.component(projection, 1)) == (0,1)
    # With zero differential, inclusion by zero is also a map.
    Z = MCM.ModuleCochainComplex([M,M], [MD.zero_morphism(M,M)])
    A = MCM.DerivedTensorComplex(M, Z; maxlen=0, maxdeg=0)
    B = MCM.DerivedTensorComplex(M, Z; maxlen=0)
    @test CC.is_cochain_map(MCM.derived_tensor_map_first(id, A, B))
    @test_throws ErrorException MCM.derived_tensor_map_second(MCM.idmap(C), short, full)

    # For resolution truncations the omitted differential is incoming.
    P = chain_poset(2)
    L = MD.PModule(P, [1,1], Dict((1,2)=>eye_mat(1)))
    R = MD.PModule(FF.opposite_poset(P), [0,1], Dict((2,1)=>zmat(0,1)))
    D = MCM.ModuleCochainComplex([L], MD.PMorphism{Kc}[])
    first = MCM.DerivedTensorComplex(R, D; maxlen=0)
    both = MCM.DerivedTensorComplex(R, D; maxlen=1)
    f = MD.id_morphism(R)
    @test_throws ErrorException MCM.derived_tensor_map_first(f, both, first)
    @test !CC.is_cochain_map(MCM.derived_tensor_map_first(f, both, first; check=false))
    inclusion = MCM.derived_tensor_map_first(f, first, both)
    @test CC.is_cochain_map(inclusion)
    @test CC.component(inclusion, 0) == eye_mat(1)
    @test size(CC.component(inclusion,-1)) == (1,0)
end

@testset "Tensor modules on opposite posets" begin
    P = chain_poset(2)
    L = MD.PModule(P, [1,1], Dict((1,2)=>eye_mat(1)))
    C = MCM.ModuleCochainComplex([L], MD.PMorphism{Kc}[])
    @test_throws ArgumentError MCM.DerivedTensorComplex(L, C; maxlen=0)
    @test_throws ArgumentError MCM.hyperTor(L, C; maxlen=1, check=true)
    @test_throws ArgumentError DF.TorDoubleComplex(L, L; maxlen=0)
    @test_throws ArgumentError DF.TorSpectralSequence(L, L)
    for Q in (FF.opposite_poset(P), FF.FinitePoset(permutedims(FF.leq_matrix(P))))
        R = MD.PModule(Q, [1,1], Dict((2,1)=>eye_mat(1)))
        H = MCM.hyperTor(R, C; maxlen=1, check=true)
        @test MCM.dim(H, 0) == DF.dim(DF.Tor(R, L; opts=OPT.DerivedFunctorOptions(maxdeg=0)), 0) == 1
        T = H.T
        @test MCM.check_derived_tensor_complex(T).valid
        @test MCM.check_derived_tensor_complex(MCM.DerivedTensorComplex(R, C, T.resR, T.DC, T.tot)).valid
        bad_offsets = copy(T.offsets)
        bad_offsets[end,1] = [0,0]
        wrong_block = MCM.DerivedTensorComplex(R, C, T.resR, bad_offsets, T.DC, T.tot)
        @test !MCM.check_derived_tensor_complex(wrong_block).valid
        wrong = MCM.DerivedTensorComplex(L, C, T.resR, T.DC, T.tot)
        @test !MCM.check_derived_tensor_complex(wrong).valid
        @test_throws ArgumentError MCM.check_derived_tensor_complex(wrong; throw=true)
    end
end

@testset "ModuleCochainMap chain map validation" begin
    M = one_vertex_module(1)
    id = MD.id_morphism(M)
    z  = TO.zero_morphism(M, M)

    C = TO.ModuleCochainComplex([M, M], [id]; tmin=0, check=true)
    D = TO.ModuleCochainComplex([M, M], [id]; tmin=0, check=true)

    # Valid map: identity
    f = TO.ModuleCochainMap(C, D, [id, id]; tmin=0, tmax=1, check=true)
    @test f.tmin == 0

    # Invalid: breaks commutativity
    @test_throws ErrorException TO.ModuleCochainMap(C, D, [id, z]; tmin=0, tmax=1, check=true)

    # Boundary check: providing only degree 1 component implies degree 0 is zero -> fails
    @test_throws ErrorException TO.ModuleCochainMap(C, D, [id]; tmin=1, tmax=1, check=true)
end

@testset "ModuleCochainHomotopy exists and validates" begin
    M = one_vertex_module(1)
    id = MD.id_morphism(M)
    zM = TO.zero_morphism(M, M)
    Z  = TO.zero_pmodule(M.Q; field=field)

    C = TO.ModuleCochainComplex([M, M], [id]; tmin=0, check=true)
    D = C

    f = TO.ModuleCochainMap(C, D, [id, id]; tmin=0, tmax=1, check=true)
    g = TO.ModuleCochainMap(C, D, [zM, zM]; tmin=0, tmax=1, check=true)

    h0 = TO.zero_morphism(M, Z)  # C^0 -> D^-1 = 0
    h1 = id                      # C^1 -> D^0

    H = TO.ModuleCochainHomotopy(f, g, [h0, h1]; tmin=0, tmax=1, check=true)
    @test MCM.is_cochain_homotopy(H)

    # Wrong homotopy
    @test_throws ErrorException TO.ModuleCochainHomotopy(f, g, [h0, zM]; tmin=0, tmax=1, check=true)
end

@testset "mapping_cone(identity) is acyclic and id is quasi-iso" begin
    M = one_vertex_module(1)
    C = TO.ModuleCochainComplex([M], TO.PMorphism[]; tmin=0, check=true)
    id = TO.ModuleCochainMap(C, C, [MD.id_morphism(M)]; tmin=0, tmax=0, check=true)

    cone = TO.mapping_cone(id)
    Hm1 = TO.cohomology_module(cone, -1)
    H0  = TO.cohomology_module(cone, 0)

    @test all(d == 0 for d in Hm1.dims)
    @test all(d == 0 for d in H0.dims)

    @test TO.is_quasi_isomorphism(id)
end

@testset "rhom_map_first strict functoriality under composition" begin
    M = one_vertex_module(2)
    N = TO.PModule{Kc}(M.Q, copy(M.dims), M.edge_maps)

    C = TO.ModuleCochainComplex([M], TO.PMorphism[]; tmin=0, check=true)

    A = scalar_morphism(M, 2)
    B = scalar_morphism(M, 3)
    BA = compose_morphism(B, A)

    f = TO.ModuleCochainMap(C, C, [A]; tmin=0, tmax=0, check=true)
    g = TO.ModuleCochainMap(C, C, [B]; tmin=0, tmax=0, check=true)
    gf = TO.ModuleCochainMap(C, C, [BA]; tmin=0, tmax=0, check=true)

    resN = DF.injective_resolution(N, TO.ResolutionOptions(maxlen=1))

    R = TO.RHomComplex(C, N; maxlen=1, resN=resN)
    Fmap = TO.rhom_map_first(f, R, R; check=true)
    Gmap = TO.rhom_map_first(g, R, R; check=true)
    GFmap = TO.rhom_map_first(gf, R, R; check=true)

    # Contravariance: (gcircf)^* = f^* circ g^*
    t0 = Fmap.tmin
    @test GFmap.maps[1] == (Gmap.maps[1] * Fmap.maps[1])
end

@testset "rhom_map_second and hyperExt_map_second functoriality" begin
    P = chain_poset(2)

    # simples at vertices 1 and 2
    S1 = IR.pmodule_from_fringe(one_by_one_fringe(
        P,
        FF.principal_upset(P, 1),
        FF.principal_downset(P, 1);
        field=field,
    ))
    S2 = IR.pmodule_from_fringe(one_by_one_fringe(
        P,
        FF.principal_upset(P, 2),
        FF.principal_downset(P, 2);
        field=field,
    ))

    # C concentrated in degree 0
    C = TO.ModuleCochainComplex([S1], TO.PMorphism[]; tmin=0, check=true)

    # N = S2 oplus S2 (so endomorphisms can be noncommuting 2x2 matrices)
    N, i1, i2, p1, p2 = TO.Modules.direct_sum_with_maps(S2, S2)

    H = TO.hyperExt(C, N; maxlen=3)
    @test TO.dim(H, 1) == 2  # Ext^1(S1, S2^2) should be 2

    # helper: endomorphism defined only at vertex u
    function endo_at_vertex(M::MD.PModule, u::Int, A::AbstractMatrix)
        comps = Vector{Matrix{Kc}}(undef, M.Q.n)
        for v in 1:M.Q.n
            dv = M.dims[v]
            comps[v] = Matrix{Kc}(I, dv, dv)
        end
        comps[u] = A
        return MD.PMorphism(M, M, comps)
    end

    idN = IR.id_morphism(N)
    Mid = TO.hyperExt_map_second(idN, H, H; t=1)
    @test Mid == Matrix{Kc}(I, 2, 2)

    twoN = scalar_morphism(N, 2)
    Mtwo = TO.hyperExt_map_second(twoN, H, H; t=1)
    @test Mtwo == 2 * Matrix{Kc}(I, 2, 2)

    gC = endo_at_vertex(N, 2, Kc[0 1; 0 0])
    gD = endo_at_vertex(N, 2, Kc[0 0; 1 0])

    MCg = TO.hyperExt_map_second(gC, H, H; t=1)
    MDg = TO.hyperExt_map_second(gD, H, H; t=1)

    gDC = compose_morphism(gD, gC)  # gD circ gC
    MDCg = TO.hyperExt_map_second(gDC, H, H; t=1)

    # Covariant functoriality: F(gD circ gC) == F(gD) * F(gC)
    @test MDCg == MDg * MCg
end

@testset "hyperExt_map_first contravariant functoriality" begin
    P = chain_poset(2)

    S1 = IR.pmodule_from_fringe(one_by_one_fringe(
        P,
        FF.principal_upset(P, 1),
        FF.principal_downset(P, 1);
        field=field,
    ))
    S2 = IR.pmodule_from_fringe(one_by_one_fringe(
        P,
        FF.principal_upset(P, 2),
        FF.principal_downset(P, 2);
        field=field,
    ))

    M, _, _, _, _ = TO.Modules.direct_sum_with_maps(S1, S1)
    N, _, _, _, _ = TO.Modules.direct_sum_with_maps(S2, S2)

    C = TO.ModuleCochainComplex([M], TO.PMorphism[]; tmin=0, check=true)
    H = TO.hyperExt(C, N; maxlen=3)
    @test TO.dim(H, 1) == 4

    function endo_at_vertex(M::MD.PModule{K}, u::Int, A::AbstractMatrix{K}) where {K}
        comps = Vector{Matrix{K}}(undef, M.Q.n)
        for v in 1:M.Q.n
            dv = M.dims[v]
            comps[v] = eye_mat(dv)
        end
        comps[u] = Matrix{Kc}(A)
        return MD.PMorphism(M, M, comps)
    end

    fA = endo_at_vertex(M, 1, Kc[0 1; 0 0])
    fB = endo_at_vertex(M, 1, Kc[0 0; 1 0])

    FA = TO.ModuleCochainMap(C, C, [fA])
    FB = TO.ModuleCochainMap(C, C, [fB])
    fBA = compose_morphism(fB, fA)
    FBA = TO.ModuleCochainMap(C, C, [fBA])

    MA = TO.hyperExt_map_first(FA, H, H; t=1)
    MB = TO.hyperExt_map_first(FB, H, H; t=1)
    MBA = TO.hyperExt_map_first(FBA, H, H; t=1)

    # Contravariant functoriality: F(fB circ fA) == F(fA) circ F(fB)
    @test MBA == MA * MB
end

# This test file focuses on the "abelian category" public API:
# kernels/cokernels/images/coimages/quotients, pushout/pullback,
# short exact sequences, and a basic snake lemma sanity check.

# Helper: a P-module on a 1-vertex poset (so no edge maps are needed).
function _vspace_module(P::FF.FinitePoset, d::Int)
    edge_maps = Dict{Tuple{Int,Int}, Matrix{Kc}}()
    return MD.PModule{Kc}(P, [d], edge_maps)
end

@inline function _ab_rand_coeff(rng::AbstractRNG)
    v = rand(rng, -3:3)
    v == 0 && (v = 1)
    return CM.coerce(field, v)
end

function _ab_rand_dense(rng::AbstractRNG, m::Int, n::Int)
    A = zeros(Kc, m, n)
    @inbounds for i in 1:m, j in 1:n
        A[i, j] = _ab_rand_coeff(rng)
    end
    return A
end

function _ab_build_morphism_fixture(P::FF.AbstractPoset;
                                    rank_part::Int=4,
                                    ker_part::Int=4,
                                    coker_part::Int=4,
                                    seed::Int=Int(0xC0FE))
    rng = MersenneTwister(seed)
    r = rank_part
    k = ker_part
    c0 = coker_part
    da = r + k
    db = r + c0
    n = FF.nvertices(P)

    dimsA = fill(da, n)
    dimsB = fill(db, n)
    edgeA = Dict{Tuple{Int,Int}, Matrix{Kc}}()
    edgeB = Dict{Tuple{Int,Int}, Matrix{Kc}}()

    for (u, v) in FF.cover_edges(P)
        Ruv = _ab_rand_dense(rng, r, r)
        Kuv = _ab_rand_dense(rng, k, k)
        Xuv = _ab_rand_dense(rng, r, c0)
        Yuv = _ab_rand_dense(rng, c0, c0)

        Auv = zeros(Kc, da, da)
        Buv = zeros(Kc, db, db)
        @inbounds begin
            copyto!(view(Auv, 1:r, 1:r), Ruv)
            copyto!(view(Auv, r+1:da, r+1:da), Kuv)
            copyto!(view(Buv, 1:r, 1:r), Ruv)
            copyto!(view(Buv, 1:r, r+1:db), Xuv)
            copyto!(view(Buv, r+1:db, r+1:db), Yuv)
        end
        edgeA[(u, v)] = Auv
        edgeB[(u, v)] = Buv
    end

    A = MD.PModule{Kc}(P, dimsA, edgeA)
    B = MD.PModule{Kc}(P, dimsB, edgeB)

    F = zeros(Kc, db, da)
    @inbounds for i in 1:r
        F[i, i] = CM.coerce(field, 1)
    end
    comps = [copy(F) for _ in 1:n]
    f = MD.PMorphism(A, B, comps)
    return A, B, f
end

function _ab_two_layer_poset(nleft::Int, nright::Int)
    (nleft > 0 && nright > 0) || error("_ab_two_layer_poset: need positive layer sizes")
    n = nleft + nright
    L = falses(n, n)
    @inbounds for i in 1:n
        L[i, i] = true
    end
    @inbounds for u in 1:nleft
        for v in (nleft + 1):n
            L[u, v] = true
        end
    end
    return FF.FinitePoset(L; check=false)
end

function _ab_kernel_with_inclusion_old(f::MD.PMorphism{K}; cache::Union{Nothing,MD.CoverCache}=nothing) where {K}
    M = f.dom
    n = FF.nvertices(M.Q)
    basisK = Vector{Matrix{K}}(undef, n)
    K_dims = zeros(Int, n)
    for i in 1:n
        B = FL.nullspace(f.comps[i])
        basisK[i] = B
        K_dims[i] = size(B, 2)
    end

    cc = (cache === nothing ? MD._get_cover_cache(M.Q) : cache)
    preds = [FF._preds(cc, v) for v in 1:n]
    succs = [FF._succs(cc, u) for u in 1:n]
    maps_from_pred = [Vector{Matrix{K}}(undef, length(preds[v])) for v in 1:n]
    maps_to_succ   = [Vector{Matrix{K}}(undef, length(succs[u])) for u in 1:n]

    @inbounds for u in 1:n
        su = succs[u]
        maps_u_M = M.edge_maps.maps_to_succ[u]
        outu = maps_to_succ[u]
        for j in eachindex(su)
            v = su[j]
            if K_dims[u] == 0 || K_dims[v] == 0
                X = zeros(K, K_dims[v], K_dims[u])
                outu[j] = X
                ip = MD._find_sorted_index(preds[v], u)
                maps_from_pred[v][ip] = X
                continue
            end
            Im = maps_u_M[j] * basisK[u]
            X = FL.solve_fullcolumn(basisK[v], Im; check_rhs=false)
            outu[j] = X
            ip = MD._find_sorted_index(preds[v], u)
            maps_from_pred[v][ip] = X
        end
    end

    storeK = MD.CoverEdgeMapStore{K,Matrix{K}}(preds, succs, maps_from_pred, maps_to_succ, cc.nedges)
    Kmod = MD.PModule{K}(M.Q, K_dims, storeK)
    iota = MD.PMorphism{K}(Kmod, M, [basisK[i] for i in 1:n])
    return Kmod, iota
end

function _ab_image_with_inclusion_old(f::MD.PMorphism{K}; cache::Union{Nothing,MD.CoverCache}=nothing) where {K}
    N = f.cod
    Q = N.Q
    n = FF.nvertices(Q)
    bases = Vector{Matrix{K}}(undef, n)
    dims = zeros(Int, n)
    for i in 1:n
        B = FL.colspace(f.comps[i])
        bases[i] = B
        dims[i] = size(B, 2)
    end

    preds = N.edge_maps.preds
    succs = N.edge_maps.succs
    maps_from_pred = [Vector{Matrix{K}}(undef, length(preds[v])) for v in 1:n]
    maps_to_succ   = [Vector{Matrix{K}}(undef, length(succs[u])) for u in 1:n]

    @inbounds for u in 1:n
        su = succs[u]
        Nu = N.edge_maps.maps_to_succ[u]
        outu = maps_to_succ[u]
        Bu = bases[u]
        du = size(Bu, 2)
        for j in eachindex(su)
            v = su[j]
            Bv = bases[v]
            dv = size(Bv, 2)
            Auv = if du == 0
                zeros(K, dv, 0)
            elseif dv == 0
                zeros(K, 0, du)
            else
                T = Nu[j] * Bu
                FL.solve_fullcolumn(Bv, T)
            end
            outu[j] = Auv
            ip = MD._find_sorted_index(preds[v], u)
            maps_from_pred[v][ip] = Auv
        end
    end

    storeIm = MD.CoverEdgeMapStore{K,Matrix{K}}(preds, succs, maps_from_pred, maps_to_succ, N.edge_maps.nedges)
    Im = MD.PModule{K}(Q, dims, storeIm)
    iota = MD.PMorphism(Im, N, [bases[i] for i in 1:n])
    return Im, iota
end

function _ab_cokernel_module_old(iota::MD.PMorphism{K}; cache::Union{Nothing,MD.CoverCache}=nothing) where {K}
    E = iota.cod
    Q = E.Q
    n = FF.nvertices(Q)
    Cdims = zeros(Int, n)
    qcomps = Vector{Matrix{K}}(undef, n)
    for i in 1:n
        Bi = FL.colspace(iota.comps[i])
        Ni = FL.nullspace(transpose(Bi))
        Cdims[i] = size(Ni, 2)
        qcomps[i] = transpose(Ni)
    end

    Cedges = Dict{Tuple{Int,Int}, Matrix{K}}()
    cc = (cache === nothing ? MD._get_cover_cache(Q) : cache)
    @inbounds for u in 1:n
        su = FF._succs(cc, u)
        maps_u = E.edge_maps.maps_to_succ[u]
        for j in eachindex(su)
            v = su[j]
            if Cdims[u] > 0 && Cdims[v] > 0
                X = FL.solve_fullcolumn(transpose(qcomps[u]), transpose(qcomps[v] * maps_u[j]))
                Cedges[(u, v)] = transpose(X)
            else
                Cedges[(u, v)] = zeros(K, Cdims[v], Cdims[u])
            end
        end
    end

    Cmod = MD.PModule{K}(Q, Cdims, Cedges)
    q = MD.PMorphism(E, Cmod, qcomps)
    return Cmod, q
end

function _ab_pushout_old(f::MD.PMorphism{K}, g::MD.PMorphism{K};
                         cache::Union{Nothing,MD.CoverCache}=nothing) where {K}
    A = f.dom
    B = f.cod
    C = g.cod
    S = MD.direct_sum(B, C)
    Q = S.Q
    phi_comps = Vector{Matrix{K}}(undef, FF.nvertices(Q))
    @inbounds for u in 1:FF.nvertices(Q)
        fu = f.comps[u]
        gu = g.comps[u]
        b = size(fu, 1)
        dimC = size(gu, 1)
        a = size(fu, 2)
        M = Matrix{K}(undef, b + dimC, a)
        if b > 0
            copyto!(view(M, 1:b, :), fu)
        end
        if dimC > 0
            @inbounds for i in 1:dimC, j in 1:a
                M[b + i, j] = -gu[i, j]
            end
        end
        phi_comps[u] = M
    end
    phi = MD.PMorphism{K}(A, S, phi_comps)
    P, q = _ab_cokernel_module_old(phi; cache=cache)
    inB_comps = Vector{Matrix{K}}(undef, FF.nvertices(Q))
    inC_comps = Vector{Matrix{K}}(undef, FF.nvertices(Q))
    @inbounds for u in 1:FF.nvertices(Q)
        qu = q.comps[u]
        b = B.dims[u]
        dimC = C.dims[u]
        inB_comps[u] = copy(view(qu, :, 1:b))
        inC_comps[u] = copy(view(qu, :, (b + 1):(b + dimC)))
    end
    inB = MD.PMorphism{K}(B, P, inB_comps)
    inC = MD.PMorphism{K}(C, P, inC_comps)
    return P, inB, inC, q, phi
end

function _ab_pullback_old(f::MD.PMorphism{K}, g::MD.PMorphism{K};
                          cache::Union{Nothing,MD.CoverCache}=nothing) where {K}
    B = f.dom
    C = g.dom
    D = f.cod
    S = MD.direct_sum(B, C)
    Q = S.Q
    psi_comps = Vector{Matrix{K}}(undef, FF.nvertices(Q))
    @inbounds for u in 1:FF.nvertices(Q)
        fu = f.comps[u]
        gu = g.comps[u]
        d = size(fu, 1)
        b = size(fu, 2)
        dimC = size(gu, 2)
        M = Matrix{K}(undef, d, b + dimC)
        if b > 0
            copyto!(view(M, :, 1:b), fu)
        end
        if dimC > 0
            @inbounds for i in 1:d, j in 1:dimC
                M[i, b + j] = -gu[i, j]
            end
        end
        psi_comps[u] = M
    end
    psi = MD.PMorphism{K}(S, D, psi_comps)
    P, iota = _ab_kernel_with_inclusion_old(psi; cache=cache)
    prB_comps = Vector{Matrix{K}}(undef, FF.nvertices(Q))
    prC_comps = Vector{Matrix{K}}(undef, FF.nvertices(Q))
    @inbounds for u in 1:FF.nvertices(Q)
        iu = iota.comps[u]
        b = B.dims[u]
        dimC = C.dims[u]
        prB_comps[u] = copy(view(iu, 1:b, :))
        prC_comps[u] = copy(view(iu, (b + 1):(b + dimC), :))
    end
    prB = MD.PMorphism{K}(P, B, prB_comps)
    prC = MD.PMorphism{K}(P, C, prC_comps)
    return P, prB, prC, iota, psi
end

function _ab_morphism_equal(a::MD.PMorphism, b::MD.PMorphism)
    a.dom.dims == b.dom.dims || return false
    a.cod.dims == b.cod.dims || return false
    for i in eachindex(a.comps)
        A = a.comps[i]
        B = b.comps[i]
        A == B || return false
    end
    return true
end

function _ab_pmodule_equal(A::MD.PModule, B::MD.PModule)
    A.dims == B.dims || return false
    for ((u, v), Muv) in A.edge_maps
        Nuv = B.edge_maps[u, v]
        Muv == Nuv || return false
    end
    return true
end

@testset "Abelian-category API" begin
    P = chain_poset(1)

    # -------------------------------------------------------------------------
    # Kernel / image / cokernel / coimage
    # -------------------------------------------------------------------------
    A = _vspace_module(P, 2)
    B = _vspace_module(P, 3)

    f_mat = Matrix{Kc}([
        CM.coerce(field, 1) CM.coerce(field, 0);
        CM.coerce(field, 0) CM.coerce(field, 0);
        CM.coerce(field, 0) CM.coerce(field, 0)
    ])
    f = MD.PMorphism(A, B, [f_mat])

    Ker, iK = TO.kernel_with_inclusion(f)
    @test Ker.dims == [1]
    @test f.comps[1] * iK.comps[1] == zeros(Kc, 3, 1)
    @test TO.kernel(f).dims == Ker.dims

    Im, iIm = TO.image_with_inclusion(f)
    @test Im.dims == [1]
    @test TO.image(f).dims == [1]

    # Factorization test: since iIm is an inclusion, f should factor through it.
    X = FL.solve_fullcolumn(iIm.comps[1], f.comps[1])
    @test iIm.comps[1] * X == f.comps[1]

    Cok, q = TO.cokernel_with_projection(f)
    @test Cok.dims == [2]
    @test q.comps[1] * f.comps[1] == zeros(Kc, 2, 2)
    @test TO.cokernel(f).dims == [2]

    Coim, pco = TO.coimage_with_projection(f)
    @test Coim.dims == [1]
    @test pco.comps[1] * iK.comps[1] == zeros(Kc, 1, 1)
    @test TO.coimage(f).dims == [1]

    # Quotient by the image submodule should match the cokernel.
    Simg = TO.image_submodule(f)
    Qmod = TO.quotient(Simg)
    @test Qmod.dims == Cok.dims

    # Ambient-restating quotient overloads are intentionally absent from the public surface.
    @test_throws MethodError TO.quotient(B, Simg)
    @test_throws MethodError TO.quotient(B, iIm)
    @test_throws MethodError TO.quotient_with_projection(B, Simg)
    @test_throws MethodError TO.quotient_with_projection(B, iIm)

    # -------------------------------------------------------------------------
    # Pushout / pullback (1-vertex sanity checks)
    # -------------------------------------------------------------------------
    A1 = _vspace_module(P, 1)
    B1 = _vspace_module(P, 1)
    C1 = _vspace_module(P, 1)

    f_id = MD.PMorphism(A1, B1, [reshape(Kc[1], 1, 1)])
    g_id = MD.PMorphism(A1, C1, [reshape(Kc[1], 1, 1)])

    Pout, inB, inC, qpo, phi = TO.AbelianCategories.pushout(f_id, g_id)
    @test Pout.dims == [1]
    @test inB.comps[1] * f_id.comps[1] == inC.comps[1] * g_id.comps[1]

    # Pullback of identities should be the diagonal (dim 1).
    D1 = _vspace_module(P, 1)
    f_toD = MD.PMorphism(B1, D1, [reshape(Kc[1], 1, 1)])
    g_toD = MD.PMorphism(C1, D1, [reshape(Kc[1], 1, 1)])

    Pin, prB, prC, iota, psi = TO.AbelianCategories.pullback(f_toD, g_toD)
    @test Pin.dims == [1]
    @test f_toD.comps[1] * prB.comps[1] == g_toD.comps[1] * prC.comps[1]

    # -------------------------------------------------------------------------
    # Short exact sequences
    # -------------------------------------------------------------------------
    A2 = _vspace_module(P, 1)
    B2 = _vspace_module(P, 2)
    C2 = _vspace_module(P, 1)

    i_mat = reshape(Kc[1, 0], 2, 1)
    p_mat = reshape(Kc[0, 1], 1, 2)

    i = MD.PMorphism(A2, B2, [i_mat])
    p = MD.PMorphism(B2, C2, [p_mat])

    # Canonical public constructor.
    ses = TO.short_exact_sequence(i, p)
    @test TO.is_exact(ses)

    # Concrete container constructor remains available when explicitly desired.
    ses_ctor = TO.ShortExactSequence(i, p)
    @test TO.is_exact(ses_ctor)

    # A non-exact variant: switch the projection.
    p_bad = MD.PMorphism(B2, C2, [reshape(Kc[1, 0], 1, 2)])
    ses_bad = TO.ShortExactSequence(i, p_bad; check=false)
    @test !TO.is_exact(ses_bad)

    # With zero composite, exactness can still fail at either end or in
    # the middle. The last pair is injective and surjective at the ends.
    @test !TO.is_exact(TO.ShortExactSequence(MD.zero_morphism(A2, B2), p; check=false))
    @test !TO.is_exact(TO.ShortExactSequence(i, MD.zero_morphism(B2, C2); check=false))
    wide = _vspace_module(P, 3)
    left = MD.PMorphism(A2, wide, [reshape(Kc[1,0,0], 3, 1)])
    right = MD.PMorphism(wide, C2, [reshape(Kc[0,0,1], 1, 3)])
    @test !TO.is_exact(TO.ShortExactSequence(left, right; check=false))

    # -------------------------------------------------------------------------
    # Snake lemma (rank sanity check for the connecting morphism)
    # -------------------------------------------------------------------------
    # Top SES: 0 -> Q -> Q^2 -> Q -> 0
    At = _vspace_module(P, 1)
    Bt = _vspace_module(P, 2)
    Ct = _vspace_module(P, 1)
    it = MD.PMorphism(At, Bt, [reshape(Kc[1, 0], 2, 1)])
    pt = MD.PMorphism(Bt, Ct, [reshape(Kc[0, 1], 1, 2)])
    top = TO.ShortExactSequence(it, pt)

    # Bottom SES: 0 -> Q^2 -> Q^3 -> Q -> 0
    Ab = _vspace_module(P, 2)
    Bb = _vspace_module(P, 3)
    Cb = _vspace_module(P, 1)
    ib = MD.PMorphism(Ab, Bb, [Matrix{Kc}([
        CM.coerce(field, 1) CM.coerce(field, 0);
        CM.coerce(field, 0) CM.coerce(field, 1);
        CM.coerce(field, 0) CM.coerce(field, 0)
    ])])
    pb = MD.PMorphism(Bb, Cb, [reshape(Kc[0, 0, 1], 1, 3)])
    bottom = TO.ShortExactSequence(ib, pb)

    # Vertical maps: alpha injective, beta injective, gamma = 0.
    alpha = MD.PMorphism(At, Ab, [reshape(Kc[1, 0], 2, 1)])
    beta = MD.PMorphism(Bt, Bb, [Matrix{Kc}([
        CM.coerce(field, 1) CM.coerce(field, 0);
        CM.coerce(field, 0) CM.coerce(field, 1);
        CM.coerce(field, 0) CM.coerce(field, 0)
    ])])
    gamma = MD.PMorphism(Ct, Cb, [reshape(Kc[0], 1, 1)])

    sn = TO.snake_lemma(top, bottom, alpha, beta, gamma)
    delta = sn.delta
    @test_throws MethodError TO.snake_lemma(it, pt, ib, pb, alpha, beta, gamma)

    @test sn.kerC[1].dims == [1]   # ker(gamma) = Ct
    @test sn.cokA[1].dims == [1]   # coker(alpha) has dim 1
    @test FL.rank(delta.comps[1]) == 1
    @test !TO.is_zero_morphism(delta)

    @testset "Products/coproducts/equalizers/coequalizers + diagram interface" begin
        # Use a 1-vertex poset to keep the matrices small and the universal
        # property checks completely explicit.
        P1 = chain_poset(1)
        Z = TO.zero_pmodule(P1; field=field)

        A = _vspace_module(P1, 2)
        B = _vspace_module(P1, 3)

        # --- biproduct sanity: p_i o i_j = delta_ij, and i1 p1 + i2 p2 = id
        S, iA, iB, pA, pB = TO.biproduct(A, B)

        @test pA.comps[1] * iA.comps[1] == Matrix{Kc}(I, 2, 2)
        @test pB.comps[1] * iB.comps[1] == Matrix{Kc}(I, 3, 3)
        @test pA.comps[1] * iB.comps[1] == zeros(Kc, 2, 3)
        @test pB.comps[1] * iA.comps[1] == zeros(Kc, 3, 2)

        @test iA.comps[1] * pA.comps[1] + iB.comps[1] * pB.comps[1] == Matrix{Kc}(I, 5, 5)

        # --- product/coproduct wrappers exist and return the expected maps
        Pprod, prA, prB = TO.product(A, B)
        Ccop, inA, inB = TO.coproduct(A, B)
        @test prA isa MD.PMorphism
        @test prB isa MD.PMorphism
        @test inA isa MD.PMorphism
        @test inB isa MD.PMorphism
        @test_throws MethodError TO.product(A, B, A)
        @test_throws MethodError TO.coproduct(A, B, A)

        # Explicit universal property check for product:
        # given maps f:X->A and g:X->B, we can build (f,g): X -> A x B
        # and verify prA*(f,g)=f and prB*(f,g)=g.
        X = _vspace_module(P1, 2)
        f = MD.id_morphism(X)  # X -> A (both 2-dim, so treat as "identity")
        # A real map X->B: 3x2
        g = TO.PMorphism(X, B, [Kc[1 0; 0 1; 0 0]])

        # (f,g) : X -> Pprod has block form [f; g]
        fg = TO.PMorphism(X, Pprod, [vcat(f.comps[1], g.comps[1])])

        @test prA.comps[1] * fg.comps[1] == f.comps[1]
        @test prB.comps[1] * fg.comps[1] == g.comps[1]

        # --- equalizer/coequalizer checks
        # Build a nonzero map h : A -> B
        h = TO.PMorphism(A, B, [Kc[1 0; 0 1; 0 0]])
        z = TO.zero_morphism(A, B)

        E, e = TO.equalizer(h, z)
    @test e isa MD.PMorphism
        # h o e == 0 o e
        he = compose_morphism(h, e)
        ze = compose_morphism(z, e)
        @test he.comps[1] == ze.comps[1]

        Q, q = TO.coequalizer(h, z)
    @test q isa MD.PMorphism
        # q o h == q o 0
        qh = compose_morphism(q, h)
        qz = compose_morphism(q, z)
        @test qh.comps[1] == qz.comps[1]

        # --- diagram object interface: limit/colimit dispatch
        Ddisc = TO.DiscretePairDiagram(A, B)
        _, dprA, dprB = TO.limit(Ddisc)
    @test dprA isa MD.PMorphism
    @test dprB isa MD.PMorphism

        Dpar = TO.ParallelPairDiagram(h, z)
        _, de = TO.limit(Dpar)
    @test de isa MD.PMorphism

        Dspan = TO.SpanDiagram(h, z)  # A -> B, A -> B (same codomain is fine for pushout)
        PO, p1, p2 = TO.colimit(Dspan)
    @test p1 isa MD.PMorphism
    @test p2 isa MD.PMorphism

        Dcosp = TO.CospanDiagram(h, z) # A -> B and A -> B; pullback exists
        PB, r1, r2 = TO.limit(Dcosp)
    @test r1 isa MD.PMorphism
    @test r2 isa MD.PMorphism
    end


end

@testset "Abelian-category API (all fields)" begin
    P = chain_poset(1)

    function vmod(d::Int)
        edge = Dict{Tuple{Int,Int}, Matrix{Kc}}()
        return MD.PModule{Kc}(P, [d], edge)
    end

    A = vmod(2)
    B = vmod(3)

    f_mat = Matrix{Kc}([
        one(Kc)  zero(Kc);
        zero(Kc) zero(Kc);
        zero(Kc) zero(Kc)
    ])
    f = MD.PMorphism(A, B, [f_mat])

    Kmod, iK = TO.kernel_with_inclusion(f)
    @test Kmod.dims == [1]
    @test f.comps[1] * iK.comps[1] == zeros(Kc, 3, 1)
    @test TO.kernel(f).dims == Kmod.dims

    Im, iIm = TO.image_with_inclusion(f)
    @test Im.dims == [1]
    @test TO.image(f).dims == [1]

    Cok, q = TO.cokernel_with_projection(f)
    @test Cok.dims == [2]
    @test q.comps[1] * f.comps[1] == zeros(Kc, 2, 2)
    @test TO.cokernel(f).dims == [2]

    Coim, pco = TO.coimage_with_projection(f)
    @test Coim.dims == [1]
    @test pco.comps[1] * iK.comps[1] == zeros(Kc, 1, 1)
    @test TO.coimage(f).dims == [1]
end

@testset "Abelian sparse edge-store propagation" begin
    P = chain_poset(4)
    d = 3
    edge = Dict{Tuple{Int,Int}, SparseMatrixCSC{Kc,Int}}()
    for (u, v) in FF.cover_edges(P)
        A = spzeros(Kc, d, d)
        A[1, 1] = CM.coerce(field, 1)
        A[2, 2] = CM.coerce(field, 1)
        A[3, 3] = CM.coerce(field, 1)
        edge[(u, v)] = A
    end
    M = MD.PModule{Kc}(P, fill(d, FF.nvertices(P)), edge)
    zcomps = [spzeros(Kc, d, d) for _ in 1:FF.nvertices(P)]
    z = MD.PMorphism(M, M, zcomps)

    Kmod, _ = TO.kernel_with_inclusion(z)
    Imod, _ = TO.image_with_inclusion(z)
    Cmod, _ = TO.cokernel_with_projection(z)

    function _first_edge_map(X::MD.PModule)
        for maps in X.edge_maps.maps_to_succ
            isempty(maps) || return maps[1]
        end
        return nothing
    end

    fk = _first_edge_map(Kmod)
    fi = _first_edge_map(Imod)
    fc = _first_edge_map(Cmod)
    @test fk !== nothing && fk isa SparseMatrixCSC
    @test fi !== nothing && fi isa SparseMatrixCSC
    @test fc !== nothing && fc isa SparseMatrixCSC
end

@testset "Abelian cokernel induced-map oracle (multi-vertex)" begin
    P = chain_poset(8)
    _, B, iota = _ab_build_morphism_fixture(P; rank_part=3, ker_part=3, coker_part=3, seed=Int(0xAB11))
    cc = MD._get_cover_cache(P)

    Cnew, qnew = TO.cokernel_with_projection(iota; cache=cc)
    Cold, qold = _ab_cokernel_module_old(iota; cache=cc)

    @test Cnew.dims == Cold.dims
    @test qnew.dom.dims == qold.dom.dims
    @test qnew.cod.dims == qold.cod.dims

    for ((u, v), Anew) in Cnew.edge_maps
        Aold = Cold.edge_maps[u, v]
        lhs = Anew * qnew.comps[u]
        rhs = qnew.comps[v] * B.edge_maps[u, v]
        @test Anew == Aold
        @test lhs == rhs
    end
    # q * iota = 0 by cokernel property.
    for u in 1:FF.nvertices(P)
        Z = qnew.comps[u] * iota.comps[u]
        @test Z == zeros(Kc, size(Z, 1), size(Z, 2))
    end
end

@testset "Abelian image parity (multi-vertex)" begin
    P = chain_poset(8)
    _, _, f = _ab_build_morphism_fixture(P; rank_part=3, ker_part=3, coker_part=3, seed=Int(0xAB12))
    cc = MD._get_cover_cache(P)

    Imnew, iImnew = TO.image_with_inclusion(f; cache=cc)
    Imold, iImold = _ab_image_with_inclusion_old(f; cache=cc)
    @test _ab_pmodule_equal(Imnew, Imold)
    @test _ab_morphism_equal(iImnew, iImold)
end

@testset "Abelian pushout/pullback parity (multi-vertex)" begin
    P = chain_poset(8)
    _, _, f = _ab_build_morphism_fixture(P; rank_part=3, ker_part=3, coker_part=3, seed=Int(0xAB31))
    z = MD.zero_morphism(f.dom, f.cod)
    cc = MD._get_cover_cache(P)

    Pnew, inBnew, inCnew, qnew, phinew = TO.AbelianCategories.pushout(f, z; cache=cc)
    Pold, inBold, inCold, qold, phiold = _ab_pushout_old(f, z; cache=cc)
    @test _ab_pmodule_equal(Pnew, Pold)
    @test _ab_morphism_equal(inBnew, inBold)
    @test _ab_morphism_equal(inCnew, inCold)
    @test _ab_morphism_equal(qnew, qold)
    @test _ab_morphism_equal(phinew, phiold)

    PBnew, prBnew, prCnew, iotanew, psinew = TO.AbelianCategories.pullback(f, z; cache=cc)
    PBold, prBold, prCold, iotaold, psiold = _ab_pullback_old(f, z; cache=cc)
    @test _ab_pmodule_equal(PBnew, PBold)
    @test _ab_morphism_equal(prBnew, prBold)
    @test _ab_morphism_equal(prCnew, prCold)
    @test _ab_morphism_equal(iotanew, iotaold)
    @test _ab_morphism_equal(psinew, psiold)
end

@testset "Abelian universal maps on branching posets" begin
    AB = TO.AbelianCategories
    # Conjugate a constant diagram by a different shear at each vertex.
    # N^2 = 0, so the inverse of I + N is I - N over every field.
    function diagram(P, d, seed, storage)
        n = FF.nvertices(P)
        changes = [zeros(Kc,d,d) for _ in 1:n]
        for v in 1:n, j in 2:d
            changes[v][1,j] = c(mod(seed*v + j*v + j, 5) - 2)
        end
        bases = [eye_mat(d) + N for N in changes]
        inverses = [eye_mat(d) - N for N in changes]
        edges = Dict((u,v) => storage(bases[v] * inverses[u]) for (u,v) in FF.cover_edges(P))
        M = MD.PModule{Kc}(P, fill(d,n), edges)
        return (; M, bases, inverses)
    end
    function arrow(A, B, F, storage)
        comps = [storage(L * F * R) for (L,R) in zip(B.bases, A.inverses)]
        return MD.PMorphism(A.M, B.M, comps)
    end

    for P in (diamond_poset(), _ab_two_layer_poset(3,4)), storage in (identity, sparse)
        A = diagram(P, 3, 1, storage)
        B = diagram(P, 2, 2, storage)
        D = diagram(P, 4, 3, storage)
        f = arrow(A, B, Kc[1 -1 0; 1 -1 0], storage)
        g = arrow(A, D, Kc[1 0 1; 0 1 1; 0 0 0; 1 1 2], storage)
        h = arrow(D, B, Kc[0 1 -1 1; 1 0 1 0], storage)
        @test all(x -> MD.check_morphism(x).valid, (f,g,h))

        S, b, d, q, phi = AB.pushout(f, g)
        T, a, e, i, psi = AB.pullback(f, h)
        @test b.dom === B.M && d.dom === D.M && b.cod === d.cod === S
        @test a.cod === A.M && e.cod === D.M && a.dom === e.dom === T
        @test phi.dom === A.M && phi.cod === q.dom && q.cod === S
        @test psi.cod === B.M && psi.dom === i.cod && i.dom === T
        @test all(x -> MD.check_morphism(x).valid, (a,b,d,e,q,phi,i,psi))
        @test MD.check_module_functoriality(S).valid
        @test MD.check_module_functoriality(T).valid
        for v in eachindex(S.dims)
            F, G, H = f.comps[v], g.comps[v], h.comps[v]
            @test phi.comps[v] == vcat(F, -G)
            @test psi.comps[v] == hcat(F, -H)
            @test hcat(b.comps[v], d.comps[v]) == q.comps[v]
            @test vcat(a.comps[v], e.comps[v]) == i.comps[v]
            @test b.comps[v] * F == d.comps[v] * G
            @test F * a.comps[v] == H * e.comps[v]
            # Together with the two equalities, these ranks certify the
            # universal property, including uniqueness of the factor maps.
            @test FL.rank(q.comps[v]) == S.dims[v] == q.dom.dims[v] - FL.rank(phi.comps[v])
            @test FL.rank(i.comps[v]) == T.dims[v] == i.cod.dims[v] - FL.rank(psi.comps[v])
        end

        # Include a zero summand. Both sides of a finite sum use precisely
        # the same ordering, even across empty blocks.
        mods = MD.PModule{Kc}[A.M, MD.zero_pmodule(P; field), B.M, D.M]
        sum_obj, injections = AB.coproduct(mods)
        product_obj, projections = AB.product(mods)
        @test _ab_pmodule_equal(sum_obj, product_obj)
        @test all(x -> MD.check_morphism(x).valid, injections)
        @test all(x -> MD.check_morphism(x).valid, projections)
        for v in eachindex(sum_obj.dims)
            @test hcat((j.comps[v] for j in injections)...) == eye_mat(sum_obj.dims[v])
            @test vcat((p.comps[v] for p in projections)...) == eye_mat(sum_obj.dims[v])
        end
        @test_throws ArgumentError AB.pushout(f, h)
        @test_throws ArgumentError AB.pullback(f, g)
    end
end

@testset "Abelian transport with mixed stalk coordinates" begin
    AB = TO.AbelianCategories
    P = _ab_two_layer_poset(3, 1)
    # A zero space, a coordinate line and a general line map into a
    # plane with no identity minor. This exercises one solve for all inputs.
    comps = [zeros(Kc, 0, 0), reshape(Kc[0,1],2,1), reshape(Kc[1,1],2,1),
             Kc[1 1; 1 0; 1 1]]
    # Repeating the first row keeps the two columns independent over F2.
    A = MD.PModule{Kc}(P, [0,1,1,2], Dict((1,4)=>zeros(Kc,2,0),
        (2,4)=>reshape(Kc[1,0],2,1), (3,4)=>reshape(Kc[0,1],2,1)))
    B = MD.PModule{Kc}(P, [0,2,2,3], Dict((1,4)=>zeros(Kc,3,0),
        (2,4)=>Kc[0 1; 0 1; 0 1], (3,4)=>Kc[1 0; 0 0; 1 0]))
    f = MD.PMorphism(A, B, comps)
    @test MD.check_morphism(f).valid
    J, j = AB.image_with_inclusion(f)
    @test J.dims == A.dims
    @test MD.check_morphism(j).valid
    @test _ab_pmodule_equal(J, AB.image(f))
    @test AB._StalkBasis(comps[end]).rows === nothing
    @test _ab_pmodule_equal(AB.quotient(j), AB.cokernel(f))
    zero_arrow = MD.zero_morphism(A, B)
    @test_throws ErrorException AB.quotient(zero_arrow)
    @test_throws ErrorException AB.quotient_with_projection(zero_arrow)
end

@testset "Abelian constructions with equal arrows" begin
    P = chain_poset(8)
    A, B, f = _ab_build_morphism_fixture(P; rank_part=3, ker_part=3, coker_part=3, seed=Int(0xAB32))

    E, e = TO.equalizer(f, f)
    @test E.dims == A.dims
    @test _ab_morphism_equal(e, MD.id_morphism(A))

    Q, q = TO.coequalizer(f, f)
    @test Q.dims == B.dims
    @test _ab_morphism_equal(q, MD.id_morphism(B))

    copy_f = MD.PMorphism(A, B, copy.(f.comps))
    for construction in (TO.AbelianCategories.pushout, TO.AbelianCategories.pullback)
        repeated = construction(f, f)
        distinct = construction(f, copy_f)
        @test _ab_pmodule_equal(first(repeated), first(distinct))
        for (a, b) in zip(Base.tail(repeated), Base.tail(distinct))
            @test _ab_morphism_equal(a, b)
            @test MD.check_morphism(a).valid
        end
    end

    Cokf = TO.cokernel(f)
    Pnew, inBnew, inCnew, qnew, phinew = TO.AbelianCategories.pushout(f, f)
    @test Pnew.dims == B.dims .+ Cokf.dims
    for u in 1:FF.nvertices(P)
        lhs = inBnew.comps[u] * f.comps[u]
        rhs = inCnew.comps[u] * f.comps[u]
        zero_block = zeros(Kc, size(qnew.comps[u], 1), size(phinew.comps[u], 2))
        @test lhs == rhs
        @test qnew.comps[u] * phinew.comps[u] == zero_block
    end

    Kerf = TO.kernel(f)
    PBnew, prBnew, prCnew, iotanew, psinew = TO.AbelianCategories.pullback(f, f)
    @test PBnew.dims == A.dims .+ Kerf.dims
    for u in 1:FF.nvertices(P)
        lhs = f.comps[u] * prBnew.comps[u]
        rhs = f.comps[u] * prCnew.comps[u]
        zero_block = zeros(Kc, size(psinew.comps[u], 1), size(iotanew.comps[u], 2))
        @test lhs == rhs
        @test psinew.comps[u] * iotanew.comps[u] == zero_block
    end
end

@testset "Abelian cache route parity" begin
    P = chain_poset(8)
    _, _, f = _ab_build_morphism_fixture(P; rank_part=3, ker_part=3, coker_part=3, seed=Int(0xAB33))
    z = MD.zero_morphism(f.dom, f.cod)
    cc = MD._get_cover_cache(P)

    Kcached, iKcached = TO.kernel_with_inclusion(f; cache=cc)
    Kauto, iKauto = TO.kernel_with_inclusion(f; cache=:auto)
    @test _ab_pmodule_equal(Kcached, Kauto)
    @test _ab_morphism_equal(iKcached, iKauto)

    Imcached, iImcached = TO.image_with_inclusion(f; cache=cc)
    Imauto, iImauto = TO.image_with_inclusion(f; cache=:auto)
    @test _ab_pmodule_equal(Imcached, Imauto)
    @test _ab_morphism_equal(iImcached, iImauto)

    Ccached, qcached = TO.cokernel_with_projection(f; cache=cc)
    Cauto, qauto = TO.cokernel_with_projection(f; cache=:auto)
    @test _ab_pmodule_equal(Ccached, Cauto)
    @test _ab_morphism_equal(qcached, qauto)

    Coimcached, pcached = TO.coimage_with_projection(f; cache=cc)
    Coimauto, pauto = TO.coimage_with_projection(f; cache=:auto)
    @test _ab_pmodule_equal(Coimcached, Coimauto)
    @test _ab_morphism_equal(pcached, pauto)

    @test _ab_pmodule_equal(TO.coimage(f; cache=cc), TO.coimage(f; cache=:auto))
    @test _ab_pmodule_equal(TO.image(f; cache=cc), TO.image(f; cache=:auto))
    @test _ab_pmodule_equal(TO.quotient(iImcached; cache=cc), TO.quotient(iImcached; cache=:auto))
    @test _ab_pmodule_equal(TO.quotient(TO.submodule(iImcached; check_mono=false); cache=cc),
                            TO.quotient(TO.submodule(iImcached; check_mono=false); cache=:auto))

    Qcached, qqcached = TO.quotient_with_projection(iImcached; cache=cc)
    Qauto, qqauto = TO.quotient_with_projection(iImauto; cache=:auto)
    @test _ab_pmodule_equal(Qcached, Qauto)
    @test _ab_morphism_equal(qqcached, qqauto)

    Pcached, inBcached, inCcached, qPcached, phicached = TO.AbelianCategories.pushout(f, z; cache=cc)
    Pauto, inBauto, inCauto, qPauto, phiauto = TO.AbelianCategories.pushout(f, z; cache=:auto)
    @test _ab_pmodule_equal(Pcached, Pauto)
    @test _ab_morphism_equal(inBcached, inBauto)
    @test _ab_morphism_equal(inCcached, inCauto)
    @test _ab_morphism_equal(qPcached, qPauto)
    @test _ab_morphism_equal(phicached, phiauto)

    PBcached, prBcached, prCcached, iotacached, psicached = TO.AbelianCategories.pullback(f, z; cache=cc)
    PBauto, prBauto, prCauto, iotaauto, psiauto = TO.AbelianCategories.pullback(f, z; cache=:auto)
    @test _ab_pmodule_equal(PBcached, PBauto)
    @test _ab_morphism_equal(prBcached, prBauto)
    @test _ab_morphism_equal(prCcached, prCauto)
    @test _ab_morphism_equal(iotacached, iotaauto)
    @test _ab_morphism_equal(psicached, psiauto)

    P1 = chain_poset(1)
    cc1 = MD._get_cover_cache(P1)
    A2 = _vspace_module(P1, 1)
    B2 = _vspace_module(P1, 2)
    C2 = _vspace_module(P1, 1)
    i = MD.PMorphism(A2, B2, [reshape(Kc[1, 0], 2, 1)])
    p = MD.PMorphism(B2, C2, [reshape(Kc[0, 1], 1, 2)])

    ses_cached = TO.ShortExactSequence(i, p; check=false)
    ses_auto = TO.ShortExactSequence(i, p; check=false)
    @test TO.is_exact(ses_cached; cache=cc1)
    @test TO.is_exact(ses_auto; cache=:auto)
    @test ses_cached.exact == ses_auto.exact

    function _snake_fixture()
        At = _vspace_module(P1, 1)
        Bt = _vspace_module(P1, 2)
        Ct = _vspace_module(P1, 1)
        it = MD.PMorphism(At, Bt, [reshape(Kc[1, 0], 2, 1)])
        pt = MD.PMorphism(Bt, Ct, [reshape(Kc[0, 1], 1, 2)])
        top = TO.ShortExactSequence(it, pt)

        Ab = _vspace_module(P1, 2)
        Bb = _vspace_module(P1, 3)
        Cb = _vspace_module(P1, 1)
        ib = MD.PMorphism(Ab, Bb, [Matrix{Kc}([
            CM.coerce(field, 1) CM.coerce(field, 0);
            CM.coerce(field, 0) CM.coerce(field, 1);
            CM.coerce(field, 0) CM.coerce(field, 0)
        ])])
        pb = MD.PMorphism(Bb, Cb, [reshape(Kc[0, 0, 1], 1, 3)])
        bottom = TO.ShortExactSequence(ib, pb)

        alpha = MD.PMorphism(At, Ab, [reshape(Kc[1, 0], 2, 1)])
        beta = MD.PMorphism(Bt, Bb, [Matrix{Kc}([
            CM.coerce(field, 1) CM.coerce(field, 0);
            CM.coerce(field, 0) CM.coerce(field, 1);
            CM.coerce(field, 0) CM.coerce(field, 0)
        ])])
        gamma = MD.PMorphism(Ct, Cb, [reshape(Kc[0], 1, 1)])
        return top, bottom, alpha, beta, gamma
    end

    top_cached, bottom_cached, alpha_cached, beta_cached, gamma_cached = _snake_fixture()
    top_auto, bottom_auto, alpha_auto, beta_auto, gamma_auto = _snake_fixture()
    sn_cached = TO.snake_lemma(top_cached, bottom_cached, alpha_cached, beta_cached, gamma_cached; cache=cc1)
    sn_auto = TO.snake_lemma(top_auto, bottom_auto, alpha_auto, beta_auto, gamma_auto; cache=:auto)
    @test _ab_pmodule_equal(sn_cached.kerA[1], sn_auto.kerA[1])
    @test _ab_pmodule_equal(sn_cached.kerB[1], sn_auto.kerB[1])
    @test _ab_pmodule_equal(sn_cached.kerC[1], sn_auto.kerC[1])
    @test _ab_pmodule_equal(sn_cached.cokA[1], sn_auto.cokA[1])
    @test _ab_pmodule_equal(sn_cached.cokB[1], sn_auto.cokB[1])
    @test _ab_pmodule_equal(sn_cached.cokC[1], sn_auto.cokC[1])
    @test _ab_morphism_equal(sn_cached.k1, sn_auto.k1)
    @test _ab_morphism_equal(sn_cached.k2, sn_auto.k2)
    @test _ab_morphism_equal(sn_cached.delta, sn_auto.delta)
    @test _ab_morphism_equal(sn_cached.c1, sn_auto.c1)
    @test _ab_morphism_equal(sn_cached.c2, sn_auto.c2)

    lim_cached = TO.AbelianCategories.limit(TO.AbelianCategories.ParallelPairDiagram(f, z); cache=cc)
    lim_auto = TO.AbelianCategories.limit(TO.AbelianCategories.ParallelPairDiagram(f, z); cache=:auto)
    @test _ab_pmodule_equal(lim_cached[1], lim_auto[1])
    @test _ab_morphism_equal(lim_cached[2], lim_auto[2])

    col_cached = TO.AbelianCategories.colimit(TO.AbelianCategories.SpanDiagram(f, z); cache=cc)
    col_auto = TO.AbelianCategories.colimit(TO.AbelianCategories.SpanDiagram(f, z); cache=:auto)
    @test _ab_pmodule_equal(col_cached[1], col_auto[1])
    @test _ab_morphism_equal(col_cached[2], col_auto[2])
    @test _ab_morphism_equal(col_cached[3], col_auto[3])
    @test _ab_morphism_equal(col_cached[4], col_auto[4])
    @test _ab_morphism_equal(col_cached[5], col_auto[5])

    @test_throws ArgumentError TO.kernel(f; cache=cc1)
    @test_throws ArgumentError TO.image(f; cache=cc1)
    @test_throws ArgumentError TO.cokernel(f; cache=cc1)
    @test_throws ArgumentError TO.is_exact(ses_cached; cache=cc)
    @test_throws ArgumentError TO.equalizer(f, f; cache=cc1)
    @test_throws ArgumentError TO.coequalizer(f, f; cache=cc1)
    @test_throws TypeError TO.coimage(f; cache=nothing)
    @test_throws TypeError TO.cokernel_with_projection(f; cache=nothing)
    @test_throws ErrorException TO.coimage(f; cache=:bogus)
    @test_throws ErrorException TO.equalizer(f, z; cache=:bogus)
end

@testset "Rational kernel transport through direct one-shot solves" begin
    if field isa CM.QQField
        P = FF.ProductOfChainsPoset((4,))
        n, r = 16, 24
        C = [QQ(2i+j+1, i+3j+2) for i in 1:r, j in 1:n]
        A = hcat(Matrix{QQ}(I,r,r), C)
        expected_inclusion = vcat(-C, Matrix{QQ}(I,n,n))
        old = FL._QQ_NEMO_DIRECT_MIN_COLS[]
        try
            for threshold in (16, typemax(Int))
                FL._QQ_NEMO_DIRECT_MIN_COLS[] = threshold
                CM.clear_runtime_caches!()
                dom = MD.PModule{QQ}(P,fill(r+n,4),
                    Dict((u,v)=>QQ(v,u)*Matrix{QQ}(I,r+n,r+n) for (u,v) in FF.cover_edges(P)))
                cod = MD.PModule{QQ}(P,fill(r,4),
                    Dict((u,v)=>QQ(v,u)*Matrix{QQ}(I,r,r) for (u,v) in FF.cover_edges(P)))
                f = MD.PMorphism{QQ}(dom,cod,[copy(A) for _ in 1:4])
                K, inclusion = TO.kernel_with_inclusion(f)
                @test K.dims == fill(n,4)
                @test all(==(expected_inclusion),inclusion.comps)
                @test all(iszero,A*expected_inclusion)
                @test MD.check_morphism(inclusion).valid
                @test MD.check_module_functoriality(K;throw=true).valid
                for u in 1:4, v in u:4
                    @test MD.map_leq(K,u,v) == QQ(v,u)*Matrix{QQ}(I,n,n)
                end
            end
        finally
            FL._QQ_NEMO_DIRECT_MIN_COLS[] = old
            CM.clear_runtime_caches!()
        end
    end
end

@testset "AbelianCategories perf guards (kernel/image/cokernel)" begin
    if field isa CM.QQField
        function _median_time_alloc(fn::Function; reps::Int=3)
            ts = Float64[]
            bs = Int[]
            for _ in 1:reps
                GC.gc()
                m = @timed fn()
                push!(ts, m.time)
                push!(bs, m.bytes)
            end
            sort!(ts)
            sort!(bs)
            return ts[cld(reps, 2)], bs[cld(reps, 2)]
        end

        for (nverts, seed) in ((28, Int(0xAB22)), (64, Int(0xAB23)))
            P = chain_poset(nverts)
            _, _, f = _ab_build_morphism_fixture(P; rank_part=4, ker_part=4, coker_part=4, seed=seed)
            cc = MD._get_cover_cache(P)

            # Warmups.
            _ab_kernel_with_inclusion_old(f; cache=cc)
            TO.kernel_with_inclusion(f; cache=cc)
            _ab_image_with_inclusion_old(f; cache=cc)
            TO.image_with_inclusion(f; cache=cc)
            _ab_cokernel_module_old(f; cache=cc)
            TO.cokernel_with_projection(f; cache=cc)

            _, balloc_old_k = _median_time_alloc(() -> _ab_kernel_with_inclusion_old(f; cache=cc))
            _, balloc_new_k = _median_time_alloc(() -> TO.kernel_with_inclusion(f; cache=cc))
            # Kernel wall time is still heuristic-sensitive across QQ fixtures;
            # keep a stable allocation guard here and cover timing in the
            # dedicated benchmark harness instead.
            @test balloc_new_k <= 1.03 * balloc_old_k

            told_i, balloc_old_i = _median_time_alloc(() -> _ab_image_with_inclusion_old(f; cache=cc))
            tnew_i, balloc_new_i = _median_time_alloc(() -> TO.image_with_inclusion(f; cache=cc))
            # Tighten the local-noise relaxation from pure 2.5x ratio:
            # keep a moderate ratio plus small absolute slack for very short timings.
            @test tnew_i <= 2.10 * told_i + 0.004
            @test balloc_new_i <= 1.03 * balloc_old_i

            told_c, balloc_old_c = _median_time_alloc(() -> _ab_cokernel_module_old(f; cache=cc))
            tnew_c, balloc_new_c = _median_time_alloc(() -> TO.cokernel_with_projection(f; cache=cc))
            @test tnew_c <= 1.30 * told_c
            @test balloc_new_c <= 1.03 * balloc_old_c
        end

        # High-fanout fixture specifically exercises batched cokernel solves.
        Pf = _ab_two_layer_poset(6, 12)
        _, _, ff = _ab_build_morphism_fixture(Pf; rank_part=4, ker_part=4, coker_part=4, seed=Int(0xAB24))
        ccf = MD._get_cover_cache(Pf)

        _ab_cokernel_module_old(ff; cache=ccf)
        TO.cokernel_with_projection(ff; cache=ccf)
        told_f, _ = _median_time_alloc(() -> _ab_cokernel_module_old(ff; cache=ccf))
        tnew_f, _ = _median_time_alloc(() -> TO.cokernel_with_projection(ff; cache=ccf))
        @test tnew_f <= 1.20 * told_f
    else
        @test true
    end
end

# Local helper: check string is ASCII-only.
_is_ascii(s::AbstractString) = all(c -> Int(c) <= 0x7f, s)

@testset "Pretty printing: Submodule / ShortExactSequence / SnakeLemmaResult" begin
    P = chain_poset(1)

    # 1-vertex PModules (no edge maps needed).
    edge_maps = Dict{Tuple{Int,Int}, Matrix{Kc}}()

    A = MD.PModule{Kc}(P, [1], edge_maps)
    B = MD.PModule{Kc}(P, [2], edge_maps)
    C = MD.PModule{Kc}(P, [1], edge_maps)

    # i : A -> B (inclusion)
    i = MD.PMorphism(A, B, [reshape(Kc[1, 0], 2, 1)])

    # p : B -> C (projection)
    p = MD.PMorphism(B, C, [reshape(Kc[0, 1], 1, 2)])

    # --- PModule show ---
    field_label = field isa CM.QQField ? "QQ" : "F$(field.p)"
    sA0 = sprint(show, A)
    @test occursin("PModule", sA0)
    @test occursin("vertices=1", sA0)
    @test occursin("total_dim=1", sA0)
    @test _is_ascii(sA0)

    sA1 = sprint(show, MIME("text/plain"), A)
    @test occursin("PModule", sA1)
    @test occursin("field: $field_label", sA1)
    @test occursin("vertices: 1", sA1)
    @test occursin("total dimension: 1", sA1)
    @test _is_ascii(sA1)

    # --- PMorphism show ---
    si0 = sprint(show, i)
    @test occursin("PMorphism", si0)
    @test occursin("field=$field_label", si0)
    @test occursin("vertices=1", si0)
    @test occursin("nonzero_components=1", si0)
    @test _is_ascii(si0)

    si1 = sprint(show, MIME("text/plain"), i)
    @test occursin("PMorphism", si1)
    @test occursin("nonzero components: 1", si1)
    @test occursin("domain total dimension: 1", si1)
    @test occursin("codomain total dimension: 2", si1)
    @test _is_ascii(si1)

    # Compact summaries retain the counts under IOContext(:limit=>true).
    Pbig = chain_poset(20)
    dims_big = collect(1:20)
    Mbig = MD.PModule{Kc}(Pbig, dims_big, Dict{Tuple{Int,Int}, Matrix{Kc}}())

    sbig = sprint(show, Mbig; context=:limit=>true)
    @test occursin("vertices=20", sbig)
    @test occursin("total_dim=210", sbig)
    @test occursin("edge_count=19", sbig)
    @test _is_ascii(sbig)

    # --- Submodule show ---
    S = TO.submodule(i; check_mono=true)

    s1 = sprint(show, S)
    @test occursin("Submodule", s1)
    @test _is_ascii(s1)

    s2 = sprint(show, MIME("text/plain"), S)
    @test occursin("Submodule", s2)
    @test occursin("sub dims", s2)
    @test occursin("ambient dims", s2)
    @test _is_ascii(s2)

    # --- ShortExactSequence show (must not force exactness check) ---
    ses = TO.ShortExactSequence(i, p; check=false)
    @test ses.checked == false

    s3 = sprint(show, ses)
    @test occursin("ShortExactSequence", s3)
    @test _is_ascii(s3)
    @test ses.checked == false  # show must not mutate cached status

    s4 = sprint(show, MIME("text/plain"), ses)
    @test occursin("0 -> A -(i)-> B -(p)-> C -> 0", s4)
    @test occursin("exact = unknown", s4)
    @test _is_ascii(s4)
    @test ses.checked == false

    # --- SnakeLemmaResult show ---
    # Build a small snake lemma instance (1-vertex, so linear algebra is tiny).
    top = TO.ShortExactSequence(i, p; check=true)

    Ab = MD.PModule{Kc}(P, [2], edge_maps)
    Bb = MD.PModule{Kc}(P, [3], edge_maps)
    Cb = MD.PModule{Kc}(P, [1], edge_maps)

    ib = MD.PMorphism(Ab, Bb, [Matrix{Kc}([
        CM.coerce(field, 1) CM.coerce(field, 0);
        CM.coerce(field, 0) CM.coerce(field, 1);
        CM.coerce(field, 0) CM.coerce(field, 0)
    ])])
    pb = MD.PMorphism(Bb, Cb, [reshape(Kc[0, 0, 1], 1, 3)])
    bottom = TO.ShortExactSequence(ib, pb; check=true)

    alpha = MD.PMorphism(A, Ab, [reshape(Kc[1, 0], 2, 1)])
    beta  = MD.PMorphism(B, Bb, [Matrix{Kc}([
        CM.coerce(field, 1) CM.coerce(field, 0);
        CM.coerce(field, 0) CM.coerce(field, 1);
        CM.coerce(field, 0) CM.coerce(field, 0)
    ])])
    gamma = MD.PMorphism(C, Cb, [reshape(Kc[0], 1, 1)])

    sn = TO.snake_lemma(top, bottom, alpha, beta, gamma; check=true)

    s5 = sprint(show, sn)
    @test occursin("SnakeLemmaResult", s5)
    @test occursin("delta:", s5)
    @test _is_ascii(s5)

    s6 = sprint(show, MIME("text/plain"), sn)
    @test occursin("kerA -> kerB -> kerC --delta--> cokerA -> cokerB -> cokerC", s6)
    @test occursin("maps: k1, k2, delta, c1, c2", s6)
    @test _is_ascii(s6)
end

@testset "AbelianCategories UX surface" begin
    P = chain_poset(1)
    edge_maps = Dict{Tuple{Int,Int}, Matrix{Kc}}()

    A = MD.PModule{Kc}(P, [1], edge_maps)
    B = MD.PModule{Kc}(P, [2], edge_maps)
    C = MD.PModule{Kc}(P, [1], edge_maps)

    i = MD.PMorphism(A, B, [reshape(Kc[1, 0], 2, 1)])
    p = MD.PMorphism(B, C, [reshape(Kc[0, 1], 1, 2)])

    S = TO.submodule(i; check_mono=true)
    ses = TO.short_exact_sequence(i, p; check=true)

    Ab = MD.PModule{Kc}(P, [2], edge_maps)
    Bb = MD.PModule{Kc}(P, [3], edge_maps)
    Cb = MD.PModule{Kc}(P, [1], edge_maps)
    ib = MD.PMorphism(Ab, Bb, [Matrix{Kc}([
        CM.coerce(field, 1) CM.coerce(field, 0);
        CM.coerce(field, 0) CM.coerce(field, 1);
        CM.coerce(field, 0) CM.coerce(field, 0)
    ])])
    pb = MD.PMorphism(Bb, Cb, [reshape(Kc[0, 0, 1], 1, 3)])
    top = TO.short_exact_sequence(i, p; check=true)
    bottom = TO.short_exact_sequence(ib, pb; check=true)
    alpha = MD.PMorphism(A, Ab, [reshape(Kc[1, 0], 2, 1)])
    beta  = MD.PMorphism(B, Bb, [Matrix{Kc}([
        CM.coerce(field, 1) CM.coerce(field, 0);
        CM.coerce(field, 0) CM.coerce(field, 1);
        CM.coerce(field, 0) CM.coerce(field, 0)
    ])])
    gamma = MD.PMorphism(C, Cb, [reshape(Kc[0], 1, 1)])
    sn = TO.snake_lemma(top, bottom, alpha, beta, gamma; check=true)

    @test TO.check_submodule(S).valid
    @test TO.check_short_exact_sequence(ses).valid
    @test TO.check_snake_lemma(sn).valid
    @test TamerOp.Advanced.check_submodule === TO.check_submodule
    @test TamerOp.Advanced.check_short_exact_sequence === TO.check_short_exact_sequence
    @test TamerOp.Advanced.check_snake_lemma === TO.check_snake_lemma
    @test TamerOp.Advanced.validation_summary === TO.validation_summary
    @test TamerOp.Advanced.exactness_summary === TO.exactness_summary

    @test TO.submodule_object(S) === A
    @test TO.ambient_module === TO.AbelianCategories.ambient_module
    @test TO.ambient_module === TO.JordanInvariants.ambient_module
    @test TO.Advanced.ambient_module === TO.ambient_module
    @test TO.ambient_module(S) === B
    @test TO.inclusion_map(S) === i
    @test TO.inclusion_map(ses) === i
    @test TO.projection_map(ses) === p
    @test TO.connecting_map(sn) === sn.delta
    @test TO.kernel_objects(sn).A === sn.kerA[1]
    @test TO.kernel_inclusions(sn).B === sn.kerB[2]
    @test TO.cokernel_objects(sn).C === sn.cokC[1]
    @test TO.cokernel_projections(sn).A === sn.cokA[2]

    exsum = TO.exactness_summary(ses)
    @test exsum.checked
    @test exsum.exact
    @test exsum.ker_cached
    @test exsum.img_cached

    sdesc = TamerOp.Advanced.describe(S)
    @test sdesc.kind == :submodule
    @test TamerOp.Advanced.dimensions(S).submodule_total == 1

    sedesc = TamerOp.Advanced.describe(ses)
    @test sedesc.kind == :short_exact_sequence
    @test TamerOp.Advanced.dimensions(ses).A_total == 1

    sndesc = TamerOp.Advanced.describe(sn)
    @test sndesc.kind == :snake_lemma
    @test TamerOp.Advanced.dimensions(sn).kerA_total == sum(sn.kerA[1].dims)

    vrepr = TO.validation_summary(TO.check_short_exact_sequence(ses))
    @test occursin("ValidationSummary", sprint(show, MIME("text/plain"), vrepr))
    @test occursin("kind = short_exact_sequence", sprint(show, MIME("text/plain"), vrepr))

    @test occursin("Best practice", string(@doc TamerOp.AbelianCategories.check_submodule))
    @test occursin("exactness", lowercase(string(@doc TamerOp.AbelianCategories.exactness_summary)))
    @test occursin("kernel objects", lowercase(string(@doc TamerOp.AbelianCategories.kernel_objects)))

    Sbad = TO.Submodule{Kc}(MD.zero_morphism(A, B))
    @test !TO.check_submodule(Sbad).valid
    @test_throws ErrorException TO.check_submodule(Sbad; throw=true)

    pbad = MD.zero_morphism(B, C)
    sesbad = TO.ShortExactSequence(i, pbad; check=false)
    @test !TO.check_short_exact_sequence(sesbad).valid
    @test_throws ErrorException TO.check_short_exact_sequence(sesbad; throw=true)

    snbad = TO.SnakeLemmaResult(sn.kerA, sn.kerB, sn.kerC,
                                sn.cokA, sn.cokB, sn.cokC,
                                sn.k1, MD.id_morphism(sn.kerB[1]), sn.delta, sn.c1, sn.c2)
    @test !TO.check_snake_lemma(snbad).valid
    @test_throws ErrorException TO.check_snake_lemma(snbad; throw=true)
end

@testset "Derived-category primitives: cone triangle and LES" begin
    # C and D concentrated in degree 0, map f = 0.
    C = CC.CochainComplex{Kc}(0, 0, [1], SparseMatrixCSC{Kc,Int}[]; labels=[["c0"]])
    D = CC.CochainComplex{Kc}(0, 0, [1], SparseMatrixCSC{Kc,Int}[]; labels=[["d0"]])
    # Compute metadata is typed; heterogeneous user labels stay at the boundary.
    @test C.labels == [[1]]
    @test D.labels == [[1]]
    @test C.annotations == [["c0"]]
    @test D.annotations == [["d0"]]

    f0 = spzeros(Kc, 1, 1)
    f = CC.CochainMap(C, D, [f0]; check=true)

    tri = CC.mapping_cone_triangle(f)
    les = CC.long_exact_sequence(tri; output=:full)

    @test les.tmin == -1
    @test les.tmax == 0

    # At t = -1: H^{-1}(D)=0 -> H^{-1}(Cone)=k -> H^0(C)=k
    idx = (-1) - les.tmin + 1
    @test les.HD[idx].dimH == 0
    @test les.Hcone[idx].dimH == 1
    @test les.HC[idx+1].dimH == 1
    @test les.HCshift[idx].quotient === les.HC[idx+1].quotient

    # Connecting map delta^{-1} : H^{-1}(Cone) -> H^0(C) should be an isomorphism in this case.
    delta = les.delta[idx]
    @test size(delta) == (1, 1)
    @test delta[1, 1] == one(Kc)
    if field isa CM.QQField
        @test !CC._use_long_exact_precompute(Kc, tri.C)
        @test les.pH[idx] == les.delta[idx]
        @test les.pH[idx] == CC.induced_map_on_cohomology(les.Hcone[idx], les.HC[idx + 1], CC._map_at(tri.p, -1))
    else
        @test CC._use_long_exact_precompute(Kc, tri.C)
    end
end

@testset "ChainComplexes canonical public front doors" begin
    C = CC.CochainComplex{Kc}(0, 1, [1, 1], [spzeros(Kc, 1, 1)])

    Hdims = CC.cohomology(C)
    @test Hdims == Dict(0 => 1, 1 => 1)
    @test CC.cohomology(C; degree=0, output=:dims) == 1

    Hbasis = CC.cohomology(C; output=:basis)
    @test Hbasis[0] == CC.cohomology_data(C, 0).Hrep
    @test CC.cohomology(C; degree=1, output=:basis) == CC.cohomology_data(C, 1).Hrep

    Hfull = CC.cohomology(C; output=:full)
    @test length(Hfull) == 2
    @test Hfull[1].dimH == 1
    @test Hfull[2].dimH == 1
    H0 = Hfull[1]
    @test CC.dimensions(H0) == (ambient=1, cycles=1, boundaries=0, cohomology=1)
    @test CC.basis(H0) == H0.Hrep
    @test CC.representatives(H0) == H0.Hrep
    @test CC.coordinates(H0, H0.Hrep[:, 1]) == ones(Kc, 1, 1)
    @test TamerOp.Advanced.basis(H0) == H0.Hrep
    @test TamerOp.Advanced.coordinates(H0, H0.Hrep[:, 1]) == Kc[one(Kc)]
    @test TamerOp.Advanced.dimensions(H0).cohomology == 1
    @test TamerOp.Advanced.representatives(H0) == H0.Hrep
    @test CC.describe(H0).kind == :cohomology
    @test_throws ErrorException CC.cohomology(C; degree=:foo)
    @test_throws ErrorException CC.cohomology(C; output=:foo)

    D = CC.CochainComplex{Kc}(0, 0, [1], SparseMatrixCSC{Kc,Int}[])
    f0 = spzeros(Kc, 1, 1)
    f = CC.CochainMap(D, D, [f0]; check=true)
    tri = CC.mapping_cone_triangle(f)

    les = CC.long_exact_sequence(f)
    @test les[-1].cone == 1
    @test les[0].C == 1

    les_dims = CC.long_exact_sequence(tri; output=:dims)
    @test les_dims[-1].cone == 1
    @test les_dims[0].C == 1

    les_maps = CC.long_exact_sequence(f; degree=-1, output=:maps)
    @test size(les_maps.delta) == (1, 1)
    @test les_maps.delta[1, 1] == one(Kc)

    les_slice = CC.long_exact_sequence(tri; degree=-1, output=:full)
    @test les_slice.cone.dimH == 1
    @test les_slice.C.dimH == 0
    @test les_slice.delta == les_maps.delta
    @test_throws ErrorException CC.long_exact_sequence(tri; degree=:foo)
    @test_throws ErrorException CC.long_exact_sequence(tri; output=:foo)

    dims = [1 1;
            1 1]

    dv = Array{SparseMatrixCSC{Kc,Int},2}(undef, 2, 2)
    dh = Array{SparseMatrixCSC{Kc,Int},2}(undef, 2, 2)
    dv[1,1] = sparse([1],[1],[one(Kc)], 1, 1)
    dv[2,1] = spzeros(Kc, 1, 1)
    dv[1,2] = spzeros(Kc, 0, 1)
    dv[2,2] = spzeros(Kc, 0, 1)
    dh[1,1] = sparse([1],[1],[one(Kc)], 1, 1)
    dh[1,2] = spzeros(Kc, 1, 1)
    dh[2,1] = spzeros(Kc, 0, 1)
    dh[2,2] = spzeros(Kc, 0, 1)

    DC = CC.DoubleComplex{Kc}(0, 1, 0, 1, dims, dv, dh)

    ss_dims_default = CC.spectral_sequence(DC; first=:vertical)
    @test ss_dims_default[(1, 0)] == 1
    @test ss_dims_default[(1, 1)] == 1

    ss = CC.spectral_sequence(DC; output=:full, first=:vertical)
    @test ss isa CC.SpectralSequence{Kc}
    @test CC.page(ss; page=2)[(1, 0)] == CC.page(ss, 2)[(1, 0)]
    @test CC.E_r(ss; page=2)[(1, 1)] == CC.E_r(ss, 2)[(1, 1)]

    page_dims = CC.spectral_sequence(DC; page=2, output=:dims, first=:vertical)
    @test page_dims[(1, 0)] == 1
    @test page_dims[(1, 1)] == 1
    @test CC.page_dims_dict(ss; page=2) == CC.page_dims_dict(ss, 2)
    @test CC.page_dict(ss; page=2) == CC.page_dict(ss, 2)
    @test CC.page_dims(ss, 2) == CC.page(ss, 2).dims
    @test CC.term_dims(ss, 2) == CC.page_dims_dict(ss, 2)
    @test CC.nonzero_terms(ss, 2) == sort!(collect(keys(CC.page_dims_dict(ss, 2))))
    @test CC.convergence_page(ss) == CC.collapse_page(ss)
    @test CC.page_differentials(ss; page=1) == CC.spectral_sequence(DC; page=1, output=:differentials, first=:vertical)
    @test CC.describe(ss).kind == :spectral_sequence
    @test CC.describe(ss).convergence_page == CC.collapse_page(ss)

    page_terms = CC.spectral_sequence(DC; page=2, output=:terms, first=:vertical)
    @test page_terms[(1, 0)].dimH == 1
    @test page_terms[(1, 1)].dimH == 1
    @test CC.page_terms(ss; page=2)[2, 1].dimH == CC.page_terms(ss, 2)[2, 1].dimH
    @test CC.page_terms_dict(ss; page=2)[(1, 0)].dimH == CC.page_terms_dict(ss, 2)[(1, 0)].dimH
    @test CC.E_r_terms(ss; page=2)[(1, 0)].dimH == CC.E_r_terms(ss, 2)[(1, 0)].dimH
    @test CC.term(ss; page=2, p=1, q=0).dimH == CC.term(ss, 2, (1, 0)).dimH
    SQ = CC.term(ss; page=2, p=1, q=0)
    @test CC.dimensions(SQ).quotient == 1
    @test CC.representatives(SQ) == SQ.Hrep
    @test CC.coordinates(SQ, SQ.Hrep[:, 1]) == ones(Kc, 1, 1)
    @test TamerOp.Advanced.basis(SQ) == SQ.Hrep
    @test TamerOp.Advanced.coordinates(SQ, SQ.Hrep[:, 1]) == Kc[one(Kc)]
    @test CC.image_basis(ss, 1, 0) == CC.filtration_basis(ss, 1, 1)
    @test CC.filtration_dims(ss; degree=1) == CC.filtration_dims(ss, 1)
    @test CC.filtration_dims(ss; filtration=1, degree=1) == CC.filtration_dims(ss, 1, 1)
    @test CC.filtration_basis(ss; filtration=1, degree=1) == CC.filtration_basis(ss, 1, 1)
    @test CC.filtration_subquotient(ss; filtration=1, degree=1).dimH == CC.filtration_subquotient(ss, 1, 1).dimH
    @test CC.image_basis(ss; p=1, q=0) == CC.image_basis(ss, 1, 0)
    @test CC.split_total_cohomology(ss; degree=1).ranges == CC.split_total_cohomology(ss, 1).ranges
    @test CC.filtration_data(ss; degree=1).dims == CC.filtration_data(ss, 1).dims
    @test CC.diagonal_criterion(ss; degree=1, page=:inf) == CC.diagonal_criterion(ss, 1; r=:inf)
    @test CC.diagonal_criterion(ss; page=:inf) == CC.diagonal_criterion(ss; r=:inf)
    @test CC.extension_problem(ss; degree=1).t == CC.extension_problem(ss, 1).t
    @test CC.edge_inclusion(ss; p=1, q=0) == CC.edge_inclusion(ss, (1, 0))
    @test CC.edge_projection(ss; p=1, q=0) == CC.edge_projection(ss, (1, 0))
    @test CC.collapse_data(ss; page=CC.collapse_page(ss)).collapse_r == CC.collapse_data(ss; r=CC.collapse_page(ss)).collapse_r
    @test CC.describe(SQ).kind == :subquotient

    page_diffs = CC.spectral_sequence(DC; page=1, output=:differentials, first=:vertical)
    @test page_diffs[(0, 0)] == CC.differential(ss, 1, (0, 0))
    @test CC.differential(ss; page=1, p=0, q=0) == CC.differential(ss, 1, (0, 0))
    @test CC.dr_target(ss; page=1, p=0, q=0) == CC.dr_target(ss, 1, (0, 0))
    @test CC.dr_source(ss; page=1, p=1, q=0) == CC.dr_source(ss, 1, (1, 0))
    @test_throws ErrorException CC.spectral_sequence(DC; page=0)
    @test_throws ErrorException CC.spectral_sequence(DC; output=:foo)

    @test TamerOp.Advanced.cohomology === CC.cohomology
    @test TamerOp.Advanced.long_exact_sequence === CC.long_exact_sequence
    @test TamerOp.Advanced.spectral_sequence === CC.spectral_sequence
    @test TamerOp.Advanced.check_complex === CC.check_complex
    @test TamerOp.Advanced.check_bicomplex === CC.check_bicomplex
    @test TamerOp.Advanced.check_filtered_complex === CC.check_filtered_complex
    @test TamerOp.Advanced.describe === CC.describe
    @test TamerOp.Advanced.page_differentials === CC.page_differentials
    @test TamerOp.Advanced.filtration_dims === CC.filtration_dims
    @test TamerOp.Advanced.filtration_basis === CC.filtration_basis
    @test TamerOp.Advanced.filtration_subquotient === CC.filtration_subquotient
    @test TamerOp.Advanced.split_total_cohomology === CC.split_total_cohomology
    @test TamerOp.Advanced.filtration_data === CC.filtration_data
    @test TamerOp.Advanced.diagonal_criterion === CC.diagonal_criterion
    @test TamerOp.Advanced.collapse_data === CC.collapse_data
    @test TamerOp.Advanced.extension_problem === CC.extension_problem
    @test TamerOp.Advanced.edge_inclusion === CC.edge_inclusion
    @test TamerOp.Advanced.edge_projection === CC.edge_projection

    pieces = Dict{Tuple{Int,Int},Int}()
    d0 = Dict{Tuple{Int,Int},SparseMatrixCSC{Kc,Int}}()
    d1 = Dict{Tuple{Int,Int},SparseMatrixCSC{Kc,Int}}()
    for a in 0:1, b in 0:1
        pieces[(a, a + b)] = dims[a + 1, b + 1]
        d0[(a, a + b)] = dv[a + 1, b + 1]
        d1[(a, a + b)] = dh[a + 1, b + 1]
    end
    FDC = CC.filtered_cochain_complex(Kc; first=:vertical, pieces=pieces, d0=d0, d1=d1)
    @test (FDC.amin, FDC.amax, FDC.bmin, FDC.bmax) == (0, 1, -1, 2)
    @test CC.spectral_sequence(FDC; page=2, output=:dims, first=:vertical) == page_dims
    @test CC.check_complex(C).valid
    @test CC.check_bicomplex(DC).valid
    @test CC.check_filtered_complex(FDC; first=:vertical).valid

    Cbad = CC.CochainComplex{Kc,Any}(0, 1, [1, 1], [spzeros(Kc, 2, 1)], [Int[], Int[]], nothing)
    creport = CC.check_complex(Cbad)
    @test !creport.valid
    @test any(occursin("expected d^0", msg) for msg in creport.issues)
    @test_throws ErrorException CC.check_complex(Cbad; throw=true)

    dims_bad = reshape([1, 1, 1], 1, 3)
    dv_bad = Array{SparseMatrixCSC{Kc,Int},2}(undef, 1, 3)
    dh_bad = Array{SparseMatrixCSC{Kc,Int},2}(undef, 1, 3)
    dv_bad[1, 1] = sparse([1], [1], [one(Kc)], 1, 1)
    dv_bad[1, 2] = sparse([1], [1], [one(Kc)], 1, 1)
    dv_bad[1, 3] = spzeros(Kc, 0, 1)
    dh_bad[1, 1] = spzeros(Kc, 0, 1)
    dh_bad[1, 2] = spzeros(Kc, 0, 1)
    dh_bad[1, 3] = spzeros(Kc, 0, 1)
    DCbad = CC.DoubleComplex{Kc}(0, 0, 0, 2, dims_bad, dv_bad, dh_bad)
    breport = CC.check_bicomplex(DCbad)
    @test !breport.valid
    @test any(occursin("d_v^(0,1) circ d_v^(0,0)", msg) for msg in breport.issues)
    @test_throws ErrorException CC.check_bicomplex(DCbad; throw=true)

    freport = CC.check_filtered_complex(DCbad; first=:vertical)
    @test !freport.valid
    @test freport.filtration_range == (0, 0)
    @test !CC.check_filtered_complex(FDC; first=:foo).valid
    @test_throws ErrorException CC.check_filtered_complex(DCbad; first=:vertical, throw=true)

    err_term = try
        CC.term(ss; page=2, p=10, q=10)
        nothing
    catch err
        sprint(showerror, err)
    end
    @test err_term !== nothing
    @test occursin("outside the supported bidegree window", err_term)

    err_sq = try
        CC.subquotient_data(reshape(Kc[one(Kc), zero(Kc)], 2, 1),
                            reshape(Kc[zero(Kc), one(Kc)], 2, 1))
        nothing
    catch err
        sprint(showerror, err)
    end
    @test err_sq !== nothing
    @test occursin("denominator generators to lie in the span", err_sq)

    err_map = try
        CC.induced_map_on_cohomology(H0, H0, spzeros(Kc, 2, 2))
        nothing
    catch err
        sprint(showerror, err)
    end
    @test err_map !== nothing
    @test occursin("expected a linear map", err_map)

    les_full = CC.long_exact_sequence(f; output=:full)
    @test CC.describe(les_full).kind == :long_exact_sequence
    @test occursin("CohomologyData", sprint(show, MIME"text/plain"(), H0))
    @test occursin("SpectralSequence", sprint(show, MIME"text/plain"(), ss))
    @test occursin("cached pages", sprint(show, MIME"text/plain"(), ss))
    @test occursin("SubquotientData", sprint(show, MIME"text/plain"(), SQ))
    @test occursin("LongExactSequence", sprint(show, MIME"text/plain"(), les_full))
end

@testset "Derived-category primitives: cone of identity is acyclic" begin
    # C: k -> k with zero differential. Cone(id_C) should be contractible, hence acyclic.
    C = CC.CochainComplex{Kc}(0, 1, [1, 1], [spzeros(Kc, 1, 1)])
    id1 = sparse([1], [1], [CM.coerce(field, 1)], 1, 1)
    f = CC.CochainMap(C, C, [id1, id1])
    tri = CC.mapping_cone_triangle(f)
    @test all(==(0), CC.homology_dims(tri.cone))
end

@testset "ChainComplexes container UX surface" begin
    C = CC.CochainComplex{Kc}(0, 1, [1, 2], [spzeros(Kc, 2, 1)]; labels=[[10], [20, 21]])
    id0 = sparse([1], [1], [one(Kc)], 1, 1)
    id1 = sparse([1, 2], [1, 2], [one(Kc), one(Kc)], 2, 2)
    f = CC.CochainMap(C, C, [id0, id1])
    tri = CC.mapping_cone_triangle(f)
    les = CC.long_exact_sequence(f; output=:full)

    dims = [1 1;
            1 1]
    dv = Array{SparseMatrixCSC{Kc,Int},2}(undef, 2, 2)
    dh = Array{SparseMatrixCSC{Kc,Int},2}(undef, 2, 2)
    dv[1, 1] = sparse([1], [1], [one(Kc)], 1, 1)
    dv[2, 1] = spzeros(Kc, 1, 1)
    dv[1, 2] = spzeros(Kc, 0, 1)
    dv[2, 2] = spzeros(Kc, 0, 1)
    dh[1, 1] = sparse([1], [1], [one(Kc)], 1, 1)
    dh[1, 2] = spzeros(Kc, 1, 1)
    dh[2, 1] = spzeros(Kc, 0, 1)
    dh[2, 2] = spzeros(Kc, 0, 1)
    DC = CC.DoubleComplex{Kc}(0, 1, 0, 1, dims, dv, dh)
    ss = CC.spectral_sequence(DC; output=:full, first=:vertical)
    fd = CC.filtration_data(ss, 1)
    ep = CC.extension_problem(ss, 1)

    @test CC.describe(C).kind == :cochain_complex
    @test CC.complex_summary(C) == CC.describe(C)
    @test CC.degree_range(C) == 0:1
    @test TOA.degree_range(C) == 0:1
    @test CC.component(C, 0).dimension == 1
    @test TOA.component(C, 0).dimension == 1
    @test CC.component_labels(C, 1) == [20, 21]
    @test CC.differential(C, 0) == spzeros(Kc, 2, 1)
    @test occursin("CochainComplex", sprint(show, MIME"text/plain"(), C))

    @test CC.describe(f).kind == :cochain_map
    @test CC.degree_range(f) == 0:1
    @test CC.source(f) === C
    @test CC.target(f) === C
    @test TOA.source(f) === C
    @test TOA.target(f) === C
    @test TOA.component(f, 0) == id0
    @test occursin("CochainMap", sprint(show, MIME"text/plain"(), f))

    @test CC.describe(tri).kind == :distinguished_triangle
    @test occursin("DistinguishedTriangle", sprint(show, MIME"text/plain"(), tri))

    @test CC.describe(DC).kind == :bicomplex
    @test CC.bicomplex_summary(DC) == CC.describe(DC)
    @test CC.a_range(DC) == 0:1
    @test CC.b_range(DC) == 0:1
    @test CC.block(DC, 0, 0).dimension == 1
    @test CC.vertical_differential(DC, 0, 0) == dv[1, 1]
    @test CC.horizontal_differential(DC, 0, 0) == dh[1, 1]
    @test occursin("DoubleComplex", sprint(show, MIME"text/plain"(), DC))

    @test CC.spectral_sequence_summary(ss) == CC.describe(ss)

    step = first(CC.filtration_steps(fd))
    graded_step = first(sort!(collect(keys(fd.graded))))
    @test CC.describe(fd).kind == :filtration_data
    @test CC.filtration_summary(fd) == CC.describe(fd)
    @test CC.filtration_steps(fd) == fd.pmin:fd.pmax
    @test CC.filtration_dimensions(fd) == fd.dims
    @test CC.filtration_dimension(fd, step) == fd.dims[step]
    @test CC.filtration_basis(fd, step) == fd.bases[step]
    @test CC.graded_piece(fd, graded_step).dimH == fd.graded[graded_step].dimH
    @test occursin("FiltrationData", sprint(show, MIME"text/plain"(), fd))

    piece = first(CC.extension_pieces(ep))
    piece_key = (piece.a, piece.b)
    @test CC.describe(ep).kind == :extension_problem
    @test CC.extension_summary(ep) == CC.describe(ep)
    @test length(CC.extension_pieces(ep)) == length(ep.pieces)
    @test CC.splitting_matrix(ep) == ep.B
    @test CC.piece_range(ep, piece_key) == ep.ranges[piece_key]
    @test occursin("ExtensionProblem", sprint(show, MIME"text/plain"(), ep))

    deg = first(CC.degree_range(les))
    idx = deg - les.tmin + 1
    @test CC.long_exact_sequence_summary(les) == CC.describe(les)
    @test CC.sequence_dimensions(les, deg) == CC.sequence_dimensions(les; degree=deg)
    @test CC.sequence_maps(les, deg) == CC.sequence_maps(les; degree=deg)
    @test CC.sequence_entry(les, deg).C === les.HC[idx]
    @test occursin("LongExactSequence", sprint(show, MIME"text/plain"(), les))

    csummary = CC.chain_complex_validation_summary(CC.check_complex(C))
    @test csummary.report.valid
    @test occursin("ChainComplexValidationSummary", sprint(show, MIME"text/plain"(), csummary))

    @test TOA.CochainComplex === CC.CochainComplex
    @test TOA.CochainMap === CC.CochainMap
    @test TOA.DoubleComplex === CC.DoubleComplex
    @test TOA.DistinguishedTriangle === CC.DistinguishedTriangle
    @test TOA.FiltrationData === CC.FiltrationData
    @test TOA.ExtensionProblem === CC.ExtensionProblem
    @test TOA.ChainComplexValidationSummary === CC.ChainComplexValidationSummary
    @test TOA.chain_complex_validation_summary === CC.chain_complex_validation_summary
    @test TOA.component_labels === CC.component_labels
    @test TOA.differential === CC.differential
    @test TOA.a_range === CC.a_range
    @test TOA.b_range === CC.b_range
    @test TOA.block === CC.block
    @test TOA.filtration_steps === CC.filtration_steps
    @test TOA.extension_pieces === CC.extension_pieces
    @test TOA.sequence_dimensions === CC.sequence_dimensions
    @test TOA.long_exact_sequence_summary === CC.long_exact_sequence_summary
end

@testset "Spectral sequence: toy double complex" begin
    # Double complex with all blocks 1-dim:
    # dv at (0,0) is identity, other dv zero.
    # dh at (0,0) is identity, other dh zero.
    dims = [1 1;
            1 1]

    dv = Array{SparseMatrixCSC{Kc,Int},2}(undef, 2, 2)
    dh = Array{SparseMatrixCSC{Kc,Int},2}(undef, 2, 2)

    dv[1,1] = sparse([1],[1],[one(Kc)], 1, 1)
    dv[2,1] = spzeros(Kc, 1, 1)
    dv[1,2] = spzeros(Kc, 0, 1)
    dv[2,2] = spzeros(Kc, 0, 1)

    dh[1,1] = sparse([1],[1],[one(Kc)], 1, 1)
    dh[1,2] = spzeros(Kc, 1, 1)
    dh[2,1] = spzeros(Kc, 0, 1)
    dh[2,2] = spzeros(Kc, 0, 1)

    DC = CC.DoubleComplex{Kc}(0, 1, 0, 1, dims, dv, dh)
    ss = CC.spectral_sequence(DC; output=:full, first=:vertical)
    ssh = CC.spectral_sequence(DC; output=:full, first=:horizontal)

    @test ss.E1_dims == [0 0;
                         1 1]
    @test ss.E2_dims == [0 0;
                         1 1]
    @test ss.Einf_dims == [0 0;
                           1 1]
    @test ss.Htot_dims == [0, 1, 1]

    @test ssh.E1_dims == [0 1;
                          0 1]
    @test ssh.E2_dims == [0 1;
                          0 1]
    @test ssh.Einf_dims == [0 1;
                            0 1]

    # Einf diagonal sums must match total cohomology dims.
    tmin = DC.amin + DC.bmin
    tmax = DC.amax + DC.bmax
    for t in tmin:tmax
        s = 0
        for a in DC.amin:DC.amax
            b = t - a
            if DC.bmin <= b <= DC.bmax
                s += ss.Einf_dims[a - DC.amin + 1, b - DC.bmin + 1]
            end
        end
        @test s == ss.Htot_dims[t - tmin + 1]
    end
end

@testset "ChainComplexes: total_complex packs bicomplex blocks correctly" begin
    dims = [1 1;
            1 1]

    dv = Array{SparseMatrixCSC{Kc,Int},2}(undef, 2, 2)
    dh = Array{SparseMatrixCSC{Kc,Int},2}(undef, 2, 2)

    dv[1,1] = sparse([1], [1], [one(Kc)], 1, 1)
    dv[2,1] = spzeros(Kc, 1, 1)
    dv[1,2] = spzeros(Kc, 0, 1)
    dv[2,2] = spzeros(Kc, 0, 1)

    dh[1,1] = sparse([1], [1], [one(Kc)], 1, 1)
    dh[1,2] = spzeros(Kc, 1, 1)
    dh[2,1] = spzeros(Kc, 0, 1)
    dh[2,2] = spzeros(Kc, 0, 1)

    DC = CC.DoubleComplex{Kc}(0, 1, 0, 1, dims, dv, dh)
    Tot = CC.total_complex(DC)

    @test Tot.tmin == 0
    @test Tot.tmax == 2
    @test Tot.dims == [1, 2, 1]
    @test size(Tot.d[1]) == (2, 1)
    @test size(Tot.d[2]) == (1, 2)

    D0 = Matrix(Tot.d[1])
    @test D0[:, 1] == Kc[one(Kc), one(Kc)]

    D1 = Matrix(Tot.d[2])
    @test D1[1, 1] == zero(Kc)
    @test D1[1, 2] == zero(Kc)
end

@testset "ChainComplexes: coordinate-native subquotient matches ambient constructor" begin
    Z = Matrix{Kc}([
        CM.coerce(field, 1) CM.coerce(field, 0) CM.coerce(field, 1);
        CM.coerce(field, 0) CM.coerce(field, 1) CM.coerce(field, 1);
        CM.coerce(field, 0) CM.coerce(field, 0) CM.coerce(field, 1);
    ])
    B = Matrix{Kc}([
        CM.coerce(field, 1) CM.coerce(field, 1);
        CM.coerce(field, 0) CM.coerce(field, 1);
        CM.coerce(field, 0) CM.coerce(field, 0);
    ])

    SQ = CC.subquotient_data(Z, B)
    Bcoords = FL.solve_fullcolumn(Z, B)
    SQcoords = CC._subquotient_from_coordinates(CC._subspace(Z), Bcoords)

    @test SQ.dimZ == SQcoords.dimZ
    @test SQ.dimB == SQcoords.dimB
    @test SQ.dimH == SQcoords.dimH
    @test SQ.Bcoords == SQcoords.Bcoords
    @test SQ.Hrep == SQcoords.Hrep

    z = Z * Matrix{Kc}([
        CM.coerce(field, 1) CM.coerce(field, 0);
        CM.coerce(field, 0) CM.coerce(field, 1);
        CM.coerce(field, 1) CM.coerce(field, 1);
    ])
    @test CC.subquotient_coordinates(SQ, z) == CC.subquotient_coordinates(SQcoords, z)
end

@testset "ChainComplexes: exact induced maps match columnwise coordinates" begin
    if field isa CM.QQField
        C = CC.CochainComplex{Kc}(0, 1, [2, 2], [sparse([1], [1], [one(Kc)], 2, 2)])
        H0 = CC.cohomology_data(C, 0)
        F = Matrix{Kc}(I, H0.dimC, H0.dimC)
        M = CC.induced_map_on_cohomology(H0, H0, F)
        Mref = zeros(Kc, H0.dimH, H0.dimH)
        for j in 1:H0.dimH
            Mref[:, j] = CC.cohomology_coordinates(H0, F * H0.Hrep[:, j])[:, 1]
        end
        @test M == Mref

        bd_next = sparse([1], [1], [one(Kc)], 2, 2)
        bd_curr = spzeros(Kc, 0, 2)
        Hh = CC.homology_data(bd_next, bd_curr, 1)
        @test Hh.dimH == 1
        G = Matrix{Kc}(I, Hh.dimC, Hh.dimC)
        N = CC.induced_map_on_homology(Hh, Hh, G)
        Nref = zeros(Kc, Hh.dimH, Hh.dimH)
        for j in 1:Hh.dimH
            Nref[:, j] = CC.homology_coordinates(Hh, G * Hh.Hrep[:, j])[:, 1]
        end
        @test N == Nref
    else
        @test true
    end
end

@testset "Dependent generators and quotient projection over exact fields" begin
    Z = Kc[1 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 1; 1 -1 1 0; 0 1 1 0]
    C = Kc[1 0; 1 0; 1 1; 0 -1]
    B = Z * C
    # The independent generators are columns 2 and 4. In the quotient,
    # e3 = e4 and e1 = -e2-e4, with representatives e2 and e4.
    G = hcat(zeros(Kc, 6), B[:, 1], -B[:, 1], B[:, 2], B[:, 1]+B[:, 2])
    expected = Kc[-1 1 0 0; -1 0 1 1]
    bad = Kc[0, 0, 0, 0, 0, 1]
    for generators in (G, view(G, :, :), sparse(G))
        S = CC.subquotient_data(Z, generators)
        @test S.Bbasis == B
        @test S.Bcoords == C
        @test CC.subquotient_coordinates(S, Z) == expected
        @test CC.subquotient_coordinates(S, G) == zeros(Kc, 2, 5)
        @test CC.subquotient_coordinates(S, Z[:, 1]) == expected[:, 1:1]
        @test S.Hrep == Z[:, [2, 4]]
        @test CC.induced_map_on_subquotients(S, S, eye_mat(6)) == eye_mat(2)
        @test S.choice.completion === nothing
        @test S.Bfull_factor[] === nothing
        @test_throws ErrorException CC.subquotient_coordinates(S, bad)
        @test S.Bfull == hcat(C, eye_mat(4)[:, [2, 4]])
    end
    @test_throws ErrorException CC.subquotient_data(Z, hcat(G, bad))
    S = CC.subquotient_data(Z, Z)
    @test_throws ErrorException CC.subquotient_coordinates(S, bad)
    @test size(CC.subquotient_coordinates(S, Z)) == (0, 4)
    @test S.choice.completion === nothing
end

@testset "Spectral sequence page selection and dictionary support" begin
    # The vertical isomorphism kills exactly (0,0) and (0,1).
    dims = ones(Int, 3, 2)
    dv = [spzeros(Kc, j == 2 ? 0 : 1, 1) for i in 1:3, j in 1:2]
    dh = [spzeros(Kc, i == 3 ? 0 : 1, 1) for i in 1:3, j in 1:2]
    dv[1, 1][1, 1] = one(Kc)
    dc = CC.DoubleComplex{Kc}(0, 2, 0, 1, dims, dv, dh)
    ss = CC.spectral_sequence(dc; output=:full)
    initial = CC.describe(ss)
    for bad in (0, -1, :typo)
        @test_throws ErrorException CC.spectral_sequence(dc; page=bad, output=:full)
        @test_throws ErrorException CC.page(ss, bad)
        @test_throws ErrorException CC.page_terms(ss, bad)
        @test_throws ErrorException CC.term(ss, bad, (0, 0))
        @test_throws ErrorException CC.differential(ss, bad)
        @test_throws ErrorException CC.page_differentials(ss, bad)
        @test_throws ErrorException CC.page_terms_dict(ss, bad)
        @test_throws ErrorException CC.page_dims_dict(ss, bad)
    end
    @test CC.describe(ss) == initial
    @test ss.Einf_spaces.value === nothing

    expected = Dict((a, b) => 1 for a in 1:2 for b in 0:1)
    @test CC.page_dims_dict(ss, 2) == CC.page_dims_dict(ss, :inf) == expected
    maps = CC.page_differentials(ss, 2)
    @test size(maps[(0, 1)]) == (1, 0)
    @test !haskey(maps, (0, 0))
    @test length(maps) == 5
    @test !haskey(ss.page_cache, 2)
    @test haskey(ss.diff_cache, 2)
    @test all(iszero, values(CC.page_differentials(ss, :inf)))
    @test ss.Einf_spaces.value === nothing
    for r in (1, 2, :inf, :infty, 3, typemax(Int))
        @test CC.page_dims_dict(ss, r) == expected
        @test keys(CC.page_terms_dict(ss, r)) == keys(expected)
        terms = CC.page_terms_dict(ss, r; nonzero_only=false)
        @test length(terms) == 6
        @test Dict(k => v.dimH for (k, v) in terms) == CC.page_dims_dict(ss, r; nonzero_only=false)
        @test CC.term(ss, r, (0, 0)).dimH == 0
        @test CC.term(ss, r, (1, 0)) === CC.page_terms(ss, r)[2, 1]
    end
    @test CC.page_terms(ss, 3) === CC.page_terms(ss, :infty) === CC.page_terms(ss, :inf)
    @test CC.E_r_terms(ss, :infty).r === CC.page(ss, 3).r === :inf
    @test keys(CC.spectral_sequence(dc; output=:terms)) == keys(expected)
    @test Set(keys(ss.page_cache)) == Set((1, 2))
end

@testset "Spectral sequence selected outputs agree with the full sequence" begin
    # A shifted square with two independent paths and opposite composites.
    # The extra summand at (-1,2) survives to give nonempty limit coordinates.
    dims = [2 1; 1 1; 0 0]
    dv = [spzeros(Kc, j == 2 ? 0 : dims[i,j+1], dims[i,j]) for i in 1:3, j in 1:2]
    dh = [spzeros(Kc, i == 3 ? 0 : dims[i+1,j], dims[i,j]) for i in 1:3, j in 1:2]
    dv[1,1][1,1] = dv[2,1][1,1] = dh[1,1][1,1] = one(Kc)
    dh[1,2][1,1] = -one(Kc)
    square = CC.DoubleComplex{Kc}(-1, 1, 2, 3, dims, dv, dh)
    point = CC.DoubleComplex{Kc}(0, 0, 0, 0, ones(Int, 1, 1),
                                 fill(spzeros(Kc, 0, 1), 1, 1), fill(spzeros(Kc, 0, 1), 1, 1))
    for dc in (square, point), first in (:vertical, :horizontal)
        ss = CC.spectral_sequence(dc; first, output=:full)
        for page in (1, 2, 3, :inf, :infty, typemax(Int))
            dims = CC.spectral_sequence(dc; first, page)
            @test dims == CC.page_dims_dict(ss, page)
            @test sum(values(dims)) == 1
            @test CC.spectral_sequence(dc; first, page, output=:differentials) == CC.page_differentials(ss, page)
            terms = CC.spectral_sequence(dc; first, page, output=:terms)
            @test keys(terms) == keys(dims)
            for (ab, t) in terms
                @test t.dimH == dims[ab]
                @test t.Hrep == CC.term(ss, page, ab).Hrep
            end
        end
    end
end

@testset "Spectral sequence filtration images and ordered denominators" begin
    # In total degree 5, the four basis vectors have first degrees 0,1,2,5.
    # The only relation is e1 + e2. While both vectors and the relation
    # survive, the quotient keeps e2. The final horizontal step keeps e1
    # alone, so the chosen vector changes even though the rank stays 1.
    dims = zeros(Int, 6, 6)
    for i in (1, 2, 3, 6)
        dims[i, 7-i] = 1
    end
    dims[1, 5] = 1
    dv = [spzeros(Kc, j == 6 ? 0 : dims[i, j+1], dims[i, j]) for i in 1:6, j in 1:6]
    dh = [spzeros(Kc, i == 6 ? 0 : dims[i+1, j], dims[i, j]) for i in 1:6, j in 1:6]
    dv[1, 5][1, 1] = dh[1, 5][1, 1] = one(Kc)
    dc = CC.DoubleComplex{Kc}(0, 5, 0, 5, dims, dv, dh)
    for first in (:vertical, :horizontal)
        ss = CC.spectral_sequence(dc; first, output=:full)
        @test ss.Htot_dims[6] == 3
        I4 = Matrix{Kc}(I, 4, 4)
        classes = CC.coordinates(ss.Htot[6], I4)
        @test classes == Kc[-1 1 0 0; 0 0 1 0; 0 0 0 1]
        ordered = first === :vertical ?
            ([2, 3, 4], [2, 3, 4], [3, 4], [4], [4], [4], Int[]) :
            ([2, 3, 4], [2, 3], [2, 3], [2, 3], [2], [1], Int[])
        for p in -1:7
            cols = ordered[clamp(p, 0, 6) + 1]
            @test CC.filtration_basis(ss, p, 5) == classes[:, cols]
            @test CC.filtration_dims(ss, p, 5) == length(cols)
        end
        @test ss.Einf_spaces.value === nothing
        @test sum(CC.page_dims(ss, :inf)) == 3
        if first === :vertical
            # Incoming boundary first, then the three deeper directions.
            s = CC.term(ss, 1, (0, 5))
            @test s.Bbasis == hcat(Kc[1, 1, 0, 0], I4[:, 2:4])
            @test s.Zbasis * s.Bcoords == s.Bbasis
            @test s.dimH == 0
        end
        for p in 0:5
            a, b = first === :vertical ? (p, 5-p) : (5-p, p)
            sq = CC.term(ss, :inf, (a, b))
            @test sq.dimH == length(ordered[p+1]) - length(ordered[p+2])
            if sq.dimH > 0
                @test sq.Zbasis == classes[:, ordered[p+1]]
                @test sq.Bbasis == classes[:, ordered[p+2]]
            end
        end
    end
end

@testset "Tor spectral summaries agree with direct Tor" begin
    P = chain_poset(2)
    Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)))
    R = MD.PModule{Kc}(Pop, [0, 1], Dict((2,1) => zeros(Kc, 0, 1)))
    L = MD.PModule{Kc}(P, [2, 1], Dict((1,2) => zeros(Kc, 1, 2)))
    # Tensoring the right simple's resolution with L gives K^2 -> K
    # with zero differential. The two axes are padded unequally.
    T = DF.Tor(R, L; opts=OPT.DerivedFunctorOptions(maxdeg=3))
    dims = [DF.dim(T, t) for t in 0:3]
    @test dims == [1, 2, 0, 0]
    for first in (:vertical, :horizontal)
        ss = DF.TorSpectralSequence(R, L; maxlenR=1, maxlenL=2, first)
        info = DF.spectral_sequence_summary(ss)
        @test info.provenance.degree == 0:3
        @test info.total_degree_range == (0, 3)
        @test info.bidegree_ranges == (a=(0, 1), b=(0, 2))
        @test info.p_range == (first == :vertical ? (0, 1) : (0, 2))
        @test info.total_homology_dims == dims
        raw = DF.wrapped_spectral_sequence(ss)
        @test raw.Htot_dims == reverse(dims)
        @test CC.describe(raw).total_cohomology_dims !== raw.Htot_dims
        @test occursin("total_degree_range: (0, 3)", sprint(show, MIME"text/plain"(), ss))
        @test DF.check_tor_spectral_sequence(ss).valid
        expected = Dict((0,0) => 1, (first == :vertical ? (1,0) : (0,1)) => 2)
        @test DF.page_dimensions(ss; page=2) == expected
        args = (; maxlenR=1, maxlenL=2, first, cache=CM.ResolutionCache())
        @test DF.TorSpectralSequence(R, L; args..., page=2) == expected
        @test DF.TorSpectralSequence(R, L; args..., output=:dims) == expected
        @test DF.TorSpectralSequence(R, L; args..., page=:inf) == expected
        terms = DF.TorSpectralSequence(R, L; args..., page=2, output=:terms)
        @test Dict(k => t.dimH for (k, t) in terms) == expected
        @test DF.TorSpectralSequence(R, L; args..., page=1, output=:differentials) ==
              CC.page_differentials(ss, 1)
        @test CC.term_dims(ss; page=2) == expected
        @test CC.term(ss; page=2, p=0, q=0).dimH == 1
        @test CC.page(ss; page=2)[0, 0] == 1
        @test CC.page_terms(ss; page=2)[(0, 0)].dimH == 1
        @test Set(keys(CC.page_differentials(ss, 1; nonzero_only=false))) ==
              Set((a, b) for a in 0:1 for b in 0:2)
        @test CC.diagonal_criterion(ss; degree=1)
        report = CC.convergence_report(ss; verbose=true)
        @test occursin("a in [0, 1]", report)
        @test occursin("b in [0, 2]", report)
        @test occursin("dim Tor_1 = 2", report)
        @test occursin("OK", report)
    end
    other = CM.coeff_type(field isa CM.QQField ? CM.F3() : CM.QQField())
    wrong = MD.PModule{other}(Pop, [0, 1], Dict((2,1) => zeros(other, 0, 1)))
    @test_throws ArgumentError DF.TorSpectralSequence(wrong, L)
    @test_throws ArgumentError DF.TorDoubleComplex(wrong, L)
    @test_throws MethodError DF.TorSpectralSequence(:invalid, L)
end

@testset "Tor page wrappers use homological bidegrees" begin
    dims = [1 2; 3 4; 5 6]
    dv = [spzeros(Kc, j == 2 ? 0 : dims[i, j+1], dims[i, j]) for i in 1:3, j in 1:2]
    dh = [spzeros(Kc, i == 3 ? 0 : dims[i+1, j], dims[i, j]) for i in 1:3, j in 1:2]
    dc = CC.DoubleComplex{Kc}(-2, 0, -1, 0, dims, dv, dh)
    tor = DF.TorSpectralSequence{Kc}(CC.spectral_sequence(dc; output=:full))
    for r in (1, 2, :inf, :infty)
        pg, ts = CC.page(tor, r), CC.page_terms(tor, r)
        @test size(ts) == size(dims)
        @test CC.page_dims(tor; page=r) == dims
        @test CC.page_dict(tor; page=r) == CC.page_dims_dict(tor, r)
        @test CC.nonzero_terms(tor; page=r) == sort!(collect(keys(CC.page_dict(tor, r))))
        @test ts[1, 2].dimH == dims[1, 2]
        for a in 0:2, b in 0:1
            ab = (a, b)
            n = dims[3-a, 2-b]
            @test pg[a, b] == pg[ab] == ts[ab].dimH == CC.term(tor, r, ab).dimH == n
            @test CC.page_dims_dict(tor, r)[ab] == CC.page_terms_dict(tor, r)[ab].dimH == n
            @test size(CC.differential(tor, r, ab), 2) == n
        end
    end
    @test CC.dr_target(tor; page=1, p=2, q=0) == (1, 0)
    @test CC.dr_source(tor, 1, 1, 0) == (2, 0)
    @test CC.E_r(tor; page=2)[2, 0] == tor[2, (2, 0)]
    @test CC.E2_terms(tor)[(2, 0)] === CC.E_r_terms(tor; page=2)[(2, 0)]
    @test CC.differential(tor; page=1, p=2, q=0) == CC.page_differentials(tor; page=1)[(2, 0)]
    @test CC.edge_projection(tor; p=2, q=0) * CC.edge_inclusion(tor; p=2, q=0) == Matrix{Kc}(I, 2, 2)
    @test CC.dr_target(tor, 1, (2, 0)) == (1, 0)
    @test CC.dr_source(tor, 1, (1, 0)) == (2, 0)
    @test CC.dr_target(tor, 1, (0, 0)) === nothing
    @test_throws ErrorException CC.term(tor, :typo, (0, 0))
end

@testset "Spectral sequence: horizontal identity forces E2 = 0 and Htot = 0" begin
    # Double complex concentrated in b=0 with an isomorphism horizontally:
    # (0,0)=k --id--> (1,0)=k. Total complex has zero cohomology.
    dims = reshape([1, 1], 2, 1)  # a=0,1; b=0
    dv = Array{SparseMatrixCSC{Kc,Int},2}(undef, 2, 1)
    dh = Array{SparseMatrixCSC{Kc,Int},2}(undef, 2, 1)

    dv[1,1] = spzeros(Kc, 0, 1)
    dv[2,1] = spzeros(Kc, 0, 1)

    dh[1,1] = sparse([1], [1], [CM.coerce(field, 1)], 1, 1)  # identity (0,0)->(1,0)
    dh[2,1] = spzeros(Kc, 0, 1)                # boundary

    DC = CC.DoubleComplex{Kc}(0, 1, 0, 0, dims, dv, dh)
    ss = CC.spectral_sequence(DC; output=:full, first=:vertical)

    @test CC.page(ss, 1)[(0,0)] == 1
    @test CC.page(ss, 1)[(1,0)] == 1

    d1 = CC.differential(ss, 1, (0,0))
    @test size(d1) == (1, 1)
    @test d1[1,1] == CM.coerce(field, 1)

    @test CC.page(ss, 2)[(0,0)] == 0
    @test CC.page(ss, 2)[(1,0)] == 0
    @test ss.Htot_dims == [0, 0]
end

@testset "Ext spectral sequence wrapper: consistency with total complex dims" begin
    # Use helper constructors from runtests.jl (as other tests already do).
    P = chain_poset(3)

    # Build simple modules at vertices 1 and 3 via 1x1 fringe presentations.
    # Note: one_by_one_fringe expects (P, U, D), not just a vertex index.
    M = IR.pmodule_from_fringe(one_by_one_fringe(
        P,
        FF.principal_upset(P, 1),
        FF.principal_downset(P, 1),
    ))

    N = IR.pmodule_from_fringe(one_by_one_fringe(
        P,
        FF.principal_upset(P, 3),
        FF.principal_downset(P, 3),
    ))

    ss = TO.ExtSpectralSequence(M, N; maxlen=2)
    @test TO.ExtSpectralSequence(M, N; maxlen=2, page=1) == CC.page_dims_dict(ss, 1)
    @test TO.ExtSpectralSequence(M, N; maxlen=2, output=:dims) == CC.page_dims_dict(ss, 2)
    @test TO.ExtSpectralSequence(M, N; maxlen=2, output=:differentials) == CC.page_differentials(ss, 2)

    if Threads.nthreads() > 1
        ss_serial = TO.ExtSpectralSequence(M, N; maxlen=2, threads=false)
        ss_thread = TO.ExtSpectralSequence(M, N; maxlen=2, threads=true)
        @test ss_thread.Htot_dims == ss_serial.Htot_dims
        @test ss_thread.Einf_dims == ss_serial.Einf_dims
    end

    tmin = ss.DC.amin + ss.DC.bmin
    tmax = ss.DC.amax + ss.DC.bmax
    ordinary = DF.Ext(M, N, TO.DerivedFunctorOptions(maxdeg=tmax))
    for t in tmin:tmax
        @test ss.Htot_dims[t - tmin + 1] == DF.dim(ordinary, t)
    end

    # Einf diagonal sums must match Htot dims.
    for t in tmin:tmax
        s = 0
        for a in ss.DC.amin:ss.DC.amax
            b = t - a
            if ss.DC.bmin <= b <= ss.DC.bmax
                s += ss.Einf_dims[a - ss.DC.amin + 1, b - ss.DC.bmin + 1]
            end
        end
        @test s == ss.Htot_dims[t - tmin + 1]
    end
end

@testset "ExtDoubleComplex threading parity" begin
    P = chain_poset(3)
    M = IR.pmodule_from_fringe(one_by_one_fringe(
        P,
        FF.principal_upset(P, 1),
        FF.principal_downset(P, 1),
    ))
    N = IR.pmodule_from_fringe(one_by_one_fringe(
        P,
        FF.principal_upset(P, 3),
        FF.principal_downset(P, 3),
    ))

    DC = TO.ExtDoubleComplex(M, N; maxlen=2, threads=false)
    @test size(DC.dims) == size(DC.dv)
    @test size(DC.dims) == size(DC.dh)

    if Threads.nthreads() > 1
        DCt = TO.ExtDoubleComplex(M, N; maxlen=2, threads=true)
        @test DCt.dims == DC.dims
        @test DCt.dv == DC.dv
        @test DCt.dh == DC.dh
    end
end

@testset "TorSpectralSequence threading parity" begin
    if Threads.nthreads() > 1
        P = chain_poset(3)
        Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)))
        M = IR.pmodule_from_fringe(one_by_one_fringe(
            Pop,
            FF.principal_upset(Pop, 3),
            FF.principal_downset(Pop, 3);
            field=field,
        ))
        N = IR.pmodule_from_fringe(one_by_one_fringe(
            P,
            FF.principal_upset(P, 1),
            FF.principal_downset(P, 3);
            field=field,
        ))

        ss_serial = DF.TorSpectralSequence(M, N; maxlen=2, threads=false)
        ss_thread = DF.TorSpectralSequence(M, N; maxlen=2, threads=true)

        # Tensor against the bottom projective evaluates M at vertex1: zero.
        @test all(iszero, ss_serial.ss.Htot_dims)
        @test ss_thread.ss.Htot_dims == ss_serial.ss.Htot_dims
        @test ss_thread.ss.Einf_dims == ss_serial.ss.Einf_dims
    end
end


@testset "Spectral sequence v2: higher differential d2 example" begin
    # Construct a double complex with a known nontrivial d2:
    #
    # Columns a=0,1,2; rows b=0,1
    #
    # C^{0,1} = Q  --dh-->  C^{1,1} = Q
    #                     ^dv
    #                     |
    #             C^{1,0} = Q  --dh-->  C^{2,0} = Q
    #
    # dv(1,0)->(1,1) is identity, dh(0,1)->(1,1) is identity, dh(1,0)->(2,0) is identity.
    #
    # This forces d1=0 but d2: E2^{0,1} -> E2^{2,0} is an isomorphism.
    dims = [0 1;
            1 1;
            1 0]  # rows are a=0,1,2; cols are b=0,1

    dv = Array{SparseMatrixCSC{Kc,Int},2}(undef, 3, 2)
    dh = Array{SparseMatrixCSC{Kc,Int},2}(undef, 3, 2)

    # dv blocks: dv[a,b] maps (a,b)->(a,b+1)
    dv[1,1] = spzeros(Kc, 1, 0)                      # (0,0)->(0,1)
    dv[2,1] = sparse([1],[1],[one(Kc)], 1, 1)        # (1,0)->(1,1) identity
    dv[3,1] = spzeros(Kc, 0, 1)                      # (2,0)->(2,1) but (2,1)=0

    dv[1,2] = spzeros(Kc, 0, 1)                      # (0,1)->(0,2)=0
    dv[2,2] = spzeros(Kc, 0, 1)                      # (1,1)->(1,2)=0
    dv[3,2] = spzeros(Kc, 0, 0)                      # (2,1)->(2,2)=0

    # dh blocks: dh[a,b] maps (a,b)->(a+1,b)
    dh[1,1] = spzeros(Kc, 1, 0)                      # (0,0)->(1,0)
    dh[1,2] = sparse([1],[1],[one(Kc)], 1, 1)        # (0,1)->(1,1) identity

    dh[2,1] = sparse([1],[1],[one(Kc)], 1, 1)        # (1,0)->(2,0) identity
    dh[2,2] = spzeros(Kc, 0, 1)                      # (1,1)->(2,1)=0

    dh[3,1] = spzeros(Kc, 0, 1)                      # boundary
    dh[3,2] = spzeros(Kc, 0, 0)

    DC = CC.DoubleComplex{Kc}(0, 2, 0, 1, dims, dv, dh)
    ss = CC.spectral_sequence(DC; output=:full, first=:vertical)

    # E2 has 1-dim at (0,1) and (2,0).
    @test CC.page(ss, 2)[(0,1)] == 1
    @test CC.page(ss, 2)[(2,0)] == 1

    # The source/target classes are the surviving standard unit vectors.
    # The lift across the identity vertical map is the standard unit vector
    # too, so the second horizontal identity gives coefficient +1 in the
    # library's total-differential sign convention, not merely a nonzero map.
    d2 = CC.differential(ss, 2, (0,1))
    @test size(d2) == (1, 1)
    @test d2[1,1] == one(Kc)

    # After r=3, the page is stable and equals E_infty.
    @test CC.page(ss, 3)[(0,1)] == 0
    @test CC.page(ss, 3)[(2,0)] == 0
    @test ss.Einf_dims == zeros(Int, size(ss.Einf_dims))

    # Collapse detection should report collapse at r=3.
    @test CC.collapse_page(ss) == 3
end

@testset "Spectral sequence v2: filtration + edge maps on simple example" begin
    # Reuse existing example from earlier test: horizontal identity in b=0.
    dims = reshape([1, 1], 2, 1)
    dv = Array{SparseMatrixCSC{Kc,Int},2}(undef, 2, 1)
    dh = Array{SparseMatrixCSC{Kc,Int},2}(undef, 2, 1)

    dv[1,1] = spzeros(Kc, 0, 1)
    dv[2,1] = spzeros(Kc, 0, 1)

    dh[1,1] = sparse([1], [1], [CM.coerce(field, 1)], 1, 1)
    dh[2,1] = spzeros(Kc, 0, 1)

    DC = CC.DoubleComplex{Kc}(0, 1, 0, 0, dims, dv, dh)
    ss = CC.spectral_sequence(DC; output=:full, first=:vertical)

    # total cohomology is zero, so filtration dims are all zero.
    @test ss.Htot_dims == [0, 0]
    @test CC.filtration_dims(ss, 0) == Dict(0 => 0, 1 => 0, 2 => 0) ||
          CC.filtration_dims(ss, 0) == Dict(0 => 0, 1 => 0)  # tolerate range differences

    # convergence report should produce a nonempty string
    rep = CC.convergence_report(ss)
    @test occursin("SpectralSequence", rep)
end

@testset "Spectral sequence v2: API helpers + E_infty edge projections" begin
    # Reuse the nontrivial d2 example from above to test bidegree bookkeeping.
    dims = [0 1;
            1 1;
            1 0]  # rows are a=0,1,2; cols are b=0,1

    dv = Array{SparseMatrixCSC{Kc,Int},2}(undef, 3, 2)
    dh = Array{SparseMatrixCSC{Kc,Int},2}(undef, 3, 2)

    dv[1,1] = spzeros(Kc, 1, 0)
    dv[2,1] = sparse([1],[1],[one(Kc)], 1, 1)
    dv[3,1] = spzeros(Kc, 0, 1)

    dv[1,2] = spzeros(Kc, 0, 1)
    dv[2,2] = spzeros(Kc, 0, 1)
    dv[3,2] = spzeros(Kc, 0, 0)

    dh[1,1] = spzeros(Kc, 1, 0)
    dh[1,2] = sparse([1],[1],[one(Kc)], 1, 1)

    dh[2,1] = sparse([1],[1],[one(Kc)], 1, 1)
    dh[2,2] = spzeros(Kc, 0, 1)

    dh[3,1] = spzeros(Kc, 0, 1)
    dh[3,2] = spzeros(Kc, 0, 0)

    DC = CC.DoubleComplex{Kc}(0, 2, 0, 1, dims, dv, dh)
    ss = CC.spectral_sequence(DC; output=:full, first=:vertical)

    @test CC.dr_target(ss, 2, (0,1)) == (2,0)
    @test CC.dr_source(ss, 2, (2,0)) == (0,1)
    @test CC.dr_target(ss, 3, (0,1)) === nothing

    # ss[r] and ss[r,(a,b)] indexing
    @test ss[2][(0,1)] == 1
    @test ss[2,(0,1)] == 1
    @test !haskey(ss.page_cache, 2)

    # page_terms provides explicit subquotient models on intermediate pages.
    spaces2 = CC.page_terms(ss, 2)
    @test haskey(ss.page_cache, 2)
    @test spaces2[1,2].dimH == 1  # (a,b)=(0,1)
    @test spaces2[3,1].dimH == 1  # (a,b)=(2,0)

    # The dimension-only E_infty path stays lazy until terms are requested.
    @test ss.Einf_spaces.value === nothing
    @test CC.page(ss, :inf)[(0,1)] == 0
    _ = CC.page_dims_dict(ss, :inf; nonzero_only=true)
    @test ss.Einf_spaces.value === nothing
    @test spaces2[1,2].choice.representatives === nothing
    @test spaces2[3,1].choice.representatives === nothing

    # E_infty terms are 0-dimensional in this example.
    @test CC.page_terms(ss, :inf)[1,2].dimH == 0
    @test ss.Einf_spaces.value !== nothing

    # A zero-differential example to test explicit E_infty edge splittings.
    dims2 = [1 1;
             1 1]  # rows are a=0,1; cols are b=0,1

    dv2 = Array{SparseMatrixCSC{Kc,Int},2}(undef, 2, 2)
    dh2 = Array{SparseMatrixCSC{Kc,Int},2}(undef, 2, 2)

    dv2[1,1] = spzeros(Kc, 1, 1)
    dv2[2,1] = spzeros(Kc, 1, 1)
    dv2[1,2] = spzeros(Kc, 0, 1)
    dv2[2,2] = spzeros(Kc, 0, 1)

    dh2[1,1] = spzeros(Kc, 1, 1)
    dh2[1,2] = spzeros(Kc, 1, 1)
    dh2[2,1] = spzeros(Kc, 0, 1)
    dh2[2,2] = spzeros(Kc, 0, 1)

    DC2 = CC.DoubleComplex{Kc}(0, 1, 0, 1, dims2, dv2, dh2)
    ss2 = CC.spectral_sequence(DC2; output=:full, first=:vertical)

    @test ss2.Htot_dims == [1,2,1]

    # Multiplicative structure helpers (with a toy "unit" multiplication on Tot).
    # This multiplication treats the unique basis element in Tot^0 as a unit and
    # sets all other products to zero.
    mul = function (t1::Int, x, t2::Int, y)
        tout = t1 + t2
        outdim = ss2.Tot.dims[tout - ss2.Tot.tmin + 1]
        if t1 == 0
            return x[1] * y
        elseif t2 == 0
            return y[1] * x
        else
            return zeros(Kc, outdim)
        end
    end

    Punit = CC.product_matrix(ss2, 1, (0,0), (0,1), mul)
    @test size(Punit) == (1, 1)
    @test Punit[1,1] == one(Kc)

    Pzero = CC.product_matrix(ss2, 1, (0,1), (1,0), mul)
    @test size(Pzero) == (1, 1)
    @test Pzero[1,1] == zero(Kc)

    cunit = CC.product_coords(ss2, 1, (0,0), [one(Kc)], (0,1), [one(Kc)], mul)
    @test size(cunit) == (1, 1)
    @test cunit[1,1] == one(Kc)

    # On total degree t=1, there are two graded pieces: (0,1) and (1,0).
    inc01 = CC.edge_inclusion(ss2, (0,1))
    inc10 = CC.edge_inclusion(ss2, (1,0))
    proj01 = CC.edge_projection(ss2, (0,1))
    proj10 = CC.edge_projection(ss2, (1,0))

    @test size(inc01) == (2, 1)
    @test size(inc10) == (2, 1)
    @test size(proj01) == (1, 2)
    @test size(proj10) == (1, 2)

    M01 = proj01 * inc01
    M10 = proj10 * inc10
    @test size(M01) == (1, 1)
    @test size(M10) == (1, 1)
    @test M01[1,1] == one(Kc)
    @test M10[1,1] == one(Kc)

    # The chosen splitting gives a direct-sum decomposition of H^1.
    Psum = inc01 * proj01 + inc10 * proj10
    I2 = [one(Kc) zero(Kc);
          zero(Kc) one(Kc)]
    @test Psum == I2

    spl = CC.split_total_cohomology(ss2, 1)
    @test size(spl.B) == (2, 2)
    @test size(spl.Binv) == (2, 2)
    @test spl.B * spl.Binv == I2

    # filtration_subquotient agrees with the E_infty terms.
    @test CC.filtration_subquotient(ss2, 0, 1).dimH == 1
    @test CC.filtration_subquotient(ss2, 1, 1).dimH == 1

    # Pretty-printing smoke tests (ASCII).
    ptxt = repr("text/plain", CC.page(ss2, 1))
    @test occursin("E_1", ptxt)
    stxt = repr("text/plain", ss2)
    @test occursin("SpectralSequence", stxt)

    @testset "Spectral sequence workflow helpers (E2 objects, filtrations, extensions)" begin
        # E2 as objects (SubquotientData) via an indexable page wrapper
        P2 = CC.E2_terms(ss)
        @test P2[(0,0)].dimH == CC.term(ss, 2, (0,0)).dimH

        # Dict helpers keyed by bidegree
        d2 = CC.page_terms_dict(ss, 2; nonzero_only=false)
        @test haskey(d2, (0,0))
        @test d2[(0,0)].dimH == CC.term(ss, 2, (0,0)).dimH

        d2dims = CC.page_dims_dict(ss, 2)
        page20 = CC.page(ss, 2)[(0,0)]
        if page20 == 0
            @test !haskey(d2dims, (0,0))
            @test !haskey(CC.page_dict(ss, 2), (0,0))
        else
            @test haskey(d2dims, (0,0))
            @test d2dims[(0,0)] == page20
            @test CC.page_dict(ss, 2)[(0,0)] == d2dims[(0,0)]
        end

        p, t = CC.ss_key(ss, 0, 0)
        @test (p, t) == CC.ss_key(ss.first, 0, 0)

        # Diagonal criterion should hold at E_infty for this convergent toy example
        @test CC.diagonal_criterion(ss; r=:inf)

        # Filtration packaging: graded piece dims sum to total cohomology dim
        Htot = CC.total_cohomology_dims(ss)
        for t in keys(Htot)
            fd = CC.filtration_data(ss, t)
            gsum = 0
            for p in fd.pmin:(fd.pmax - 1)
                gsum += fd.graded[p].dimH
            end
            @test gsum == Htot[t]
        end

        # Collapse info returns explicit filtrations
        cd = CC.collapse_data(ss)
        @test cd.collapse_r == CC.collapse_page(ss)
        @test cd.diagonal_ok

        # Extension problem helper returns an explicit splitting of H^t
        for t in keys(Htot)
            ep = CC.extension_problem(ss, t)
            d = Htot[t]
            @test size(ep.B, 1) == d
            @test size(ep.B, 2) == d
            @test ep.Binv * ep.B == Matrix{Kc}(I, d, d)
            @test ep.B * ep.Binv == Matrix{Kc}(I, d, d)
        end
    end
end

@testset "A02 bounded cohomology keeps neighboring differentials" begin
    # C^0=k -> C^1=k^2 -> C^2=k^2 -> C^3=k. The first
    # two differentials have ranks one and disjoint image/kernel directions.
    # H^0=0, H^1=0, H^2=k, H^3=k.
    d0 = reshape(Kc[c(1), c(0)], 2, 1)
    d1 = Kc[0 1; 0 0]
    d2 = zeros(Kc, 1, 2)
    # CochainComplex stores sparse matrices; cover both sparse and dense
    # differential patterns with the same hand-computed cohomology.
    for dense_pattern in (false, true)
        ds = dense_pattern ? sparse.([ones(Kc, 2, 1), Kc[1 -1; 1 -1], d2]) : sparse.([d0, d1, d2])
        C = CC.CochainComplex{Kc}(0, 3, [1, 2, 2, 1], ds)
        full = CC.cohomology_data(C)
        @test [h.dimH for h in full] == [0, 0, 1, 1]
        @test [h.dimH for h in CC.cohomology_data(C; degrees=0:0)] == [0]
        @test [h.dimH for h in CC.cohomology_data(C; degrees=1:1)] == [0]
        @test [h.dimH for h in CC.cohomology_data(C; degrees=2:2)] == [1]
        @test [h.dimH for h in CC.cohomology_data(C; degrees=0:3)] == [h.dimH for h in full]
        emptydata = CC.cohomology_data(C; degrees=1:0)
        @test emptydata isa Vector{CC.CohomologyData{Kc}}
        @test isempty(emptydata)
        @test_throws ArgumentError CC.cohomology_data(C; degrees=-1:0)
        @test_throws ArgumentError CC.cohomology_data(C; degrees=3:4)
        @test_throws TypeError CC.cohomology_data(C; degrees=0:2:2)
        for shift_amount in (-4, 5)
            shifted = CC.shift(C, shift_amount)
            base_degree = shifted.tmin
            shifted_full = CC.cohomology_data(shifted)
            selected = CC.cohomology_data(shifted; degrees=(base_degree + 2):(base_degree + 3))
            @test [h.t for h in selected] == [base_degree + 2, base_degree + 3]
            @test [h.dimH for h in selected] == [1, 1]
            @test [h.K for h in selected] == [h.K for h in shifted_full[3:4]]
            @test [h.B for h in selected] == [h.B for h in shifted_full[3:4]]
            @test only(CC.cohomology_data(shifted; degrees=(base_degree + 2):(base_degree + 2))).dimH == 1
            @test only(CC.cohomology_data(shifted; degrees=(base_degree + 3):(base_degree + 3))).dimH == 1
        end
    end
    # H^0 is zero because d0 is injective. The unrequested d1 has a large
    # identity kernel; the benchmark measures avoiding its materialization.
    halo_dim = 256
    halo = CC.CochainComplex{Kc}(0, 2, [1, halo_dim, 0],
        [sparse([1], [1], Kc[c(1)], halo_dim, 1), spzeros(Kc, 0, halo_dim)])
    bounded = only(CC.cohomology_data(halo; degrees=0:0))
    scalar = CC.cohomology_data(halo, 0)
    @test bounded.dimH == scalar.dimH == 0
    @test bounded.dimZ == bounded.dimB == 0
    @test size(bounded.K) == (1, 0)
end

@testset "A02 shifted hyperderived degrees and RHom differential signs" begin
    M = one_vertex_module(1)
    N = MD.PModule{Kc}(M.Q, [1], Dict{Tuple{Int,Int},Matrix{Kc}}())
    M2 = MD.PModule{Kc}(M.Q, [2], Dict{Tuple{Int,Int},Matrix{Kc}}())
    inclusion = MD.PMorphism(M, M2, [reshape(Kc[c(1), c(0)], 2, 1)])
    resN = DF.injective_resolution(N, TO.ResolutionOptions(maxlen=0))
    for p in (-2, 1, 3)
        C = MCM.ModuleCochainComplex([M], MD.PMorphism[]; tmin=p)
        D = MCM.ModuleCochainComplex([M2], MD.PMorphism[]; tmin=p)
        f = MCM.ModuleCochainMap(C, D, [inclusion]; tmin=p, tmax=p)
        HX = MCM.hyperExt(C, N; maxlen=0, resN=resN)
        HD = MCM.hyperExt(D, N; maxlen=0, resN=resN)
        HT = MCM.hyperTor(N, C; maxlen=0)
        HTD = MCM.hyperTor(N, D; maxlen=0)
        @test MCM.degree_range(HX) == (-p):(-p)
        @test MCM.degree_range(HT) == (-p):(-p)
        @test MCM.dim(HX, -p) == 1
        @test MCM.dim(HT, -p) == 1
        @test MCM.check_rhom_complex(HX.R).valid
        @test MCM.describe(HX).resolution_complete
        @test MCM.describe(HT).resolution_complete
        @test MCM.hyperExt_map_first(f, HX, HD; t=-p) == reshape(Kc[c(1), c(0)], 1, 2)
        @test MCM.hyperTor_map_second(f, HT, HTD; n=-p) == reshape(Kc[c(1), c(0)], 2, 1)
        for H in (HX, HT)
            @test MCM.dim(H, -p-1) == 0
            @test MCM.dim(H, -p+1) == 0
            @test size(MCM.cycles(H, -p-1)) == (0, 0)
            @test size(MCM.boundaries(H, -p-1)) == (0, 0)
            @test length(MCM.basis(H, -p)) == 1
            z = MCM.representative(H, -p, Kc[c(1)])
            @test MCM.coordinates(H, -p, z) == Kc[c(1)]
        end
    end

    # Nonzero differentials in both bicomplex directions require a Koszul
    # sign. RHom of the identity complex must be acyclic over every field.
    P = chain_poset(2)
    P1 = IR.pmodule_from_fringe(interval_module(P, 1, 2))
    S2 = IR.pmodule_from_fringe(interval_module(P, 2, 2))
    contractible = MCM.ModuleCochainComplex([P1, P1], [MD.id_morphism(P1)]; tmin=-1)
    R = MCM.RHomComplex(contractible, S2; maxlen=1, threads=false)
    @test CC.check_bicomplex(R.DC).valid
    @test all(iszero, CC.cohomology_dims(R.tot))
    @test MCM.total_dimension(MCM.hyperExt(contractible, S2; maxlen=1)) == 0
    @test_throws ArgumentError MCM.RHomComplex(contractible, S2; maxlen=-1)
    if Threads.nthreads() > 1
        Rt = MCM.RHomComplex(contractible, S2; maxlen=1, threads=true)
        @test Rt.DC.dims == R.DC.dims
        @test Rt.DC.dv == R.DC.dv
        @test Rt.DC.dh == R.DC.dh
    end
end

@testset "A02 hyperderived resolution boundaries are not invariants" begin
    P = diamond_poset()
    P1f = interval_module(P, 1, 4)
    S4f = interval_module(P, 4, 4)
    P1 = IR.pmodule_from_fringe(P1f)
    S4 = IR.pmodule_from_fringe(S4f)
    Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)))
    R4 = IR.pmodule_from_fringe(interval_module(Pop, 4, 4))
    for p in (0, 2)
        C = MCM.ModuleCochainComplex([P1], MD.PMorphism[]; tmin=p)
        HX = MCM.hyperExt(C, S4; maxlen=1)
        HT = MCM.hyperTor(R4, C; maxlen=1)
        @test CC.cohomology_data(HX.R.tot, 1-p).dimH == 1
        @test CC.cohomology_data(HT.T.tot, p-1).dimH == 1
        for H in (HX, HT)
            @test MCM.degree_range(H) == (-p):(-p)
            @test !MCM.describe(H).resolution_complete
            @test occursin("resolution_complete=false", sprint(show, H))
            @test occursin("resolution_complete: false", sprint(show, MIME"text/plain"(), H))
            @test MCM.dim(H, -p) == 0
            @test_throws ArgumentError MCM.dim(H, 1-p)
            @test_throws ArgumentError MCM.basis(H, 1-p)
            @test_throws ArgumentError MCM.cycles(H, 1-p)
            @test_throws ArgumentError MCM.boundaries(H, 1-p)
            @test_throws ArgumentError MCM.coordinates(H, 1-p, Kc[])
            @test_throws ArgumentError MCM.representative(H, 1-p, Kc[])
        end
        HXfull = MCM.hyperExt(C, S4; maxlen=2)
        HTfull = MCM.hyperTor(R4, C; maxlen=2)
        @test all(iszero(MCM.dim(HXfull, t)) for t in -p:2-p)
        @test all(iszero(MCM.dim(HTfull, n)) for n in -p:2-p)
        HXempty = MCM.hyperExt(C, S4; maxlen=0)
        HTempty = MCM.hyperTor(R4, C; maxlen=0)
        for H in (HXempty, HTempty)
            @test isempty(MCM.degree_range(H))
            @test occursin("degrees=$(repr(MCM.degree_range(H)))", sprint(show, H))
            @test occursin("resolution_complete=false", sprint(show, H))
            plain = sprint(show, MIME"text/plain"(), H)
            @test occursin("degree_range: $(repr(MCM.degree_range(H)))", plain)
            @test occursin("resolution_complete: false", plain)
            @test_throws ArgumentError MCM.dim(H, -p)
        end
    end
    # The projective resolution of S1 has length two. Its last term
    # detects Ext^2(S1,S4) even when the complex starts away from zero.
    S1 = IR.pmodule_from_fringe(interval_module(P, 1, 1))
    for p in (-2, 1)
        D = MCM.ModuleCochainComplex([S4], MD.PMorphism[]; tmin=p)
        short = MCM.hyperExt(S1,D; maxlen=1)
        full = MCM.hyperExt(S1,D; maxlen=2)
        @test MCM.degree_range(short) == p:p
        @test_throws ArgumentError MCM.dim(short,p+1)
        @test MCM.degree_range(full) == p:p+2
        @test MCM.dim(full,p+2) == 1
    end
    # Enlarging a resolution budget preserves already certified nonzero
    # classes, including representative/coordinate access and cache reuse.
    CS4 = MCM.ModuleCochainComplex([S4], MD.PMorphism[]; tmin=0)
    hcache = DF.HomSystemCache{Kc}()
    HXshort = MCM.hyperExt(CS4, S4; maxlen=1, cache=hcache)
    HXlong = MCM.hyperExt(CS4, S4; maxlen=2, cache=hcache)
    @test MCM.hyperExt(CS4, S4; maxlen=1, cache=hcache) === HXshort
    HTshort = MCM.hyperTor(R4, CS4; maxlen=1)
    HTlong = MCM.hyperTor(R4, CS4; maxlen=2)
    for (short, long) in ((HXshort, HXlong), (HTshort, HTlong))
        @test MCM.dim(short, 0) == MCM.dim(long, 0) == 1
        z = MCM.representative(short, 0, Kc[c(1)])
        @test MCM.coordinates(long, 0, z) == Kc[c(1)]
    end
    idC = MCM.ModuleCochainMap(CS4, CS4, [MD.id_morphism(S4)])
    @test MCM.hyperExt_map_first(idC, HXshort, HXshort; t=0) == eye_mat(1)
    @test MCM.hyperExt_map_second(MD.id_morphism(S4), HXshort, HXshort; t=0) == eye_mat(1)
    @test MCM.hyperTor_map_first(MD.id_morphism(R4), HTshort, HTshort; n=0) == eye_mat(1)
    @test MCM.hyperTor_map_second(idC, HTshort, HTshort; n=0) == eye_mat(1)
    @test_throws ArgumentError MCM.hyperExt_map_first(idC, HXshort, HXshort; t=1)
    @test_throws ArgumentError MCM.hyperExt_map_second(MD.id_morphism(S4), HXshort, HXshort; t=1)
    @test_throws ArgumentError MCM.hyperTor_map_first(MD.id_morphism(R4), HTshort, HTshort; n=1)
    @test_throws ArgumentError MCM.hyperTor_map_second(idC, HTshort, HTshort; n=1)
    Ctwo = MCM.ModuleCochainComplex([P1, P1], [MD.zero_morphism(P1, P1)]; tmin=0)
    @test_throws ArgumentError MCM.hyperTor(R4, Ctwo; maxlen=1, maxdeg=0)
    @test_throws ArgumentError MCM.DerivedTensorComplex(R4, Ctwo; maxlen=-1)
    @test_throws ArgumentError MCM.DerivedTensorComplex(R4, Ctwo; maxlen=1, maxdeg=2)
end

@testset "A02 indicator Ext and spectral sequences certify resolution limits" begin
    P = diamond_poset()
    P1f, S4f = interval_module(P, 1, 4), interval_module(P, 4, 4)
    P1, S4 = IR.pmodule_from_fringe(P1f), IR.pmodule_from_fringe(S4f)
    Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)))
    R4 = IR.pmodule_from_fringe(interval_module(Pop, 4, 4))
    partial = DF.ext_dimensions_via_indicator_resolutions(P1f, S4f; maxlen=1)
    @test partial == Dict(0 => 0)
    @test isempty(DF.ext_dimensions_via_indicator_resolutions(P1f, S4f; maxlen=0))
    @test_throws ArgumentError DF.ExtSpectralSequence(P1, S4; maxlen=1)
    @test_throws ArgumentError DF.TorSpectralSequence(R4, P1; maxlen=1)
    # Users may still ask for the actual explicitly truncated complexes.
    extdc = DF.ExtDoubleComplex(P1, S4; maxlen=1)
    tordc = DF.TorDoubleComplex(R4, P1; maxlen=1)
    @test CC.cohomology_data(CC.total_complex(extdc), 1).dimH == 1
    @test CC.cohomology_data(CC.total_complex(tordc), -1).dimH == 1
    @test all(iszero, DF.ExtSpectralSequence(P1, S4).Htot_dims)
    @test all(iszero, DF.wrapped_spectral_sequence(DF.TorSpectralSequence(R4, P1)).Htot_dims)
    @test all(iszero, DF.ExtSpectralSequence(P1, S4; maxlen=2).Htot_dims)
    @test all(iszero, DF.wrapped_spectral_sequence(DF.TorSpectralSequence(R4, P1; maxlen=2)).Htot_dims)
    # A cached raw truncation cannot count as a completion certificate.
    ecache = CM.ResolutionCache()
    @test_throws ArgumentError DF.ExtSpectralSequence(P1, S4; maxlen=1, cache=ecache)
    @test_throws ArgumentError DF.ExtSpectralSequence(P1, S4; maxlen=1, page=1, cache=ecache)
    @test_throws ErrorException DF.ExtSpectralSequence(P1, S4; page=0, cache=ecache)
    @test isempty(ecache.ext_doublecomplex)
    DF.ExtDoubleComplex(P1, S4; maxlen=1, cache=ecache)
    @test length(ecache.ext_doublecomplex) == 1
    @test_throws ArgumentError DF.ExtSpectralSequence(P1, S4; maxlen=1, cache=ecache)
    @test length(ecache.ext_doublecomplex) == 1
    completed = DF.ExtDoubleComplex(P1, S4; maxlen=2, cache=ecache)
    ess = DF.ExtSpectralSequence(P1, S4; maxlen=2, cache=ecache)
    @test ess.DC === completed
    @test length(ecache.ext_doublecomplex) == 2
    @test_throws ArgumentError DF.ExtDoubleComplex(P1, S4; maxlen=-4, cache=ecache)
    @test DF.ExtSpectralSequence(P1, S4; maxlen=2, cache=ecache).DC === ess.DC
    @test DF.ExtSpectralSequence(P1, S4; maxlen=2, first=:horizontal, cache=ecache).DC === ess.DC
    defaultss = DF.ExtSpectralSequence(P1, S4; cache=ecache)
    @test defaultss.DC !== ess.DC
    @test DF.ExtDoubleComplex(P1, S4; cache=ecache) === defaultss.DC
    @test length(ecache.ext_doublecomplex) == 3
    @test DF.ExtSpectralSequence(P1, S4; cache=ecache).DC === defaultss.DC
    @test_throws ArgumentError DF.ExtSpectralSequence(P1, S4; maxlen=-1, cache=ecache)
    @test_throws OverflowError DF.ExtSpectralSequence(P1, S4; maxlen=typemax(Int), cache=ecache)
    CM._clear_resolution_cache!(ecache)
    @test isempty(ecache.ext_doublecomplex)
    @test DF.ExtSpectralSequence(P1, S4; maxlen=2, cache=ecache).DC !== ess.DC
    @test_throws ArgumentError DF.TorDoubleComplex(R4, P1; maxlen=-1)
    rcache = CM.ResolutionCache()
    @test_throws ArgumentError DF.TorSpectralSequence(R4, P1; maxlen=1, cache=rcache)
    @test_throws ArgumentError DF.TorSpectralSequence(R4, P1; maxlen=1, page=1, cache=rcache)
    @test_throws ErrorException DF.TorSpectralSequence(R4, P1; page=:invalid, cache=rcache)
    @test isempty(rcache.tor_doublecomplex)
    defaultdc = DF.TorDoubleComplex(R4, P1; cache=rcache)
    padded = DF.TorDoubleComplex(R4, P1; maxlen=3, cache=rcache)
    @test size(defaultdc.dims) == (3, 1)
    @test DF.wrapped_spectral_sequence(DF.TorSpectralSequence(R4, P1; first=:horizontal, cache=rcache)).DC === defaultdc
    @test size(padded.dims) == (4, 4)
    @test DF.TorDoubleComplex(R4, P1; cache=rcache) === defaultdc
    @test DF.TorDoubleComplex(R4, P1; maxlen=3, cache=rcache) === padded
    @test DF.wrapped_spectral_sequence(DF.TorSpectralSequence(R4, P1; cache=rcache)).DC === defaultdc
    @test DF.wrapped_spectral_sequence(DF.TorSpectralSequence(R4, P1; maxlen=3, cache=rcache)).DC === padded
    DF.TorDoubleComplex(R4, P1; maxlen=1, cache=rcache)
    @test_throws ArgumentError DF.TorSpectralSequence(R4, P1; maxlen=1, cache=rcache)
    CM._clear_resolution_cache!(rcache)
    @test isempty(rcache.tor_doublecomplex)
    rebuilt = DF.wrapped_spectral_sequence(DF.TorSpectralSequence(R4, P1; cache=rcache))
    @test rebuilt.DC !== defaultdc
    @test DF.TorDoubleComplex(R4, P1; cache=rcache) === rebuilt.DC
    if Threads.nthreads() > 1
        up = IR.upset_resolution(P1; maxlen=2, threads=false)
        down = IR.downset_resolution(S4; maxlen=2, threads=false)
        fullpair = IR.IndicatorResolutionsResult(up, down)
        Ffull, dFfull, Efull, dEfull = fullpair
        total_serial = HE.build_hom_tot_complex(Ffull, dFfull, Efull, dEfull; threads=false)
        @test first(total_serial) == [1, 2, 1]
        for _ in 1:4
            @test HE.build_hom_tot_complex(Ffull, dFfull, Efull, dEfull; threads=true) == total_serial
            @test HE.ext_dims_via_resolutions(fullpair; threads=true) == Dict(0 => 0, 1 => 0, 2 => 0)
        end
    end

    # One-term complete resolutions need their retained augmentation to
    # distinguish completion from truncation.
    M = one_vertex_module(1)
    Mf = FF.one_by_one_fringe(M.Q, FF.principal_upset(M.Q, 1), FF.principal_downset(M.Q, 1), c(1); field=field)
    paired = IR.indicator_resolutions(Mf, Mf; maxlen=0)
    @test HE.ext_dims_via_resolutions(paired) == Dict(0 => 1)
    F, dF, E, dE = paired
    @test isempty(HE.ext_dims_via_resolutions(F, dF, E, dE))
    @test DF.ExtSpectralSequence(M, M; maxlen=0).Htot_dims == [1]
    @test DF.wrapped_spectral_sequence(DF.TorSpectralSequence(M, M; maxlen=0)).Htot_dims == [1]

    if field isa CM.QQField
        # B4 has a length-four resolution. The old implicit cap three produced
        # a spurious Tor_3. Evaluation against the bottom projective is zero.
        B4 = FF.FinitePoset([((i - 1) & (j - 1)) == i - 1 for i in 1:16, j in 1:16])
        B4op = FF.FinitePoset(transpose(FF.leq_matrix(B4)))
        left = IR.pmodule_from_fringe(interval_module(B4, 1, 16))
        right = IR.pmodule_from_fringe(interval_module(B4op, 16, 16))
        bcache = CM.ResolutionCache()
        dcfull = DF.TorDoubleComplex(right, left; cache=bcache)
        @test size(dcfull.dims) == (5, 1)
        @test all(iszero, CC.cohomology_dims(CC.total_complex(dcfull)))
        dcpartial = DF.TorDoubleComplex(right, left; maxlen=3, cache=bcache)
        @test CC.cohomology_data(CC.total_complex(dcpartial), -3).dimH == 1
        @test_throws ArgumentError DF.TorSpectralSequence(right, left; maxlen=3, cache=bcache)
        @test all(iszero, DF.wrapped_spectral_sequence(DF.TorSpectralSequence(right, left; cache=bcache)).Htot_dims)
    end
end
end # with_fields

@testset "Homology of a rational complex is invariant under boundary rescaling" begin
    for scale in (QQ(1), QQ(10)^10, QQ(1) / 2^40)
        H = CC.homology_data(reshape(QQ[scale, 0], 2, 1), zeros(QQ, 0, 2), 0)
        @test CC.dimensions(H).homology == 1
        @test CC.coordinates(H, CC.basis(H)) == ones(QQ, 1, 1)
        @test iszero(CC.coordinates(H, QQ[1, 0]))
        @test !iszero(CC.coordinates(H, QQ[0, 1]))
    end
    @test_throws ArgumentError CC.homology_data(ones(2, 1), zeros(0, 2), 0)
end

@testset "A05 prime-field homology with large coefficients" begin
    # A filled triangle with one extra loop has (b0,b1,b2)=(1,1,0).
    # Rescaling every edge by a nonzero residue changes the differential
    # coefficients but not the homology. Build the rescaled maps with BigInt
    # arithmetic so the oracle does not depend on FpElem multiplication.
    large_primes = Sys.WORD_SIZE == 64 ?
        (4294967311, 9223372036854775783) : (2147483647,)
    for p in (2, 3, 5, large_primes...)
        field = CM.Fp(p)
        K = CM.coeff_type(field)
        bp = big(p)
        scale = big(fld(p, 2))
        unscale = invmod(scale, bp)
        d1 = K.(mod.(scale * BigInt[-1 -1 0 0; 1 0 -1 0; 0 1 1 0], bp))
        d2 = reshape(K.(mod.(unscale * BigInt[1, -1, 1, 0], bp)), 4, 1)
        for storage in (identity, sparse)
            D1, D2 = storage(d1), storage(d2)
            @test D1 * D2 == zeros(K, 3, 1)
            H0 = CC.homology_data(D1, storage(zeros(K, 0, 3)), 0)
            H1 = CC.homology_data(D2, D1, 1)
            H2 = CC.homology_data(storage(zeros(K, 1, 0)), D2, 2)
            @test (H0.dimH, H1.dimH, H2.dimH) == (1, 1, 0)
            @test (H1.dimZ, H1.dimB) == (2, 1)
            @test CC.homology_coordinates(H1, D2) == zeros(K, 1, 1)
            @test CC.homology_coordinates(H1, K[0, 0, 0, 1])[1, 1] != zero(K)
            @test CC.homology_coordinates(H0, K[1, 0, 0]) ==
                  CC.homology_coordinates(H0, K[0, 1, 0]) ==
                  CC.homology_coordinates(H0, K[0, 0, 1])
            @test_throws ErrorException CC.homology_coordinates(H1, K[1, 0, 0, 0])
            # A scalar chain map induces that scalar on either nonzero
            # homology group, regardless of the representatives chosen.
            scalar = K(p - 1)
            @test CC.induced_map_on_homology(H0, H0, scalar * Matrix{K}(I, 3, 3)) == reshape(K[scalar], 1, 1)
            @test CC.induced_map_on_homology(H1, H1, scalar * Matrix{K}(I, 4, 4)) == reshape(K[scalar], 1, 1)
        end
    end
end

@testset "A12 spectral inspection preserves lazy pages" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        # A staircase of length r has exactly two vertical-cohomology classes,
        # joined by a nonzero d_r. Padding with zero columns separates actual
        # collapse at r+1 from the filtration-width bound r+3.
        for r in (2, 3)
            dims = zeros(Int, r + 3, r)
            dims[1, r] = dims[r + 1, 1] = 1
            for a in 1:(r - 1)
                dims[a + 1, r - a] = dims[a + 1, r - a + 1] = 1
            end
            dv = [spzeros(K, b < r ? dims[a, b + 1] : 0, dims[a, b])
                  for a in 1:(r + 3), b in 1:r]
            dh = [spzeros(K, a < r + 3 ? dims[a + 1, b] : 0, dims[a, b])
                  for a in 1:(r + 3), b in 1:r]
            for a in 1:(r - 1)
                dv[a + 1, r - a][1, 1] = one(K)
            end
            for a in 0:(r - 1)
                dh[a + 1, r - a][1, 1] = one(K)
            end
            dc = CC.DoubleComplex{K}(0, r + 2, 0, r - 1, dims, dv, dh)
            ss = CC.spectral_sequence(dc; output=:full, first=:vertical)
            wrapped = DF.TorSpectralSequence{K}(ss)
            @test Set(keys(ss.page_cache)) == Set([1])
            @test Set(keys(ss.diff_cache)) == Set([1])
            @test all(iszero, ss.Einf_dims)
            @test all(iszero, ss.Htot_dims)
            @test sum(ss.E1_dims) == sum(ss.E2_dims) == 2
            @test CC.describe(ss).convergence_page === nothing
            @test CC.describe(ss).convergence_bound == r + 3
            @test DF.spectral_sequence_summary(wrapped).convergence_page === nothing

            # Every cache remains unchanged by printing, summaries, provenance,
            # and the already stored E1/E2/infinity dimension queries.
            initial_state = (copy(ss.page_cache), copy(ss.diff_cache), copy(ss.split_cache),
                             deepcopy(ss.filt_img), ss.Einf_spaces.value,
                             map(H -> H.quotient.choice.representatives, ss.Htot))
            @test DF.check_ext_spectral_sequence(ss; throw=true).valid
            @test DF.check_tor_spectral_sequence(wrapped; throw=true).valid
            for pass in 1:2
                for object in (ss, wrapped)
                    @test !isempty(sprint(show, object))
                    @test !isempty(sprint(show, MIME"text/plain"(), object))
                    @test CC.describe(object).convergence_page === nothing
                    @test TO.provenance(object).category == :vector_space_complexes
                end
                for page in (1, 2, :inf)
                    expected = page === :inf ? Dict{Tuple{Int,Int},Int}() :
                               Dict((0, r - 1) => 1, (r, 0) => 1)
                    @test CC.page_dims_dict(ss, page) == expected
                end
                @test CC.spectral_sequence_summary(ss).convergence_page === nothing
                @test DF.spectral_sequence_summary(wrapped).convergence_page === nothing
                @test (ss.page_cache, ss.diff_cache, ss.split_cache,
                       ss.filt_img, ss.Einf_spaces.value,
                       map(H -> H.quotient.choice.representatives, ss.Htot)) == initial_state
            end

            # Requesting convergence explicitly is allowed to compute pages.
            # The differential, not matching another implementation, supplies
            # the independent answer: d_r kills both classes, so collapse is r+1.
            @test CC.convergence_page(ss) == r + 1
            @test CC.describe(ss).convergence_page == r + 1
            populated_pages = copy(ss.page_cache)
            @test haskey(populated_pages, 3)
            @test populated_pages[3].spaces === nothing
            @test Set(keys(ss.diff_cache)) == Set([1])
            @test DF.spectral_sequence_summary(wrapped).convergence_page == r + 1
            @test !isempty(sprint(show, MIME"text/plain"(), wrapped))
            @test ss.page_cache == populated_pages
            @test Set(keys(ss.diff_cache)) == Set([1])
            dr = CC.differential(ss, r, (0, r - 1))
            @test size(dr) == (1, 1)
            @test !iszero(dr[1, 1])
            @test CC.page_dims_dict(ss, r + 1) == Dict{Tuple{Int,Int},Int}()
            @test CC.spectral_sequence(dc; page=r) == Dict((0, r - 1) => 1, (r, 0) => 1)
            @test CC.spectral_sequence(dc; page=r, output=:differentials)[(0, r-1)] == dr
            @test isempty(CC.spectral_sequence(dc; page=r + 1))
            @test CC.term(ss, 3, (0, r - 1)).dimH == (r == 3 ? 1 : 0)
            @test ss.page_cache[3].spaces !== nothing
            # Transposing the staircase exchanges both filtration axes.
            transposed = CC.DoubleComplex{K}(0, r - 1, 0, r + 2, permutedims(dims),
                                             permutedims(dh), permutedims(dv))
            @test CC.spectral_sequence(transposed; first=:horizontal, page=r) ==
                  Dict((r - 1, 0) => 1, (0, r) => 1)
            @test isempty(CC.spectral_sequence(transposed; first=:horizontal, page=r + 1))
        end
    end
end

@testset "A12 homology inspection preserves representatives" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        entering = sparse(reshape(K[1, 0, 0], 3, 1))
        leaving = sparse(reshape(K[0, 0, 1], 1, 3))
        complex = CC.CochainComplex{K}(0, 2, [1, 3, 1], [entering, leaving])
        # Both windowed and single-degree cohomology builders defer quotient
        # representatives during passive inspection.
        cohomology = only(CC.cohomology_data(complex; degrees=1:1))
        homology = CC.homology_data(entering, leaving, 1)
        for object in (cohomology, homology)
            @test (object.dimC, object.dimZ, object.dimB, object.dimH) == (3, 2, 1, 1)
            @test object.quotient.choice.representatives === nothing
            for pass in 1:2
                @test !isempty(sprint(show, object))
                @test !isempty(sprint(show, MIME"text/plain"(), object))
                @test CC.describe(object).dimensions == CC.dimensions(object)
                @test object.quotient.choice.representatives === nothing
                @test object.quotient.choice.completion === nothing
            end
            representative = CC.basis(object)
            @test size(representative) == (3, 1)
            @test leaving * representative == zeros(K, 1, 1)
            @test CC.coordinates(object, entering) == zeros(K, 1, 1)
            @test CC.coordinates(object, representative) == ones(K, 1, 1)
            @test CC.basis(object) === representative
        end
    end
end

@testset "A75 spectral higher differentials commute with explicit comparison maps" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        for r in (2, 3)
            # Two parallel length-r staircases, with the last horizontal map
            # replaced by T. Its rank is one in every field: d_r kills one
            # class at each endpoint and leaves two total-cohomology classes.
            T = K[0 1; 0 0]
            U = Matrix{K}(I, 2, 2) + T
            dims = zeros(Int, r + 3, r)
            dims[1, r] = dims[r + 1, 1] = 2
            for a in 1:(r - 1)
                dims[a + 1, r - a] = dims[a + 1, r - a + 1] = 2
            end
            dv = [spzeros(K, b < r ? dims[a, b + 1] : 0, dims[a, b])
                  for a in 1:(r + 3), b in 1:r]
            dh = [spzeros(K, a < r + 3 ? dims[a + 1, b] : 0, dims[a, b])
                  for a in 1:(r + 3), b in 1:r]
            gauges = [dims[a, b] == 0 ? zeros(K, 0, 0) :
                      K[1 1; a % 2 1 + a % 2] for a in 1:(r + 3), b in 1:r]
            inverse_gauges = [size(B, 1) == 0 ? B : K[B[2,2] -B[1,2]; -B[2,1] B[1,1]]
                              for B in gauges]
            for a in 1:(r - 1)
                # DoubleComplex stores already anticommuting differentials;
                # its total map is their sum. Encode the usual vertical sign
                # here so the standard staircase recurrence is explicit.
                dv[a + 1, r - a] = sparse((isodd(a) ? -one(K) : one(K)) .* Matrix{K}(I, 2, 2))
            end
            for a in 0:(r - 1)
                dh[a + 1, r - a] = sparse(a == r - 1 ? T : Matrix{K}(I, 2, 2))
            end
            gv = [b < r ? sparse(gauges[a,b+1] * dv[a,b] * inverse_gauges[a,b]) : dv[a,b]
                  for a in 1:(r + 3), b in 1:r]
            gh = [a < r + 3 ? sparse(gauges[a+1,b] * dh[a,b] * inverse_gauges[a,b]) : dh[a,b]
                  for a in 1:(r + 3), b in 1:r]
            dc = CC.DoubleComplex{K}(0, r + 2, 0, r - 1, dims, dv, dh)
            gc = CC.DoubleComplex{K}(0, r + 2, 0, r - 1, dims, gv, gh)
            ss = CC.spectral_sequence(dc; output=:full)
            sg = CC.spectral_sequence(gc; output=:full)
            # Construct total maps independently by the documented increasing
            # first-degree order. Every gauge is unimodular over Z, hence
            # invertible after reduction in F2, F3 and F5 as well as QQ/Real.
            total = function (t, kind)
                blocks = Matrix{K}[]
                for a in 0:(r + 2)
                    b = t - a
                    if 0 <= b < r && dims[a+1,b+1] != 0
                        push!(blocks, kind === :gauge ? gauges[a+1,b+1] :
                            kind === :inverse ? inverse_gauges[a+1,b+1] : U)
                    end
                end
                isempty(blocks) ? zeros(K, 0, 0) : Matrix(blockdiag(sparse.(blocks)...))
            end
            for t in (r - 1):r
                @test total(t, :inverse) * total(t, :gauge) == Matrix{K}(I, 2r, 2r)
            end
            d = ss.Tot.d[r]
            dg = sg.Tot.d[r]
            @test dg * total(r - 1, :gauge) == total(r, :gauge) * d
            @test d * total(r - 1, :unipotent) == total(r, :unipotent) * d
            @test ss.Htot_dims[r:r+1] == sg.Htot_dims[r:r+1] == [1, 1]
            @test sum(ss.Htot_dims) == 2
            @test Set(keys(ss.page_cache)) == Set([1])
            # Eager term access on the gauged side; differential-first access
            # on the original side. The resulting maps must be naturally
            # identified, even if elimination selected different bases.
            for page in 1:(r + 1)
                CC.page_terms(sg, page)
            end
            source, target = (0, r - 1), (r, 0)
            endpoint_target = zeros(K, 2r, 2)
            endpoint_target[(2r-1):2r, :] = Matrix{K}(I, 2, 2)
            sign = one(K)
            final_lift = zeros(K, 2r, 2)
            for page in 1:r
                lift = zeros(K, 2r, 2)
                coefficient = one(K)
                for a in 0:(page - 1)
                    a > 0 && (coefficient *= isodd(a + 1) ? -one(K) : one(K))
                    lift[(2a+1):(2a+2), :] = coefficient .* Matrix{K}(I, 2, 2)
                end
                page == r && (final_lift .= lift; sign = coefficient)
                dpage = CC.differential(ss, page, source)
                src = CC.term(ss, page, source)
                dst = CC.term(ss, page, target)
                gsrc = CC.term(sg, page, source)
                gdst = CC.term(sg, page, target)
                JS, JD = CC.coordinates(src, lift), CC.coordinates(dst, endpoint_target)
                if page == 2
                    # Exact filtered terms solve only on their supported rows.
                    # A vector outside that filtration must not be silently
                    # projected before its quotient coordinates are computed.
                    outside = copy(endpoint_target)
                    outside[1, 1] = one(K)
                    @test_throws ErrorException CC.coordinates(dst, outside)
                end
                JGS = CC.coordinates(gsrc, total(r-1, :gauge) * lift)
                JGD = CC.coordinates(gdst, total(r, :gauge) * endpoint_target)
                @test (src.dimH, dst.dimH, gsrc.dimH, gdst.dimH) == (2, 2, 2, 2)
                for (S, G, degree, J, JG) in ((src, gsrc, r-1, JS, JGS), (dst, gdst, r, JD, JGD))
                    forward = CC.coordinates(G, total(degree, :gauge) * CC.basis(S))
                    backward = CC.coordinates(S, total(degree, :inverse) * CC.basis(G))
                    endomorphism = CC.coordinates(S, total(degree, :unipotent) * CC.basis(S))
                    composite = CC.coordinates(G, total(degree, :gauge) * total(degree, :unipotent) * CC.basis(S))
                    @test forward * J == JG
                    @test backward * forward == Matrix{K}(I, 2, 2)
                    @test endomorphism * J == J * U
                    @test composite == forward * endomorphism
                    @test CC.coordinates(G, total(degree, :gauge) * S.Bbasis) == zeros(K, 2, S.dimB)
                    @test S.field === G.field === field
                end
                if page < r
                    @test dpage == zeros(K, size(dpage))
                else
                    # The recurrence is dictated by d_tot = dh + (-1)^a dv:
                    # x_a = (-1)^(a+1) x_(a-1), hence d2=+T and d3=-T.
                    @test sign == (r == 2 ? one(K) : -one(K))
                    @test dpage * JS == JD * (sign .* T)
                    gauged_d = CC.differential(sg, page, source)
                    @test gauged_d * JGS == JGD * (sign .* T)
                    FS = CC.coordinates(gsrc, total(r-1, :gauge) * CC.basis(src))
                    FD = CC.coordinates(gdst, total(r, :gauge) * CC.basis(dst))
                    @test gauged_d * FS == FD * dpage
                    @test CC.differential(ss, page, source) === dpage
                    # Check the supported multiplication against the full
                    # ambient differential and a checked coordinate query.
                    image = CC.differential(ss.Tot, r-1) * CC.basis(src)
                    @test CC.coordinates(dst, image) == dpage
                end
            end
            # Explicit endpoint kernel/cokernel generators identify the stable
            # page with graded total cohomology. U acts as identity on both.
            for (termkey, degree, representative) in
                ((source, r-1, final_lift[:, 1:1]), (target, r, endpoint_target[:, 2:2]))
                stable = CC.term(ss, r+1, termkey)
                @test stable.dimH == 1
                @test TamerOp.FieldLinAlg.rank(CC.coordinates(stable, representative)) == 1
                H, HG = ss.Htot[degree+1], sg.Htot[degree+1]
                cohom_map = CC.induced_map_on_cohomology(H, HG, total(degree, :gauge))
                cohom_endo = CC.induced_map_on_cohomology(H, H, total(degree, :unipotent))
                @test cohom_endo == ones(K, 1, 1)
                @test cohom_map * CC.coordinates(H, representative) ==
                          CC.coordinates(HG, total(degree, :gauge) * representative)
                inf, infg = CC.term(ss, :inf, termkey), CC.term(sg, :inf, termkey)
                @test inf.dimH == infg.dimH == 1
                graded_map = CC.coordinates(infg, cohom_map * CC.basis(inf))
                @test graded_map * CC.coordinates(inf, CC.coordinates(H, representative)) ==
                          CC.coordinates(infg, CC.coordinates(HG, total(degree, :gauge) * representative))
                @test TamerOp.FieldLinAlg.rank(graded_map) == 1
            end
            @test CC.collapse_page(ss) == CC.collapse_page(sg) == r + 1
        end
    end
end

@testset "A75 algebra backends preserve quotient maps through explicit identifications" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        # A unimodular change of basis of 0 -> k -> k^4 -> k -> 0,
        # with d0=e1 and d1=e4*. H^1 has the explicit basis e2,e3.
        G = K[1 1 0 0; 0 1 1 0; 0 0 1 1; 0 0 0 1]
        Ginv = K[1 -1 1 -1; 0 1 -1 1; 0 0 1 -1; 0 0 0 1]
        d0, d1 = G[:, 1:1], Ginv[4:4, :]
        U = K[1 1; -1 0]
        Fstandard = Matrix{K}(I, 4, 4)
        Fstandard[2:3, 2:3] = U
        F = G * Fstandard * Ginv
        @test d1 * F == d1
        @test F * d0 == d0
        backends = field isa CM.QQField ? (:julia_exact, :julia_sparse, :nemo) :
                   field == CM.Fp(5) ? (:julia_exact, :nemo) : (:auto,)
        spaces = CC.CohomologyData{K}[]
        for backend in backends
            if backend === :nemo && !TamerOp.FieldLinAlg._have_nemo()
                @test_skip "Nemo unavailable"
                continue
            end
            storage = backend === :nemo ? A -> CM.BackendMatrix(A; backend=:nemo) :
                      backend === :julia_sparse ? sparse : identity
            Z = Matrix(TamerOp.FieldLinAlg.nullspace(storage(d1); backend=backend))
            B = Matrix(TamerOp.FieldLinAlg.colspace(storage(d0); backend=backend))
            @test size(Z) == (4, 3)
            @test size(B) == (4, 1)
            @test d1 * Z == zeros(K, 1, 3)
            for lazy in (true, false)
                H = CC.CohomologyData(1, CC._cycle_quotient(Z, B; lazy_reps=lazy))
                @test H.dimH == 2
                lazy && (@test H.quotient.choice.representatives === nothing)
                J = CC.coordinates(H, G[:, 2:3])
                A = CC.induced_map_on_cohomology(H, H, storage(F))
                @test A * J == J * U
                @test CC.coordinates(H, d0) == zeros(K, 2, 1)
                @test H.field === field
                push!(spaces, H)
            end
            # Convert backend storage into the complex's canonical sparse
            # storage, and pass the backend-stored map into its cohomology.
            C = CC.CochainComplex{K}(0, 2, [1, 4, 1], sparse.([storage(d0), storage(d1)]))
            @test CC.cohomology_dims(C) == [0, 2, 0]
            if K === TamerOp.CoreModules.QQ
                @test CC.cohomology_dims(C; backend=:modular, primes=[3, 5]) == [0, 2, 0]
                @test_throws ArgumentError CC.cohomology_dims(C; backend=:modular, primes=[4])
            end
            H = CC.cohomology(C; degree=1, output=:full)
            @test CC.induced_map_on_cohomology(H, H, storage(F)) * CC.coordinates(H, G[:, 2:3]) ==
                      CC.coordinates(H, G[:, 2:3]) * U
            push!(spaces, H)
        end
        reference = first(spaces)
        reference_map = CC.induced_map_on_cohomology(reference, reference, F)
        for H in spaces
            forward = CC.coordinates(H, CC.basis(reference))
            backward = CC.coordinates(reference, CC.basis(H))
            actual = CC.induced_map_on_cohomology(H, H, F)
            @test backward * forward == Matrix{K}(I, 2, 2)
            @test forward * reference_map == actual * forward
        end
    end
end

@testset "Shared subquotients give the same classes and induced maps in both gradings" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)

        # B=<e1> inside Z=<e1,e2,e3> in k^4. In the classes of e2 and
        # e3 the action is known before any choices of kernel basis.
        I4 = Matrix{K}(I, 4, 4)
        Z, B, R = I4[:, 1:3], I4[:, 1:1], I4[:, 2:3]
        incoming, outgoing = sparse(hcat(B, B)), sparse(I4[4:4, :])
        C = CC.CochainComplex{K}(-2, 0, [2, 4, 1], [incoming, outgoing])
        chain = CC.homology_data(incoming, outgoing, 7)
        cochain = CC.cohomology_data(C, -1)
        # The same two arrows, listed in increasing chain degree, supply
        # both H_0 and H_1. The final boundary still contributes to H_1.
        for threads in (false, true)
            groups = CC.homology_data([outgoing, incoming]; threads)
            @test [H.s for H in groups] == [0, 1]
            @test [H.dimH for H in groups] == [0, 2]
            @test all(H -> H.field === field, groups)
            @test all(H -> H.quotient.choice.representatives === nothing, groups)
            @test CC.basis(groups[2]) == CC.basis(chain)
            @test CC.coordinates(groups[2], R) == CC.coordinates(chain, R)
        end
        @test isempty(CC.homology_data(Matrix{K}[]))
        quotient = CC.subquotient_data(Z, incoming)
        @test chain.s == 7 && cochain.t == -1
        @test chain.quotient isa CC.SubquotientData{K}
        @test cochain.quotient isa CC.SubquotientData{K}
        @test CC.basis(chain) == CC.basis(cochain)
        @test CC.dimensions(quotient) == (ambient=4, numerator=3, denominator=1, quotient=2)
        @test quotient.choice.representatives === nothing

        f = K[1 1 0 0; 0 0 1 0; 0 1 -1 0; 0 0 0 1]
        action = K[0 1; 1 -1]
        for (H, induced, lift) in (
                (quotient, CC.induced_map_on_subquotients, CC.subquotient_representative),
                (chain, CC.induced_map_on_homology, CC.homology_representative),
                (cochain, CC.induced_map_on_cohomology, CC.cohomology_representative))
            J = CC.coordinates(H, R)
            @test CC.coordinates(H, R + hcat(B, B)) == J
            @test CC.coordinates(H, lift(H, J)) == J
            @test CC.coordinates(H, lift(H, J[:, 1])) == J[:, 1:1]
            map = induced(H, H, sparse(f))
            @test map * J == J * action
            @test induced(H, H, f * f) == map * map
            @test_throws ErrorException CC.coordinates(H, I4[:, 4])
            bad_boundary = copy(f)
            bad_boundary[:, 1] = I4[:, 2]
            @test_throws ErrorException induced(H, H, bad_boundary)
            bad_cycle = copy(f)
            bad_cycle[:, 2] = I4[:, 4]
            @test_throws ErrorException induced(H, H, bad_cycle)
        end

        # Even a zero source or target quotient cannot certify descent.
        trivial = CC.subquotient_data(Z, Z)
        @test_throws ErrorException CC.induced_map_on_subquotients(trivial, quotient, I4)
        @test_throws ErrorException CC.induced_map_on_subquotients(quotient, trivial, I4[:, [1,4,3,2]])
        @test size(CC.induced_map_on_subquotients(quotient, trivial, I4)) == (0, 2)
        @test_throws ArgumentError CC.subquotient_data(hcat(B, B), zeros(K, 4, 0))
        @test_throws DimensionMismatch CC.homology_data(incoming, zeros(K, 0, 3), 7)

        # Two degrees may share a quotient. Concurrent readers must see
        # the same published representatives and compatible coordinates.
        S = CC.subquotient_data(Z, B)
        views = (CC.CohomologyData(-1, S), CC.HomologyData(7, S), S)
        jobs = [Threads.@spawn (CC.basis(H), CC.coordinates(H, R)) for H in views]
        for (reps, coords) in fetch.(jobs)
            @test reps === CC.basis(S)
            @test reps * coords == R
        end
    end
end

@testset "A75 restricted quotient coordinates validate all ambient components" begin
    field = CM.QQField()
    empty = CC._subquotient_from_coordinates(
        CC._supported_subspace(2, 1:0, zeros(QQ, 0, 0)), zeros(QQ, 0, 0))
    @test CC.coordinates(empty, zeros(QQ, 2, 1)) == zeros(QQ, 0, 1)
    @test_throws ErrorException CC.coordinates(empty, reshape(QQ[1, 0], 2, 1))
    restricted = CC._subquotient_from_coordinates(
        CC._supported_subspace(2, 2:2, ones(QQ, 1, 1)), zeros(QQ, 1, 0))
    @test CC.coordinates(restricted, QQ[0, 2]) == fill(QQ(2), 1, 1)
    @test_throws ErrorException CC.coordinates(restricted, QQ[1//(2^40), 2])
end


@testset "Lazy cohomology boundary coordinates preserve quotient algebra" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        # A unimodular change of basis of k -> k^4 -> k. The middle
        # cohomology has basis classes G*e2, G*e3 over every supported field.
        G = K[1 0 0 0; 1 1 0 0; 0 1 1 0; 0 0 1 1]
        Ginv = K[1 0 0 0; -1 1 0 0; 1 -1 1 0; -1 1 -1 1]
        d0, d1 = sparse(G[:, 1:1]), sparse(Ginv[4:4, :])
        C = CC.CochainComplex{K}(0, 2, [1, 4, 1], [d0, d1])
        U = K[1 1; -1 0]
        Fstandard = Matrix{K}(I, 4, 4)
        Fstandard[2:3, 2:3] = U
        F = G * Fstandard * Ginv
        @test d1 * F == d1
        @test F * d0 == d0
        eager = CC.CohomologyData(1, CC._differential_quotient(d0, d1; lazy_reps=false))
        for H in (CC.cohomology_data(C, 1), CC.cohomology_data(C)[2],
                  only(CC.cohomology_data(C; degrees=1:1)))
            @test CC.dimensions(H) == (ambient=4, cycles=3, boundaries=1, cohomology=2)
            @test H.field === field
            @test H.quotient.choice.representatives === nothing
            @test H.quotient.choice.boundary === nothing
            initial = H.quotient.choice.boundary
            @test CC.describe(H).dimensions == CC.dimensions(H)
            @test !isempty(sprint(show, MIME"text/plain"(), H))
            @test H.quotient.choice.boundary === initial
            @test H.quotient.choice.representatives === nothing
            # Cx remains available, with its original mathematical meaning.
            @test H.K * H.Cx == H.B
            @test H.Cx === H.quotient.choice.boundary
            @test H.quotient.choice.representatives === nothing
            @test CC.basis(H) == CC.basis(eager)
            @test H.Bfull == eager.Bfull
            @test H.Q == eager.Q
            J = CC.coordinates(H, G[:, 2:3])
            @test FL.rank(J) == 2
            @test CC.coordinates(H, Matrix(d0)) == zeros(K, 2, 1)
            @test CC.coordinates(H, G[:, 2:3] + Matrix(d0) * K[1 -1]) == J
            @test CC.coordinates(H, CC.basis(H)) == Matrix{K}(I, 2, 2)
            @test CC.coordinates(H, CC.cohomology_representative(H, J)) == J
            @test CC._project_known(H.quotient, G[:, 2:3]) == J
            @test CC.induced_map_on_cohomology(H, H, F) * J == J * U
            @test CC.induced_map_on_cohomology(H, H, F * F) * J == J * U * U
            @test_throws ErrorException CC.coordinates(H, G[:, 4])
        end
        # Concurrent first access publishes one consistent coordinate/basis
        # choice. Use per-task results, avoiding shared mutable test state.
        fresh = CC.cohomology_data(C, 1)
        jobs = [Threads.@spawn begin
            cx = fresh.Cx
            reps = CC.basis(fresh)
            coords = CC.coordinates(fresh, G[:, 2:3])
            (cx, reps, coords)
        end for _ in 1:16]
        results = fetch.(jobs)
        for (cx, reps, coords) in results
            @test cx === fresh.Cx
            @test reps === CC.basis(fresh)
            @test fresh.K * cx == fresh.B
            @test coords == CC.coordinates(eager, G[:, 2:3])
        end
        # Vanishing cohomology must still reject noncycles, without needing
        # quotient coordinates just to return the zero cohomology class.
        acyclic = CC.CochainComplex{K}(0, 2, [1, 2, 1],
            [sparse(reshape(K[1, 0], 2, 1)), sparse(reshape(K[0, 1], 1, 2))])
        Hzero = CC.cohomology_data(acyclic, 1)
        @test Hzero.dimH == 0
        @test size(CC.coordinates(Hzero, K[1, 0])) == (0, 1)
        @test_throws ErrorException CC.coordinates(Hzero, K[0, 1])
        @test Hzero.quotient.choice.boundary === nothing
        @test Hzero.K * Hzero.Cx == Hzero.B
        @test size(CC.basis(Hzero)) == (2, 0)
        @test size(Hzero.Bfull) == (1, 1)
        @test size(Hzero.Q) == (1, 0)
        # Malformed input has plausible ranks, but d1*d0 != 0. Laziness
        # cannot turn this into a spurious, positive-dimensional quotient.
        bad = CC.CochainComplex{K}(0, 2, [1, 3, 1],
            [sparse(reshape(K[1, 0, 0], 3, 1)), sparse(reshape(K[1, 0, 0], 1, 3))])
        @test_throws ErrorException CC.cohomology_data(bad, 1)
        @test_throws Exception CC.cohomology_data(bad)
        @test_throws Exception CC.cohomology_data(bad; degrees=1:1)
        @test_throws ErrorException CC._cycle_quotient(
            K[1 0; 0 1; 0 0], reshape(K[0, 0, 1], 3, 1))
    end
end

@testset "Quotient representatives preserve selected-column ordering" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        I4 = Matrix{K}(I, 4, 4)
        # Z is the graph of a linear map k^4 -> k^2. Modding out its
        # second and fourth columns leaves the first and third, in that order.
        Z = K[1 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 1; 1 1 0 1; 0 1 1 0]
        Cx = I4[:, [2, 4]]
        B = Z[:, [2, 4]]
        expected = Z[:, [1, 3]]
        Zcopy, Bcopy = copy(Z), copy(B)
        completion = FL.basis_completion(Cx, FL.basis_selection(Cx).columns)
        basis_full, complement, indices = completion.full, completion.complement, completion.columns
        @test indices == [1, 3]
        @test complement == I4[:, [1, 3]]
        @test basis_full == hcat(Cx, I4[:, [1, 3]])
        @test FL.extend_to_basis_from_basis(Cx) == basis_full

        # Edge cases preserve dimensions, identity completion, and the empty
        # quotient; no artificial representative is introduced.
        for (numerator_dim, boundary_dim) in ((0, 0), (4, 0), (4, 4))
            C = Matrix{K}(I, numerator_dim, numerator_dim)[:, 1:boundary_dim]
            completion = FL.basis_completion(C, FL.basis_selection(C).columns)
            full, Q, selected = completion.full, completion.complement, completion.columns
            @test full == Matrix{K}(I, numerator_dim, numerator_dim)
            @test selected == collect(boundary_dim+1:numerator_dim)
            @test size(Q) == (numerator_dim, numerator_dim-boundary_dim)
            @test full[:, boundary_dim+1:end] == Q
        end

        # A nontrivial map of Z/B acts by U in the independently known basis.
        U = K[1 1; -1 0]
        G = Matrix{K}(I, 6, 6)
        G[5:6, 1:4] = Z[5:6, :]
        Ginv = Matrix{K}(I, 6, 6)
        Ginv[5:6, 1:4] = -Z[5:6, :]
        Fstandard = Matrix{K}(I, 6, 6)
        Fstandard[[1, 3], [1, 3]] = U
        F = G * Fstandard * Ginv
        weights = K[1 -1 2; 0 1 -1]
        boundary_weights = K[1 0 -1; -1 1 0]
        cycles = expected * weights + B * boundary_weights
        noncycle = K[0, 0, 0, 0, 1, 0]

        for lazy in (true, false)
            coho = CC.CohomologyData(1, CC._cycle_quotient(Z, B; lazy_reps=lazy))
            homo = CC.HomologyData(1, CC._cycle_quotient(Z, B; lazy_reps=lazy))
            for H in (coho, homo)
                @test H.field === field
                lazy && (@test H.quotient.choice.representatives === nothing)
                @test CC.basis(H) == expected
                @test H.Q == complement
                @test H.Bfull == basis_full
                @test CC.coordinates(H, cycles) == weights
                @test CC.coordinates(H, B) == zeros(K, 2, 2)
                @test CC.coordinates(H, expected) == Matrix{K}(I, 2, 2)
                @test size(CC.coordinates(H, zeros(K, 6, 0))) == (2, 0)
                @test_throws ErrorException CC.coordinates(H, noncycle)
                @test_throws ErrorException CC.coordinates(H, hcat(cycles, noncycle))
            end
            @test CC.induced_map_on_cohomology(coho, coho, F) == U
            @test CC.induced_map_on_homology(homo, homo, F) == U
            @test CC.induced_map_on_cohomology(coho, coho, F * F) == U * U
        end
        SQ = CC.subquotient_data(Z, hcat(B, B[:, 1]))
        @test CC.basis(SQ) == expected
        @test CC.coordinates(SQ, cycles) == weights
        @test CC.coordinates(SQ, B) == zeros(K, 2, 2)
        @test CC.coordinates(SQ, expected) == Matrix{K}(I, 2, 2)
        @test_throws ErrorException CC.coordinates(SQ, noncycle)
        @test_throws ErrorException CC.coordinates(SQ, hcat(cycles, noncycle))
        @test Z == Zcopy
        @test B == Bcopy

        for boundaries in (zeros(K, 6, 0), Z)
            for H in (CC.CohomologyData(0, CC._cycle_quotient(Z, boundaries)),
                      CC.HomologyData(0, CC._cycle_quotient(Z, boundaries)),
                      CC.subquotient_data(Z, boundaries))
                hdim = 4 - size(boundaries, 2)
                @test size(CC.basis(H)) == (6, hdim)
                @test size(CC.coordinates(H, Z)) == (hdim, 4)
                @test_throws ErrorException CC.coordinates(H, noncycle)
            end
        end
    end
end

@testset "QQ quotient coordinate projections preserve checked public coordinates" begin
    field = CM.QQField()
    # This rational graph basis is deliberately not orthonormal; coordinates
    # are known from its identity first block, independently of any solver.
    Z = QQ[1 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 1;
           1//2 -2//3 0 5//7; 0 7//11 -3//5 0]
    B = Z[:, [2, 4]]
    reps = Z[:, [1, 3]]
    weights = QQ[2//3 -7//13 0; -1//5 3//11 2//17]
    boundaries = QQ[1//7 0 -3//5; -2//3 1//13 0]
    z = reps * weights + B * boundaries
    fresh = CC.CohomologyData(1, CC._cycle_quotient(Z, B))
    @test fresh.quotient.choice.representatives === nothing
    @test fresh.quotient.choice.projection === nothing

    # Competing first readers must publish a consistent basis and projection.
    # The quotient projection is used only on independently known cocycles.
    jobs = [Threads.@spawn begin
        batch = CC._project_known(fresh.quotient, z)
        vector = CC._project_known(fresh.quotient, view(z, :, 2))
        (CC.basis(fresh), CC._quotient_projection(fresh.quotient), batch, vector)
    end for _ in 1:16]
    results = fetch.(jobs)
    plan = CC._quotient_projection(fresh.quotient)
    for (basis, cached, batch, vector) in results
        @test basis === CC.basis(fresh)
        @test basis == reps
        @test cached.rows === plan.rows
        @test cached.proj === plan.proj
        @test batch == weights
        @test vector == weights[:, 2]
    end

    # These equations uniquely specify the quotient map in the retained
    # representative basis, without asking for an unnecessary square inverse.
    @test plan.proj * reps[plan.rows, :] == Matrix{QQ}(I, 2, 2)
    @test plan.proj * B[plan.rows, :] == zeros(QQ, 2, 2)
    @test fresh.Bfull_factor[] === nothing
    for input in (z, sparse(z), view(hcat(z, z), :, 1:3))
        @test CC.coordinates(fresh, input) == weights
        @test CC._project_known(fresh.quotient, input) == weights
    end
    for input in (z[:, 2], sparse(z[:, 2]), view(z, :, 2))
        @test CC.coordinates(fresh, input) == weights[:, 2:2]
        @test CC._project_known(fresh.quotient, input) == weights[:, 2]
    end
    @test CC._project_known(fresh.quotient, B) == zeros(QQ, 2, 2)
    @test size(CC._project_known(fresh.quotient, zeros(QQ, 6, 0))) == (2, 0)
    @test_throws DimensionMismatch CC._project_known(fresh.quotient, zeros(QQ, 5, 2))
    @test_throws DimensionMismatch CC._project_known(fresh.quotient, zeros(QQ, 5))

    # Retaining a projection does not authorize the public API to discard the
    # part of an arbitrary vector outside Z, even when the quotient is zero.
    bad = QQ[0, 0, 0, 0, 1, 0]
    @test_throws ErrorException CC.coordinates(fresh, bad)
    @test_throws ErrorException CC.coordinates(fresh, hcat(z, bad))
    @test_throws ErrorException CC.coordinates(fresh, zeros(QQ, 5, 1))
    zeroquotient = CC.CohomologyData(1, CC._cycle_quotient(Z, Z))
    @test CC.coordinates(zeroquotient, z) == zeros(QQ, 0, 3)
    @test_throws ErrorException CC.coordinates(zeroquotient, bad)
    @test size(CC._project_known(zeroquotient.quotient, z)) == (0, 3)
    @test isempty(CC._project_known(zeroquotient.quotient, z[:, 1]))
    @test_throws DimensionMismatch CC._project_known(zeroquotient.quotient, zeros(QQ, 5, 1))
    @test_throws DimensionMismatch CC._project_known(zeroquotient.quotient, zeros(QQ, 5))
end


@testset "Checked quotient coordinates validate every ambient row" begin
    field = CM.QQField()
    # The graph is embedded with scattered independent rows. A dense rational
    # change of column basis prevents the selected square matrix from being
    # the identity. Quotienting columns 2 and 4 still leaves columns 1 and 3.
    graph = QQ[0 0 0 0; 1 0 0 0; 2//3 0 0 0;
               0 1 0 0; 0 0 1 0; -3//5 1//2 7//11 0;
               0 0 0 1; 1//3 2//5 -1//7 3//11]
    u = QQ[1, 2, -1, 3]
    v = QQ[1//2, -1//3, 2//5, 1//7]
    gauge = Matrix{QQ}(I, 4, 4) + u * transpose(v)
    @test 1 + dot(v, u) != 0 # exact Sherman-Morrison invertibility condition
    Z = graph * gauge
    B = Z[:, [2, 4]]
    reps = Z[:, [1, 3]]
    weights = QQ[2//3 -7//13 0; -1//5 3//11 2//17]
    boundary_weights = QQ[1//7 0 -3//5; -2//3 1//13 0]
    cycles = reps * weights + B * boundary_weights
    Zcopy, Bcopy, inputcopy = copy(Z), copy(B), copy(cycles)
    builders = (CC.CohomologyData, CC.HomologyData)

    for build in builders, lazy in (true, false)
        H = build(2, CC._cycle_quotient(Z, B; lazy_reps=lazy))
        @test H.quotient.choice.checked === nothing
        @test CC.coordinates(H, cycles) == weights
        plan = H.quotient.choice.checked
        @test plan.rows == [2, 4, 5, 7]
        @test plan.check_rows == [1, 3, 6, 8]
        @test plan.check == graph[plan.check_rows, :]
        @test CC.basis(H) == reps
        @test CC.coordinates(H, B) == zeros(QQ, 2, 2)
        @test CC.coordinates(H, reps) == Matrix{QQ}(I, 2, 2)
        for input in (cycles, sparse(cycles), view(hcat(cycles, cycles), :, 1:3))
            @test CC.coordinates(H, input) == weights
            @test H.quotient.choice.checked === plan
        end
        for input in (cycles[:, 2], sparse(cycles[:, 2]), view(cycles, :, 2),
                      transpose(cycles[:, 2]), reshape(cycles[:, 2], 1, :))
            @test CC.coordinates(H, input) == weights[:, 2:2]
        end
        for input in (zeros(QQ, 8, 0), spzeros(QQ, 8, 0), view(cycles, :, 1:0))
            @test size(CC.coordinates(H, input)) == (2, 0)
        end
        @test_throws ErrorException CC.coordinates(H, zeros(QQ, 7))
        @test_throws ErrorException CC.coordinates(H, zeros(QQ, 7, 2))

        # Every invalid input agrees with a valid cycle on all selected rows.
        # A projection alone would return the same plausible coordinates.
        for row in plan.check_rows
            invalid = copy(cycles[:, 2])
            invalid[row] += QQ(1, 101)
            @test invalid[plan.rows] == cycles[plan.rows, 2]
            for input in (invalid, sparse(invalid), view(reshape(invalid, :, 1), :, 1),
                          transpose(invalid), hcat(cycles, invalid))
                @test_throws ErrorException CC.coordinates(H, input)
            end
        end

        # Mutation of a returned coordinate matrix never changes its cache.
        returned = CC.coordinates(H, cycles)
        returned[1, 1] += 1
        @test CC.coordinates(H, cycles) == weights
        if H isa CC.CohomologyData
            @test plan.proj === CC._quotient_projection(H.quotient).proj
        end
    end
    @test Z == Zcopy
    @test B == Bcopy
    @test cycles == inputcopy

    # Mixed concurrent first callers include invalid inputs as well as scalar,
    # batched and sparse inputs. All successful calls use one published plan.
    for build in builders
        H = build(2, CC._cycle_quotient(Z, B))
        bad = copy(cycles[:, 1])
        bad[8] += 1
        tasks = [Threads.@spawn begin
            if j % 4 == 0
                rejected = try
                    CC.coordinates(H, bad)
                    false
                catch err
                    err isa ErrorException
                end
                (rejected, H.quotient.choice.checked)
            elseif j % 4 == 1
                (CC.coordinates(H, sparse(cycles)) == weights,
                 H.quotient.choice.checked)
            elseif j % 4 == 2
                (CC.coordinates(H, view(cycles, :, 2)) == weights[:, 2:2],
                 H.quotient.choice.checked)
            else
                (CC.coordinates(H, cycles) == weights,
                 H.quotient.choice.checked)
            end
        end for j in 1:24]
        for (j, (correct, cached)) in enumerate(fetch.(tasks))
            @test correct
            if j % 4 == 0
                @test cached === nothing || cached === H.quotient.choice.checked
            else
                @test cached === H.quotient.choice.checked
                @test cached !== nothing
            end
        end
    end

    # Rejected first queries retain the old lazy behavior: they may factor
    # the cycle basis but do not construct any quotient representatives.
    for build in builders
        H = build(2, CC._cycle_quotient(Z, B))
        bad = copy(cycles[:, 1])
        bad[3] += 1
        @test_throws ErrorException CC.coordinates(H, bad)
        @test H.quotient.choice.representatives === nothing
        @test H.quotient.choice.completion === nothing
        @test H.quotient.choice.checked === nothing
        @test H.Bfull_factor[] === nothing
        @test CC.coordinates(H, cycles) == weights
    end

    # A zero quotient must validate membership, while a zero cycle space
    # accepts only zero inputs. A full cycle space accepts every ambient vector.
    for build in builders
        Hzero = build(0, CC._cycle_quotient(Z, Z))
        reps_before = Hzero.quotient.choice.representatives
        @test CC.coordinates(Hzero, cycles) == zeros(QQ, 0, 3)
        @test Hzero.quotient.choice.representatives === reps_before
        @test Hzero.Bfull_factor[] === nothing
        bad = copy(cycles[:, 1])
        bad[6] += 1
        @test_throws ErrorException CC.coordinates(Hzero, bad)

        Hempty = build(0, CC._cycle_quotient(zeros(QQ, 8, 0), zeros(QQ, 8, 0)))
        @test size(CC.coordinates(Hempty, zeros(QQ, 8))) == (0, 1)
        @test size(CC.coordinates(Hempty, spzeros(QQ, 8, 3))) == (0, 3)
        @test size(CC.coordinates(Hempty, zeros(QQ, 8, 0))) == (0, 0)
        for row in 1:8
            bad = zeros(QQ, 8)
            bad[row] = 1
            @test_throws ErrorException CC.coordinates(Hempty, bad)
        end

        Hfull = build(0, CC._cycle_quotient(gauge, gauge[:, [2, 4]]))
        @test isempty(CC.coordinates(Hfull, zeros(QQ, 4, 0)))
        @test isempty(Hfull.quotient.choice.checked.check_rows)
        @test CC.coordinates(Hfull, gauge * QQ[1 2; 3 4; 5 6; 7 8]) == QQ[1 2; 5 6]

        Hambient0 = build(0, CC._cycle_quotient(zeros(QQ, 0, 0), zeros(QQ, 0, 0)))
        @test size(CC.coordinates(Hambient0, QQ[])) == (0, 1)
        @test size(CC.coordinates(Hambient0, zeros(QQ, 0, 3))) == (0, 3)
        @test size(CC.coordinates(Hambient0, zeros(QQ, 1, 0))) == (0, 1)
    end
end


@testset "QQ quotient projections reuse cycle factors and preserve lazy bases" begin
    field = CM.QQField()
    # Embed six cycle coordinates in nine ambient coordinates. Earlier
    # dependent rows use only preceding independent rows, prescribing the
    # earliest independent row indices without calling an elimination routine.
    ambient_rows = [1, 2, 4, 5, 7, 8]
    omitted_rows = [3, 6, 9]
    graph = zeros(QQ, 9, 6)
    graph[ambient_rows, :] = Matrix{QQ}(I, 6, 6)
    graph[3, 1:2] = QQ[1//3, -2//5]
    graph[6, 1:4] = QQ[3//7, 1//2, -4//9, 2//11]
    graph[9, :] = QQ[1//2, -2//3, 3//5, -4//7, 5//11, -6//13]
    u, v = QQ[1, 2, 3, 4, 5, 6], QQ[1//3, 1//4, 1//5, 1//6, 1//7, 1//8]
    gauge = Matrix{QQ}(I, 6, 6) + u * transpose(v)
    inverse_gauge = Matrix{QQ}(I, 6, 6) - u * transpose(v) / (1 + dot(v, u))
    @test gauge * inverse_gauge == Matrix{QQ}(I, 6, 6)
    Z = graph * gauge

    # Dense mixing of two boundary generators gives a nonidentity minor in
    # rows 2 and 4. Its ordered complement is 1,3,5,6. In cycle coordinates,
    # subtracting the boundary determined by entries 2 and 4 gives the
    # explicitly written quotient map below.
    boundary_graph = QQ[0 0; 1 0; 2//3 0; 0 1; -3//5 7//11; 5//13 -2//7]
    boundary_gauge = QQ[2 3//5; -1//7 4//3]
    @test 2 * QQ(4, 3) - QQ(3, 5) * QQ(-1, 7) != 0
    Cx = boundary_graph * boundary_gauge
    B = Z * Cx
    complement_rows = [1, 3, 5, 6]
    complement = Matrix{QQ}(I, 6, 6)[:, complement_rows]
    expected_reps = Z[:, complement_rows]
    quotient = QQ[1 0 0 0 0 0;
                  0 -2//3 1 0 0 0;
                  0 3//5 0 -7//11 1 0;
                  0 -5//13 0 2//7 0 1]
    @test quotient * Cx == zeros(QQ, 4, 2)
    @test quotient * complement == Matrix{QQ}(I, 4, 4)
    weights = QQ[1//2 -2//3 3//5; -3//7 4//9 1//3; 2//11 0 -5//13; 0 7//17 3//2]
    boundary_weights = QQ[2//3 -1//5 4//7; -3//11 2//13 1//2]
    cycles = expected_reps * weights + B * boundary_weights
    alpha = QQ[(i - 2j) // (i + j + 1) for i in 1:6, j in 1:3]
    arbitrary_cycles = Z * alpha
    invalid = copy(cycles[:, 1])
    invalid[6] += QQ(1, 101)
    @test invalid[ambient_rows] == cycles[ambient_rows, 1]
    savedZ, savedB, saved_cycles = deepcopy(Z), deepcopy(B), deepcopy(cycles)

    for build in (CC.CohomologyData, CC.HomologyData)
        H = build(1, CC._cycle_quotient(copy(Z), copy(B)))
        factor_ref = H isa CC.CohomologyData ? H.Kfactor : H.Zfactor
        factor = factor_ref[]
        # Construction already checked the boundary solve. Its actual factor
        # must remain available, rather than being recomputed by coordinates.
        @test factor !== nothing
        @test factor.rows == ambient_rows
        @test factor.invB == inverse_gauge
        # Keep H alive while constructing another result on equal but distinct
        # matrices. Cross-result reuse and result-local reuse should alias one
        # inverse, rather than trade one form of reuse for the other.
        repeated = build(1, CC._cycle_quotient(copy(Z), copy(B)))
        repeated_ref = repeated isa CC.CohomologyData ? repeated.Kfactor : repeated.Zfactor
        cycle_basis = H isa CC.CohomologyData ? H.K : H.Z
        repeated_basis = repeated isa CC.CohomologyData ? repeated.K : repeated.Z
        @test repeated_basis !== cycle_basis
        @test repeated_basis == cycle_basis
        @test repeated_ref[] === factor
        @test H.Cx == Cx
        @test_throws ErrorException CC.coordinates(H, invalid)
        @test H.quotient.choice.checked === nothing
        @test H.quotient.choice.completion === nothing
        @test H.quotient.choice.representatives === nothing
        @test CC.coordinates(H, cycles) == weights
        @test CC.coordinates(repeated, cycles) == weights
        @test repeated_ref[] === factor_ref[] === factor
        @test CC.coordinates(H, arbitrary_cycles) == quotient * alpha
        @test CC.coordinates(H, B) == zeros(QQ, 4, 2)
        @test size(CC.coordinates(H, zeros(QQ, 9, 0))) == (4, 0)
        plan = H.quotient.choice.checked
        @test plan.rows == ambient_rows
        @test plan.check == graph[omitted_rows, :]
        @test plan.proj == quotient * inverse_gauge
        if H isa CC.CohomologyData
            @test CC._project_known(H.quotient, cycles) == weights
            @test CC._project_known(H.quotient, cycles[:, 2]) == weights[:, 2]
            @test CC._quotient_projection(H.quotient).proj === plan.proj
        end
        @test factor_ref[] === factor
        @test H.Bfull_factor[] === nothing
        @test H.quotient.choice.completion === nothing
        @test H.quotient.choice.representatives === nothing
        # Later basis materialization keeps exactly the old ordered columns
        # and does not replace the already published coordinate calculation.
        @test CC.basis(H) == expected_reps
        @test H.Q == complement
        @test H.Bfull == hcat(Cx, complement)
        @test CC.coordinates(H, expected_reps) == Matrix{QQ}(I, 4, 4)
        @test H.quotient.choice.checked === plan
        @test factor_ref[] === factor
        @test H.Bfull_factor[] === nothing

        # With no boundaries, cycle coefficients are already quotient
        # coordinates; no completed basis or inverse is needed.
        free = build(1, CC._cycle_quotient(copy(Z), zeros(QQ, 9, 0)))
        @test CC.coordinates(free, arbitrary_cycles) == alpha
        @test free.quotient.choice.completion === nothing
        @test free.quotient.choice.representatives === nothing
        @test free.Bfull_factor[] === nothing
    end

    # A trusted coordinate query may be the first query too. It must not
    # materialize representatives, nor weaken a later public membership check.
    trusted = CC.CohomologyData(1, CC._cycle_quotient(copy(Z), copy(B)))
    @test CC._project_known(trusted.quotient, cycles) == weights
    projection = CC._quotient_projection(trusted.quotient).proj
    @test_throws ErrorException CC.coordinates(trusted, invalid)
    @test trusted.quotient.choice.checked === nothing
    @test CC.coordinates(trusted, cycles) == weights
    @test trusted.quotient.choice.checked.proj === projection
    @test trusted.Bfull_factor[] === nothing
    @test trusted.quotient.choice.completion === nothing
    @test trusted.quotient.choice.representatives === nothing

    # A differential certificate defers the boundary solve itself. Invalid
    # first input must still fail before that solve or any quotient work.
    differential = zeros(QQ, 3, 9)
    differential[:, omitted_rows] = Matrix{QQ}(I, 3, 3)
    differential[:, ambient_rows] = -graph[omitted_rows, :]
    @test differential * Z == zeros(QQ, 3, 6)
    # The reuse also matters on the public homology surface: repeated equal
    # differentials produce equal fresh cycle bases, while the first result
    # keeps the existing factor alive.
    public_first = CC.homology_data(copy(B), copy(differential), 1)
    public_second = CC.homology_data(copy(B), copy(differential), 1)
    @test public_first.Z !== public_second.Z
    @test public_first.Z == public_second.Z
    @test public_first.Zfactor[] === public_second.Zfactor[] === nothing
    @test public_first.quotient.choice.boundary === nothing
    @test CC.dimensions(public_first) == CC.dimensions(public_second)
    @test public_first.dimH == 4
    @test CC.coordinates(public_first, cycles) == CC.coordinates(public_second, cycles)
    @test public_first.Zfactor[] !== nothing
    @test public_second.Zfactor[] === public_first.Zfactor[]
    @test CC.coordinates(public_first, CC.basis(public_second)) == Matrix{QQ}(I, 4, 4)
    @test CC.coordinates(public_first, B) == zeros(QQ, 4, 2)

    deferred = CC.CohomologyData(1, CC._cycle_quotient(copy(Z), copy(B);
         cycle_differential=differential))
    @test deferred.quotient.choice.boundary === nothing
    @test deferred.Kfactor[] === nothing
    @test_throws ErrorException CC.coordinates(deferred, invalid)
    @test deferred.quotient.choice.boundary === nothing
    factor = deferred.Kfactor[]
    @test factor !== nothing
    @test CC.coordinates(deferred, cycles) == weights
    @test deferred.Kfactor[] === factor
    @test deferred.Cx == Cx
    @test deferred.Bfull_factor[] === nothing
    @test deferred.quotient.choice.completion === nothing
    @test deferred.quotient.choice.representatives === nothing
    @test Z == savedZ
    @test B == savedB
    @test cycles == saved_cycles
end
@testset "Prime quotient factors are local checked and reusable" begin
    for p in (2,3,5,101)
        field = CM.PrimeField(p); K = CM.coeff_type(field)
        # Integral unimodular changes of basis remain invertible in every field.
        G = K[1 1 0 0; 0 1 2 0; 0 0 1 1; 0 0 0 1]
        graph = vcat(Matrix{K}(I,4,4),K[1 2 3 4; 2 1 0 1])
        Z = graph*G
        C = K[1 0; 2 0; 0 1; 1 3]
        B = Z*C
        reps = Z[:,[2,4]]
        weights = K[1 2 0; 3 1 2]
        cycles = reps*weights+B*K[2 0 1; 1 2 3]
        invalid = copy(cycles);invalid[6,2] += one(K)
        for build in (CC.CohomologyData,CC.HomologyData)
            H = build(1, CC._cycle_quotient(copy(Z),copy(B);lazy_reps=true))
            ref = H isa CC.CohomologyData ? H.Kfactor : H.Zfactor
            @test (ref[] !== nothing) == (p > 3)
            @test CC.coordinates(H,cycles) == weights
            fac = ref[]
            @test (fac !== nothing) == (p > 3)
            @test CC.coordinates(H,cycles[:,2]) == weights[:,2:2]
            @test CC.coordinates(H,sparse(cycles)) == weights
            @test CC.coordinates(H,B) == zeros(K,2,2)
            @test CC.basis(H) == reps
            @test H.quotient.choice.completion === nothing
            @test H.Bfull_factor[] === nothing
            @test ref[] === fac
            @test_throws ErrorException CC.coordinates(H,invalid)
            @test CC.coordinates(H,zeros(K,6,0)) == zeros(K,2,0)
            fresh = build(1, CC._cycle_quotient(copy(Z),copy(B);lazy_reps=true))
            freshref = fresh isa CC.CohomologyData ? fresh.Kfactor : fresh.Zfactor
            @test (freshref[] !== nothing) == (p > 3)
            freshref[] = nothing
            if p > 3 && Threads.nthreads() > 1
                tasks = [Threads.@spawn CC.coordinates(fresh,cycles) for _ in 1:8]
                @test all(x->x==weights,fetch.(tasks))
                freshref = fresh isa CC.CohomologyData ? fresh.Kfactor : fresh.Zfactor
                @test freshref[] !== fac
                @test freshref[].invB == fac.invB
            end
            allboundaries = build(1, CC._cycle_quotient(copy(Z),copy(Z)))
            @test isempty(CC.coordinates(allboundaries,cycles))
            @test_throws ErrorException CC.coordinates(allboundaries,invalid)
            emptycycles = build(1, CC._cycle_quotient(zeros(K,6,0),zeros(K,6,0)))
            @test isempty(CC.coordinates(emptycycles,zeros(K,6,2)))
            @test_throws ErrorException CC.coordinates(emptycycles,ones(K,6))
        end
        SQ = CC.subquotient_data(Z,B)
        @test CC.subquotient_coordinates(SQ,cycles) == weights
        @test_throws ErrorException CC.subquotient_coordinates(SQ,invalid)
    end
    # Existing operation-specific Nemo routing still owns large prime solves.
    saved = FL.FP_NEMO_SOLVE_THRESHOLD[]
    try
        FL.FP_NEMO_SOLVE_THRESHOLD[] = 0
        field = CM.PrimeField(101); K = CM.coeff_type(field)
        Z = K[1 0; 0 1; 1 2; 2 1; 1 1];B=Z[:,1:1]
        H = CC.CohomologyData(1, CC._cycle_quotient(Z,B))
        @test CC.coordinates(H,Z[:,2]) == ones(K,1,1)
        @test H.Kfactor[] === nothing
        @test haskey(FL._NEMO_FULLCOLUMN_FACTOR_CACHE_FP, Z)
    finally
        FL.FP_NEMO_SOLVE_THRESHOLD[] = saved
    end
end

@testset "Dense Nemo coordinate routing preserves factors maps and membership" begin
    field=CM.QQField();saved=FL._current_linalg_thresholds();enabled=FL._NEMO_ENABLED[]
    try
        FL._QQ_NEMO_FACTOR_MIN_COLS[]=16
        FL._QQ_NEMO_PRODUCT_MIN_INNER[]=16
        FL._QQ_NEMO_PRODUCT_MIN_WORK[]=1024
        for n in (4,16)
            I_n=Matrix{QQ}(I,n,n)
            u=QQ[i for i in 1:n];v=QQ[1//(i+1) for i in 1:n]
            U=I_n+u*transpose(v)
            invU=I_n-u*transpose(v)/(1+dot(v,u))
            graph=QQ[(i+2j)//(i+j+2) for i in 1:n,j in 1:n]
            Z=vcat(I_n,graph)*U
            bc=collect(2:2:n);hc=collect(1:2:n);k=length(hc)
            B=Z[:,bc];R=Z[:,hc]
            weights=QQ[(i-2j)//(i+j+1) for i in 1:k,j in 1:8]
            boundary_weights=QQ[(i+j)//(i+2j+1) for i in 1:k,j in 1:8]
            cycles=R*weights+B*boundary_weights
            action=Matrix{QQ}(I,k,k);action[1,end]+=2
            block=copy(I_n);block[hc,hc]=action
            # This map has the prescribed action in the cycle basis and fixes B.
            ambient=zeros(QQ,2n,2n);ambient[:,1:n]=Z*block*invU
            @test ambient*B==B
            @test ambient*R==R*action
            invalid=copy(cycles);invalid[end,1]+=1
            beforeZ,beforeB,beforeCycles=deepcopy(Z),deepcopy(B),deepcopy(cycles)
            for build in (CC.CohomologyData,CC.HomologyData), use_nemo in (false,true)
                FL._clear_fullcolumn_cache!();FL._NEMO_ENABLED[]=use_nemo
                FL._reset_conversion_counters!()
                H=build(1, CC._cycle_quotient(copy(Z),copy(B)))
                fac=(H isa CC.CohomologyData ? H.Kfactor : H.Zfactor)[]
                @test fac.rows==collect(1:n)
                @test fac.invB==invU
                @test fac.invB isa Matrix{QQ}
                @test (FL._conversion_counters().qq_to_nemo>0)==(use_nemo && n==16)
                @test_throws ErrorException CC.coordinates(H,invalid)
                @test H.quotient.choice.checked===nothing
                @test CC.coordinates(H,cycles)==weights
                @test CC.coordinates(H,cycles[:,2])==weights[:,2:2]
                @test CC.coordinates(H,B)==zeros(QQ,k,k)
                @test CC.coordinates(H,zeros(QQ,2n,0))==zeros(QQ,k,0)
                plan=H.quotient.choice.checked
                @test plan.check==graph
                @test plan.proj==invU[hc,:]
                @test H.Bfull_factor[]===nothing
                @test H.quotient.choice.representatives===nothing
                again=build(1, CC._cycle_quotient(copy(Z),copy(B)))
                @test (again isa CC.CohomologyData ? again.Kfactor : again.Zfactor)[]===fac
                @test CC.basis(H)==R
                mapped=H isa CC.CohomologyData ?
                    CC.induced_map_on_cohomology(H,H,ambient) : CC.induced_map_on_homology(H,H,ambient)
                @test mapped==action
                @test CC.coordinates(H,ambient*cycles)==action*weights
                @test H.quotient.choice.checked===plan
                @test all(==(weights),fetch.([Threads.@spawn CC.coordinates(H,cycles) for _ in 1:8]))
                @test fac.invB==invU
                @test_throws ErrorException CC.coordinates(H,invalid)
                # A deferred factor exercises concurrent first coordinate queries.
                free=build(1, CC._cycle_quotient(copy(Z),zeros(QQ,2n,0)))
                alpha=QQ[(i+j)//(i+2j+3) for i in 1:n,j in 1:8];z=Z*alpha
                @test all(==(alpha),fetch.([Threads.@spawn CC.coordinates(free,z) for _ in 1:8]))
                @test free.quotient.choice.representatives===nothing
                # Homology zero still requires membership checking.
                zeroH=build(1, CC._cycle_quotient(copy(Z),copy(Z)))
                @test CC.coordinates(zeroH,cycles)==zeros(QQ,0,8)
                @test_throws ErrorException CC.coordinates(zeroH,invalid)
            end
            @test Z==beforeZ && B==beforeB && cycles==beforeCycles
        end
    finally
        FL._NEMO_ENABLED[]=enabled;FL._apply_linalg_thresholds!(saved)
        FL._clear_fullcolumn_cache!()
    end
end

# Finite-poset duality tests use an independent interval plus two contractible
# summands, written in stalk-dependent bases. Neither the module object nor its
# arrows are inferred from a rank-only comparison.
function _a49_test_complex(field, P; tmin=3, seed=49)
    K=CM.coeff_type(field); n=FF.nvertices(P); rng=MersenneTwister(seed)
    active=[v!=n for v=1:n]
    # n is maximal in these test posets, so its complement is a downset.
    S=Matrix{K}[]; Si=Matrix{K}[]
    for v=1:n
        d=2+active[v]; T=CM.eye(field,d); U=copy(T)
        for k=1:2d
            i=rand(rng,1:d); j=rand(rng,1:d-1); j>=i && (j+=1)
            a=CM.coerce(field,rand(rng,(-1,1)))
            T[i,:] .+= a .* T[j,:]; U[:,j] .-= a .* U[:,i]
        end
        push!(S,T); push!(Si,U)
    end
    E=FF.cover_edges(P)
    oneM=MD.PModule{K}(P,ones(Int,n),Dict(e=>CM.eye(field,1) for e in E))
    maps=Dict{Tuple{Int,Int},Matrix{K}}()
    for (u,v) in E
        B=zeros(K,2+active[v],2+active[u]); B[1,1]=one(K); B[end,end]=one(K)
        active[u] && active[v] && (B[2,2]=one(K))
        maps[u,v]=S[v]*B*Si[u]
    end
    M=MD.PModule{K}(P,2 .+ Int.(active),maps)
    a=MD.PMorphism(oneM,M,[T[:,1:1] for T in S])
    b=MD.PMorphism(M,oneM,[U[end:end,:] for U in Si])
    C=MCM.ModuleCochainComplex([oneM,M,oneM],[a,b];tmin=tmin)
    H=MD.PModule{K}(P,Int.(active),Dict((u,v)=>ones(K,Int(active[v]),Int(active[u])) for (u,v) in E))
    reps=[active[v] ? S[v][:,2:2] : zeros(K,2,0) for v=1:n]
    return C,H,reps,S,Si
end

@testset "A49 finite-poset duality and cohomology routes" begin
    @test TOA.pointwise_dual === MD.pointwise_dual
    @test TOA.opposite_poset === FF.opposite_poset
    with_fields(FIELDS_FULL) do field
        K=CM.coeff_type(field)
        for P in (chain_poset(4), FF.ProductOfChainsPoset((2,2))), seed=49:51
            n=FF.nvertices(P); Q=FF.opposite_poset(P)
            @test FF.opposite_poset(Q) === P
            @test FF.fringe_summary(Q).nvertices==n
            @test occursin("OppositePoset",sprint(show,Q))
            @test Set(FF.cover_edges(Q))==Set((v,u) for (u,v) in FF.cover_edges(P))
            for u=1:n,v=1:n
                @test FF.leq(Q,u,v)==FF.leq(P,v,u)
            end
            @test collect(FF.upset_indices(Q,1))==collect(FF.downset_indices(P,1))
            C,H,oracle_reps=_a49_test_complex(field,P;seed=seed)
            M=C.terms[2]; DM=MD.pointwise_dual(M;opposite=Q); DDM=MD.pointwise_dual(DM)
            @test DDM.Q===P && DDM.dims==M.dims
            @test MD.check_module(DM).valid
            @test MD.check_module_functoriality(DM).valid
            for (u,v) in FF.cover_edges(P)
                @test DDM.edge_maps[u,v]==M.edge_maps[u,v]
                @test DM.edge_maps[v,u]==transpose(M.edge_maps[u,v])
            end
            for u=1:n,v=1:n
                FF.leq(P,u,v) || continue
                @test MD.map_leq(DM,v,u) == transpose(MD.map_leq(M,u,v))
            end
            @test_throws ArgumentError MD.pointwise_dual(M;opposite=P)
            D=MD.pointwise_dual(C;opposite=Q)
            DD=MD.pointwise_dual(D)
            @test (D.tmin,D.tmax)==(-5,-3)
            @test (DD.tmin,DD.tmax)==(3,5)
            @test MCM.check_module_complex(D).valid
            @test all(i->DD.diffs[i].comps==C.diffs[i].comps,eachindex(C.diffs))
            # Canonical stalk computation, heavy witness computation and a known
            # interval model are compared by actual change-of-coordinate maps.
            got,frames=MCM._cohomology_module_frames(C,4)
            data=MCM.cohomology_module_data(C,4)
            @test got.dims==H.dims==data.H.dims
            iso=MD.PMorphism(H,got,[frames[v].q * FL.solve_fullcolumn(frames[v].Z,oracle_reps[v]) for v=1:n])
            @test MD.check_morphism(iso).valid
            @test MCM.is_isomorphism(iso)
            heavy=MD.PMorphism(got,data.H,[data.q.comps[v]*FL.solve_fullcolumn(data.iZ.comps[v],frames[v].lift) for v=1:n])
            @test MD.check_morphism(heavy).valid
            @test MCM.is_isomorphism(heavy)
            for t in (2,3,5,6)
                @test all(iszero,MCM.cohomology_module(C,t).dims)
            end
            # The evaluation pairing gives H^(-4)(DC) -> D H^4(C).
            dualH,dualframes=MCM._cohomology_module_frames(D,-4)
            targetH=MD.pointwise_dual(got;opposite=Q)
            pairing=MD.PMorphism(dualH,targetH,[transpose(frames[v].lift)*dualframes[v].lift for v=1:n])
            @test MD.check_morphism(pairing).valid
            @test MCM.is_isomorphism(pairing)
            scale=CM.coerce(field,2)
            f=MD.PMorphism(M,M,[scale*CM.eye(field,d) for d in M.dims])
            df=MD.pointwise_dual(f;opposite=Q)
            @test MD.check_morphism(df).valid
            @test all(v->df.comps[v] == transpose(f.comps[v]),1:n)
            maps=MD.PMorphism{K}[MD.PMorphism(T,T,[scale*CM.eye(field,d) for d in T.dims]) for T in C.terms]
            cf=MCM.ModuleCochainMap(C,C,maps)
            dcf=MD.pointwise_dual(cf;opposite=Q)
            @test MCM.check_module_complex_map(dcf).valid
            hf=MCM.induced_map_on_cohomology_modules(cf,4)
            dhf=MCM.induced_map_on_cohomology_modules(dcf,-4)
            @test MD.check_morphism(hf).valid
            for v=1:n
                @test hf.comps[v] == scale*CM.eye(field,got.dims[v])
                @test transpose(hf.comps[v])*pairing.comps[v] == pairing.comps[v]*dhf.comps[v]
            end
            # A two-step resolution is nontrivial for the downset interval.
            R=DF.projective_resolution(H,TO.ResolutionOptions(maxlen=3);threads=false)
            DR=MD.pointwise_dual(R;opposite=Q)
            RR=MD.pointwise_dual(DR)
            @test DF.check_projective_resolution(R;check_cover=true).valid
            @test DF.check_injective_resolution(DR;check_hull=true).valid
            @test DF.check_projective_resolution(RR;check_cover=true).valid
            @test R.gens==RR.gens==DR.gens
            @test all(i->R.d_mat[i] == RR.d_mat[i],eachindex(R.d_mat))
            @test DF.Resolutions._resolution_is_complete(DR)
            @test all(i->R.d_mor[i].comps==RR.d_mor[i].comps,eachindex(R.d_mor))
            F=IR.fringe_presentation(H)
            DFri=MD.pointwise_dual(F;opposite=Q)
            @test FF.check_fringe_module(DFri).valid
            @test [FF.fiber_dimension(DFri,v) for v=1:n]==H.dims
            @test MD.pointwise_dual(DFri).phi==F.phi
            U=IR.upset_presentation_one_step(F)
            DU=MD.pointwise_dual(U;opposite=Q)
            @test DU.rho==U.delta
            @test MD.pointwise_dual(DU).delta==U.delta
            @test all(i->DU.D0[i].mask==U.U0[i].mask,eachindex(U.U0))
        end
    end
end

@testset "A49 duality storage and public contracts" begin
    @test TOA.cohomology_module === MCM.cohomology_module
    @test TOA.cohomology_duality === MCM.cohomology_duality
    field=CM.QQField(); K=CM.coeff_type(field); P=chain_poset(2)
    for d in (0,4,256)
        A=CM.eye(field,d); d>0 && (A[1,end]=CM.coerce(field,2))
        for B in (A,sparse(A))
            M=MD.PModule{K}(P,[d,d],Dict((1,2)=>B))
            D=MD.pointwise_dual(M)
            @test Matrix(D.edge_maps[2,1])==transpose(A)
            @test Matrix(MD.map_leq(D,2,1;opts=TO.ModuleOptions()))==transpose(A)
            @test FF.check_poset(D.Q).valid
            @test TO.describe(D.Q)==FF.fringe_summary(D.Q)
            @test_throws ArgumentError MD.pointwise_dual(M;opposite=chain_poset(3))
            @test_throws Exception MD.map_leq(D,1,2)
            @test_throws Exception MD.map_leq(D,0,2)
            if d==256 && B isa Matrix && FL._have_nemo()
                @test M.edge_maps[1,2] isa CM.BackendMatrix{K}
            end
            if Threads.nthreads()>1
                ds=fetch.([Threads.@spawn MD.pointwise_dual(M) for _=1:8])
                @test all(X->Matrix(X.edge_maps[2,1])==transpose(A),ds)
            end
        end
    end
    P0=FF.FinitePoset(falses(0,0)); M0=MD.zero_pmodule(P0;field=field)
    @test isempty(MD.pointwise_dual(M0).dims)
    C,H,_=_a49_test_complex(field,FF.ProductOfChainsPoset((2,2)))
    iso=MCM.cohomology_duality(C,4)
    @test MD.check_morphism(iso).valid
    @test MCM.is_isomorphism(iso)
    @test TOA.cohomology_module(C,4).dims==H.dims
    # A supplied structurally opposite poset is permitted; unrelated labels/order are not.
    Q=FF.FinitePoset(permutedims(FF.leq_matrix(C.terms[1].Q)))
    @test MD.pointwise_dual(H;opposite=Q).Q===Q
    C0=MCM.ModuleCochainComplex([H],MD.PMorphism{K}[];tmin=7)
    D0=MD.pointwise_dual(C0)
    @test D0.tmin==D0.tmax==-7
    @test isempty(D0.diffs)
end

@testset "A49 naturality under changes of stalk bases" begin
    with_fields(FIELDS_FULL) do field
        K=CM.coeff_type(field); P=FF.ProductOfChainsPoset((2,2)); Q=FF.opposite_poset(P)
        C,_,_,S,Si=_a49_test_complex(field,P;seed=81)
        D,_,_,T,Ti=_a49_test_complex(field,P;seed=82)
        E,_,_,U,Ui=_a49_test_complex(field,P;seed=83)
        function change(C,D,S,Ti)
            comps=MD.PMorphism{K}[
                MD.PMorphism(C.terms[1],D.terms[1],[CM.eye(field,1) for _=1:4]),
                MD.PMorphism(C.terms[2],D.terms[2],[S[v]*Ti[v] for v=1:4]),
                MD.PMorphism(C.terms[3],D.terms[3],[CM.eye(field,1) for _=1:4])]
            MCM.ModuleCochainMap(C,D,comps)
        end
        f=change(C,D,T,Si);g=change(D,E,U,Ti);gf=change(C,E,U,Si)
        hf=MCM.induced_map_on_cohomology_modules(f,4)
        hg=MCM.induced_map_on_cohomology_modules(g,4)
        hgf=MCM.induced_map_on_cohomology_modules(gf,4)
        @test MD.check_morphism(hf).valid
        @test MCM.is_isomorphism(hf)
        df=MD.pointwise_dual(f;opposite=Q); dg=MD.pointwise_dual(g;opposite=Q)
        dgf=MD.pointwise_dual(gf;opposite=Q)
        for i=1:3,v=1:4
            @test dgf.comps[i].comps[v] == df.comps[i].comps[v]*dg.comps[i].comps[v]
        end
        dhf=MCM.induced_map_on_cohomology_modules(df,-4)
        pC=MCM.cohomology_duality(C,4;opposite=Q)
        pD=MCM.cohomology_duality(D,4;opposite=Q)
        for v=1:4
            @test hgf.comps[v] == hg.comps[v]*hf.comps[v]
            @test pC.comps[v]*dhf.comps[v] == transpose(hf.comps[v])*pD.comps[v]
        end
        # Kernel inclusion dualizes to a cokernel projection, including maps.
        b=C.diffs[2]; Z,iZ=TO.kernel_with_inclusion(b)
        db=MD.pointwise_dual(b;opposite=Q)
        cok,q=TO.cokernel_with_projection(db)
        diZ=MD.pointwise_dual(iZ;opposite=Q)
        @test diZ.cod.dims==cok.dims
        @test MD.check_morphism(diZ).valid
        for v=1:4
            @test diZ.comps[v]*db.comps[v] == zeros(K,Z.dims[v],b.cod.dims[v])
            @test FL.rank(diZ.comps[v])==cok.dims[v]
        end
    end
end

@testset "A49 truncated and empty dual resolutions" begin
    field=CM.QQField();P=chain_poset(2)
    H=IR.pmodule_from_fringe(one_by_one_fringe(P,FF.principal_upset(P,1),FF.principal_downset(P,1);field=field))
    for M in (H,MD.zero_pmodule(P;field=field)), maxlen=0:1
        R=DF.projective_resolution(M,TO.ResolutionOptions(maxlen=maxlen);threads=false)
        D=MD.pointwise_dual(R);RR=MD.pointwise_dual(D)
        @test length(RR.Pmods)==length(R.Pmods)==maxlen+1
        @test DF.check_injective_resolution(D).valid
        @test DF.check_projective_resolution(RR).valid
        @test DF.Resolutions._resolution_is_complete(D)==DF.Resolutions._resolution_is_complete(R)
        @test RR.d_mat==R.d_mat
    end
end

@testset "A49 derived pushforward cohomology coordinates" begin
    with_fields(FIELDS_FULL) do field
        K=CM.coeff_type(field); P=FF.ProductOfChainsPoset((2,2))
        C,_,repsC,S,Si=_a49_test_complex(field,P;tmin=-1,seed=81)
        D,_,repsD,T,Ti=_a49_test_complex(field,P;tmin=-1,seed=82)
        dual_id=MD.pointwise_dual(MD.id_morphism(C.terms[2]))
        @test dual_id.dom === dual_id.cod
        @test MD.check_morphism(dual_id).valid
        idC=MCM.ModuleCochainMap(C,C,MD.PMorphism{K}[MD.id_morphism(M) for M in C.terms])
        dual_idC=MD.pointwise_dual(idC)
        @test dual_idC.C === dual_idC.D
        @test MCM.check_module_complex_map(dual_idC).valid
        comps=MD.PMorphism{K}[
            MD.PMorphism(C.terms[1],D.terms[1],[CM.eye(field,1) for _=1:4]),
            MD.PMorphism(C.terms[2],D.terms[2],[T[v]*Si[v] for v=1:4]),
            MD.PMorphism(C.terms[3],D.terms[3],[CM.eye(field,1) for _=1:4])]
        F=MCM.ModuleCochainMap(C,D,comps)
        maps = [MCM.induced_map_on_cohomology_modules(F,-i) for i in 0:1]
        for i=0:1
            HC=MCM.cohomology_module(C,-i);HD=MCM.cohomology_module(D,-i)
            @test MD.check_morphism(maps[i+1]).valid
            @test maps[i+1].dom.dims==HC.dims
            @test maps[i+1].cod.dims==HD.dims
            for (u,v) in FF.cover_edges(P)
                @test maps[i+1].dom.edge_maps[u,v] == HC.edge_maps[u,v]
                @test maps[i+1].cod.edge_maps[u,v] == HD.edge_maps[u,v]
            end
        end
        # The known interval classes are carried identically through the map.
        _,fc=MCM._cohomology_module_frames(C,0)
        _,fd=MCM._cohomology_module_frames(D,0)
        for v=1:4
            x=fc[v].q*FL.solve_fullcolumn(fc[v].Z,repsC[v])
            y=fd[v].q*FL.solve_fullcolumn(fd[v].Z,repsD[v])
            @test maps[1].comps[v]*x == y
        end
    end
end

@testset "Cohomology cycle coordinates preserve exact membership" begin
    for field in FIELDS_FULL
        K=CM.coeff_type(field)
        matrix(A)=K[CM.coerce(field,x) for x in A]
        Z=matrix([1 2;1 0;0 1;3 -1])
        X=matrix([2 3;5 7]);Y=Z*X
        rows=TO.AbelianCategories._StalkBasis(Z).rows
        @test Z[rows,:]==Matrix{K}(I,2,2)
        @test MCM._cohomology_cycle_coordinates(Z,rows,Y) == X
        @test MCM._cohomology_cycle_coordinates(Z,rows,Y;check_rhs=true) == X
        # Selecting the correct rows alone would accept this non-cycle.
        bad=copy(Y);bad[1,1]+=one(K)
        @test_throws Exception MCM._cohomology_cycle_coordinates(Z,rows,bad;check_rhs=true)
    end
    Z=QQ[2 3;3 5;4 7];X=reshape(QQ[2,-1],2,1)
    @test TO.AbelianCategories._StalkBasis(Z).rows===nothing
    @test MCM._cohomology_cycle_coordinates(Z,nothing,Z*X)==X
    emptyZ=zeros(QQ,3,0)
    @test TO.AbelianCategories._StalkBasis(emptyZ).rows==Int[]
    @test MCM._cohomology_cycle_coordinates(emptyZ,Int[],zeros(QQ,3,2))==zeros(QQ,0,2)
end
