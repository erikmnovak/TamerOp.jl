using Test
# Method-specific documentation lookup needs REPL's doc search even in scripts.
import REPL

using LinearAlgebra
using InteractiveUtils
using Random
using SparseArrays
import Base.Threads

if !@isdefined(CM)
    const CM = TamerOp.CoreModules
end
if !@isdefined(FF)
    const FF = TamerOp.FiniteFringe
end
if !@isdefined(IR)
    const IR = TamerOp.IndicatorResolutions
end
if !@isdefined(MD)
    const MD = TamerOp.Modules
end
if !@isdefined(DF)
    const DF = TamerOp.DerivedFunctors
end
if !@isdefined(TO)
    const TO = TamerOp
end
if !@isdefined(OPT)
    const OPT = TamerOp.Options
end


# This file assumes the helper constructors defined in runtests.jl:
# - chain_poset(n)
# - diamond_poset()
# - one_by_one_fringe(P, U, D)
# - boolean_lattice_B3_poset()

function _derived_window_interval(Q, u, v, field)
    K = CM.coeff_type(field)
    return IR.pmodule_from_fringe(one_by_one_fringe(
        Q, FF.principal_upset(Q, u), FF.principal_downset(Q, v);
        scalar=one(K), field=field))
end

function _derived_window_chain(field)
    P = chain_poset(2)
    Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)); check=false)
    interval(Q, u, v) = _derived_window_interval(Q, u, v, field)
    return (S1=interval(P, 1, 1), S2=interval(P, 2, 2), P1=interval(P, 1, 2),
            R1=interval(Pop, 1, 1), R2=interval(Pop, 2, 2), Rfull=interval(Pop, 2, 1))
end

@testset "Projective coefficients agree with every stalk of the differential" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        (; S1, P1, Rfull) = _derived_window_chain(field)
        R = DF.projective_resolution(S1, OPT.ResolutionOptions(maxlen=1))
        @test DF.check_projective_resolution(R; check_cover=true).valid
        @test DF.dim(DF.Ext(R, P1), 0) == DF.dim(DF.Hom(S1, P1)) == 0
        # Replacing the inclusion P_2 -> P_1 by zero in the coefficient
        # matrix alone would turn the zero Hom space into a line.
        bad = DF.ProjectiveResolution(S1, R.Pmods, R.gens, R.d_mor, [spzeros(K, 1, 1)], R.aug)
        report = DF.check_projective_resolution(bad; check_cover=true)
        @test !report.valid
        @test any(s -> occursin("coefficient", s), report.issues)
        @test_throws ArgumentError DF.check_projective_resolution(bad; throw=true)
        @test_throws ArgumentError DF.Ext(bad, P1)
        for (model, a, b) in ((:first, S1, Rfull), (:second, Rfull, S1))
            opts = OPT.DerivedFunctorOptions(; maxdeg=0, model)
            @test DF.dim(DF.Tor(a, b, opts; res=R), 0) == 0
            @test_throws ArgumentError DF.Tor(a, b, opts; res=bad)
        end

        # Agreement at the base of P_2 does not excuse a different map at 3.
        Q = chain_poset(3)
        M = _derived_window_interval(Q, 1, 1, field)
        T = DF.projective_resolution(M, OPT.ResolutionOptions(maxlen=1))
        d = only(T.d_mor)
        parts = copy(d.comps)
        parts[3] = zero(parts[3])
        inconsistent = MD.PMorphism(d.dom, d.cod, parts)
        wrong = DF.ProjectiveResolution(M, T.Pmods, T.gens, [inconsistent], T.d_mat, T.aug)
        @test !DF.check_projective_resolution(wrong).valid

        # The inclusion at 1 -> 2 selects the second row in generator order.
        U = MD.PModule{K}(S1.Q, [1, 2], Dict((1, 2) => reshape(K[0, 1], 2, 1)))
        term(gens) = DF.ProjectiveResolution(U, [U], [gens], MD.PMorphism{K}[],
                                              SparseMatrixCSC{K,Int}[], MD.id_morphism(U))
        @test DF.check_projective_resolution(term([2, 1])).valid
        @test !DF.check_projective_resolution(term([1, 2])).valid

        # Incomparable generators on an antichain never share a stalk.
        A = FF.FinitePoset(Bool[1 0; 0 1])
        V = MD.PModule{K}(A, [1, 1], Dict{Tuple{Int,Int},Matrix{K}}())
        Z = MD.zero_pmodule(A; field)
        C = sparse(K[1 1; 0 1])
        split = DF.ProjectiveResolution(Z, [V, V], [[1, 2], [1, 2]],
                                        [MD.id_morphism(V)], [C], MD.zero_morphism(V, Z))
        @test !DF.check_projective_resolution(split).valid
        C[1, 2] = zero(K) # An explicitly stored zero is legal.
        @test DF.check_projective_resolution(split).valid

        # A supplied resolution may extend beyond the requested degrees.
        long = DF.projective_resolution(S1, OPT.ResolutionOptions(maxlen=2))
        long.d_mat[2] = spzeros(K, 1, 1)
        @test !DF.check_projective_resolution(long).valid
        @test DF.dim(DF.Ext(long, P1; maxdeg=0), 0) == 0
        opts = OPT.DerivedFunctorOptions(maxdeg=0, model=:second)
        @test DF.dim(DF.Tor(Rfull, S1, opts; res=long), 0) == 0
    end
end

@testset "Ext comparison validates models and fills only missing degrees" begin
    field = CM.F3()
    K = CM.coeff_type(field)
    (; S1, S2) = _derived_window_chain(field)
    E = DF.Ext(S1, S2, OPT.DerivedFunctorOptions(maxdeg=3, model=:unified))
    for (from, to) in ((:typo, :typo), (:canonical, :typo), (:typo, :projective))
        @test_throws ErrorException DF.comparison_isomorphism(E, 1; from, to)
    end
    @test DF.comparison_isomorphism(E, 1; from=:canonical, to=:projective) == ones(K, 1, 1)
    @test E.Einj === nothing
    f, g = DF.comparison_isomorphisms(E)
    saved = f[2]
    c = E.comparison
    cached_f, cached_g = c.P2I[2], c.I2P[2]
    @test isnothing.(c.P2I) == [true, false, true, true]
    @test first(g) == zeros(K, 0, 0)
    @test isnothing.(c.I2P) == [false, false, true, true]
    @test !c.complete
    whole = collect(f)
    @test c.complete
    @test c.P2I[2] === cached_f && c.I2P[2] === cached_g
    @test whole[2] == saved && whole[2] !== cached_f
    fill!(whole[2], zero(K))
    @test f[2] == saved
    @test g[2] * saved == ones(K, 1, 1)
end

@testset "Ext comparison uses only adjacent total degrees" begin
    field = CM.F3()
    P = diamond_poset()
    S1 = _derived_window_interval(P, 1, 1, field)
    S4 = _derived_window_interval(P, 4, 4, field)
    E = DF.Ext(S1, S4, OPT.DerivedFunctorOptions(maxdeg=10, model=:unified))
    projective, injective = DF.projective_model(E), DF.injective_model(E)
    for t in (0, 1, 2, 10)
        ctx = DF.ExtTorSpaces._build_ext_comparison_context(projective, injective, t:t)
        @test (ctx.Tot.tmin, ctx.Tot.tmax) == (max(0, t-1), t+1)
        @test length.(ctx.diagonals) == collect(max(1, t):t+2)
        @test length(ctx.Tot.d) == min(t+1, 2)
        if t == 1
            # Both paths around a square contribute in characteristic three.
            incoming, outgoing = ctx.Tot.d
            @test !iszero(incoming) && !iszero(outgoing)
            @test iszero(outgoing * incoming)
        end
    end
    @test DF.dim(E, 2) == 1
    forward, backward = DF.comparison_isomorphisms(E)
    f, g = DF.comparison_isomorphisms(projective, injective; maxdeg=2)
    @test length(f) == length(g) == 3
    @test forward[3] == f[3]
    @test findall(!isnothing, E.comparison.P2I) == [3]
    cached = E.comparison.I2P[3]
    @test collect(backward)[1:3] == g
    @test E.comparison.I2P[3] === cached
    @test collect(forward)[1:3] == f
end

@testset "Ext comparison matrices can be edited independently" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        (; S1, S2) = _derived_window_chain(field)
        E = DF.Ext(S1, S2, OPT.DerivedFunctorOptions(maxdeg=1, model=:unified))
        forward, backward = DF.comparison_isomorphisms(E)
        x = ones(K, 1)
        y = DF.representative(E, 1, x; model=:injective)
        for (family, from, to) in ((forward, :projective, :injective),
                                   (backward, :injective, :projective))
            expected = copy(family[2])
            @test !iszero(expected)
            fill!(DF.comparison_isomorphism(E, 1; from, to), zero(K))
            @test family[2] == expected
            fill!(family[2], zero(K))
            @test DF.comparison_isomorphism(E, 1; from, to) == expected
        end
        @test !E.comparison.complete
        for family in (forward, backward)
            fill!(collect(family)[2], zero(K))
        end
        @test forward[2] * backward[2] == ones(K, 1, 1)
        @test DF.representative(E, 1, x; model=:injective) == y
        @test DF.coordinates(E, 1, y; model=:injective) == x
    end
end

@testset "Ext dimensions defer quotient data without losing maps and products" begin
    with_fields(FIELDS_FULL) do field
        P = diamond_poset()
        K = CM.coeff_type(field)
        c(x) = CM.coerce(field, x)
        # Four vertex simples plus the constant projective-injective module.
        # Invertible integral changes of basis mix the summands in every
        # characteristic; the cochain complex has actual nonzero boundaries.
        gauge = [K[1 c(v); 0 1] for v in 1:4]
        inverse_gauge = [K[1 -c(v); 0 1] for v in 1:4]
        edges = Dict((u, v) => gauge[v] * K[0 0; 0 1] * inverse_gauge[u]
                     for (u, v) in FF.cover_edges(P))
        M = MD.PModule{K}(P, fill(2, 4), edges)
        A = DF.ExtAlgebra(M, OPT.DerivedFunctorOptions(maxdeg=2, model=:projective))
        E = DF.underlying_ext_space(A)
        @test [DF.dim(E, t) for t in 0:2] == [7, 4, 1]
        @test [H.dimB for H in E.cohom] == [0, 3, 1]
        @test DF.ext_summary(E).degree_dimensions == Dict(0 => 7, 1 => 4, 2 => 1)
        @test all(H -> H.quotient.choice.representatives === nothing, E.cohom)
        @test all(H -> H.quotient.choice.boundary === nothing, E.cohom[2:3])
        @test isempty(DF.cached_product_degrees(A))

        # Request degrees out of order: materializing one quotient must not
        # force another. Every returned representative is a cocycle and every
        # boundary addition must leave its class unchanged.
        for t in (2, 0, 1)
            H = E.cohom[t + 1]
            standard = Matrix{K}(I, DF.dim(E, t), DF.dim(E, t))
            for coord in eachcol(standard)
                z = DF.representative(E, t, coord)
                @test iszero(E.complex.d[t + 1] * z)
                @test DF.coordinates(E, t, z) == coord
                for boundary in eachcol(DF.boundaries(E, t))
                    @test DF.coordinates(E, t, z + boundary) == coord
                end
            end
            @test H.K * H.Cx == H.B
            if t == 2
                @test E.cohom[2].quotient.choice.boundary === nothing
                @test E.cohom[2].quotient.choice.representatives === nothing
            end
        end

        # Projection onto the bottom simple has known ranks on Ext in each
        # argument. This tests a genuine non-scalar map after lazy queries.
        components = [zeros(K, 2, 2) for _ in 1:4]
        components[1] = gauge[1] * K[1 0; 0 0] * inverse_gauge[1]
        projection = MD.PMorphism(M, M, components)
        @test MD.check_morphism(projection).valid
        first_maps, second_maps = Matrix{K}[], Matrix{K}[]
        for t in 0:2
            first = Matrix(DF.ext_map_first(E, E, projection; t))
            second = Matrix(DF.ext_map_second(E, E, projection; t))
            @test FL.rank(first) == (1, 2, 1)[t + 1]
            @test FL.rank(second) == (2, 0, 0)[t + 1]
            @test first * first == first
            @test second * second == second
            @test first * second == second * first
            push!(first_maps, first)
            push!(second_maps, second)
        end

        I1 = Matrix{K}(I, 4, 4)
        products = hcat([DF.multiply(A, 1, I1[:, i], 1, I1[:, j])
                         for i in 1:4 for j in 1:4]...)
        @test FL.rank(products) == 1
        @test first_maps[3] * products == products * kron(I1, first_maps[2])
        @test second_maps[3] * products == products * kron(second_maps[2], I1)
        @test products * kron(first_maps[2], I1) ==
              products * kron(I1, second_maps[2])
        oneA = DF.unit(A)
        for t in 0:2, x in DF.basis(A, t)
            @test DF.coordinates(oneA * x) == DF.coordinates(x)
            @test DF.coordinates(x * oneA) == DF.coordinates(x)
        end
        # Reusing the full result leaves its mathematical dimensions intact.
        @test [DF.dim(E, t) for t in 0:2] == [7, 4, 1]
    end
end

@testset "Product-poset Ext coordinates and projector maps" begin
    # For a product of chains of lengths l_i, the vertex-simple Ext polynomial
    # is product(l_i + (l_i - 1)t): a nonzero degree-t class advances one
    # step along t distinct axes. Adding the constant P_min = I_max module
    # adds three Hom dimensions and no positive-degree Ext.
    grid_points = [(i, j) for j in 1:4 for i in 1:4]
    grid_order = BitMatrix([all(grid_points[u][axis] <= grid_points[v][axis]
                               for axis in 1:2)
                            for u in eachindex(grid_points), v in eachindex(grid_points)])
    cases = (
        ("Boolean three-cube", boolean_lattice_B3_poset(), [11, 12, 6, 1], [1, 3, 3, 1]),
        ("Four by four grid", FF.FinitePoset(grid_order), [19, 24, 9], [1, 2, 1]),
    )
    for (label, P, expected, bottom_source_ranks) in cases
        @testset "$label" begin
            with_fields(FIELDS_FULL) do field
                K = CM.coeff_type(field)
                c(x) = CM.coerce(field, x)
                # Nonintegral, determinant-one gauges mix the simple and
                # constant summands. Denominator seven is invertible in every
                # tested field.
                gauge, inverse_gauge = Matrix{K}[], Matrix{K}[]
                for v in 1:P.n
                    a, b = c((mod(v, 3) - 1) // 7), c((mod(v + 1, 3) - 1) // 7)
                    push!(gauge, K[1 + a*b a; b 1])
                    push!(inverse_gauge, K[1 -a; -b 1 + a*b])
                    @test gauge[end] * inverse_gauge[end] == Matrix{K}(I, 2, 2)
                end
                edges = Dict((u, v) => gauge[v] * K[0 0; 0 1] * inverse_gauge[u]
                             for (u, v) in FF.cover_edges(P))
                M = MD.PModule{K}(P, fill(2, P.n), edges)
                @test MD.check_module(M).valid
                top_degree = length(expected) - 1
                E = DF.Ext(M, M, OPT.DerivedFunctorOptions(
                    maxdeg=top_degree + 1, model=:projective))
                @test [DF.dim(E, t) for t in 0:top_degree + 1] == vcat(expected, 0)

                constant = MD.PMorphism(M, M,
                    [gauge[v] * K[0 0; 0 1] * inverse_gauge[v] for v in 1:P.n])
                all_simples = MD.PMorphism(M, M,
                    [gauge[v] * K[1 0; 0 0] * inverse_gauge[v] for v in 1:P.n])
                bottom_blocks = [zeros(K, 2, 2) for _ in 1:P.n]
                bottom_blocks[1] = gauge[1] * K[1 0; 0 0] * inverse_gauge[1]
                bottom = MD.PMorphism(M, M, bottom_blocks)
                @test MD.check_morphism(constant).valid
                @test MD.check_morphism(all_simples).valid
                @test MD.check_morphism(bottom).valid

                for t in 0:top_degree
                    d = expected[t + 1]
                    identity = Matrix{K}(I, d, d)
                    reps = DF.basis(E, t)
                    @test length(reps) == d
                    for j in 1:d
                        @test DF.coordinates(E, t, reps[j]) == identity[:, j]
                        @test E.complex.d[t + 1] * reps[j] == zeros(K, E.complex.dims[t + 2])
                    end
                    # An independently chosen rational combination exercises
                    # actual coordinates, rather than only unit-vector roundtrips.
                    weights = K[c((-1)^j * (mod(j, 5) + 1) // 7) for j in 1:d]
                    mixed = sum(weights[j] .* reps[j] for j in 1:d)
                    @test DF.coordinates(E, t, mixed) == weights
                    if t > 0
                        boundaries = DF.boundaries(E, t)
                        @test size(boundaries, 2) > 0
                        for boundary in eachcol(boundaries)
                            @test !(boundary == zeros(K, length(boundary)))
                            @test DF.coordinates(E, t, boundary) == zeros(K, d)
                            @test DF.coordinates(E, t, mixed + boundary) == weights
                        end
                    end

                    # The bottom simple contributes binomial(axis_count,t)
                    # source classes, but no positive-degree target classes.
                    # Constant-source and constant-target classes vanish in
                    # positive degree because C is projective and injective.
                    bottom_first = Matrix(DF.ext_map_first(E, E, bottom; t))
                    bottom_second = Matrix(DF.ext_map_second(E, E, bottom; t))
                    constant_first = Matrix(DF.ext_map_first(E, E, constant; t))
                    constant_second = Matrix(DF.ext_map_second(E, E, constant; t))
                    @test FL.rank(bottom_first) == bottom_source_ranks[t + 1]
                    @test FL.rank(bottom_second) == (t == 0 ? 2 : 0)
                    @test FL.rank(constant_first) == (t == 0 ? 2 : 0)
                    @test FL.rank(constant_second) == (t == 0 ? 2 : 0)
                    for projection in (bottom_first, bottom_second,
                                       constant_first, constant_second)
                        @test projection * projection == projection
                    end
                    @test bottom_first * bottom_second == bottom_second * bottom_first
                    @test constant_first * constant_second == constant_second * constant_first
                    @test bottom_first * constant_first == zeros(K, d, d)
                    @test bottom_second * constant_second == zeros(K, d, d)
                    if t > 0
                        @test constant_first == zeros(K, d, d)
                        @test constant_second == zeros(K, d, d)
                        if t == top_degree
                            # Check actual induced maps for the complementary
                            # all-simples projector on a nonzero top Ext group.
                            @test Matrix(DF.ext_map_first(E, E, all_simples; t)) == identity
                            @test Matrix(DF.ext_map_second(E, E, all_simples; t)) == identity
                        end
                    else
                        @test FL.rank( constant_first * constant_second) == 1
                    end
                end
                # Compute and check the first vanishing degree, rather than
                # inferring it from the requested truncation.
                vanished = top_degree + 1
                @test isempty(DF.basis(E, vanished))
                zero_cocycle = zeros(K, E.cohom[vanished + 1].dimC)
                @test isempty(DF.coordinates(E, vanished, zero_cocycle))
            end
        end
    end
end

@testset "Unified Ext bases retain canonical coordinates and independent copies" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        P = diamond_poset()
        # Four simples plus the constant projective-injective summand give
        # independently known Ext dimensions (7,4,1), with nonzero boundaries.
        gauge = [K[1 CM.coerce(field, v); 0 1] for v in 1:4]
        inverse_gauge = [K[1 -CM.coerce(field, v); 0 1] for v in 1:4]
        edges = Dict((u, v) => gauge[v] * K[0 0; 0 1] * inverse_gauge[u]
                     for (u, v) in FF.cover_edges(P))
        M = MD.PModule{K}(P, fill(2, 4), edges)
        components = [zeros(K, 2, 2) for _ in 1:4]
        components[1] = gauge[1] * K[1 0; 0 0] * inverse_gauge[1]
        projection = MD.PMorphism(M, M, components)
        @test MD.check_morphism(projection).valid
        for canon in (:projective, :injective)
            E = DF.Ext(M, M, OPT.DerivedFunctorOptions(maxdeg=2, model=:unified, canon=canon))
            native = canon === :projective ? E.Eproj : E.Einj
            other_slot = canon === :projective ? :Einj : :Eproj
            @test [DF.dim(E, t) for t in 0:2] == [7, 4, 1]
            for t in 0:2
                canonical = DF.basis(E, t)
                @test all(a == b for (a, b) in zip(canonical, DF.basis(native, t)))
                @test getfield(E, other_slot) === nothing
                @test all(isnothing, E.comparison.P2I)
                @test all(isnothing, E.comparison.I2P)
            end
            for t in 0:2
                d = DF.dim(E, t)
                identity = Matrix{K}(I, d, d)
                for model in (:canonical, :projective, :injective)
                    requested = model === :canonical ? canon : model
                    B = DF.basis(E, t; model)
                    realization = requested === :projective ? E.Eproj : E.Einj
                    @test B isa Vector{Vector{K}}
                    @test length(B) == d
                    for i in 1:d
                        # The scalar API is a separate implementation; roundtrips
                        # and cocycle equations additionally verify the quotient.
                        @test B[i] == DF.representative(E, t, identity[:, i]; model)
                        @test DF.coordinates(E, t, B[i]; model) == identity[:, i]
                        @test realization.complex.d[t + 1] * B[i] == zeros(K, realization.complex.dims[t + 2])
                        for boundary in eachcol(DF.boundaries(realization, t))
                            @test DF.coordinates(E, t, B[i] + boundary; model) == identity[:, i]
                        end
                    end
                    # Returned vectors may be edited without mutating cached
                    # representatives, comparison maps, or another returned vector.
                    saved = deepcopy(B)
                    B[1][1] += one(K)
                    again = DF.basis(E, t; model)
                    @test all(a == b for (a, b) in zip(again, saved))
                    @test all(B[i] !== again[i] for i in 1:d)
                    @test all(B[i] == saved[i] for i in 2:d)
                end
                # The bottom-simple projection has known ranks on the two Ext
                # arguments. Both realizations must express the same canonical map.
                for (operation, expected_rank) in ((DF.ext_map_first, (1, 2, 1)[t + 1]),
                                                  (DF.ext_map_second, (2, 0, 0)[t + 1]))
                    a = Matrix(operation(E, E, projection; t, backend=:projective))
                    b = Matrix(operation(E, E, projection; t, backend=:injective))
                    @test FL.rank(a) == expected_rank
                    @test a == b
                    @test a * a == a
                end
            end
            # Products of the transported degree-one basis still span the
            # diamond-relation class in degree two. Convert actual returned
            # cochains to native coordinates for the projective Yoneda API.
            Ep = DF.projective_model(E)
            x = [DF.coordinates(Ep, 1, z) for z in DF.basis(E, 1; model=:projective)]
            products = hcat([last(DF.yoneda_product(Ep, 1, a, Ep, 1, b; ELN=Ep))
                             for a in x for b in x]...)
            @test FL.rank(products) == 1
            @test_throws ErrorException DF.basis(E, 0; model=:unsupported)
            @test_throws AssertionError DF.basis(E, -1)
            @test_throws AssertionError DF.basis(E, 3)
        end

        # Vanishing Hom and higher Ext need no other model or quotient data,
        # but even an empty answer must reject an invalid requested model.
        (; S1, S2) = _derived_window_chain(field)
        for canon in (:projective, :injective)
            E = DF.Ext(S1, S2, OPT.DerivedFunctorOptions(maxdeg=2, model=:unified, canon=canon))
            original_models = (E.Eproj, E.Einj)
            for t in (0, 2), model in (:canonical, :projective, :injective)
                @test DF.basis(E, t; model) == Vector{Vector{K}}()
                @test (E.Eproj, E.Einj) === original_models
                @test all(isnothing, E.comparison.P2I)
                @test all(isnothing, E.comparison.I2P)
            end
            @test_throws ErrorException DF.basis(E, 0; model=:unsupported)
            @test_throws ErrorException DF.basis(E, 2; model=:unsupported)
        end
    end

    check_inverse = DF.ExtTorSpaces._check_ext_comparison_inverses
    @test_throws ErrorException check_inverse(Matrix{QQ}(I, 1, 1),
                                             fill(QQ(1) + QQ(1, 10^12), 1, 1), 0)
end

@testset "Derived functors respect requested degree windows" begin
    with_fields(FIELDS_FULL) do field
        (; S1, S2, P1, R1, R2, Rfull) = _derived_window_chain(field)
        session = CM.SessionCache()
        workflow_ext = TO.ext(S1, P1; maxdeg=0, cache=session)
        workflow_tor_first = TO.tor(R2, P1; maxdeg=0, model=:first, cache=session)
        workflow_tor_second = TO.tor(Rfull, S1; maxdeg=0, model=:second)
        for result in (workflow_ext, workflow_tor_first, workflow_tor_second)
            @test DF.degree_range(result) == 0:0
            @test DF.dim(result, 0) == 0
            @test_throws ArgumentError DF.dim(result, 1)
        end
        # 0 -> S2 -> P1 -> S1 -> 0 is the unique nonsplit extension.
        # Hom(S1,P1) and Hom(P1,S2) vanish: retaining the next differential
        # is necessary even when only degree zero is requested.
        ext_cases = ((S1, P1, [0, 0, 0]), (P1, S2, [0, 0, 0]),
                     (S1, S2, [0, 1, 0]), (S1, S1, [1, 0, 0]))
        for model in (:projective, :injective, :unified), (M, N, expected) in ext_cases
            for d in 0:2
                E = DF.Ext(M, N, OPT.DerivedFunctorOptions(maxdeg=d, model=model))
                @test DF.degree_range(E) == 0:d
                @test DF.dim(E, -1) == 0
                @test_throws ArgumentError DF.dim(E, d + 1)
                @test [DF.dim(E, t) for t in 0:d] == expected[1:(d + 1)]
                @test [length(DF.basis(E, t)) for t in 0:d] == expected[1:(d + 1)]
                if model !== :unified
                    @test E.complex.tmax >= d + 1
                    @test length(E.cohom) == d + 1
                    for t in 0:d
                        @test CC.cohomology(E.complex; degree=t, output=:dims) == expected[t + 1]
                        @test CC.cohomology(E.complex; degree=t, output=:full).dimH == expected[t + 1]
                    end
                end
            end
        end

        # Tensoring the short projective resolutions above gives these exact
        # Tor groups. Both resolution choices must retain the incoming boundary.
        tor_cases = ((R2, P1, [0, 0, 0]), (Rfull, S1, [0, 0, 0]),
                     (R2, S1, [0, 1, 0]), (R1, S1, [1, 0, 0]))
        for model in (:first, :second), (R, L, expected) in tor_cases
            for d in 0:2
                T = DF.Tor(R, L, OPT.DerivedFunctorOptions(maxdeg=d, model=model))
                @test DF.degree_range(T) == 0:d
                @test DF.dim(T, -1) == 0
                @test_throws ArgumentError DF.dim(T, d + 1)
                @test [DF.dim(T, s) for s in 0:d] == expected[1:(d + 1)]
                @test [length(DF.basis(T, s)) for s in 0:d] == expected[1:(d + 1)]
                @test length(T.dims) >= d + 2
                @test length(T.homol) == d + 1
            end
        end

    end
end

@testset "Derived top-degree classes preserve maps and comparisons" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        (; S1, S2, R2) = _derived_window_chain(field)
        function test_equal_matrix(A, B)
            @test A == B
        end
        scalar_map(M, c) = MD.PMorphism(M, M, [c .* CM.eye(field, d) for d in M.dims])
        for canon in (:projective, :injective)
            E = DF.Ext(S1, S2, OPT.DerivedFunctorOptions(maxdeg=1, model=:unified, canon=canon))
            @test DF.degree_range(E) == 0:1
            @test [DF.dim(E, t) for t in 0:1] == [0, 1]
            forward = DF.comparison_isomorphism(E, 1; from=:projective, to=:injective)
            backward = DF.comparison_isomorphism(E, 1; from=:injective, to=:projective)
            test_equal_matrix(backward * forward, CM.eye(field, 1))
        end

        # Nonzero top-degree classes retain their coordinates and induced maps.
        # The scalar 2 also checks a zero map in characteristic 2.
        c = CM.coerce(field, 2)
        for model in (:projective, :injective, :unified)
            E = DF.Ext(S1, S2, OPT.DerivedFunctorOptions(maxdeg=1, model=model))
            test_equal_matrix(DF.ext_map_first(E, E, IR.id_morphism(S1); t=1), CM.eye(field, 1))
            test_equal_matrix(DF.ext_map_first(E, E, scalar_map(S1, c); t=1), c .* CM.eye(field, 1))
            test_equal_matrix(DF.ext_map_second(E, E, scalar_map(S2, c); t=1), c .* CM.eye(field, 1))
            coords = K[one(K)]
            recovered = DF.coordinates(E, 1, DF.representative(E, 1, coords))
            @test recovered == coords
        end
        for model in (:first, :second)
            T = DF.Tor(R2, S1, OPT.DerivedFunctorOptions(maxdeg=1, model=model))
            test_equal_matrix(DF.tor_map_first(T, T, scalar_map(R2, c); s=1), c .* CM.eye(field, 1))
            test_equal_matrix(DF.tor_map_second(T, T, IR.id_morphism(S1); s=1), CM.eye(field, 1))
            test_equal_matrix(DF.tor_map_second(T, T, scalar_map(S1, c); s=1), c .* CM.eye(field, 1))
            coords = K[one(K)]
            recovered = DF.coordinates(T, 1, DF.representative(T, 1, coords))
            @test recovered == coords
        end

    end
end

@testset "Hom solve caches validate basis identity and field contracts" begin
    functor = DF.Functoriality
    finite = CM.F3()
    rational = CM.QQField()
    M3 = _derived_window_chain(finite).S1
    Mr = _derived_window_chain(rational).S1
    Mother = _derived_window_chain(rational).S1
    H3, Hr, Hother = DF.Hom(M3, M3), DF.Hom(Mr, Mr), DF.Hom(Mother, Mother)
    f3 = MD.PMorphism(M3, M3, [CM.coerce(finite, 2) .* CM.eye(finite, d) for d in M3.dims])
    fr = MD.PMorphism(Mr, Mr, [QQ(2) .* CM.eye(rational, d) for d in Mr.dims])
    old_plan = functor._FUNCTORIALITY_USE_HOM_BASIS_SOLVE_PLAN_CACHE[]
    old_workspace = functor._FUNCTORIALITY_USE_HOM_SOLVE_WORKSPACE_CACHE[]
    try
        for use_plan in (true, false)
            functor._FUNCTORIALITY_USE_HOM_BASIS_SOLVE_PLAN_CACHE[] = use_plan
            functor._FUNCTORIALITY_USE_HOM_SOLVE_WORKSPACE_CACHE[] = !use_plan
            store, cache_lock, entry = use_plan ?
                (functor._HOM_BASIS_SOLVE_PLAN_CACHE, functor._HOM_BASIS_SOLVE_PLAN_LOCK,
                    functor._hom_solve_plan_entry) :
                (functor._HOM_SOLVE_WORKSPACE_CACHE, functor._HOM_SOLVE_WORKSPACE_LOCK,
                    functor._hom_solve_workspace_entry)
            key3, keyr, keyother = UInt(objectid(H3.basis_matrix)),
                UInt(objectid(Hr.basis_matrix)), UInt(objectid(Hother.basis_matrix))
            saved = lock(cache_lock) do
                Dict(key => get(store, key, nothing) for key in (key3, keyr, keyother))
            end
            read_payload(key) = lock(() -> store[key], cache_lock)
            write_payload(key, value) = lock(() -> (store[key] = value), cache_lock)
            try
                finite_entry = entry(H3)
                @test entry(H3) === finite_entry
                finite_payload = read_payload(key3)
                # Deterministically emulate reuse of a collected matrix's
                # integer objectid across fields, without depending on GC.
                for induce in (functor._precompose_matrix, functor._postcompose_matrix)
                    write_payload(keyr, finite_payload)
                    @test induce(Hr, Hr, fr) == QQ[2;;]
                    rational_entry = entry(Hr)
                    @test use_plan ? rational_entry.plan isa FL.ParticularSolvePlan{QQ} :
                        rational_entry isa functor._HomSolveWorkspaceEntry{QQ}
                    @test entry(Hr) === rational_entry
                    @test induce(H3, H3, f3) == CM.coerce(finite, 2) .* CM.eye(finite, 1)
                end

                rational_entry = entry(Hr)
                write_payload(keyother, read_payload(keyr))
                @test entry(Hother) !== rational_entry
                @test entry(Hother) === entry(Hother)
                # A dead weak identity witness must invalidate even a value
                # whose coefficient type and field happen to be correct.
                write_payload(keyr, functor._HomSolveCacheEntry(WeakRef(nothing), rational_entry))
                rebuilt = entry(Hr)
                @test rebuilt !== rational_entry
                @test entry(Hr) === rebuilt
                @test functor._precompose_matrix(Hr, Hr, fr) == QQ[2;;]
            finally
                lock(cache_lock) do
                    for (key, value) in saved
                        value === nothing ? delete!(store, key) : (store[key] = value)
                    end
                end
            end
        end
        functor._FUNCTORIALITY_USE_HOM_BASIS_SOLVE_PLAN_CACHE[] = false
        functor._FUNCTORIALITY_USE_HOM_SOLVE_WORKSPACE_CACHE[] = false
        for induce in (functor._precompose_matrix, functor._postcompose_matrix)
            @test induce(Hr, Hr, fr) == QQ[2;;]
            @test induce(H3, H3, f3) == CM.coerce(finite, 2) .* CM.eye(finite, 1)
        end
    finally
        functor._FUNCTORIALITY_USE_HOM_BASIS_SOLVE_PLAN_CACHE[] = old_plan
        functor._FUNCTORIALITY_USE_HOM_SOLVE_WORKSPACE_CACHE[] = old_workspace
    end
end

@testset "Connecting maps use the degrees of the source, middle and target" begin
    with_fields(FIELDS_FULL) do field
        (; S1, S2, P1) = _derived_window_chain(field)
        i = MD.PMorphism(S2, P1, [CM.zeros(field, 1, 0), CM.eye(field, 1)])
        p = MD.PMorphism(P1, S1, [CM.eye(field, 1), CM.zeros(field, 0, 1)])
        opts = OPT.ResolutionOptions(maxlen=3)
        inj = DF.injective_resolution(S2, opts)
        proj = DF.projective_resolution(S1, opts)
        # In either variance the identity maps to the class of this nonsplit
        # extension. A middle complex computed through degree zero stores d^0.
        for (space, delta, source, target) in (
            ((M, d) -> DF.ExtInjective(M, inj; maxdeg=d),
             (X, Y, Z, t) -> DF.connecting_hom_first(X, Y, Z, i, p; t), S2, S1),
            ((M, d) -> DF.Ext(proj, M; maxdeg=d),
             (X, Y, Z, t) -> DF.connecting_hom(Z, Y, X, i, p; t), S1, S2))
            X0, X1 = space(source, 0), space(source, 1)
            Y0, Y1 = space(P1, 0), space(P1, 1)
            Z0, Z1, Z2 = space(target, 0), space(target, 1), space(target, 2)
            expected = delta(X1, Y1, Z1, 0)
            @test size(expected) == (1, 1)
            @test !iszero(only(expected))
            @test delta(X0, Y1, Z1, 0) == expected
            @test delta(X0, Y0, Z1, 0) == expected
            @test_throws ArgumentError delta(X1, Y1, Z0, 0)
            @test_throws ArgumentError delta(X0, Y1, Z2, 1)
            @test_throws ArgumentError delta(X1, Y0, Z2, 1)
            @test_throws ArgumentError delta(X1, Y1, Z1, -1)
            @test_throws ArgumentError delta(X1, Y1, Z1, typemax(Int))
        end
    end
end

@testset "Derived long exact sequences certify connecting degrees" begin
    with_fields(FIELDS_FULL) do field
        (; S1, S2, P1, R1, R2, Rfull) = _derived_window_chain(field)
        # The nonsplit short exact sequences give isomorphisms at their
        # connecting maps. This also certifies the extra target degree of Ext LES.
        inclusion = MD.PMorphism(S2, P1, [CM.zeros(field, 1, 0), CM.eye(field, 1)])
        projection = MD.PMorphism(P1, S1, [CM.eye(field, 1), CM.zeros(field, 0, 1)])
        inclusion_op = MD.PMorphism(R1, Rfull, [CM.eye(field, 1), CM.zeros(field, 1, 0)])
        projection_op = MD.PMorphism(Rfull, R2, [CM.zeros(field, 0, 1), CM.eye(field, 1)])
        for d in 0:1
            second = DF.ExtLongExactSequenceSecond(S1, S2, P1, S1, inclusion, projection,
                OPT.DerivedFunctorOptions(maxdeg=d))
            first = DF.ExtLongExactSequenceFirst(S2, P1, S1, S2, inclusion, projection,
                OPT.DerivedFunctorOptions(maxdeg=d))
            for les in (second, first)
                @test DF.degree_range(les) == 0:d
                @test DF.degree_range(les.EA) == DF.degree_range(les.EC) == 0:(d + 1)
                @test [DF.dim(les.EB, t) for t in 0:(d + 1)] == zeros(Int, d + 2)
                @test size(les.delta[1]) == (1, 1)
                @test FL.rank(les.delta[1]) == 1
                @test all(iszero, les.iH[1]) && all(iszero, les.pH[1])
            end
            @test [DF.dim(second.EA, t) for t in 0:(d + 1)] == [Int(t == 1) for t in 0:(d + 1)]
            @test [DF.dim(first.EC, t) for t in 0:(d + 1)] == [Int(t == 1) for t in 0:(d + 1)]
            tor_second = DF.TorLongExactSequenceSecond(R2, inclusion, projection,
                OPT.DerivedFunctorOptions(maxdeg=d))
            tor_first = DF.TorLongExactSequenceFirst(S1, inclusion_op, projection_op,
                OPT.DerivedFunctorOptions(maxdeg=d))
            for les in (tor_second, tor_first)
                @test DF.degree_range(les) == 0:d
                @test DF.degree_range(les.TorA) == DF.degree_range(les.TorC) == 0:d
                @test [DF.dim(les.TorA, s) for s in 0:d] == [Int(s == 0) for s in 0:d]
                @test [DF.dim(les.TorB, s) for s in 0:d] == zeros(Int, d + 1)
                @test [DF.dim(les.TorC, s) for s in 0:d] == [Int(s == 1) for s in 0:d]
                @test size(les.delta[1], 1) == 0
                if d == 1
                    @test size(les.delta[2]) == (1, 1)
                    @test FL.rank(les.delta[2]) == 1
                end
            end
        end

    end
end

@testset "A61 algebra workload survives clearing training caches" begin
    with_fields(FIELDS_FULL) do field
        (; S1, P1) = _derived_window_chain(field)
        Msum = MD.direct_sum(S1, P1)
        K = CM.coeff_type(field)
        for pass in 1:2
            E = TamerOp.Workflow.ext(Msum, Msum; maxdeg=1)
            @test [DF.dim(E, t) for t in 0:1] == [3, 0]
            A = DF.ExtAlgebra(Msum, OPT.DerivedFunctorOptions(maxdeg=1))
            @test [DF.dim(A, t) for t in 0:1] == [3, 0]
            x = DF.element(A, 0, K[1, 2, 1])
            for product in (one(A) * x, x * one(A))
                @test product.coords == x.coords
            end
            DF.Resolutions._clear_resolution_plan_caches!()
            DF.Functoriality._clear_functoriality_caches!()
            IR._clear_indicator_prefix_caches!()
            FL._clear_fullcolumn_cache!()
            FL._clear_f2_fullcolumn_cache!()
            FL._clear_f3_fullcolumn_cache!()
            for name in (:_ACTIVE_INDEX_PLAN_CACHE, :_BASE_VERTEX_GROUPS_CACHE,
                         :_ACTIVE_UPSET_VECTOR_CACHE)
                @test isempty(getfield(DF.Resolutions, name))
            end
        end
    end
    # The branching QQ workload uses nonzero higher-degree map batches. The
    # module is the four vertex simples plus the constant module in rational
    # stalk bases, so the expected dimensions follow from the diamond relation.
    field = CM.QQField()
    K = CM.coeff_type(field)
    P = diamond_poset()
    edges = Dict(
        (1, 2) => K[-3//44 3//11; -3//11 12//11],
        (1, 3) => K[-3//55 12//55; -3//11 12//11],
        (2, 4) => K[-2//57 10//57; -4//19 20//19],
        (3, 4) => K[-5//174 5//29; -5//29 30//29],
    )
    M = MD.PModule{K}(P, fill(2, 4), edges)
    for pass in 1:2
        maps = DF.basis(DF.Hom(M, M))
        @test length(maps) == 7
        @test all(f -> MD.check_morphism(f).valid, maps)
        E = DF.Ext(M, M, OPT.DerivedFunctorOptions(maxdeg=2, model=:projective))
        @test [DF.dim(E, t) for t in 0:2] == [7, 4, 1]
        DF.Resolutions._clear_resolution_plan_caches!()
        DF.Functoriality._clear_functoriality_caches!()
        IR._clear_indicator_prefix_caches!()
        FL._clear_fullcolumn_cache!()
        FL._clear_f2_fullcolumn_cache!()
        FL._clear_f3_fullcolumn_cache!()
        for name in (:_ACTIVE_INDEX_PLAN_CACHE, :_BASE_VERTEX_GROUPS_CACHE,
                     :_ACTIVE_UPSET_VECTOR_CACHE)
            @test isempty(getfield(DF.Resolutions, name))
        end
    end
end

@testset "Ext algebra uses certified degree-zero endomorphisms" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        (; S1, P1) = _derived_window_chain(field)
        c = CM.coerce(field, 2)
        # End(S1 + P1) has dimension 3. A truncated projective presentation
        # incorrectly counts the nonexistent map S1 -> P1 as a fourth map.
        Msum = MD.direct_sum(S1, P1)
        for d in 0:1
            algebra = DF.ExtAlgebra(Msum, OPT.DerivedFunctorOptions(maxdeg=d))
            @test DF.degree_range(algebra) == 0:d
            @test [DF.dim(algebra, t) for t in 0:d] == [t == 0 ? 3 : 0 for t in 0:d]
            x = DF.element(algebra, 0, K[one(K), c, one(K)])
            left = (one(algebra) * x).coords
            right = (x * one(algebra)).coords
            @test left == x.coords
            @test right == x.coords
        end

    end
end

@testset "Derived degree-two diamond relation and vanishing oracles" begin
    with_fields(FIELDS_FULL) do field
        interval(Q, u, v) = _derived_window_interval(Q, u, v, field)
        # The diamond has one relation in degree two. Its projective resolution
        # of S1 has terms P1, P2 + P3, P4, so the following answers are explicit.
        Q = diamond_poset()
        Qop = FF.FinitePoset(transpose(FF.leq_matrix(Q)); check=false)
        A, B = interval(Q, 1, 1), interval(Q, 4, 4)
        P2, I3 = interval(Q, 2, 4), interval(Q, 1, 3)
        R4 = interval(Qop, 4, 4)
        for model in (:projective, :injective), d in 1:3
            E = DF.Ext(A, B, OPT.DerivedFunctorOptions(maxdeg=d, model=model))
            @test DF.degree_range(E) == 0:d
            @test [DF.dim(E, t) for t in 0:d] == [Int(t == 2) for t in 0:d]
            # These cochain complexes have a nonzero degree-one outgoing map.
            for (M, N) in ((A, P2), (I3, B))
                Z = DF.Ext(M, N, OPT.DerivedFunctorOptions(maxdeg=d, model=model))
                @test [DF.dim(Z, t) for t in 0:d] == zeros(Int, d + 1)
            end
        end
        for model in (:first, :second), d in 1:3
            T = DF.Tor(R4, A, OPT.DerivedFunctorOptions(maxdeg=d, model=model))
            @test DF.degree_range(T) == 0:d
            @test [DF.dim(T, s) for s in 0:d] == [Int(s == 2) for s in 0:d]
            Z = DF.Tor(R4, P2, OPT.DerivedFunctorOptions(maxdeg=d, model=model))
            @test [DF.dim(Z, s) for s in 0:d] == zeros(Int, d + 1)
        end
    end
end

@testset "Explicit resolutions certify and cap derived degree windows" begin
    field = CM.QQField()
    K = CM.coeff_type(field)
    P = chain_poset(2)
    Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)); check=false)
    interval(Q, u, v) = IR.pmodule_from_fringe(one_by_one_fringe(
        Q, FF.principal_upset(Q, u), FF.principal_downset(Q, v);
        scalar=one(K), field=field))
    S1, S2, P1 = interval(P, 1, 1), interval(P, 2, 2), interval(P, 1, 2)
    R2 = interval(Pop, 2, 2)
    resP = DF.projective_resolution(S1, OPT.ResolutionOptions(maxlen=3))
    resI = DF.injective_resolution(S2, OPT.ResolutionOptions(maxlen=3))
    resR = DF.projective_resolution(R2, OPT.ResolutionOptions(maxlen=3))
    @test DF.degree_range(DF.Ext(resP, S2)) == 0:2
    @test DF.degree_range(DF.ExtInjective(S1, resI)) == 0:2
    for d in 0:2
        E = DF.Ext(resP, S2; maxdeg=d)
        I = DF.ExtInjective(S1, resI; maxdeg=d)
        @test DF.degree_range(E) == DF.degree_range(I) == 0:d
        @test [DF.dim(E, t) for t in 0:d] == [Int(t == 1) for t in 0:d]
        @test [DF.dim(I, t) for t in 0:d] == [Int(t == 1) for t in 0:d]
        for (model, res) in ((:first, resR), (:second, resP))
            T = DF.Tor(R2, S1, OPT.DerivedFunctorOptions(maxdeg=d, model=model); res=res)
            @test DF.degree_range(T) == 0:d
            @test [DF.dim(T, s) for s in 0:d] == [Int(s == 1) for s in 0:d]
        end
    end
    @test_throws ArgumentError DF.Ext(resP, S2; maxdeg=-1)
    @test_throws ArgumentError DF.Ext(resP, S2; maxdeg=3)
    @test_throws ArgumentError DF.ExtInjective(S1, resI; maxdeg=-1)
    @test_throws ArgumentError DF.ExtInjective(S1, resI; maxdeg=3)
    for model in (:projective, :injective, :unified)
        @test_throws ArgumentError DF.Ext(S1, S2, OPT.DerivedFunctorOptions(maxdeg=-1, model=model))
    end
    for model in (:first, :second)
        @test_throws ArgumentError DF.Tor(R2, S1, OPT.DerivedFunctorOptions(maxdeg=-1, model=model))
    end
    shortP = DF.projective_resolution(S1, OPT.ResolutionOptions(maxlen=0))
    shortI = DF.injective_resolution(S2, OPT.ResolutionOptions(maxlen=0))
    shortR = DF.projective_resolution(R2, OPT.ResolutionOptions(maxlen=0))
    @test_throws ArgumentError DF.Ext(shortP, P1)
    @test_throws ArgumentError DF.Ext(shortP, P1; maxdeg=0)
    @test_throws ArgumentError DF.ExtInjective(P1, shortI)
    @test_throws ArgumentError DF.ExtInjective(P1, shortI; maxdeg=0)
    for (model, res) in ((:first, shortR), (:second, shortP))
        @test_throws ArgumentError DF.Tor(R2, S1, OPT.DerivedFunctorOptions(maxdeg=0, model=model); res=res)
    end
    for (model, res) in ((:first, resR), (:second, resP))
        @test_throws ArgumentError DF.Tor(R2, S1, OPT.DerivedFunctorOptions(maxdeg=3, model=model); res=res)
    end
end

@testset "Derived degree windows survive cache reuse and reset" begin
    field = CM.QQField()
    K = CM.coeff_type(field)
    P = chain_poset(2)
    Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)); check=false)
    interval(Q, u, v) = IR.pmodule_from_fringe(one_by_one_fringe(
        Q, FF.principal_upset(Q, u), FF.principal_downset(Q, v);
        scalar=one(K), field=field))
    S1, S2, R2 = interval(P, 1, 1), interval(P, 2, 2), interval(Pop, 2, 2)
    for model in (:projective, :injective, :unified)
        cache = CM.ResolutionCache()
        @test isempty(cache.ext_projective) && isempty(cache.ext_injective) && isempty(cache.ext_unified)
        small = OPT.DerivedFunctorOptions(maxdeg=0, model=model)
        large = OPT.DerivedFunctorOptions(maxdeg=2, model=model)
        E0 = DF.Ext(S1, S2, small; cache=cache)
        @test DF.Ext(S1, S2, small; cache=cache) === E0
        E2 = DF.Ext(S1, S2, large; cache=cache)
        @test E2 !== E0
        @test DF.degree_range(E0) == 0:0
        @test DF.degree_range(E2) == 0:2
        @test [DF.dim(E2, t) for t in 0:2] == [0, 1, 0]
        @test DF.dim(E0, 0) == 0
        CM._clear_resolution_cache!(cache)
        @test isempty(cache.ext_projective) && isempty(cache.ext_injective) && isempty(cache.ext_unified)
        Enew = DF.Ext(S1, S2, small; cache=cache)
        @test Enew !== E0
        @test DF.dim(Enew, 0) == 0
    end
    for model in (:first, :second)
        cache = CM.ResolutionCache()
        @test isempty(cache.tor_first) && isempty(cache.tor_second)
        small = OPT.DerivedFunctorOptions(maxdeg=0, model=model)
        large = OPT.DerivedFunctorOptions(maxdeg=2, model=model)
        T0 = DF.Tor(R2, S1, small; cache=cache)
        @test DF.Tor(R2, S1, small; cache=cache) === T0
        T2 = DF.Tor(R2, S1, large; cache=cache)
        @test T2 !== T0
        @test DF.degree_range(T0) == 0:0
        @test DF.degree_range(T2) == 0:2
        @test [DF.dim(T2, s) for s in 0:2] == [0, 1, 0]
        @test DF.dim(T0, 0) == 0
        CM._clear_resolution_cache!(cache)
        @test isempty(cache.tor_first) && isempty(cache.tor_second)
        Tnew = DF.Tor(R2, S1, small; cache=cache)
        @test Tnew !== T0
        @test DF.dim(Tnew, 0) == 0
    end
end

@testset "A12 module inspection preserves stored data" begin
    n = 4096
    field = CM.F3()
    K = CM.coeff_type(field)
    P = FF.ProductOfChainsPoset((n,))
    # Zero structure maps with stalk dimensions repeating 0,1,2,3 give a
    # valid representation with known total 6144 and identity morphism.
    stalks = [mod(i - 1, 4) for i in 1:n]
    M = MD.PModule{K}(P, stalks, Dict{Tuple{Int,Int},Matrix{K}}())
    f = MD.id_morphism(M)
    cache_counts = module_object -> Tuple(
        (name, length(getfield(module_object, name).values))
        for name in fieldnames(typeof(module_object))
        if getfield(module_object, name) isa CM._TaskLocalCache)
    before = cache_counts(M)
    for _ in 1:2
        dM = TOA.describe(M)
        df = TOA.describe(f)
        @test dM.vertices == n
        @test dM.total_dimension == 6144
        @test dM.maximum_stalk == 3
        @test dM.edge_count == 4095
        @test df.domain_total_dimension == 6144
        @test df.codomain_total_dimension == 6144
        @test df.nonzero_components == 3072
        @test occursin("total_dim=6144", sprint(show, M))
        @test occursin("nonzero_components=3072", sprint(show, f))
        @test occursin("max stalk dimension: 3", sprint(show, MIME"text/plain"(), M))
        @test occursin("domain total dimension: 6144", sprint(show, MIME"text/plain"(), f))
        @test cache_counts(M) == before
    end
    # Full dimensions explicitly return owned vectors. Passive summaries
    # expose only scalars, so they need no duplicate of either stalk vector.
    dims = TOA.dimensions(M)
    @test dims.stalks == stalks
    @test dims.stalks !== stalks
    dims.stalks[1] = 100
    @test MD.dim_at(M, 1) == 0
    TOA.dimensions(M)
    TOA.dimensions(f)
    TOA.describe(M)
    TOA.describe(f)
    module_dimensions_bytes = @allocated TOA.dimensions(M)
    module_summary_bytes = @allocated TOA.describe(M)
    morphism_dimensions_bytes = @allocated TOA.dimensions(f)
    morphism_summary_bytes = @allocated TOA.describe(f)
    @test module_summary_bytes + div(n * sizeof(Int), 2) < module_dimensions_bytes
    @test morphism_summary_bytes + n * sizeof(Int) < morphism_dimensions_bytes
    @test cache_counts(M) == before
end

@testset "Modules UX surface" begin
    field = CM.QQField()
    K = CM.coeff_type(field)
    P = chain_poset(2)
    edge = Dict((1, 2) => sparse([1], [1], [one(K)], 1, 1))
    M = MD.PModule{K}(P, [1, 1], edge)
    f = MD.PMorphism(M, M, [sparse([1], [1], [one(K)], 1, 1), sparse([1], [1], [one(K)], 1, 1)])

    @test MD.check_module(M).valid
    @test MD.check_morphism(f).valid
    @test TOA.check_module === MD.check_module
    @test TOA.check_morphism === MD.check_morphism
    @test TOA.dim_at === MD.dim_at
    @test TOA.structure_map === MD.structure_map
    @test TOA.component === MD.component
    @test TOA.support === MD.support
    @test TOA.support_dims === MD.support_dims
    @test TOA.check_module_data === MD.check_module_data
    @test TOA.check_morphism_data === MD.check_morphism_data

    mdims = TOA.dimensions(M)
    @test mdims.vertices == 2
    @test mdims.total == 2
    @test TOA.dim_at(M, 2) == 1
    @test TOA.dimensions(M, 1).stalk == 1
    @test TOA.describe(M).kind == :pmodule
    @test TOA.describe(f).kind == :pmorphism
    @test TOA.basis(M, 1) == CM.eye(field, 1)
    @test TOA.coordinates(M, 1, K[one(K)]) == K[one(K)]
    @test TOA.structure_map(M; source=1, target=2) == sparse([1], [1], [one(K)], 1, 1)
    @test TOA.component(f, 2) == sparse([1], [1], [one(K)], 1, 1)
    @test TOA.support(M) == [1, 2]
    @test TOA.nonzero_vertices(M) == [1, 2]
    @test TOA.support_dims(M) == (vertices=[1, 2], dims=[1, 1])
    @test occursin("Best practices", string(@doc MD.check_module))
    @test occursin("Best practices", string(@doc MD.check_morphism))
    @test occursin("functor `Q -> Vec_K`", string(@doc MD.PModule))
    @test occursin("morphism of modules", lowercase(string(@doc MD.PMorphism)))
    @test occursin("stalk-dimension query", string(@doc MD.dim_at))
    @test occursin("named-keyword companion", string(@doc MD.structure_map))
    @test occursin("one component map per vertex", string(@doc MD.check_morphism_data))
    @test occursin("dimension summaries", string(Base.Docs.doc(TOA.dimensions, Tuple{typeof(M)})))
    @test occursin("canonical basis", string(Base.Docs.doc(TOA.basis, Tuple{typeof(M),Int})))
    @test occursin("compact mathematical summary", string(Base.Docs.doc(TOA.describe, Tuple{typeof(M)})))
    @test occursin("identity coordinate convention", string(Base.Docs.doc(TOA.coordinates, Tuple{typeof(M),Int,Vector{K}})))
    @test occursin("PModule", sprint(show, MIME"text/plain"(), M))
    @test occursin("PMorphism", sprint(show, MIME"text/plain"(), f))

    Mbad = MD.PModule{K}(P, [1, 1], Dict((1, 2) => spzeros(K, 2, 1)); check_sizes=false)
    mreport = MD.check_module(Mbad)
    @test !mreport.valid
    @test any(occursin("expected map 1 <= 2", msg) for msg in mreport.issues)
    @test_throws ErrorException MD.check_module(Mbad; throw=true)
    mdata_bad = MD.check_module_data(P, [1, 1], Dict((1, 2) => spzeros(K, 2, 1)))
    @test !mdata_bad.valid
    @test any(occursin("expected map 1 <= 2", msg) for msg in mdata_bad.issues)
    @test_throws ErrorException MD.check_module_data(P, [1, 1], Dict((1, 2) => spzeros(K, 2, 1)); throw=true)

    fbad = MD.PMorphism{K,SparseMatrixCSC{K,Int}}(
        M, M, [spzeros(K, 1, 1), sparse([1], [1], [one(K)], 2, 1)]
    )
    freport = MD.check_morphism(fbad)
    @test !freport.valid
    @test any(occursin("component 2", msg) for msg in freport.issues)
    @test_throws ErrorException MD.check_morphism(fbad; throw=true)
    fdata_bad = MD.check_morphism_data(M, M, [spzeros(K, 1, 1), sparse([1], [1], [one(K)], 2, 1)])
    @test !fdata_bad.valid
    @test any(occursin("component 2", msg) for msg in fdata_bad.issues)
    @test_throws ErrorException MD.check_morphism_data(M, M, [spzeros(K, 1, 1), sparse([1], [1], [one(K)], 2, 1)]; throw=true)
end

@testset "A131 workflow boundaries preserve maps and representatives" begin
    # M = S_1^2 + S_2^2 on a two-vertex chain. Its endomorphism space has
    # dimension 8, and Ext^1(M,M) has dimension 4 over every tested field.
    for field in FIELDS_FULL
        K = CM.coeff_type(field)
        sc = CM.SessionCache()
        for P in (FF.FinitePoset(Bool[1 1; 0 1]), FF.ProductOfChainsPoset((2,)))
            M = MD.PModule{K}(P, [2,2], Dict((1,2) => zeros(K,2,2)))
            for cache in (nothing, :auto, sc)
                H = TamerOp.hom(M, M; cache=cache)
                maps = DF.basis(H)
                @test DF.dim(H) == length(maps) == 8
                @test all(f -> MD.check_morphism(f; throw=true).valid, maps)
                for model in (:projective, :injective, :unified)
                    E = TamerOp.ext(M, M; maxdeg=1, model=model, cache=cache)
                    @test [DF.dim(E,t) for t in 0:1] == [8,4]
                    c = K[CM.coerce(field,x) for x in (1,0,1,1)]
                    z = DF.representative(E, 1, c)
                    @test DF.coordinates(E, 1, z) == c
                    @test_throws ArgumentError DF.dim(E, 2)
                end
            end
        end
        empty!(sc)
    end
end

@testset "Derived functors across fields (A2)" begin
    P = chain_poset(2)
    U1 = FF.principal_upset(P, 1)
    D1 = FF.principal_downset(P, 1)
    U2 = FF.principal_upset(P, 2)
    D2 = FF.principal_downset(P, 2)

    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        S1 = one_by_one_fringe(P, U1, D1; scalar=one(K), field=field)
        S2 = one_by_one_fringe(P, U2, D2; scalar=one(K), field=field)

        ext12 = DF.ext_dimensions_via_indicator_resolutions(S1, S2; maxlen=3)
        ext21 = DF.ext_dimensions_via_indicator_resolutions(S2, S1; maxlen=3)
        ext11 = DF.ext_dimensions_via_indicator_resolutions(S1, S1; maxlen=3)
        ext22 = DF.ext_dimensions_via_indicator_resolutions(S2, S2; maxlen=3)

        @test [get(ext12, t, 0) for t in 0:3] == [0, 1, 0, 0]
        @test [get(ext21, t, 0) for t in 0:3] == [0, 0, 0, 0]
        @test [get(ext11, t, 0) for t in 0:3] == [1, 0, 0, 0]
        @test [get(ext22, t, 0) for t in 0:3] == [1, 0, 0, 0]
        @test get(ext12, 0, 0) == FF.hom_dimension(S1, S2)
        @test get(ext21, 0, 0) == FF.hom_dimension(S2, S1)
        @test get(ext11, 0, 0) == FF.hom_dimension(S1, S1)
        @test get(ext22, 0, 0) == FF.hom_dimension(S2, S2)
    end
end

@testset "Resolution threading parity" begin
    if Threads.nthreads() > 1
        P = chain_poset(3)
        U = FF.principal_upset(P, 2)
        D = FF.principal_downset(P, 2)
        FQ = CM.QQField()
        H = one_by_one_fringe(P, U, D; scalar=CM.coerce(FQ, 1), field=FQ)
        M = IR.pmodule_from_fringe(H)
        res = TO.ResolutionOptions(maxlen=2)

        R_serial = DF.projective_resolution(M, res; threads=false)
        R_thread = DF.projective_resolution(M, res; threads=true)
        @test R_thread.gens == R_serial.gens
        @test R_thread.d_mat == R_serial.d_mat

        E_serial = DF.injective_resolution(M, res; threads=false)
        E_thread = DF.injective_resolution(M, res; threads=true)
        @test E_thread.gens == E_serial.gens
        @test length(E_thread.d_mor) == length(E_serial.d_mor)
        for i in eachindex(E_thread.d_mor)
            @test E_thread.d_mor[i].comps == E_serial.d_mor[i].comps
        end
    end
end

@testset "Indicator Hom differentials and cache reuse" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        P = diamond_poset()
        U0, D0 = FF.principal_upset(P, 1), FF.principal_downset(P, 4)
        U1 = FF.Upset(P, BitVector([0, 1, 1, 1]))
        D1 = FF.Downset(P, BitVector([1, 1, 1, 0]))
        up(us) = TamerOp.IndicatorTypes.UpsetPresentation(P, us, FF.Upset[],
            spzeros(K, 0, length(us)), nothing)
        down(ds) = TamerOp.IndicatorTypes.DownsetCopresentation(P, ds, FF.Downset[],
            spzeros(K, 0, length(ds)), nothing)
        F, E = [up([U0, U0]), up([U1])], [down([D0]), down([D1, D1])]
        x, z = one(K), zero(K)
        dF, dE = [sparse([x -x])], [sparse(reshape([x, -x], 2, 1))]

        # U1 meets D1 at two incomparable vertices. Restriction copies the
        # value to both vertices, once for each copy of D1. The diagonal of
        # degree one starts with (0,1), where precomposition changes sign.
        v00 = [x z; z x; -x z; z -x]
        v10 = reshape([x, x, -x, -x], 4, 1)
        h00 = [x -x]
        h01 = [-x x z z; -x x z z; z z -x x; z z -x x]
        expected = [vcat(v00, h00), hcat(h01, v10)]
        for threads in (false, true)
            dc = DF.ExtDoubleComplex(F, dF, E, dE; threads)
            @test CC.check_bicomplex(dc).valid
            @test dc.dims == [2 4; 1 4]
            @test dc.dv[1,1] == v00
            @test dc.dv[2,1] == v10
            @test dc.dh[1,1] == h00
            @test dc.dh[1,2] == h01
            tot = CC.total_complex(dc)
            @test tot.dims == [2, 5, 4]
            @test tot.d == expected
            @test HE.build_hom_tot_complex(F, dF, E, dE; threads) == (tot.dims, tot.d)
            first_two = HE._hom_total(F, dF, E, dE, 1; threads)
            @test first_two.dims == [2, 5]
            @test first_two.d == expected[1:1]
        end

        cache = CM.ResolutionCache()
        @test isempty(cache.hom_bicomplex)
        original = DF.ExtDoubleComplex(F, dF, E, dE; cache)
        @test length(cache.hom_bicomplex) == 1
        @test DF.ExtDoubleComplex(F, dF, E, dE; cache).dh === original.dh
        # Negation is invisible in characteristic two, so also change the support.
        for (df, de) in (([-dF[1]], dE), (dF, [-dE[1]]),
                         ([sparse([x z])], dE), (dF, [sparse(reshape([z, x], 2, 1))]))
            fresh = DF.ExtDoubleComplex(F, df, E, de)
            reused = DF.ExtDoubleComplex(F, df, E, de; cache)
            @test reused.dh == fresh.dh
            @test reused.dv == fresh.dv
        end
        # The same vectors can be used to supply a different set of input
        # matrices. A stored zero must have the same effect as an absent entry.
        dF[1][1,2] = z
        @test DF.ExtDoubleComplex(F, dF, E, dE; cache).dh[1,1] == [x z]
        dF[1][1,2] = -x
        dE[1][1,1] = z
        @test DF.ExtDoubleComplex(F, dF, E, dE; cache).dv[2,1] == reshape([z, z, -x, -x], 4, 1)
        dE[1][1,1] = x
        F[2].U0[1] = FF.principal_upset(P, 2)
        @test DF.ExtDoubleComplex(F, dF, E, dE; cache).dims == [2 4; 1 2]
        F[2].U0[1] = U1
        @test DF.ExtDoubleComplex(F, dF, E, dE; cache) === original
        @test original.dh[1,2] == h01
        @test original.dv[2,1] == v10
        @test_throws ArgumentError DF.ExtDoubleComplex(F, empty(dF), E, dE; cache)
        @test_throws DimensionMismatch DF.ExtDoubleComplex(F, [spzeros(K, 2, 1)], E, dE; cache)
        @test_throws DimensionMismatch HE.build_hom_tot_complex(F, dF, E, [spzeros(K, 1, 2)])
        CM._clear_resolution_cache!(cache)
        @test isempty(cache.hom_bicomplex)
        @test DF.ExtDoubleComplex(F, dF, E, dE; cache) !== original

        # Truncating both resolutions at degree one certifies only Hom.
        # Dropping the outgoing map would incorrectly give dimension one.
        S1 = _derived_window_interval(P, 1, 1, field)
        S4 = _derived_window_interval(P, 4, 4, field)
        for limit in (1, 2)
            pair = IR.IndicatorResolutionsResult(IR.upset_resolution(S1; maxlen=limit),
                                                  IR.downset_resolution(S4; maxlen=limit))
            oracle = limit == 1 ? Dict(0 => 0) : Dict(t => Int(t == 2) for t in 0:4)
            for threads in (false, true)
                @test HE.ext_dims_via_resolutions(pair; threads) == oracle
                @test HE.ext_dims_via_resolutions(pair...; threads) == oracle
            end
        end
    end
end

@testset "Derived assembly parity + allocation guards" begin
    field = CM.QQField()
    K = CM.coeff_type(field)
    P = chain_poset(3)

    M = IR.pmodule_from_fringe(
        one_by_one_fringe(P, FF.principal_upset(P, 2), FF.principal_downset(P, 3); scalar=one(K), field=field)
    )
    N = IR.pmodule_from_fringe(
        one_by_one_fringe(P, FF.principal_upset(P, 3), FF.principal_downset(P, 3); scalar=one(K), field=field)
    )

    DC_ext_s = DF.ExtDoubleComplex(M, N; maxlen=2, threads=false)
    if Threads.nthreads() > 1
        DC_ext_t = DF.ExtDoubleComplex(M, N; maxlen=2, threads=true)
        @test DC_ext_t.dims == DC_ext_s.dims
        @test DC_ext_t.dv == DC_ext_s.dv
        @test DC_ext_t.dh == DC_ext_s.dh
    end

    Rop = MD.pointwise_dual(M)
    DC_tor_s = DF.TorDoubleComplex(Rop, N; maxlen=2, threads=false)
    if Threads.nthreads() > 1
        DC_tor_t = DF.TorDoubleComplex(Rop, N; maxlen=2, threads=true)
        @test DC_tor_t.dims == DC_tor_s.dims
        @test DC_tor_t.dv == DC_tor_s.dv
        @test DC_tor_t.dh == DC_tor_s.dh
    end

    # Warm + allocation budgets on fixed tiny fixtures.
    DF.ExtDoubleComplex(M, N; maxlen=2, threads=false)
    alloc_extdc = @allocated DF.ExtDoubleComplex(M, N; maxlen=2, threads=false)
    @test alloc_extdc < 60_000_000

    DF.TorDoubleComplex(Rop, N; maxlen=2, threads=false)
    alloc_tordc = @allocated DF.TorDoubleComplex(Rop, N; maxlen=2, threads=false)
    @test alloc_tordc < 60_000_000

    Hm = one_by_one_fringe(P, FF.principal_upset(P, 2), FF.principal_downset(P, 3); scalar=one(K), field=field)
    Hn = one_by_one_fringe(P, FF.principal_upset(P, 3), FF.principal_downset(P, 3); scalar=one(K), field=field)
    DF.ext_dimensions_via_indicator_resolutions(Hm, Hn; maxlen=2, verify=false)
    alloc_extdims = @allocated DF.ext_dimensions_via_indicator_resolutions(Hm, Hn; maxlen=2, verify=false)
    @test alloc_extdims < 80_000_000

    cache = CM.ResolutionCache()
    Fcache, dFcache = IR.upset_resolution(M; maxlen=2)
    Ecache, dEcache = IR.downset_resolution(N; maxlen=2)
    hom_data_1 = DF.HomExtEngine.build_hom_bicomplex_data(Fcache, dFcache, Ecache, dEcache; threads=false, cache=cache)
    hom_data_2 = DF.HomExtEngine.build_hom_bicomplex_data(Fcache, dFcache, Ecache, dEcache; threads=false, cache=cache)
    @test hom_data_2 === hom_data_1

    DC_ext_cache_1 = DF.ExtDoubleComplex(M, N; maxlen=2, threads=false, cache=cache)
    DC_ext_cache_2 = DF.ExtDoubleComplex(M, N; maxlen=2, threads=false, cache=cache)
    @test DC_ext_cache_2 === DC_ext_cache_1

    DC_tor_cache_1 = DF.TorDoubleComplex(Rop, N; maxlen=2, threads=false, cache=cache)
    DC_tor_cache_2 = DF.TorDoubleComplex(Rop, N; maxlen=2, threads=false, cache=cache)
    @test DC_tor_cache_2 === DC_tor_cache_1
end

@testset "Ext/Tor core threaded parity" begin
    if Threads.nthreads() > 1
        field = CM.QQField()
        K = CM.coeff_type(field)

        P = chain_poset(3)
        Hm = one_by_one_fringe(P, FF.principal_upset(P, 1), FF.principal_downset(P, 2); scalar=one(K), field=field)
        Hn = one_by_one_fringe(P, FF.principal_upset(P, 2), FF.principal_downset(P, 3); scalar=one(K), field=field)
        M = IR.pmodule_from_fringe(Hm)
        N = IR.pmodule_from_fringe(Hn)

        resM = DF.projective_resolution(M, TO.ResolutionOptions(maxlen=3); threads=false)
        E_serial = DF.Ext(resM, N; threads=false)
        E_thread = DF.Ext(resM, N; threads=true)
        @test E_thread.complex.d == E_serial.complex.d
        @test [DF.dim(E_thread, t) for t in 0:2] == [DF.dim(E_serial, t) for t in 0:2]

        Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)); check=false)
        RopH = one_by_one_fringe(Pop, FF.principal_upset(Pop, 2), FF.principal_downset(Pop, 2), one(K); field=field)
        LH = one_by_one_fringe(P, FF.principal_upset(P, 1), FF.principal_downset(P, 1), one(K); field=field)
        Rop = IR.pmodule_from_fringe(RopH)
        L = IR.pmodule_from_fringe(LH)

        resR = DF.projective_resolution(Rop, TO.ResolutionOptions(maxlen=3); threads=false)
        T_serial = DF.ExtTorSpaces._tor_from_resolution(DF.TorSpace{K}, resR, L, 2; threads=false)
        T_thread = DF.ExtTorSpaces._tor_from_resolution(DF.TorSpace{K}, resR, L, 2; threads=true)
        @test T_thread.bd == T_serial.bd
        @test [DF.dim(T_thread, s) for s in 0:2] == [DF.dim(T_serial, s) for s in 0:2]
    end
end

@testset "Ext resolution parity" begin
    field = CM.QQField()
    K = CM.coeff_type(field)
    P = chain_poset(3)

    Hm = one_by_one_fringe(P, FF.principal_upset(P, 1), FF.principal_downset(P, 2), one(K); field=field)
    Hn = one_by_one_fringe(P, FF.principal_upset(P, 2), FF.principal_downset(P, 3), one(K); field=field)
    M = IR.pmodule_from_fringe(Hm)
    N = IR.pmodule_from_fringe(Hn)

    resM = DF.projective_resolution(M, TO.ResolutionOptions(maxlen=3); threads=false)
    E_from_res = DF.Ext(resM, N; threads=false)
    E_projective = DF.Ext(M, N, TO.DerivedFunctorOptions(maxdeg=2, model=:projective))
    @test [DF.dim(E_from_res, t) for t in 0:2] == [DF.dim(E_projective, t) for t in 0:2]

    resN = DF.injective_resolution(N, TO.ResolutionOptions(maxlen=3); threads=false)
    Einj_from_res = DF.ExtInjective(M, resN; threads=false)
    Einj_direct = DF.ExtInjective(M, N, TO.DerivedFunctorOptions(maxdeg=2, model=:injective))
    @test [DF.dim(Einj_from_res, t) for t in 0:2] == [DF.dim(Einj_direct, t) for t in 0:2]
end

@testset "Resolution cache plumbing" begin
    P, S1, S2 = simple_modules_chain2()
    field = S1.field
    opts = TO.ResolutionOptions(maxlen=2)
    cache = CM.ResolutionCache()

    RP1 = DF.projective_resolution(S1, opts; cache=cache)
    @test cache.projective_primary_type === nothing
    RP2 = DF.projective_resolution(S1, opts; cache=cache)
    @test RP1 === RP2
    @test cache.projective_primary_type === nothing
    RP3 = DF.projective_resolution(S1, opts; cache=cache)
    @test RP3 === RP1
    @test cache.projective_primary_type === typeof(RP1)
    other_pkey = CM._resolution_key2(S2, 7)
    @test DF.Resolutions._cache_projective_store!(cache, other_pkey, 17) == 17
    @test DF.Resolutions._cache_projective_get(cache, other_pkey, Int) == 17

    RI1 = DF.injective_resolution(S1, opts; cache=cache)
    @test cache.injective_primary_type === nothing
    RI2 = DF.injective_resolution(S1, opts; cache=cache)
    @test RI1 === RI2
    @test cache.injective_primary_type === nothing
    RI3 = DF.injective_resolution(S1, opts; cache=cache)
    @test RI3 === RI1
    @test cache.injective_primary_type === typeof(RI1)
    other_ikey = CM._resolution_key2(S2, 9)
    @test DF.Resolutions._cache_injective_store!(cache, other_ikey, 23) == 23
    @test DF.Resolutions._cache_injective_get(cache, other_ikey, Int) == 23

    M = IR.pmodule_from_fringe(S1)
    N = IR.pmodule_from_fringe(S2)
    df_proj = TO.DerivedFunctorOptions(maxdeg=2, model=:projective)
    df_inj = TO.DerivedFunctorOptions(maxdeg=2, model=:injective)
    df_uni = TO.DerivedFunctorOptions(maxdeg=2, model=:unified, canon=:projective)
    EP1 = DF.Ext(M, N, df_proj; cache=cache)
    EP2 = DF.Ext(M, N, df_proj; cache=cache)
    @test EP1 === EP2
    EI1 = DF.Ext(M, N, df_inj; cache=cache)
    EI2 = DF.Ext(M, N, df_inj; cache=cache)
    @test EI1 === EI2
    EU1 = DF.Ext(M, N, df_uni; cache=cache)
    EU2 = DF.Ext(M, N, df_uni; cache=cache)
    @test EU1 === EU2
    cmp = getfield(EU1, :comparison)
    @test all(isnothing, cmp.P2I)
    @test all(isnothing, cmp.I2P)
    _ = DF.comparison_isomorphism(EU1, 1; from=:projective, to=:injective)
    @test cmp.P2I[2] !== nothing
    @test cmp.I2P[2] !== nothing
    @test cmp.P2I[1] === nothing
    @test cmp.I2P[1] === nothing
    @test !cmp.complete

    Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)); check=false)
    Uop = FF.principal_upset(Pop, 2)
    Dop = FF.principal_downset(Pop, 2)
    Hop = one_by_one_fringe(Pop, Uop, Dop; scalar=CM.coerce(S1.field, 1), field=S1.field)
    Rop = IR.pmodule_from_fringe(Hop)
    df_tor_first = TO.DerivedFunctorOptions(maxdeg=2, model=:first)
    df_tor_second = TO.DerivedFunctorOptions(maxdeg=2, model=:second)
    TF1 = DF.Tor(Rop, M, df_tor_first; cache=cache)
    TF2 = DF.Tor(Rop, M, df_tor_first; cache=cache)
    @test TF1 === TF2
    TS1 = DF.Tor(Rop, M, df_tor_second; cache=cache)
    TS2 = DF.Tor(Rop, M, df_tor_second; cache=cache)
    @test TS1 === TS2

    DCE1 = DF.ExtDoubleComplex(M, N; maxlen=2, threads=false, cache=cache)
    DCE2 = DF.ExtDoubleComplex(M, N; maxlen=2, threads=false, cache=cache)
    @test DCE1 === DCE2
    DCT1 = DF.TorDoubleComplex(Rop, M; maxlen=2, threads=false, cache=cache)
    DCT2 = DF.TorDoubleComplex(Rop, M; maxlen=2, threads=false, cache=cache)
    @test DCT1 === DCT2

    T1 = IR.indicator_resolutions(S1, S2; maxlen=2, cache=cache)
    T2 = IR.indicator_resolutions(S1, S2; maxlen=2, cache=cache)
    @test T1 === T2

    CM._clear_resolution_cache!(cache)
    @test cache.projective_primary_type === typeof(RP1)
    @test isempty(cache.projective_primary)
    @test cache.injective_primary_type === typeof(RI1)
    @test isempty(cache.injective_primary)
    @test cache.indicator_primary_type === nothing
    @test isempty(cache.ext_projective)
    @test isempty(cache.ext_injective)
    @test isempty(cache.ext_unified)
    @test isempty(cache.tor_first)
    @test isempty(cache.tor_second)
    @test isempty(cache.hom_bicomplex)
    @test isempty(cache.ext_doublecomplex)
    @test isempty(cache.tor_doublecomplex)

    sc = CM.SessionCache()

    enc = RES.EncodingResult(P, M, nothing; H=S1, opts=OPT.EncodingOptions(field=S1.field), backend=:test)
    WR1 = TO.resolve(enc; kind=:projective, opts=opts, cache=sc)
    WR2 = TO.resolve(enc; kind=:projective, opts=opts, cache=sc)
    @test WR1.res === WR2.res

    # Workflow-level ext/tor should reuse cached resolutions automatically.
    N = IR.pmodule_from_fringe(S2)
    encN = RES.EncodingResult(P, N, nothing; H=S2, opts=OPT.EncodingOptions(field=S2.field), backend=:test)
    E1 = TO.ext(enc, encN; maxdeg=2, model=:projective, cache=sc)
    E2 = TO.ext(enc, encN; maxdeg=2, model=:projective, cache=sc)
    @test E1.res === E2.res
    H1 = TO.hom(enc, encN; cache=sc)
    H2 = TO.hom(enc, encN; cache=sc)
    @test DF.dim(H1) == DF.dim(H2)
    d_fast_h = TO.hom_dimension(enc, encN; cache=sc)
    @test d_fast_h == DF.dim(H1)
    Epm1 = TO.ext(enc.M, encN.M; maxdeg=2, model=:projective, cache=sc)
    Epm2 = TO.ext(enc.M, encN.M; maxdeg=2, model=:projective, cache=sc)
    @test Epm1.res === Epm2.res
    Hpm1 = TO.hom(enc.M, encN.M; cache=sc)
    Hpm2 = TO.hom(enc.M, encN.M; cache=sc)
    @test DF.dim(Hpm1) == DF.dim(Hpm2)
    @test_throws MethodError TO.hom(enc, encN.M; cache=sc)
    @test_throws MethodError TO.hom(enc.M, encN; cache=sc)
    @test_throws MethodError TO.ext(enc, encN.M; maxdeg=2, model=:projective, cache=sc)

    C0 = TO.ModuleCochainComplex([enc.M], TO.PMorphism[]; tmin=0, check=true)
    encC0 = RES.EncodedComplexResult(P, C0, nothing)
    RH1 = TO.rhom(C0, encN.M; cache=sc)
    RH2 = TO.rhom(C0, encN.M; cache=sc)
    RH3 = TO.rhom(encC0, encN.M; cache=sc)
    @test RH1.tmin == RH2.tmin
    @test RH1.tmax == RH2.tmax
    @test length(RH1.d) == length(RH2.d)
    @test RH3.tmin == RH1.tmin
    @test RH3.tmax == RH1.tmax
    @test length(RH3.d) == length(RH1.d)
    HX1 = TO.hyperext(C0, encN.M; maxlen=2, cache=sc)
    HX2 = TO.hyperext(C0, encN.M; maxlen=2, cache=sc)
    HX3 = TO.hyperext(encC0, encN.M; maxlen=2, cache=sc)
    @test DF.dim(HX1, 0) == DF.dim(HX2, 0)
    @test DF.dim(HX3, 0) == DF.dim(HX1, 0)
    @test_throws MethodError TO.rhom(C0, encN; cache=sc)
    @test_throws MethodError TO.hyperext(C0, encN; maxlen=2, cache=sc)
    @test_throws MethodError TO.hyperext(C0, encN.M; maxdeg=2, cache=sc)
    @test_throws MethodError TO.hyperext(encC0, encN.M; maxdeg=2, cache=sc)

    encRop = RES.EncodingResult(Pop, Rop, nothing; H=Hop, opts=OPT.EncodingOptions(field=Hop.field), backend=:test)
    @test_throws ErrorException TO.hom_dimension(enc, encRop; cache=sc)

    T1 = TO.tor(encRop, enc; maxdeg=2, model=:first, cache=sc)
    T2 = TO.tor(encRop, enc; maxdeg=2, model=:first, cache=sc)
    @test T1.resRop === T2.resRop

    T3 = TO.tor(encRop, enc; maxdeg=2, model=:second, cache=sc)
    T4 = TO.tor(encRop, enc; maxdeg=2, model=:second, cache=sc)
    @test T3.resL === T4.resL
    Tpm1 = TO.tor(encRop.M, enc.M; maxdeg=2, model=:first, cache=sc)
    Tpm2 = TO.tor(encRop.M, enc.M; maxdeg=2, model=:first, cache=sc)
    @test Tpm1.resRop === Tpm2.resRop
    DT1 = TO.derived_tensor(encRop, C0)
    DT2 = TO.derived_tensor(encRop, encC0)
    @test CC.describe(DT2).degree_range == CC.describe(DT1).degree_range
    HT1 = TO.hypertor(encRop, C0; maxlen=2)
    HT2 = TO.hypertor(encRop, encC0; maxlen=2)
    @test DF.dim(HT2, 0) == DF.dim(HT1, 0)
    HTmodule = TO.hypertor(encRop.M, C0; maxlen=2)
    @test DF.dim(HTmodule, 0) == DF.dim(HT1, 0)
    @test_throws MethodError TO.hypertor(encRop.M, C0; maxdeg=0)
    @test_throws MethodError TO.hypertor(encRop, C0; maxdeg=2)
    @test_throws MethodError TO.hypertor(encRop, encC0; maxdeg=2)
    @test_throws MethodError TO.tor(encRop, enc.M; maxdeg=2, model=:first, cache=sc)
    @test_throws MethodError TO.tor(encRop.M, enc; maxdeg=2, model=:first, cache=sc)

    # hom_dimension should cache computed fringes when enc.H is absent.
    enc_noH = RES.EncodingResult(P, M, nothing; H=nothing, opts=OPT.EncodingOptions(field=S1.field), backend=:test)
    encN_noH = RES.EncodingResult(P, N, nothing; H=nothing, opts=OPT.EncodingOptions(field=S2.field), backend=:test)
    ec = CM._workflow_encoding_cache(sc)
    g0 = length(ec.geometry)
    d1 = TO.hom_dimension(enc_noH, encN_noH; cache=sc)
    g1 = length(ec.geometry)
    d2 = TO.hom_dimension(enc_noH, encN_noH; cache=sc)
    g2 = length(ec.geometry)
    @test d1 == d2
    @test d1 == DF.dim(TO.hom(enc_noH, encN_noH; cache=sc))
    @test g1 >= g0 + 2
    @test g2 == g1

    CM._clear_resolution_cache!(cache)
    RP3 = DF.projective_resolution(S1, opts; cache=cache)
    @test RP3 !== RP1

    WRS1 = TO.resolve(enc; kind=:projective, opts=opts, cache=sc)
    WRS2 = TO.resolve(enc; kind=:projective, opts=opts, cache=sc)
    @test WRS1.res === WRS2.res

    ES1 = TO.ext(enc, encN; maxdeg=2, model=:projective, cache=sc)
    ES2 = TO.ext(enc, encN; maxdeg=2, model=:projective, cache=sc)
    @test ES1.res === ES2.res

    TS1 = TO.tor(encRop, enc; maxdeg=2, model=:first, cache=sc)
    TS2 = TO.tor(encRop, enc; maxdeg=2, model=:first, cache=sc)
    @test TS1.resRop === TS2.resRop

    # Module cache keys include field identity: changing field should route to a
    # different module cache bucket.
    mc1 = CM._module_cache!(sc, enc.M)
    mc2 = CM._module_cache!(sc, enc.M)
    @test mc1 === mc2
    enc_f2 = CM.change_field(enc, CM.F2())
    mc3 = CM._module_cache!(sc, enc_f2.M)
    @test mc3 !== mc1

    CM._clear_session_cache!(sc)
    WRS3 = TO.resolve(enc; kind=:projective, opts=opts, cache=sc)
    @test WRS3.res !== WRS1.res
    @test_throws ErrorException TO.resolve(enc; kind=:proj, opts=opts, cache=sc)
    @test_throws ErrorException TO.resolve(enc; kind=:inj, opts=opts, cache=sc)
end

@testset "A13 result provenance and coefficient-change correctness" begin
    @test TamerOp.provenance === RES.provenance
    @test TOA.provenance === RES.provenance
    for field in (CM.QQField(), CM.F2(), CM.F3(), CM.Fp(5))
        K = CM.coeff_type(field)
        P = FF.FinitePoset(reshape(Bool[1], 1, 1))
        M = MD.PModule{K}(P, [1], Dict{Tuple{Int,Int},Matrix{K}}())
        enc = RES.EncodingResult(P, M, nothing; backend=:test)
        @test RES.result_summary(enc).field == field
        @test RES.encoding_poset(enc) === P
        @test CM.change_field(enc, field) === enc
        inv = RES.InvariantResult(enc, :custom, [1];
            opts=OPT.InvariantOptions(box=([1], [2])), meta=(parameters=(method=:provided,),))
        ip = RES.provenance(inv)
        @test ip.field == field && ip.base_poset === P
        @test ip.source.field == field
        @test ip.source.base_poset === P
        @test ip.query.box == ([1], [2])
        @test ip.query.parameters.method == :provided
        @test ip.evaluation_window == :not_recorded
        @test CM.change_field(inv, field) === inv
        other = field == CM.F2() ? CM.QQField() : CM.F2()
        @test_throws ArgumentError CM.change_field(inv, other)
        res = TamerOp.Workflow.resolve(enc; opts=OPT.ResolutionOptions(maxlen=1))
        @test RES.provenance(res).field == field
        @test RES.provenance(res).base_poset === P
        @test RES.provenance(res).ambient_identification == :not_asserted
        @test CM.change_field(res, field) === res
        @test_throws ArgumentError CM.change_field(res, other)
        identity_map = EN.EncodingMap(P, P, [1])
        restricted = TamerOp.restriction(identity_map, enc; cache=nothing)
        rp = RES.provenance(restricted)
        @test rp.source == ip.source
        @test rp.degree === nothing
        @test rp.window == rp.orientation == :not_applicable
        @test rp.reconstruction == :none
        for (operation, convention) in ((TamerOp.derived_pushforward_left, :homological),
                                        (TamerOp.derived_pushforward_right, :cohomological))
            translated = operation(identity_map, enc;
                opts=OPT.DerivedFunctorOptions(maxdeg=1), cache=nothing)
            @test [RES.provenance(x).degree for x in translated] == [0, 1]
            @test [RES.provenance(x).degree_convention for x in translated] == [convention, convention]
            @test all(x -> RES.provenance(x).source.base_poset === P,translated)
            @test [RES.translated_module(x).dims for x in translated] == [[1], [0]]
        end
    end

    # The same integral differential has different homology in characteristic 2.
    # Copying its old dimensions and changing the field label is mathematically wrong.
    P = FF.FinitePoset(reshape(Bool[1], 1, 1))
    for (field, expected) in ((CM.QQField(), [0, 0]), (CM.F2(), [1, 1]))
        K = CM.coeff_type(field)
        C = CC.CochainComplex{K}(0, 1, [1, 1],
            [sparse(reshape(K[CM.coerce(field, 2)], 1, 1))])
        @test CC.cohomology_dims(C) == expected
        dims = RES.CohomologyDimsResult(P, [expected[1]], nothing; degree=0, field=field)
        @test RES.provenance(dims).field == field
        @test RES.provenance(dims).output == :dimension_function
        @test CM.change_field(dims, field) === dims
        @test_throws ArgumentError CM.change_field(dims, field == CM.F2() ? CM.QQField() : CM.F2())
    end
    M = MD.PModule{QQ}(P, [1], Dict{Tuple{Int,Int},Matrix{QQ}}())
    enc = RES.EncodingResult(P, M, nothing)
    changed = CM.change_field(enc, CM.F3())
    @test changed.opts.field == CM.F3()
    @test RES.result_summary(changed).field == CM.F3()
end

@testset "A13 A71 public encoding and refinement provenance" begin
    CO = TamerOp.ChangeOfPosets
    @test TOA.joint_encoding === CO.joint_encoding
    @test TOA.kan_unit === CO.kan_unit
    @test TOA.kan_counit === CO.kan_counit
    P = chain_poset(2)
    Q = chain_poset(3)
    left = EN.EncodingMap(Q, P, [1, 1, 2])
    right = EN.EncodingMap(Q, P, [1, 2, 2])
    joint = CO.joint_encoding(left, right)
    M = MD.PModule{QQ}(P, [1, 1], Dict((1, 2) => QQ[2;;]))
    A = RES.EncodingResult(P, M, left)
    B = RES.EncodingResult(P, M, right)
    unclassified = RES.EncodingResult(P, M, nothing)
    @test_throws ArgumentError TamerOp.common_refinement(unclassified, B, joint)
    @test_throws ArgumentError TamerOp.common_refinement(A, unclassified, joint)
    for cache in (nothing, CM.SessionCache())
        tr = TamerOp.common_refinement(A, B, joint; cache=cache)
        @test RES.provenance(tr).refinement == :realized_joint_image
        @test FF.nvertices(CO.common_poset(tr)) == 3
        pair = CO.translated_modules(tr)
        @test pair.left.dims == pair.right.dims == [1, 1, 1]
        # A repeated label gives the identity. The other cover acts by 2.
        @test MD.structure_map(pair.left; source=1, target=2) == QQ[1;;]
        @test MD.structure_map(pair.left; source=2, target=3) == QQ[2;;]
        @test MD.structure_map(pair.right; source=1, target=2) == QQ[2;;]
        @test MD.structure_map(pair.right; source=2, target=3) == QQ[1;;]
    end
    FZ = TamerOp.FlangeZn
    face = FZ.face(1, [false])
    flange = FZ.Flange{QQ}(1, [FZ.IndFlat(face, [0])], [FZ.IndInj(face, [1])], ones(QQ, 1, 1))
    native = TamerOp.encode(flange)
    coarse = TamerOp.coarsen(native)
    @test RES.result_summary(coarse).field == RES.result_summary(native).field
    @test FF.nvertices(coarse.P) <= FF.nvertices(native.P)
end

@testset "Tor boundary assembly parity" begin
    field = CM.QQField()
    K = CM.coeff_type(field)
    oneK = one(K)

    P = chain_poset(3)
    Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)); check=false)

    HL = FF.FringeModule{K}(
        P,
        [FF.principal_upset(P, 1), FF.principal_upset(P, 2)],
        [FF.principal_downset(P, 2), FF.principal_downset(P, 3)],
        sparse([1, 2, 1], [1, 1, 2], [oneK, oneK, oneK], 2, 2)
    )
    HRop = FF.FringeModule{K}(
        Pop,
        [FF.principal_upset(Pop, 2), FF.principal_upset(Pop, 3)],
        [FF.principal_downset(Pop, 1), FF.principal_downset(Pop, 2)],
        sparse([1, 2, 2], [1, 1, 2], [oneK, oneK, oneK], 2, 2)
    )

    L = IR.pmodule_from_fringe(HL)
    Rop = IR.pmodule_from_fringe(HRop)
    opts = TO.ResolutionOptions(maxlen=3)
    resRop = DF.projective_resolution(Rop, opts; threads=false)
    resL = DF.projective_resolution(L, opts; threads=false)
    df_first = TO.DerivedFunctorOptions(maxdeg=2, model=:first)
    df_second = TO.DerivedFunctorOptions(maxdeg=2, model=:second)

    # Assemble each nonzero coefficient separately in the prescribed summand
    # order. This reference does not use any batched map or block helpers.
    function boundary(M, res, s)
        sources, targets = res.gens[s+1], res.gens[s]
        B = zeros(K, sum(M.dims[targets]), sum(M.dims[sources]))
        col = 0
        for (i, u) in enumerate(sources)
            row = 0
            for (j, v) in enumerate(targets)
                c = res.d_mat[s][j, i]
                if !iszero(c)
                    B[row+1:row+M.dims[v], col+1:col+M.dims[u]] = c .* MD.map_leq(M, u, v)
                end
                row += M.dims[v]
            end
            col += M.dims[u]
        end
        return B
    end

    function check_tensor(R, M, right, left, lenR, lenL)
        DC = DF.TorDoubleComplex(R, M; maxlenR=lenR, maxlenL=lenL, threads=false)
        cache = CM.ResolutionCache()
        DC2 = DF.TorDoubleComplex(R, M; maxlenR=lenR, maxlenL=lenL, threads=true, cache)
        @test DC2 === DF.TorDoubleComplex(R, M; maxlenR=lenR, maxlenL=lenL, cache)
        @test DC2.dims == DC.dims
        @test DC2.dh == DC.dh
        @test DC2.dv == DC.dv
        # A resolution in cochain degrees -lenL:0 is also a hyper-Tor
        # input. It stores zero maps at the edges, including at length zero.
        MC = TO.ModuleComplexes
        C = MC.ModuleCochainComplex(-lenL, 0, left.Pmods[lenL+1:-1:1], left.d_mor[lenL:-1:1])
        hyper = MC.DerivedTensorComplex(R, C; maxlen=lenR, threads=true, check=true)
        @test hyper.DC.dims == DC.dims
        @test hyper.DC.dh[1:lenR, :] == DC.dh
        @test hyper.DC.dv[:, 1:lenL] == DC.dv
        for i in 1:lenR+1
            @test size(hyper.DC.dv[i, end]) == (0, DC.dims[i, end])
        end
        for j in 1:lenL+1
            @test size(hyper.DC.dh[end, j]) == (0, DC.dims[end, j])
        end
        for a in 0:lenR, b in 0:lenL
            i, j = lenR + 1 - a, lenL + 1 - b
            gens = right.gens[a+1]
            @test DC.dims[i,j] == sum(left.Pmods[b+1].dims[gens])
            if a > 0
                @test DC.dh[i,j] == boundary(left.Pmods[b+1], right, a)
            end
            if b > 0
                # Vertical differential is (-1)^a times the direct sum.
                V = zeros(K, DC.dims[i,j+1], DC.dims[i,j])
                r = c = 0
                for u in gens
                    A = left.d_mor[b].comps[u]
                    nr, nc = size(A)
                    V[r+1:r+nr,c+1:c+nc] = isodd(a) ? -A : A
                    r += nr
                    c += nc
                end
                @test DC.dv[i,j] == V
            end
            if a > 0 && b > 0
                @test iszero(DC.dv[i+1,j] * DC.dh[i,j] + DC.dh[i,j+1] * DC.dv[i,j])
            end
        end
    end

    for (options, res, fixed) in ((df_first, resRop, L), (df_second, resL, Rop))
        T = DF.Tor(Rop, L, options; res)
        @test T.bd == [boundary(fixed, res, s) for s in 1:3]
    end
    for (lenR, lenL) in ((2, 2), (0, 2), (2, 0), (0, 0))
        check_tensor(Rop, L, resRop, resL, lenR, lenL)
    end

    function _grid_poset(nx::Int, ny::Int)
        rel = falses(nx * ny, nx * ny)
        idx(ix, iy) = (iy - 1) * nx + ix
        for y1 in 1:ny, x1 in 1:nx
            i = idx(x1, y1)
            for y2 in y1:ny, x2 in x1:nx
                rel[i, idx(x2, y2)] = true
            end
        end
        return FF.FinitePoset(rel; check=false)
    end

    function _random_fringe(Q::FF.AbstractPoset, field::CM.AbstractCoeffField, seed::Integer)
        rng = MersenneTwister(Int(seed))
        Kloc = CM.coeff_type(field)
        n = FF.nvertices(Q)
        nups = 12
        ndowns = 12
        U = Vector{FF.Upset}(undef, nups)
        D = Vector{FF.Downset}(undef, ndowns)
        up_verts = Vector{Int}(undef, nups)
        down_verts = Vector{Int}(undef, ndowns)
        @inbounds for i in 1:nups
            up_verts[i] = rand(rng, 1:n)
            U[i] = FF.principal_upset(Q, up_verts[i])
        end
        @inbounds for j in 1:ndowns
            down_verts[j] = rand(rng, 1:n)
            D[j] = FF.principal_downset(Q, down_verts[j])
        end
        phi = zeros(Kloc, ndowns, nups)
        @inbounds for j in 1:ndowns, i in 1:nups
            FF.leq(Q, up_verts[i], down_verts[j]) || continue
            rand(rng) < 0.45 || continue
            v = rand(rng, -2:2)
            v == 0 && (v = 1)
            phi[j, i] = CM.coerce(field, v)
        end
        return FF.FringeModule{Kloc}(Q, U, D, phi)
    end

    Pm = _grid_poset(4, 4)
    Popm = FF.FinitePoset(transpose(FF.leq_matrix(Pm)); check=false)
    Lm = IR.pmodule_from_fringe(_random_fringe(Pm, field, 0xBEEF))
    Ropm = IR.pmodule_from_fringe(_random_fringe(Popm, field, 0xFACE))
    opts_m = TO.ResolutionOptions(maxlen=4)
    resRopm = DF.projective_resolution(Ropm, opts_m; threads=false)
    resLm = DF.projective_resolution(Lm, opts_m; threads=false)

    for (model, res, fixed) in ((:first, resRopm, Lm), (:second, resLm, Ropm))
        T = DF.Tor(Ropm, Lm, TO.DerivedFunctorOptions(maxdeg=3, model=model); res)
        @test T.bd == [boundary(fixed, res, s) for s in 1:4]
    end
    check_tensor(Ropm, Lm, resRopm, resLm, 3, 2)
end

@testset "HomSystemCache type stability" begin
    P, S1, S2 = simple_modules_chain2()
    M = IR.pmodule_from_fringe(S1)
    N = IR.pmodule_from_fringe(S2)
    K = CM.coeff_type(M.field)
    cache = DF.HomSystemCache{K}()
    @test keytype(cache.hom) == DF._HomKey2
    @test keytype(cache.precompose) == DF._HomKey3
    @test keytype(cache.postcompose) == DF._HomKey3
    @test keytype(cache.tensor) == NTuple{6,UInt}

    _hom_cached(M1, N1, c) = DF.hom_with_cache(M1, N1; cache=c)
    report_hom = sprint(io -> InteractiveUtils.code_warntype(io, _hom_cached,
                                                              Tuple{typeof(M), typeof(N), typeof(cache)}))
    @test !occursin("Body::Any", report_hom)
    H = @inferred _hom_cached(M, N, cache)
    @test H isa DF.HomSpace{K}

    idM = IR.id_morphism(M)
    idN = IR.id_morphism(N)
    Hself = @inferred _hom_cached(M, N, cache)

    _pre_cached(Hd, Hc, f, c) = DF.precompose_matrix_cached(Hd, Hc, f; cache=c)
    report_pre = sprint(io -> InteractiveUtils.code_warntype(io, _pre_cached,
                                                              Tuple{typeof(Hself), typeof(Hself), typeof(idM), typeof(cache)}))
    @test !occursin("Body::Any", report_pre)
    pre = @inferred _pre_cached(Hself, Hself, idM, cache)
    @test pre isa SparseArrays.SparseMatrixCSC{K,Int}

    _post_cached(Hd, Hc, g, c) = DF.postcompose_matrix_cached(Hd, Hc, g; cache=c)
    report_post = sprint(io -> InteractiveUtils.code_warntype(io, _post_cached,
                                                               Tuple{typeof(Hself), typeof(Hself), typeof(idN), typeof(cache)}))
    @test !occursin("Body::Any", report_post)
    post = @inferred _post_cached(Hself, Hself, idN, cache)
    @test post isa SparseArrays.SparseMatrixCSC{K,Int}
end

@testset "Characteristic-sensitive rank (A1)" begin
    P = chain_poset(1)
    U = FF.principal_upset(P, 1)
    D = FF.principal_downset(P, 1)

    FQ = CM.QQField()
    KQ = CM.coeff_type(FQ)
    @inline cq(x) = CM.coerce(FQ, x)
    Hqq = one_by_one_fringe(P, U, D; scalar=cq(2), field=FQ)
    Hf2 = one_by_one_fringe(P, U, D; scalar=2, field=CM.F2())

    Mqq = IR.pmodule_from_fringe(Hqq)
    Mf2 = IR.pmodule_from_fringe(Hf2)

    @test FF.fiber_dimension(Hqq, 1) == 1
    @test FF.fiber_dimension(Hf2, 1) == 0
    @test Mqq.dims[1] == 1
    @test Mf2.dims[1] == 0
end

@testset "Characteristic-sensitive Hom/Ext (A2)" begin
    P = chain_poset(2)
    U1 = FF.principal_upset(P, 1)
    D1 = FF.principal_downset(P, 1)
    U2 = FF.principal_upset(P, 2)
    D2 = FF.principal_downset(P, 2)

    # One-generator modules with scalar 2: nonzero over QQ, zero over F2.
    FQ = CM.QQField()
    KQ = CM.coeff_type(FQ)
    @inline cq(x) = CM.coerce(FQ, x)
    Hqq = one_by_one_fringe(P, U1, D1; scalar=cq(2), field=FQ)
    Hf2 = one_by_one_fringe(P, U1, D1; scalar=2, field=CM.F2())

    Mqq = IR.pmodule_from_fringe(Hqq)
    Mf2 = IR.pmodule_from_fringe(Hf2)

    @test Mqq.dims[1] == 1
    @test Mf2.dims[1] == 0

    extqq = DF.ext_dimensions_via_indicator_resolutions(Hqq, Hqq; maxlen=2)
    extf2 = DF.ext_dimensions_via_indicator_resolutions(Hf2, Hf2; maxlen=2)

    @test get(extqq, 0, 0) == 1
    @test get(extf2, 0, 0) == 0
end


# -----------------------------------------------------------------------------
# Small helper: direct sum of poset-modules and the split short exact sequence
# -----------------------------------------------------------------------------

function direct_sum_with_split_sequence(A::MD.PModule{K}, C::MD.PModule{K}) where {K}
    Q = A.Q
    field = A.field
    @test FF.poset_equal(Q, C.Q)
    A.field == C.field || error("direct_sum_with_split_sequence: field mismatch")

    dimsB = [A.dims[v] + C.dims[v] for v in 1:Q.n]

    # Block-diagonal structure maps on cover edges.
    edge_mapsB = Dict{Tuple{Int,Int}, Matrix{K}}()
    for (i, j) in FF.cover_edges(Q)
        # We are iterating over cover edges of Q. The module edge-map store
        # guarantees cover-edge maps exist (missing entries are filled with zeros
        # at construction), so we can index directly and avoid Base.get().
        Aij = A.edge_maps[i, j]
        Cij = C.edge_maps[i, j]

        top    = hcat(Aij, CM.zeros(field, size(Aij,1), size(Cij,2)))
        bottom = hcat(CM.zeros(field, size(Cij,1), size(Aij,2)), Cij)
        edge_mapsB[(i,j)] = vcat(top, bottom)
    end

    B = MD.PModule{K}(Q, dimsB, edge_mapsB)

    # Inclusion i: A -> A oplus C (first summand)
    comps_i = Vector{Matrix{K}}(undef, Q.n)
    for v in 1:Q.n
        comps_i[v] = vcat(CM.eye(field, A.dims[v]),
                          CM.zeros(field, C.dims[v], A.dims[v]))
    end
    i = MD.PMorphism(A, B, comps_i)

    # Projection p: A oplus C -> C (second summand)
    comps_p = Vector{Matrix{K}}(undef, Q.n)
    for v in 1:Q.n
        comps_p[v] = hcat(CM.zeros(field, C.dims[v], A.dims[v]),
                          CM.eye(field, C.dims[v]))
    end
    p = MD.PMorphism(B, C, comps_p)

    return B, i, p
end

@testset "DerivedFunctors semantic accessors" begin
    field = CM.QQField()
    K = CM.coeff_type(field)
    P = chain_poset(2)

    S1 = IR.pmodule_from_fringe(
        one_by_one_fringe(P, FF.principal_upset(P, 1), FF.principal_downset(P, 1);
                          scalar=one(K), field=field)
    )
    S2 = IR.pmodule_from_fringe(
        one_by_one_fringe(P, FF.principal_upset(P, 2), FF.principal_downset(P, 2);
                          scalar=one(K), field=field)
    )
    I12 = IR.pmodule_from_fringe(
        one_by_one_fringe(P, FF.principal_upset(P, 1), FF.principal_downset(P, 2);
                          scalar=one(K), field=field)
    )

    resP = DF.projective_resolution(S1, TO.ResolutionOptions(maxlen=2))
    resI = DF.injective_resolution(S1, TO.ResolutionOptions(maxlen=1))

    @test DF.source_module(resP) === S1
    @test DF.source_module(resI) === S1
    @test DF.augmentation_map(resP) === resP.aug
    @test DF.coaugmentation_map(resI) === resI.iota0
    @test DF.resolution_terms(resP) == resP.Pmods
    @test DF.resolution_terms(resP) !== resP.Pmods
    @test DF.resolution_terms(resI) == resI.Emods
    @test DF.resolution_terms(resI) !== resI.Emods
    @test DF.resolution_differentials(resP) == resP.d_mor
    @test DF.resolution_differentials(resI) == resI.d_mor
    @test DF.resolution_length(resP) == length(resP.d_mor)
    @test DF.resolution_length(resI) == length(resI.d_mor)
    @test TOA.resolution_length(resP) == DF.resolution_length(resP)

    H = DF.Hom(S1, I12)
    @test DF.source_module(H) === S1
    @test DF.target_module(H) === I12
    @test DF.nonzero_degrees(H) == (DF.dim(H) == 0 ? Int[] : [0])
    @test DF.degree_dimensions(H) == (DF.dim(H) == 0 ? Dict{Int,Int}() : Dict(0 => DF.dim(H)))

    Eproj = DF.Ext(resP, I12)
    Einj = DF.ExtInjective(S1, I12, TO.DerivedFunctorOptions(maxdeg=1, model=:injective))
    Euni = DF.ExtSpace(S1, I12, TO.DerivedFunctorOptions(maxdeg=1, model=:unified, canon=:projective))

    @test DF.source_module(Eproj) === S1
    @test DF.target_module(Eproj) === I12
    @test DF.source_module(Einj) === S1
    @test DF.target_module(Einj) === I12
    @test DF.source_module(Euni) === S1
    @test DF.target_module(Euni) === I12
    @test sort(DF.nonzero_degrees(Eproj)) == sort(collect(keys(DF.degree_dimensions(Eproj))))
    @test sort(DF.nonzero_degrees(Einj)) == sort(collect(keys(DF.degree_dimensions(Einj))))
    @test sort(DF.nonzero_degrees(Euni)) == sort(collect(keys(DF.degree_dimensions(Euni))))

    Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)); check=false)
    RopH = one_by_one_fringe(Pop, FF.principal_upset(Pop, 2), FF.principal_downset(Pop, 2);
                             scalar=one(K), field=field)
    Rop = IR.pmodule_from_fringe(RopH)

    Tfirst = DF.Tor(Rop, I12, TO.DerivedFunctorOptions(maxdeg=1, model=:first))
    Tsecond = DF.Tor(Rop, I12, TO.DerivedFunctorOptions(maxdeg=1, model=:second))

    @test DF.source_module(Tfirst) === Rop
    @test DF.target_module(Tfirst) === I12
    @test DF.source_module(Tsecond) === Rop
    @test DF.target_module(Tsecond) === I12
    @test sort(DF.nonzero_degrees(Tfirst)) == sort(collect(keys(DF.degree_dimensions(Tfirst))))
    @test sort(DF.nonzero_degrees(Tsecond)) == sort(collect(keys(DF.degree_dimensions(Tsecond))))
    @test TOA.source_module === DF.source_module
    @test TOA.target_module === DF.target_module
    @test TOA.nonzero_degrees === DF.nonzero_degrees
    @test TOA.degree_dimensions === DF.degree_dimensions

    B, i, p = direct_sum_with_split_sequence(S2, S1)
    Rop1 = IR.pmodule_from_fringe(
        one_by_one_fringe(Pop, FF.principal_upset(Pop, 1), FF.principal_downset(Pop, 1);
                          scalar=one(K), field=field)
    )
    Bop, iop, pop = direct_sum_with_split_sequence(Rop, Rop1)
    les_second = DF.ExtLongExactSequenceSecond(S1, S2, B, S1, i, p,
                                               TO.DerivedFunctorOptions(maxdeg=1, model=:projective))
    les_first = DF.ExtLongExactSequenceFirst(S2, B, S1, S1, i, p,
                                             TO.DerivedFunctorOptions(maxdeg=1, model=:injective))
    tor_les_second = DF.TorLongExactSequenceSecond(Rop, i, p,
                                                   TO.DerivedFunctorOptions(maxdeg=1, model=:first))
    tor_les_first = DF.TorLongExactSequenceFirst(S1, iop, pop,
                                                 TO.DerivedFunctorOptions(maxdeg=1, model=:second))

    dims_second = DF.sequence_dimensions(les_second, 0)
    maps_second = DF.sequence_maps(les_second, 0)
    entry_second = DF.sequence_entry(les_second, 0)
    @test dims_second.A == DF.dim(les_second.EA, 0)
    @test maps_second.i == les_second.iH[1]
    @test entry_second.delta == les_second.delta[1]
    @test TOA.sequence_dimensions(les_second, 0) == dims_second

    dims_first = DF.sequence_dimensions(les_first, 0)
    maps_first = DF.sequence_maps(les_first, 0)
    entry_first = DF.sequence_entry(les_first, 0)
    @test dims_first.C == DF.dim(les_first.EC, 0)
    @test maps_first.p == les_first.pH[1]
    @test entry_first.delta == les_first.delta[1]

    tor_dims_second = DF.sequence_dimensions(tor_les_second, 0)
    tor_maps_second = DF.sequence_maps(tor_les_second, 0)
    tor_entry_second = DF.sequence_entry(tor_les_second, 0)
    @test tor_dims_second.A == DF.dim(tor_les_second.TorA, 0)
    @test tor_maps_second.i == tor_les_second.iH[1]
    @test tor_entry_second.delta == tor_les_second.delta[1]

    tor_dims_first = DF.sequence_dimensions(tor_les_first, 0)
    tor_maps_first = DF.sequence_maps(tor_les_first, 0)
    tor_entry_first = DF.sequence_entry(tor_les_first, 0)
    @test tor_dims_first.A == DF.dim(tor_les_first.TorA, 0)
    @test tor_maps_first.i == tor_les_first.iH[1]
    @test tor_entry_first.delta == tor_les_first.delta[1]

    ess = DF.ExtSpectralSequence(S1, S1; maxlen=1)
    tss = DF.TorSpectralSequence(Rop, S1; maxlen=1)
    @test DF.page_dimensions(ess, 2) == TO.ChainComplexes.page_dims_dict(ess, 2)
    @test DF.page_dimensions(tss, 2) == TO.ChainComplexes.page_dims_dict(tss, 2)
    @test DF.page_dimensions(tss; page=2) == DF.page_dimensions(tss, 2)
    @test TOA.page_dimensions === DF.page_dimensions
    @test DF.spectral_sequence_summary(tss).kind == :tor_spectral_sequence
    @test DF.spectral_sequence_summary(ess).kind == :spectral_sequence

    Aext = DF.ExtAlgebra(S1, TO.DerivedFunctorOptions(maxdeg=1))
    Ator = DF.TorAlgebra(Tsecond)
    @test DF.algebra_field(Aext) == FF.field(Aext) == field
    @test DF.algebra_field(Ator) == FF.field(Ator) == field
    @test DF.nonzero_degrees(Aext) == [t for t in DF.degree_range(Aext) if DF.dim(Aext, t) != 0]
    @test DF.nonzero_degrees(Ator) == [t for t in DF.degree_range(Ator) if DF.dim(Ator.T, t) != 0]
    @test length(DF.generator_degrees(Aext)) == sum(DF.dim(Aext, t) for t in DF.degree_range(Aext))
    @test length(DF.generator_degrees(Ator)) == sum(DF.dim(Ator.T, t) for t in DF.degree_range(Ator))
    @test TOA.generator_degrees === DF.generator_degrees
    @test TOA.algebra_field === DF.algebra_field
end

@testset "DerivedFunctors summaries and validation helpers" begin
    field = CM.QQField()
    K = CM.coeff_type(field)
    P = chain_poset(2)

    S1 = IR.pmodule_from_fringe(
        one_by_one_fringe(P, FF.principal_upset(P, 1), FF.principal_downset(P, 1);
                          scalar=one(K), field=field)
    )
    I12 = IR.pmodule_from_fringe(
        one_by_one_fringe(P, FF.principal_upset(P, 1), FF.principal_downset(P, 2);
                          scalar=one(K), field=field)
    )
    Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)); check=false)
    Rop = IR.pmodule_from_fringe(
        one_by_one_fringe(Pop, FF.principal_upset(Pop, 2), FF.principal_downset(Pop, 2);
                          scalar=one(K), field=field)
    )

    resP = DF.projective_resolution(S1, TO.ResolutionOptions(maxlen=2))
    resI = DF.injective_resolution(S1, TO.ResolutionOptions(maxlen=1))
    H = DF.Hom(S1, I12)
    Eproj = DF.Ext(resP, I12)
    Euni = DF.ExtSpace(S1, I12, TO.DerivedFunctorOptions(maxdeg=1, model=:unified, canon=:projective))
    Tfirst = DF.Tor(Rop, I12, TO.DerivedFunctorOptions(maxdeg=1, model=:first))
    Tsecond = DF.Tor(Rop, I12, TO.DerivedFunctorOptions(maxdeg=1, model=:second))
    Aext = DF.ExtAlgebra(S1, TO.DerivedFunctorOptions(maxdeg=1))

    B, i, p = direct_sum_with_split_sequence(I12, S1)
    les = DF.ExtLongExactSequenceSecond(S1, I12, B, S1, i, p,
                                        TO.DerivedFunctorOptions(maxdeg=1, model=:projective))

    DC = DF.ExtDoubleComplex(S1, I12; maxlen=1)
    ess = DF.ExtSpectralSequence(S1, I12; maxlen=1)
    tss = DF.TorSpectralSequence(Rop, I12; maxlen=1)

    @test DF.resolution_summary(resP).kind == :projective_resolution
    @test DF.resolution_summary(resI).kind == :injective_resolution
    @test DF.hom_summary(H).kind == :hom_space
    @test DF.ext_summary(Eproj).model == :projective
    @test DF.ext_summary(Euni).model == :unified
    @test DF.tor_summary(Tfirst).model == :first
    @test DF.tor_summary(Tsecond).model == :second
    @test DF.double_complex_summary(DC).kind == :derived_double_complex
    @test DF.derived_les_summary(les).kind == :ext_long_exact_sequence_second
    @test DF.algebra_summary(Aext).kind == :ext_algebra

    @test DF.total_dimension(H) == DF.dim(H)
    @test DF.total_dimension(Eproj) == sum(values(DF.degree_dimensions(Eproj)))
    @test DF.total_dimension(Tfirst) == sum(values(DF.degree_dimensions(Tfirst)))
    @test DF.total_dimension(Aext) == sum(DF.dim(Aext, t) for t in DF.degree_range(Aext))

    repP = DF.check_projective_resolution(resP)
    repI = DF.check_injective_resolution(resI)
    repEss = DF.check_ext_spectral_sequence(ess)
    repTss = DF.check_tor_spectral_sequence(tss)
    repA = DF.check_ext_algebra(Aext)

    @test repP.valid
    @test repI.valid
    @test repEss.valid
    @test repTss.valid
    @test repA.valid

    wrapped = DF.derived_functor_validation_summary(repP)
    @test wrapped isa DF.DerivedFunctorValidationSummary
    @test occursin("DerivedFunctorValidationSummary", sprint(show, wrapped))
    @test occursin("DerivedFunctorValidationSummary", sprint(show, MIME"text/plain"(), wrapped))

    bad_dmat = copy(resP.d_mat)
    bad_dmat[1] = spzeros(K, size(resP.d_mat[1], 1) + 1, size(resP.d_mat[1], 2))
    bad_resP = DF.ProjectiveResolution(resP.M, resP.Pmods, resP.gens, resP.d_mor, bad_dmat, resP.aug)
    bad_rep = DF.check_projective_resolution(bad_resP)
    @test !bad_rep.valid
    @test !isempty(bad_rep.issues)
    @test_throws ArgumentError DF.check_projective_resolution(bad_resP; throw=true)

    bad_A = DF.ExtAlgebra{K}(ReentrantLock(), Aext.E, Dict((0, 0) => zeros(K, 1, 2)), nothing, Aext.tmin, Aext.tmax)
    bad_arep = DF.check_ext_algebra(bad_A)
    @test !bad_arep.valid
    @test_throws ArgumentError DF.check_ext_algebra(bad_A; throw=true)

    @test TOA.total_dimension === DF.total_dimension
    @test TOA.hom_summary === DF.hom_summary
    @test TOA.ext_summary === DF.ext_summary
    @test TOA.tor_summary === DF.tor_summary
    @test TOA.double_complex_summary === DF.double_complex_summary
    @test TOA.derived_les_summary === DF.derived_les_summary
    @test TOA.algebra_summary === DF.algebra_summary
    @test TOA.check_projective_resolution === DF.check_projective_resolution
    @test TOA.check_injective_resolution === DF.check_injective_resolution
    @test TOA.check_ext_spectral_sequence === DF.check_ext_spectral_sequence
    @test TOA.check_tor_spectral_sequence === DF.check_tor_spectral_sequence
    @test TOA.check_ext_algebra === DF.check_ext_algebra
    @test TOA.derived_functor_validation_summary === DF.derived_functor_validation_summary
end

@testset "DerivedFunctors describe/show wrapper surface" begin
    field = CM.QQField()
    K = CM.coeff_type(field)
    P = chain_poset(2)

    S1 = IR.pmodule_from_fringe(
        one_by_one_fringe(P, FF.principal_upset(P, 1), FF.principal_downset(P, 1);
                          scalar=one(K), field=field)
    )
    S2 = IR.pmodule_from_fringe(
        one_by_one_fringe(P, FF.principal_upset(P, 2), FF.principal_downset(P, 2);
                          scalar=one(K), field=field)
    )
    I12 = IR.pmodule_from_fringe(
        one_by_one_fringe(P, FF.principal_upset(P, 1), FF.principal_downset(P, 2);
                          scalar=one(K), field=field)
    )
    Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)); check=false)
    Rop = IR.pmodule_from_fringe(
        one_by_one_fringe(Pop, FF.principal_upset(Pop, 2), FF.principal_downset(Pop, 2);
                          scalar=one(K), field=field)
    )
    Rop1 = IR.pmodule_from_fringe(
        one_by_one_fringe(Pop, FF.principal_upset(Pop, 1), FF.principal_downset(Pop, 1);
                          scalar=one(K), field=field)
    )

    resP = DF.projective_resolution(S1, TO.ResolutionOptions(maxlen=2))
    resI = DF.injective_resolution(S1, TO.ResolutionOptions(maxlen=1))
    H = DF.Hom(S1, I12)
    Eproj = DF.Ext(resP, I12)
    Einj = DF.ExtInjective(S1, I12, TO.DerivedFunctorOptions(maxdeg=1, model=:injective))
    Euni = DF.ExtSpace(S1, I12, TO.DerivedFunctorOptions(maxdeg=1, model=:unified, canon=:projective))
    Tfirst = DF.Tor(Rop, I12, TO.DerivedFunctorOptions(maxdeg=1, model=:first))
    Tsecond = DF.Tor(Rop, I12, TO.DerivedFunctorOptions(maxdeg=1, model=:second))
    Aext = DF.ExtAlgebra(S1, TO.DerivedFunctorOptions(maxdeg=1))
    DF.precompute!(Aext)
    coverP = only(FF.cover_edges(P))
    coverPop = only(FF.cover_edges(Pop))
    S2alg = MD.PModule{K}(P, [0, 1], Dict{Tuple{Int,Int},Matrix{K}}(coverP => CM.zeros(field, 1, 0)))
    P2op = MD.PModule{K}(Pop, [1, 1], Dict{Tuple{Int,Int},Matrix{K}}(coverPop => CM.ones(field, 1, 1)))
    T0 = DF.Tor(P2op, S2alg, TO.DerivedFunctorOptions(maxdeg=0))
    Ator = DF.TorAlgebra(T0)
    DF.set_chain_product!(Ator, 0, 0, sparse(CM.ones(field, 1, 1)))
    DF.multiplication_matrix(Ator, 0, 0)
    ext_deg = first(DF.nonzero_degrees(Aext))
    tor_deg = first(DF.nonzero_degrees(Ator))
    ext_coords = zeros(K, DF.dim(Aext, ext_deg))
    ext_coords[1] = one(K)
    tor_coords = zeros(K, DF.dim(Ator, tor_deg))
    tor_coords[1] = one(K)
    xext = DF.element(Aext, ext_deg, ext_coords)
    xtor = DF.element(Ator, tor_deg, tor_coords)

    B, i, p = direct_sum_with_split_sequence(S2, S1)
    Bop, iop, pop = direct_sum_with_split_sequence(Rop, Rop1)
    les_second = DF.ExtLongExactSequenceSecond(S1, S2, B, S1, i, p,
                                               TO.DerivedFunctorOptions(maxdeg=1, model=:projective))
    les_first = DF.ExtLongExactSequenceFirst(S2, B, S1, S1, i, p,
                                             TO.DerivedFunctorOptions(maxdeg=1, model=:injective))
    tor_les_second = DF.TorLongExactSequenceSecond(Rop, i, p,
                                                   TO.DerivedFunctorOptions(maxdeg=1, model=:first))
    tor_les_first = DF.TorLongExactSequenceFirst(S1, iop, pop,
                                                 TO.DerivedFunctorOptions(maxdeg=1, model=:second))
    tss = DF.TorSpectralSequence(Rop, I12; maxlen=1)

    @test TO.describe(resP).kind == :projective_resolution
    @test TO.describe(resI).kind == :injective_resolution
    @test TO.describe(H).kind == :hom_space
    @test TO.describe(Eproj).model == :projective
    @test TO.describe(Einj).model == :injective
    @test TO.describe(Euni).model == :unified
    @test TO.describe(Tfirst).model == :first
    @test TO.describe(Tsecond).model == :second
    @test TO.describe(Aext).kind == :ext_algebra
    @test TO.describe(Ator).kind == :tor_algebra
    @test TO.describe(xext).kind == :ext_element
    @test TO.describe(xtor).kind == :tor_element
    @test TO.describe(les_second).kind == :ext_long_exact_sequence_second
    @test TO.describe(les_first).kind == :ext_long_exact_sequence_first
    @test TO.describe(tor_les_second).kind == :tor_long_exact_sequence_second
    @test TO.describe(tor_les_first).kind == :tor_long_exact_sequence_first
    @test TO.describe(tss).kind == :tor_spectral_sequence

    shown = (
        ("ProjectiveResolution", resP),
        ("InjectiveResolution", resI),
        ("HomSpace", H),
        ("ExtSpaceProjective", Eproj),
        ("ExtSpaceInjective", Einj),
        ("ExtSpace", Euni),
        ("TorSpace", Tfirst),
        ("TorSpaceSecond", Tsecond),
        ("ExtAlgebra", Aext),
        ("TorAlgebra", Ator),
        ("ExtElement", xext),
        ("TorElement", xtor),
        ("ExtLongExactSequenceSecond", les_second),
        ("ExtLongExactSequenceFirst", les_first),
        ("TorLongExactSequenceSecond", tor_les_second),
        ("TorLongExactSequenceFirst", tor_les_first),
        ("TorSpectralSequence", tss),
    )
    for (name, obj) in shown
        @test occursin(name, sprint(show, obj))
        @test occursin(name, sprint(show, MIME"text/plain"(), obj))
    end

    @test DF.wrapped_spectral_sequence(tss) === tss.ss
    @test DF.underlying_ext_space(Aext) === Aext.E
    @test DF.underlying_tor_space(Ator) === Ator.T
    @test !isempty(DF.cached_product_degrees(Aext))
    @test (0, 0) in DF.cached_product_degrees(Ator)
    @test DF.parent_algebra(xext) === Aext
    @test DF.parent_algebra(xtor) === Ator
    @test DF.element_degree(xext) == ext_deg
    @test DF.element_degree(xtor) == tor_deg
    @test DF.element_coordinates(xext) == ext_coords
    @test DF.element_coordinates(xtor) == tor_coords
    @test DF.coordinates(xext) == ext_coords
    @test DF.coordinates(xtor) == tor_coords

    good_tor_report = DF.check_tor_algebra(Ator)
    @test good_tor_report.valid
    @test good_tor_report.kind == :tor_algebra

    bad_tor = DF.TorAlgebra{K}(
        ReentrantLock(), UInt(0), Ator.T,
        Dict{Tuple{Int,Int},SparseMatrixCSC{K,Int}}(),
        nothing,
        Dict((0, 0) => zeros(K, 1, 2)),
        nothing,
    )
    bad_tor_report = DF.check_tor_algebra(bad_tor)
    @test !bad_tor_report.valid
    @test !isempty(bad_tor_report.issues)
    @test_throws ArgumentError DF.check_tor_algebra(bad_tor; throw=true)

    @test TOA.wrapped_spectral_sequence === DF.wrapped_spectral_sequence
    @test TOA.underlying_ext_space === DF.underlying_ext_space
    @test TOA.underlying_tor_space === DF.underlying_tor_space
    @test TOA.cached_product_degrees === DF.cached_product_degrees
    @test TOA.parent_algebra === DF.parent_algebra
    @test TOA.element_degree === DF.element_degree
    @test TOA.element_coordinates === DF.element_coordinates
    @test TOA.check_tor_algebra === DF.check_tor_algebra
    @test TOA.ProjectiveResolution === DF.ProjectiveResolution
    @test TOA.InjectiveResolution === DF.InjectiveResolution
    @test TOA.HomSpace === DF.HomSpace
    @test TOA.ExtSpaceProjective === DF.ExtSpaceProjective
    @test TOA.ExtSpaceInjective === DF.ExtSpaceInjective
    @test TOA.ExtSpace === DF.ExtSpace
    @test TOA.TorSpace === DF.TorSpace
    @test TOA.TorSpaceSecond === DF.TorSpaceSecond
    @test TOA.ExtAlgebra === DF.ExtAlgebra
    @test TOA.TorAlgebra === DF.TorAlgebra
    @test TOA.ExtElement === DF.ExtElement
    @test TOA.TorElement === DF.TorElement
end

@testset "Minimality diagnostics for projective/injective resolutions" begin
    with_fields(FIELDS_FULL) do field
        # Use a small poset where minimal resolutions are nontrivial.
        P = diamond_poset()
        K = CM.coeff_type(field)
        c(x) = CM.coerce(field, x)

        # Simple at vertex 1.
        S1 = IR.pmodule_from_fringe(
            one_by_one_fringe(P, FF.principal_upset(P, 1), FF.principal_downset(P, 1); scalar=one(K), field=field)
        )

        # Projective resolution should be minimal (and certified minimal by the checker).
        resP = DF.projective_resolution(S1, TO.ResolutionOptions(maxlen=4))
        repP = DF.minimality_report(resP)
        @test repP.cover_ok
        @test repP.minimal
        @test isempty(repP.diagonal_violations)
        @test DF.is_minimal(resP)
        DF.assert_minimal(resP)

        # Passing ResolutionOptions(minimal=true, check=true) should succeed and return a minimal resolution.
        resPmin = DF.projective_resolution(S1, TO.ResolutionOptions(maxlen=4, minimal=true, check=true))
        @test DF.is_minimal(resPmin)

        # Corrupt the resolution by inserting a diagonal coefficient in d^1 (degree 1 -> 0),
        # which should violate minimality (a generator mapping to itself at the same vertex).
        if length(resP.gens) >= 2 && !isempty(resP.gens[1]) && !isempty(resP.d_mat)
            gens_bad = [copy(g) for g in resP.gens]
            d_mat_bad = copy(resP.d_mat)

            # Ensure we can reference a "same vertex" pair across cod/domain by duplicating
            # an existing vertex label in degree 1.
            push!(gens_bad[2], gens_bad[1][1])

            D = d_mat_bad[1]
            extra = spzeros(K, size(D, 1), 1)
            extra[1, 1] = c(1)   # explicit diagonal coefficient
            d_mat_bad[1] = hcat(D, extra)

            res_bad = DF.ProjectiveResolution(resP.M, resP.Pmods, gens_bad, resP.d_mor, d_mat_bad, resP.aug)
            rep_bad = DF.minimality_report(res_bad; check_cover=true)
            @test !rep_bad.minimal
            @test !isempty(rep_bad.diagonal_violations)
            @test !DF.is_minimal(res_bad)
            @test_throws ErrorException DF.assert_minimal(res_bad)
        end

        # Injective resolution: also expected to be minimal for these constructions.
        resI = DF.injective_resolution(S1, TO.ResolutionOptions(maxlen=4))
        repI = DF.minimality_report(resI)
        @test repI.hull_ok
        @test repI.minimal
        @test isempty(repI.diagonal_violations)
        @test DF.is_minimal(resI)
        DF.assert_minimal(resI)

        resImin = DF.injective_resolution(S1, TO.ResolutionOptions(maxlen=4, minimal=true, check=true))
        @test DF.is_minimal(resImin)
    end
end

@testset "Betti extraction from projective resolutions (diamond)" begin
    with_fields(FIELDS_FULL) do field
        P = diamond_poset()
        K = CM.coeff_type(field)

        # Simple modules S1..S4 as fringe modules, then as poset-modules.
        Sm = Vector{MD.PModule{K}}(undef, P.n)
        for v in 1:P.n
            Hv = one_by_one_fringe(P, FF.principal_upset(P, v), FF.principal_downset(P, v), one(K); field=field)
            Sm[v] = IR.pmodule_from_fringe(Hv)
        end
        S1, S2, S3, S4 = Sm

        # Minimal projective resolution of S1 on the diamond should have:
        # P0 = P1, P1 = P2 oplus P3, P2 = P4.
        res = DF.projective_resolution(S1, TO.ResolutionOptions(maxlen=2))
        b = DF.betti(res)

        Btbl = DF.betti_table(res)
        @test b == Dict((0, 1) => 1, (1, 2) => 1, (1, 3) => 1, (2, 4) => 1)
        @test Btbl == [1 0 0 0; 0 1 1 0; 0 0 0 1]
    end
end


@testset "Yoneda product (diamond: Ext^1 x Ext^1 -> Ext^2)" begin
    with_fields(FIELDS_FULL) do field
        P = diamond_poset()
        K = CM.coeff_type(field)
        c(x) = CM.coerce(field, x)

        Sm = Vector{MD.PModule{K}}(undef, P.n)
        for v in 1:P.n
            Hv = one_by_one_fringe(P, FF.principal_upset(P, v), FF.principal_downset(P, v); scalar=one(K), field=field)
            Sm[v] = IR.pmodule_from_fringe(Hv)
        end
        S1, S2, S3, S4 = Sm

        # Compute the target Ext space once so coordinates are comparable.
        E14 = DF.Ext(S1, S4, TO.DerivedFunctorOptions(maxdeg=2))
        @test DF.dim(E14, 2) == 1

        # Via the chain 1 -> 2 -> 4
        E24 = DF.Ext(S2, S4, TO.DerivedFunctorOptions(maxdeg=1))
        E12 = DF.Ext(S1, S2, TO.DerivedFunctorOptions(maxdeg=2))
        @test DF.dim(E24, 1) == 1
        @test DF.dim(E12, 1) == 1

        beta = [c(1)]
        alpha = [c(1)]
        _, coords_2 = TO.DerivedFunctors.yoneda_product(E24, 1, beta, E12, 1, alpha; ELN=E14)
        @test coords_2[1] != 0

        # Via the chain 1 -> 3 -> 4
        E34 = DF.Ext(S3, S4, TO.DerivedFunctorOptions(maxdeg=1))
        E13 = DF.Ext(S1, S3, TO.DerivedFunctorOptions(maxdeg=2))
        _, coords_3 = TO.DerivedFunctors.yoneda_product(E34, 1, [c(1)], E13, 1, [c(1)]; ELN=E14)
        @test coords_3[1] != 0

        # The signed diamond relation is the relation dual to the commutative
        # square: the two oriented length-two extension products sum to zero.
        # In odd characteristic this distinguishes the relation from equality.
        @test coords_2 == -coords_3

        # The class only needs degree one. The lift uses P_2, while
        # certification of the product uses P_3 in the target resolution.
        short = DF.Ext(E14.res, S2; maxdeg=1)
        minimal = DF.Ext(S1, S2, TO.DerivedFunctorOptions(maxdeg=1))
        for right in (short, minimal)
            @test last(DF.yoneda_product(E24, 1, beta, right, 1, alpha; ELN=E14)) == coords_2
            @test last(DF.yoneda_product(E24, 1, hcat(beta), right, 1, hcat(alpha); ELN=E14)) ==
                  reshape(coords_2, 1, 1, 1)
        end
        @test last(DF.yoneda_product(E24, 1, beta, short, 1, alpha)) == coords_2
        @test_throws ErrorException DF.yoneda_product(E24, 1, beta, minimal, 1, alpha)
        @test_throws ErrorException DF.yoneda_product(E24, 1, beta, short, 1, alpha;
            ELN=DF.Ext(E14.res, S4; maxdeg=1))
        @test_throws ErrorException DF.yoneda_product(E24, 1, beta, short, typemax(Int), alpha; ELN=E14)
    end
end

@testset "Functoriality on the diamond relation" begin
    field = CM.QQField()
    K = CM.coeff_type(field)
    c(x) = CM.coerce(field, x)

    P = diamond_poset()
    Sm = Vector{MD.PModule{K}}(undef, P.n)
    for v in 1:P.n
        Hv = one_by_one_fringe(P, FF.principal_upset(P, v), FF.principal_downset(P, v), one(K); field=field)
        Sm[v] = IR.pmodule_from_fringe(Hv)
    end
    S1, S2, _, S4 = Sm

    E14 = DF.Ext(S1, S4, TO.DerivedFunctorOptions(maxdeg=2, model=:projective))

    Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)); check=false)
    RopH = one_by_one_fringe(Pop, FF.principal_upset(Pop, 2), FF.principal_downset(Pop, 2), one(K); field=field)
    LH = one_by_one_fringe(P, FF.principal_upset(P, 1), FF.principal_downset(P, 1), one(K); field=field)
    Rop = IR.pmodule_from_fringe(RopH)
    L = IR.pmodule_from_fringe(LH)
    T = DF.Tor(Rop, L, TO.DerivedFunctorOptions(maxdeg=1, model=:first))

    @test DF.ext_map_first(E14, E14, IR.id_morphism(S1); t=2) == K[1;;]
    @test DF.tor_map_first(T, T, IR.id_morphism(Rop); s=1) == K[1;;]
    _, product = DF.yoneda_product(
        DF.Ext(S2, S4, TO.DerivedFunctorOptions(maxdeg=1, model=:projective)), 1, [c(1)],
        DF.Ext(S1, S2, TO.DerivedFunctorOptions(maxdeg=2, model=:projective)), 1, [c(1)];
        ELN=E14)
    @test length(product) == 1 && !iszero(only(product))
end


@testset "Yoneda strict associativity (B3, degree 3 is nonzero)" begin
    with_fields(FIELDS_FULL) do field
        P = boolean_lattice_B3_poset()
        K = CM.coeff_type(field)
        c(x) = CM.coerce(field, x)

        Sm = Vector{MD.PModule{K}}(undef, P.n)
        for v in 1:P.n
            Hv = one_by_one_fringe(P, FF.principal_upset(P, v), FF.principal_downset(P, v); scalar=one(K), field=field)
            Sm[v] = IR.pmodule_from_fringe(Hv)
        end

        # Element numbering is the bitmask order described in boolean_lattice_B3_poset().
        S0   = Sm[1]  # {}
        S1   = Sm[2]  # {1}
        S12  = Sm[5]  # {1,2}
        S123 = Sm[8]  # {1,2,3}

        # Target space: Ext^3(S0, S123) should be 1-dimensional for B3.
        E03 = DF.Ext(S0, S123, TO.DerivedFunctorOptions(maxdeg=3))
        @test DF.dim(E03, 3) == 1

        # Degree-1 generators on the cover chain:
        #   {} -> {1} -> {1,2} -> {1,2,3}
        E23 = DF.Ext(S12, S123, TO.DerivedFunctorOptions(maxdeg=3))
        E12 = DF.Ext(S1,  S12, TO.DerivedFunctorOptions(maxdeg=3))
        E01 = DF.Ext(E03.res, S1; maxdeg=1)

        @test DF.dim(E23, 1) == 1
        @test DF.dim(E12, 1) == 1
        @test DF.dim(E01, 1) == 1

        # Intermediate targets in degree 2 (also 1-dimensional for this choice).
        E13 = DF.Ext(S1,  S123, TO.DerivedFunctorOptions(maxdeg=3))
        E02 = DF.Ext(S0,  S12, TO.DerivedFunctorOptions(maxdeg=3))
        @test DF.dim(E13, 2) == 1
        @test DF.dim(E02, 2) == 1

        # Left bracketing: (e23 * e12) * e01
        _, x = TO.DerivedFunctors.yoneda_product(E23, 1, [c(1)], E12, 1, [c(1)]; ELN=E13)  # x in Ext^2(S1,S123)
        _, left = TO.DerivedFunctors.yoneda_product(E13, 2, x, E01, 1, [c(1)]; ELN=E03)

        # A degree-one class suffices, but the length-two lift needs a
        # valid third differential even when the target is supplied.
        short = DF.Ext(S0, S1, TO.DerivedFunctorOptions(maxdeg=1))
        @test_throws ArgumentError DF.yoneda_product(E13, 2, x, short, 1, [c(1)]; ELN=E03)
        bad = deepcopy(E03.res)
        bad.d_mat[3] = spzeros(K, 0, 0)
        malformed = DF.Ext(bad, S1; maxdeg=1)
        @test_throws ArgumentError DF.yoneda_product(E13, 2, x, malformed, 1, [c(1)]; ELN=E03)

        # Right bracketing: e23 * (e12 * e01)
        _, y = TO.DerivedFunctors.yoneda_product(E12, 1, [c(1)], E01, 1, [c(1)]; ELN=E02)  # y in Ext^2(S0,S12)
        _, right = TO.DerivedFunctors.yoneda_product(E23, 1, [c(1)], E02, 2, y; ELN=E03)

        # Both bracketings use the same target coordinates: associativity is
        # equality, with no sign ambiguity (including over odd prime fields).
        @test left[1] != 0
        @test right[1] != 0
        @test left == right
    end
end


@testset "Ext degree-zero product is ordered matrix composition" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        P = chain_poset(1)
        M = MD.PModule{K}(P, [2], Dict{Tuple{Int,Int},Matrix{K}}())
        A = DF.ExtAlgebra(M, OPT.DerivedFunctorOptions(maxdeg=0))
        E = DF.underlying_ext_space(A)
        @test DF.dim(A, 0) == 4
        # Hom(M,M) is Mat_2(k). Products are left-after-right composition,
        # so the two elementary nilpotents multiply to different idempotents.
        X = K[0 1; 0 0]
        Y = K[0 0; 1 0]
        encode(f) = DF.coordinates(E, 0, vec(f * Matrix(E.res.aug.comps[1])))
        x, y = encode(X), encode(Y)
        xy = DF.multiply(A, 0, x, 0, y)
        yx = DF.multiply(A, 0, y, 0, x)
        @test xy == encode(K[1 0; 0 0])
        @test yx == encode(K[0 0; 0 1])
        @test !(xy == yx)
        @test DF.multiply(A, 0, x, 0, x) == zeros(K, 4)
        @test one(A).coords == encode(CM.eye(field, 2))
        @test DF.element_coordinates(DF.element(A, 0, x) * DF.element(A, 0, y)) == xy
        @test isempty(DF.cached_product_degrees(A))
        table = DF.multiplication_matrix(A, 0, 0)
        @test table * kron(x, y) == xy
        @test table * kron(y, x) == yx
        @test DF.multiply(A, 0, x, 0, y) == xy
        @test DF.multiplication_matrix(A, 0, 0) === table
    end
end

@testset "Ext product tables are requested explicitly" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        P = chain_poset(1)
        stalk(n) = MD.PModule{K}(P, [n], Dict{Tuple{Int,Int},Matrix{K}}())
        M = stalk(3)
        A = DF.ExtAlgebra(M)
        T = DF.Tor(stalk(1), M, OPT.DerivedFunctorOptions(model=:second); res=A.E.res)
        u = one(A)
        # End(K^3) has nine coordinates. A single product should not
        # require all 729 structure constants, even with repeated calls.
        @test DF.dim(A, 0) == 9
        @test (u * u).coords == u.coords
        @test DF.multiply(A, 0, view(u.coords, :), 0, u.coords) == u.coords
        @test DF.multiply(A, 1, K[], 0, u.coords) == K[]
        @test_throws ErrorException DF.multiply(A, 1, K[1], 0, u.coords)
        @test_throws ArgumentError DF.multiply(A, typemax(Int), K[], 1, K[])
        @test_throws ArgumentError DF.multiplication_matrix(A, 1, typemax(Int))
        @test DF.ext_action_on_tor(A, T, u) == [CM.eye(field, DF.dim(T, s)) for s in DF.degree_range(T)]
        @test isempty(DF.cached_product_degrees(A))

        @test DF.precompute!(A) === A
        @test DF.cached_product_degrees(A) == [(p,q) for p in 0:3 for q in 0:(3-p)]
        @test size(DF.multiplication_matrix(A, 0, 0)) == (9, 81)
        @test size(DF.multiplication_matrix(A, 1, 0)) == (0, 0)
        @test (u * u).coords == u.coords
    end
end

@testset "Yoneda products respect coboundaries and comparison maps" begin
    with_fields(FIELDS_FULL) do field
        P = diamond_poset()
        K = CM.coeff_type(field)
        simple(v) = _derived_window_interval(P, v, v, field)
        S1, S2, S4 = simple(1), simple(2), simple(4)
        P1 = _derived_window_interval(P, 1, 4, field)
        M, i2, _, p2, _ = MD.direct_sum_with_maps(S2, P1)
        N, i4, _, p4, _ = MD.direct_sum_with_maps(S4, P1)
        opts = OPT.DerivedFunctorOptions(maxdeg=2, model=:projective)
        E12 = DF.Ext(S1, S2, opts)
        E24 = DF.Ext(S2, S4, opts)
        E14 = DF.Ext(E12.res, S4)
        ELM = DF.Ext(E12.res, M)
        ELN = DF.Ext(E12.res, N)
        EMN = DF.Ext(M, N, opts)
        E2N = DF.Ext(E24.res, N)
        @test DF.dim(ELM, 1) == DF.dim(EMN, 1) == DF.dim(ELN, 2) == 1

        # P1 is both projective and injective. Its summands create actual
        # coboundaries without changing the one-dimensional extension classes.
        ba = DF.boundaries(ELM, 1)
        bb = DF.boundaries(EMN, 1)
        @test size(ba, 2) > 0
        @test size(bb, 2) > 0
        alpha = DF.representative(ELM, 1, K[1])
        beta = DF.representative(EMN, 1, K[1])
        _, expected, base_cocycle = DF.yoneda_product(
            EMN, 1, K[1], ELM, 1, K[1]; ELN, return_cocycle=true)
        @test !all(iszero, expected)
        @test DF.coordinates(ELN, 2, base_cocycle) == expected
        for da in (zeros(K, length(alpha)), ba[:, 1]),
            db in (zeros(K, length(beta)), bb[:, 1])
            a = alpha + da
            b = beta + db
            @test DF.coordinates(ELM, 1, a) == K[1]
            @test DF.coordinates(EMN, 1, b) == K[1]
            @test ELM.complex.d[2] * a == zeros(K, ELM.complex.dims[3])
            @test EMN.complex.d[2] * b == zeros(K, EMN.complex.dims[3])
            lift = DF.Functoriality._lift_cocycle_to_chainmap_coeff(
                ELM.res, EMN.res, ELM, 1, a; upto=1)
            # This is the classical unshifted comparison convention, dF=Fd.
            # No Koszul sign is inserted in this Yoneda composition model.
            @test EMN.res.d_mat[1] * lift[2] == lift[1] * ELM.res.d_mat[2]
            product = DF.Algebras._yoneda_cocycle(EMN, 1, b, ELM, 1, a, ELN, nothing)
            @test DF.coordinates(ELN, 2, product) == expected
            # A pure boundary in either factor must induce the zero class.
            boundary_product = DF.Algebras._yoneda_cocycle(
                EMN, 1, bb[:, 1], ELM, 1, a, ELN, nothing)
            @test DF.coordinates(ELN, 2, boundary_product) == zeros(K, 1)
        end
        boundary_product = DF.Algebras._yoneda_cocycle(
            EMN, 1, beta, ELM, 1, ba[:, 1], ELN, nothing)
        @test DF.coordinates(ELN, 2, boundary_product) == zeros(K, 1)

        # Naturality under actual inclusions/projections, not just identity or
        # scalar endomorphisms. First enlarge the middle and target modules.
        a = DF.ext_map_second(E12, ELM, i2; t=1) * K[1]
        beta2 = DF.ext_map_second(E24, E2N, i4; t=1) * K[1]
        b = DF.ext_map_first(EMN, E2N, p2; t=1) * beta2
        _, product = DF.yoneda_product(EMN, 1, b, ELM, 1, a; ELN)
        _, base_product = DF.yoneda_product(E24, 1, K[1], E12, 1, K[1]; ELN=E14)
        pushed_product = DF.ext_map_second(E14, ELN, i4; t=2) * base_product
        @test product == pushed_product
        @test DF.ext_map_second(ELN, E14, p4; t=2) * product == base_product
        # Balancing at the middle argument: beta o (i_* alpha) = (i^* beta) o alpha.
        restricted_beta = DF.ext_map_first(E2N, EMN, i2; t=1) * b
        _, balanced_product = DF.yoneda_product(E2N, 1, restricted_beta,
                                                E12, 1, K[1]; ELN)
        @test product == balanced_product

        # Contravariant naturality in the first argument.
        L2, _, _, projection, _ = MD.direct_sum_with_maps(S1, P1)
        EL2M = DF.Ext(L2, M, opts)
        EL2N = DF.Ext(EL2M.res, N)
        pulled_alpha = DF.ext_map_first(EL2M, ELM, projection; t=1) * a
        _, pulled_product = DF.yoneda_product(EMN, 1, b, EL2M, 1, pulled_alpha; ELN=EL2N)
        @test pulled_product == DF.ext_map_first(EL2N, ELN, projection; t=2) * product

        # Reorient P_2(S1). This is the same resolution up to a basis change,
        # but the identity comparison in degree two is minus the identity.
        # Reading an old cochain in the new target coordinates gives the wrong
        # sign over QQ/odd primes even though both Ext dimensions are one.
        copied_poset = FF.FinitePoset(copy(FF.leq_matrix(P)))
        copied_S1 = _derived_window_interval(copied_poset, 1, 1, field)
        copied_S4 = _derived_window_interval(copied_poset, 4, 4, field)
        copied_res = DF.projective_resolution(copied_S1, OPT.ResolutionOptions(maxlen=3))
        for (res, target) in ((E12.res, S4), (copied_res, copied_S4))
            signs = [t == 2 ? -one(K) : one(K) for t in 0:(length(res.Pmods)-1)]
            factors = [signs[t] * signs[t+1] for t in eachindex(res.d_mat)]
            changed_d = [factors[t] .* res.d_mat[t] for t in eachindex(res.d_mat)]
            changed_mor = [MD.PMorphism(d.dom, d.cod,
                [factors[t] .* component for component in d.comps])
                for (t, d) in enumerate(res.d_mor)]
            changed_res = DF.ProjectiveResolution(res.M, res.Pmods, res.gens,
                                                  changed_mor, changed_d, res.aug)
            @test DF.check_projective_resolution(changed_res).valid
            changed_target = DF.Ext(changed_res, target)
            _, changed_product, changed_cocycle = DF.yoneda_product(
                E24, 1, K[1], E12, 1, K[1]; ELN=changed_target, return_cocycle=true)
            # Batch preparation must perform the same target-resolution
            # transport, including the sign over odd characteristics.
            _, table, cocycles = DF.yoneda_product(E24, 1, reshape(K[1,-1,0],1,:),
                E12, 1, reshape(K[1,-1],1,:); ELN=changed_target, return_cocycle=true)
            for i in 1:2, j in 1:3
                scale = K[1,-1,0][j] * K[1,-1][i]
                @test table[:,j,i] == scale .* changed_product
                @test cocycles[:,j,i] == scale .* changed_cocycle
            end
            @test changed_product == -base_product
            @test changed_cocycle == -DF.representative(E14, 2, base_product)
            @test DF.coordinates(changed_target, 2, changed_cocycle) == changed_product
            if res.M === S1
                @test changed_product ==
                          DF.ext_map_first(changed_target, E14, IR.id_morphism(S1); t=2) * base_product
            end
        end
    end
end

@testset "Connecting homomorphisms: split and nonsplit extensions on the diamond" begin
    with_fields(FIELDS_FULL) do field
        Q = diamond_poset()
        Qop = FF.FinitePoset(transpose(FF.leq_matrix(Q)))
        simple(P, v) = _derived_window_interval(P, v, v, field)
        S1, S4, R4 = simple(Q, 1), simple(Q, 4), simple(Qop, 4)
        function extension(P, u, v, split)
            # 0 -> S_v -> B -> S_u -> 0, with edge u -> v zero or the identity.
            A, C = simple(P, v), simple(P, u)
            B = split ? MD.direct_sum(A, C) : _derived_window_interval(P, u, v, field)
            i = MD.PMorphism(A, B, [CM.ones(field, B.dims[j], A.dims[j]) for j in 1:P.n])
            p = MD.PMorphism(B, C, [CM.ones(field, C.dims[j], B.dims[j]) for j in 1:P.n])
            return TamerOp.AbelianCategories.short_exact_sequence(i, p)
        end

        # The two paths from 1 to 4 give one relation. All four connecting
        # maps have one-dimensional source and target. A split extension
        # gives zero, while the edge through vertex 2 gives an isomorphism.
        for split in (true, false)
            lower = extension(Q, 1, 2, split)
            upper = extension(Q, 2, 4, split)
            opposite = extension(Qop, 4, 2, split)
            eopts = OPT.DerivedFunctorOptions(maxdeg=1)
            topts = OPT.DerivedFunctorOptions(maxdeg=2)
            first = DF.ExtLongExactSequenceFirst(lower, S4, eopts)
            second = DF.ExtLongExactSequenceSecond(S1, upper, eopts)
            tor1 = DF.TorLongExactSequenceFirst(S1, opposite, topts)
            tor2 = DF.TorLongExactSequenceSecond(R4, lower, topts)
            for seq in (first, second, tor1, tor2)
                delta = DF.sequence_maps(seq; degree=last(DF.degree_range(seq))).delta
                @test size(delta) == (1, 1)
                @test iszero(delta) == split
            end
            @test first.delta[2] == DF.connecting_hom_first(first.EA, first.EB, first.EC, lower; t=1)
            @test second.delta[2] == DF.connecting_hom(second.EA, second.EB, second.EC, upper.i, upper.p; t=1)
        end
    end
end

@testset "DerivedFunctors Hom workspace parity" begin
    field = CM.QQField()
    K = CM.coeff_type(field)
    Q = chain_poset(4)

    Sm = Vector{MD.PModule{K}}(undef, Q.n)
    for v in 1:Q.n
        Hv = one_by_one_fringe(Q, FF.principal_upset(Q, v), FF.principal_downset(Q, v);
                               scalar=one(K), field=field)
        Sm[v] = IR.pmodule_from_fringe(Hv)
    end
    S1, S2, S3, S4 = Sm

    resS1 = DF.projective_resolution(S1, TO.ResolutionOptions(maxlen=4))
    A = S4
    C = S3
    B, i, p = direct_sum_with_split_sequence(A, C)
    EMA = DF.Ext(resS1, A)
    EMB = DF.Ext(resS1, B)
    EMC = DF.Ext(resS1, C)

    A1 = S3
    C1 = S2
    B1, i1, p1 = direct_sum_with_split_sequence(A1, C1)
    resN = DF.injective_resolution(S4, TO.ResolutionOptions(maxlen=3))
    EA = TO.ExtInjective(A1, resN)
    EB = TO.ExtInjective(B1, resN)
    EC = TO.ExtInjective(C1, resN)

    old_hom_solve_cache = DF.Functoriality._FUNCTORIALITY_USE_HOM_SOLVE_WORKSPACE_CACHE[]
    old_hom_basis_plan = DF.Functoriality._FUNCTORIALITY_USE_HOM_BASIS_SOLVE_PLAN_CACHE[]
    try
        DF.Functoriality._FUNCTORIALITY_USE_HOM_SOLVE_WORKSPACE_CACHE[] = false
        DF.Functoriality._FUNCTORIALITY_USE_HOM_BASIS_SOLVE_PLAN_CACHE[] = false
        lift_off = DF.Functoriality.lift_chainmap(resS1, resS1, IR.id_morphism(S1); maxlen=2)
        delta_off = DF.connecting_hom(EMA, EMB, EMC, i, p; t=2)
        delta_first_off = DF.connecting_hom_first(EA, EB, EC, i1, p1; t=1)
        ext_first_off = DF.ext_map_first(EA, EB, i1; t=1)
        ext_second_off = DF.ext_map_second(EC, EC, IR.id_morphism(S4); t=1)
        les_first_off = DF.ExtLongExactSequenceFirst(A1, B1, C1, S4, i1, p1,
                                                     TO.DerivedFunctorOptions(maxdeg=1, model=:injective))

        DF.Functoriality._FUNCTORIALITY_USE_HOM_SOLVE_WORKSPACE_CACHE[] = true
        DF.Functoriality._FUNCTORIALITY_USE_HOM_BASIS_SOLVE_PLAN_CACHE[] = true
        lift_on = DF.Functoriality.lift_chainmap(resS1, resS1, IR.id_morphism(S1); maxlen=2)
        delta_on = DF.connecting_hom(EMA, EMB, EMC, i, p; t=2)
        delta_first_on = DF.connecting_hom_first(EA, EB, EC, i1, p1; t=1)
        ext_first_on = DF.ext_map_first(EA, EB, i1; t=1)
        ext_second_on = DF.ext_map_second(EC, EC, IR.id_morphism(S4); t=1)
        les_first_on = DF.ExtLongExactSequenceFirst(A1, B1, C1, S4, i1, p1,
                                                    TO.DerivedFunctorOptions(maxdeg=1, model=:injective))

        @test length(lift_on) == length(lift_off)
        @test all(lift_on[k] == lift_off[k] for k in eachindex(lift_on))
        @test delta_on == delta_off
        @test delta_first_on == delta_first_off
        @test ext_first_on == ext_first_off
        @test ext_second_on == ext_second_off
        @test les_first_on.pH == les_first_off.pH
        @test les_first_on.iH == les_first_off.iH
        @test les_first_on.delta == les_first_off.delta
    finally
        DF.Functoriality._FUNCTORIALITY_USE_HOM_SOLVE_WORKSPACE_CACHE[] = old_hom_solve_cache
        DF.Functoriality._FUNCTORIALITY_USE_HOM_BASIS_SOLVE_PLAN_CACHE[] = old_hom_basis_plan
    end
end

@testset "Projective lift identity regression on grid direct sum" begin
    field = CM.QQField()
    K = CM.coeff_type(field)

    function dense_grid_poset(nx::Int, ny::Int)
        n = nx * ny
        rel = falses(n, n)
        @inbounds for y1 in 1:ny, x1 in 1:nx
            i = x1 + (y1 - 1) * nx
            for y2 in y1:ny, x2 in x1:nx
                j = x2 + (y2 - 1) * nx
                rel[i, j] = true
            end
        end
        return FF.FinitePoset(rel; check=false)
    end

    @inline grid2_index(row::Int, col::Int) = row + (col - 1) * 2

    function interval_module(P, lo::Int, hi::Int)
        H = FF.one_by_one_fringe(
            P,
            FF.principal_upset(P, lo),
            FF.principal_downset(P, hi),
            one(K);
            field=field,
        )
        return IR.pmodule_from_fringe(H)
    end

    function sum_modules(mods)
        M = mods[1]
        for i in 2:length(mods)
            M = MD.direct_sum(M, mods[i])
        end
        return M
    end

    function grid_module(Q; variant::Int)
        m = div(FF.nvertices(Q), 2)
        specs = variant == 1 ? [
            (grid2_index(1, 1), grid2_index(2, m)),
            (grid2_index(1, 1), grid2_index(1, m)),
            (grid2_index(2, 1), grid2_index(2, m)),
            (grid2_index(1, 2), grid2_index(2, max(2, m - 1))),
        ] : [
            (grid2_index(1, 1), grid2_index(2, m)),
            (grid2_index(1, max(1, cld(m, 2))), grid2_index(2, m)),
            (grid2_index(1, 2), grid2_index(1, m)),
            (grid2_index(2, 2), grid2_index(2, max(2, m - 1))),
        ]
        return sum_modules([interval_module(Q, lo, hi) for (lo, hi) in specs])
    end

    Q = dense_grid_poset(2, 6)
    A = grid_module(Q; variant=1)
    B = grid_module(Q; variant=2)
    S = MD.direct_sum(A, B)
    idS = MD.id_morphism(S)
    res = DF.projective_resolution(S, OPT.ResolutionOptions(maxlen=2); threads=false)
    res_alt = DF.projective_resolution(S, OPT.ResolutionOptions(maxlen=2); threads=false)

    @test_throws AssertionError DF.Functoriality.lift_chainmap(res, res, idS; maxlen=3)
    lift = DF.Functoriality.lift_chainmap(res, res, idS; maxlen=2)
    @test length(lift) == 3
    @test all(size(lift[k]) == (length(res.gens[k]), length(res.gens[k])) for k in eachindex(lift))
    for k in eachindex(lift)
        n = length(res.gens[k])
        if n == 0
            @test nnz(lift[k]) == 0
        else
            idx = collect(1:n)
            expect = sparse(idx, idx, fill(one(K), n), n, n)
            @test lift[k] == expect
        end
    end

    lift_alt = DF.Functoriality.lift_chainmap(res, res_alt, idS; maxlen=2)
    @test length(lift_alt) == 3
    phi0 = DF.Resolutions._projective_component(res, res_alt, 1, lift_alt[1])
    lhs0 = DF.compose(res_alt.aug, phi0)
    rhs0 = DF.compose(idS, res.aug)
    @test all(lhs0.comps[u] == rhs0.comps[u] for u in eachindex(lhs0.comps))
    phi_prev = phi0
    for k in 1:2
        phik = DF.Resolutions._projective_component(res, res_alt, k+1, lift_alt[k+1])
        lhsk = DF.compose(res_alt.d_mor[k], phik)
        rhsk = DF.compose(phi_prev, res.d_mor[k])
        @test all(lhsk.comps[u] == rhsk.comps[u] for u in eachindex(lhsk.comps))
        phi_prev = phik
    end

    P = chain_poset(3)
    pi_of_q = Vector{Int}(undef, FF.nvertices(Q))
    @inbounds for col in 1:6
        p = min(3, max(1, cld(3 * col, 6)))
        pi_of_q[grid2_index(1, col)] = p
        pi_of_q[grid2_index(2, col)] = p
    end
    pi = TO.Encoding.EncodingMap(Q, P, pi_of_q)

    F = TO.ChangeOfPosets.pushforward_left_complex(
        pi,
        idS,
        OPT.DerivedFunctorOptions(maxdeg=1);
        check=true,
        res_dom=res,
        res_cod=res,
        threads=false,
    )
    @test length(F.comps) == 3
    @test F.tmin == -2
    @test F.tmax == 0
    @test all(F.comps[i].dom.dims == F.comps[i].cod.dims for i in eachindex(F.comps))
end

@testset "ChangeOfPosets derived caches reuse cochain maps and induced morphisms" begin
    field = CM.QQField()
    K = CM.coeff_type(field)
    Q = chain_poset(4)
    P = chain_poset(2)
    pi = TO.Encoding.EncodingMap(Q, P, [1, 1, 2, 2])
    M = IR.pmodule_from_fringe(one_by_one_fringe(Q,
                                                 FF.principal_upset(Q, 2),
                                                 FF.principal_downset(Q, 4);
                                                 scalar=one(K), field=field))
    idM = MD.id_morphism(M)
    df = OPT.DerivedFunctorOptions(maxdeg=1)
    resP = DF.projective_resolution(M, OPT.ResolutionOptions(maxlen=2))
    resI = DF.injective_resolution(M, OPT.ResolutionOptions(maxlen=2))
    sc = CM.SessionCache()

    F1 = TO.ChangeOfPosets.pushforward_left_complex(
        pi,
        idM,
        df;
        check=true,
        res_dom=resP,
        res_cod=resP,
        threads=false,
        session_cache=sc,
    )
    F2 = TO.ChangeOfPosets.pushforward_left_complex(
        pi,
        idM,
        df;
        check=true,
        res_dom=resP,
        res_cod=resP,
        threads=false,
        session_cache=sc,
    )
    @test F1 === F2

    L1 = TO.ChangeOfPosets.Lpushforward_left(
        pi,
        idM,
        df;
        check=true,
        res_dom=resP,
        res_cod=resP,
        threads=false,
        session_cache=sc,
    )
    L2 = TO.ChangeOfPosets.Lpushforward_left(
        pi,
        idM,
        df;
        check=true,
        res_dom=resP,
        res_cod=resP,
        threads=false,
        session_cache=sc,
    )
    @test L1 === L2

    G1 = TO.ChangeOfPosets.pushforward_right_complex(
        pi,
        idM,
        df;
        check=true,
        res_dom=resI,
        res_cod=resI,
        threads=false,
        session_cache=sc,
    )
    G2 = TO.ChangeOfPosets.pushforward_right_complex(
        pi,
        idM,
        df;
        check=true,
        res_dom=resI,
        res_cod=resI,
        threads=false,
        session_cache=sc,
    )
    @test G1 === G2

    R1 = TO.ChangeOfPosets.Rpushforward_right(
        pi,
        idM,
        df;
        check=true,
        res_dom=resI,
        res_cod=resI,
        threads=false,
        session_cache=sc,
    )
    R2 = TO.ChangeOfPosets.Rpushforward_right(
        pi,
        idM,
        df;
        check=true,
        res_dom=resI,
        res_cod=resI,
        threads=false,
        session_cache=sc,
    )
    @test R1 === R2
end

@testset "A32 derived right pushforward cycle oracle" begin
    owner = TO.ChangeOfPosets
    MC = TO.ModuleComplexes
    # The order complex is a circle: its constant rank-two diagram has H^0
    # and H^1 of dimension two and no higher cohomology. Scalar and nilpotent
    # coefficient maps act on both copies in the same way.
    for field in (CM.QQField(),CM.F2(),CM.F3(),CM.Fp(101))
        K = CM.coeff_type(field)
        order = Matrix{Bool}(I,6,6)
        for (u,v) in ((1,4),(2,4),(2,5),(3,5),(3,6),(1,6))
            order[u,v] = true
        end
        Q = FF.FinitePoset(order); P = chain_poset(1)
        pi = TO.Encoding.EncodingMap(Q,P,ones(Int,6))
        N = MD.PModule{K}(Q,fill(2,6),
            Dict((u,v)=>Matrix{K}(I,2,2) for (u,v) in FF.cover_edges(Q)))
        opts = OPT.DerivedFunctorOptions(maxdeg=2)
        res = DF.injective_resolution(N,OPT.ResolutionOptions(maxlen=3,check=true);threads=false)
        for A in (CM.coerce(field,2)*Matrix{K}(I,2,2), K[0 1;0 0]), threads in (false,true)
            f = MD.PMorphism(N,N,[copy(A) for _ in 1:6])
            sc = CM.SessionCache()
            F = owner.pushforward_right_complex(pi,f,opts;res_dom=res,res_cod=res,threads,session_cache=sc)
            @test MC.check_module_complex(F.C).valid
            @test MC.check_module_complex(F.D).valid
            @test MC.check_module_complex_map(F).valid
            @test owner.pushforward_right_complex(pi,f,opts;res_dom=res,res_cod=res,threads,session_cache=sc) === F
            for t in 0:2
                g = MC.induced_map_on_cohomology_modules(F,t)
                @test g.dom.dims == g.cod.dims == [t<2 ? 2 : 0]
                @test MD.check_morphism(g).valid
                if t<2
                    B = Matrix(g.comps[1])
                    if iszero(A[1,2])
                        @test B == A
                    else
                        @test FL.rank(B)==1
                        @test iszero(B*B)
                    end
                end
            end
            CM._clear_session_cache!(sc)
            G = owner.pushforward_right_complex(pi,f,opts;res_dom=res,res_cod=res,threads,session_cache=sc)
            @test G !== F
            @test all(a.comps==b.comps for (a,b) in zip(F.comps,G.comps))
        end
    end
end

@testset "ChangeOfPosets uses exactly the requested resolution prefix" begin
    CO = TO.ChangeOfPosets
    MC = TO.ModuleComplexes
    Q = triangle_boundary_poset()
    pi = EN.EncodingMap(Q, chain_poset(1), ones(Int, 6))
    # The order complex is a circle. Both derived functors applied to the
    # constant diagram have one generator in degrees zero and one.
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        M = MD.PModule{K}(Q, ones(Int, 6),
            Dict(e => ones(K,1,1) for e in FF.cover_edges(Q)))
        id = MD.id_morphism(M)
        scale = CM.coerce(field, 2)
        f = MD.PMorphism(M, M, [fill(scale,1,1) for _ in 1:6])
        for (resolve, push, derived, sign) in (
            (DF.projective_resolution, CO.pushforward_left_complex, TO.derived_pushforward_left, -1),
            (DF.injective_resolution, CO.pushforward_right_complex, TO.derived_pushforward_right, 1))
            long = resolve(M, OPT.ResolutionOptions(maxlen=3); threads=false)
            short = resolve(M, OPT.ResolutionOptions(maxlen=1); threads=false)
            sc = CM.SessionCache()
            for d in (0, 1, 2)
                df = OPT.DerivedFunctorOptions(maxdeg=d)
                @testset "degree $d, direction $sign" begin
                    C = push(pi, M, df; res=long, threads=false, session_cache=sc)
                    @test (C.tmin,C.tmax) == minmax(0,sign*(d+1))
                    @test length(C.terms) == d+2
                    @test length(C.diffs) == d+1
                    @test MC.check_module_complex(C).valid
                    objects = derived(pi, M; opts=df, res=long, session_cache=sc)
                    @test [only(N.dims) for N in objects] == [Int(i <= 1) for i in 0:d]
                    F = push(pi, id, df; res_dom=long, res_cod=long, threads=true, session_cache=sc)
                    @test F.C === F.D === C
                    @test MC.check_module_complex_map(F).valid
                    @test length(F.comps) == d+2
                    @test all(A == Matrix{K}(I,size(A)...) for g in F.comps for A in g.comps)
                    maps = derived(pi, f, df; res_dom=long, res_cod=long, session_cache=sc)
                    @test length(maps) == d+1
                    for i in 0:d
                        n = Int(i <= 1)
                        @test MC.cohomology_module(C, sign*i).dims == [n]
                        @test only(maps[i+1].comps) == fill(scale,n,n)
                    end
                end
            end
            df = OPT.DerivedFunctorOptions(maxdeg=0)
            for (a,b) in ((long,short),(short,long))
                F = push(pi, f, df; res_dom=a, res_cod=b)
                @test MC.check_module_complex_map(F).valid
                @test only(MC.induced_map_on_cohomology_modules(F,0).comps) == fill(scale,1,1)
            end
            df = OPT.DerivedFunctorOptions(maxdeg=1)
            @test_throws ArgumentError push(pi, M, df; res=short)
            @test_throws ArgumentError push(pi, f, df; res_dom=long, res_cod=short)
            @test_throws ArgumentError derived(pi, f, df; res_dom=short, res_cod=long)
            other = resolve(deepcopy(M), OPT.ResolutionOptions(maxlen=2); threads=false)
            @test_throws ArgumentError push(pi, M, df; res=other)
            @test_throws ArgumentError push(pi, id, df; res_dom=other, res_cod=long)
            @test length(long.d_mor) == 3
        end
    end
end

@testset "Connecting homomorphisms: nonsplit extension gives nonzero delta" begin
    with_fields(FIELDS_FULL) do field
        # On the 2-element chain 1<2, Ext^1(S1,S2) has dimension 1.
        # The interval module k[1,2] (dims [1,1] and identity map along 1<2)
        # is a nonsplit extension 0 -> S2 -> k[1,2] -> S1 -> 0.
        P = chain_poset(2)
        K = CM.coeff_type(field)

        S1 = IR.pmodule_from_fringe(one_by_one_fringe(P, FF.principal_upset(P, 1), FF.principal_downset(P, 1); scalar=one(K), field=field))
        S2 = IR.pmodule_from_fringe(one_by_one_fringe(P, FF.principal_upset(P, 2), FF.principal_downset(P, 2); scalar=one(K), field=field))
        I12 = IR.pmodule_from_fringe(one_by_one_fringe(P, FF.principal_upset(P, 1), FF.principal_downset(P, 2); scalar=one(K), field=field))

        # i: S2 -> I12 is inclusion on stalk 2.
        comps_i = [CM.zeros(field, I12.dims[v], S2.dims[v]) for v in 1:P.n]
        comps_i[2] = CM.eye(field, 1)
        i = MD.PMorphism(S2, I12, comps_i)

        # p: I12 -> S1 is projection on stalk 1.
        comps_p = [CM.zeros(field, S1.dims[v], I12.dims[v]) for v in 1:P.n]
        comps_p[1] = CM.eye(field, 1)
        p = MD.PMorphism(I12, S1, comps_p)

        # Fix M = S1. Then delta^0: Hom(S1,S1) -> Ext^1(S1,S2) sends id to the extension class,
        # so it must be nonzero (hence rank 1, since both sides are 1-dimensional).
        resM = DF.projective_resolution(S1, TO.ResolutionOptions(maxlen=2))
        EMA = DF.Ext(resM, S2)
        EMB = DF.Ext(resM, I12)
        EMC = DF.Ext(resM, S1)
        delta0 = DF.connecting_hom(EMA, EMB, EMC, i, p; t=0)

        # The packaged long exact sequence should expose the same delta^0.
        les = TO.ExtLongExactSequenceSecond(S1, S2, I12, S1, i, p, TO.DerivedFunctorOptions(maxdeg=0))
        @test FL.rank(delta0) == 1
        @test FL.rank(les.delta[1]) == 1
        @test les.delta[1] == delta0
    end
end

@testset "ExtAlgebra: cached multiplication agrees with yoneda_product" begin
    with_fields(FIELDS_FULL) do field
        P = diamond_poset()
        K = CM.coeff_type(field)
        c(x) = CM.coerce(field, x)

        # Build simples S1..S4 as 1x1 fringe modules, then as poset-modules.
        Sm = Vector{MD.PModule{K}}(undef, P.n)
        for v in 1:P.n
            Hv = one_by_one_fringe(P, FF.principal_upset(P, v), FF.principal_downset(P, v); scalar=one(K), field=field)
            Sm[v] = IR.pmodule_from_fringe(Hv)
        end
        S1, S2, S3, S4 = Sm

        # We take a direct sum with enough structure to produce nontrivial Ext in degree 1
        # and allow products in degree 2 on the diamond.
        #
        # M = S1 oplus S2 oplus S4 is small but already contains:
        # - degree-1 extension classes among summands, and
        # - degree-2 composites (in the full Ext(M,M)).
        M12, _, _ = direct_sum_with_split_sequence(S1, S2)
        M, _, _ = direct_sum_with_split_sequence(M12, S4)

        A = TO.ExtAlgebra(M, TO.DerivedFunctorOptions(maxdeg=2))
        E = A.E

        # Sanity: dimensions agree with the underlying Ext space.
        for t in 0:E.tmax
            @test DF.dim(A, t) == DF.dim(E, t)
        end
        @test [DF.dim(A, t) for t in 0:2] == [3, 2, 1]

        # The unit should act as both-sided identity on every homogeneous degree <= tmax.
        oneA = one(A)
        for t in 0:E.tmax
            dt = DF.dim(A, t)
            if dt == 0
                continue
            end

            # Deterministic "generic" element: (1,2,3,...,dt).
            x = DF.element(A, t, [c(i) for i in 1:dt])

            @test (oneA * x).coords == x.coords
            @test (x * oneA).coords == x.coords
        end

        # Only a table request should populate the cache.
        if E.tmax >= 2 && DF.dim(A, 1) > 0
            d1 = DF.dim(A, 1)
            x = DF.element(A, 1, [c(i) for i in 1:d1])
            y = DF.element(A, 1, [c(d1 - i + 1) for i in 1:d1])

            prod1 = x * y
            @test isempty(DF.cached_product_degrees(A))
            table = DF.multiplication_matrix(A, 1, 1)
            @test DF.cached_product_degrees(A) == [(1, 1)]
            prod2 = x * y
            @test DF.multiplication_matrix(A, 1, 1) === table
            @test table * kron(x.coords, y.coords) == prod1.coords

            # Cached multiplication must match a direct call to the mathematical core (Yoneda product)
            # in the same Ext space and bases.
            _, coords_direct = TO.DerivedFunctors.yoneda_product(A.E, 1, x.coords, A.E, 1, y.coords; ELN=A.E)
            @test prod1.coords == coords_direct
            @test prod2.coords == coords_direct
        end

        # Associativity in the cached algebra (within truncation).
        #
        # On the diamond, Ext^3 is expected to vanish for many modules; we therefore test an
        # associativity instance that stays inside degrees <= 2 by including a degree-0 factor.
        if E.tmax >= 2 && DF.dim(A, 1) > 0
            d1 = DF.dim(A, 1)

            # First basis direction e_1
            a = DF.element(A, 1, [one(K); zeros(K, d1 - 1)])

            # Last basis direction e_{d1}
            b = DF.element(A, 1, [zeros(K, d1 - 1); one(K)])

            c0 = oneA

            @test ((a * b) * c0).coords == (a * (b * c0)).coords
            @test ((c0 * a) * b).coords == (c0 * (a * b)).coords
        end
    end
end

@testset "Sparse assembly replacements (dense->sparse removed)" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        c(x) = CM.coerce(field, x)

        # 0) _append_scaled_triplets! matches the old findnz(sparse(F)) pattern (up to matrix equality)
        let
            F = [c(1) c(0); c(2) c(3)]
            I1 = Int[]; J1 = Int[]; V1 = K[]
            TO.CoreModules._append_scaled_triplets!(I1, J1, V1, F, 10, 20; scale=c(2))

            S1 = sparse(I1, J1, V1, 12, 22)

            Ii, Ji, Vi = findnz(sparse(F))
            S2 = sparse(Ii .+ 10, Ji .+ 20, Vi .* c(2), 12, 22)

            @test S1 == S2
        end

        # Build a small poset and module with nontrivial (but diagonal) structure maps.
        P = chain_poset(3)
        dims = fill(2, 3)

        A12 = [c(1) c(0); c(0) c(2)]
        A23 = [c(3) c(0); c(0) c(5)]

        edge_maps = Dict{Tuple{Int,Int}, Matrix{K}}()
        edge_maps[(1,2)] = A12
        edge_maps[(2,3)] = A23

        M = MD.PModule{K}(P, dims, edge_maps)

        # 1) _coeff_matrix_upsets: new sparse assembly equals old dense->sparse reference
        let
            U1 = TO.FiniteFringe.principal_upset(P, 1)
            U2 = TO.FiniteFringe.principal_upset(P, 2)
            U3 = TO.FiniteFringe.principal_upset(P, 3)
            domU = [U1, U2, U3]
            codU = [U1, U2, U3]

            Cnew = DF._coeff_matrix_upsets(domU, codU, K)

            Cold_dense = CM.zeros(field, length(codU), length(domU))
            for i in 1:length(domU), j in 1:length(codU)
                cval = one(K)
                for v in codU[j]
                    if !(v in domU[i])
                        cval = zero(K)
                        break
                    end
                end
                Cold_dense[j,i] = cval
            end
            Cold = sparse(Cold_dense)

            @test Cnew == Cold
            @test Cnew isa SparseMatrixCSC{K,Int}
        end

        # 1b) _coeff_matrix_upsets(P, dom_bases, cod_bases, f) agrees with the top-vertex matrix
        #
        # On a chain poset, vertex n is a top element. At that vertex, all principal upsets
        # are active, so the morphism component matrix is the full coefficient matrix.
        let
            P = chain_poset(3)
            DF = TO.DerivedFunctors

            # A simple module with zero structure maps. This forces projective_cover to
            # pick generators at multiple vertices in a predictable way, producing a
            # nontrivial next-stage differential P1 -> P0.
            dims = fill(1, 3)
            edge_maps = Dict{Tuple{Int,Int}, Matrix{K}}()
            edge_maps[(1,2)] = CM.zeros(field, 1, 1)
            edge_maps[(2,3)] = CM.zeros(field, 1, 1)
            M = MD.PModule{K}(P, dims, edge_maps)

            P0, pi0, gens0 = IR.projective_cover(M)
            Ker, iota = TO.kernel_with_inclusion(pi0)
            P1, pi1, gens1 = IR.projective_cover(Ker)

            # Differential d : P1 -> P0
            d = DF.compose(iota, pi1)

            dom_bases = [v for group in gens1 for (v, _) in group]
            cod_bases = [v for group in gens0 for (v, _) in group]

            C = DF._coeff_matrix_upsets(P, dom_bases, cod_bases, d)

            # On the chain poset(3), vertex 3 is top, so all summands are active there.
            @test C == sparse(d.comps[3])
            @test C isa SparseMatrixCSC{K,Int}
        end


        # 2) _hom_on_projectives: dense & sparse coeff match dense reference
        let
            dom_gens = [3,2,1]
            cod_gens = [3,2,1]

            dom_offsets = zeros(Int, length(dom_gens) + 1)
            cod_offsets = zeros(Int, length(cod_gens) + 1)
            for i in 1:length(dom_gens)
                dom_offsets[i+1] = dom_offsets[i] + M.dims[dom_gens[i]]
                cod_offsets[i+1] = cod_offsets[i] + M.dims[cod_gens[i]]
            end

            coeff_dense = [
                c(1) c(0) c(0);
                c(2) c(3) c(0);
                c(0) c(4) c(5)
            ]
            coeff_sparse = sparse(coeff_dense)

            # Old dense reference
            Fref_dense = CM.zeros(field, dom_offsets[end], cod_offsets[end])
            for i in 1:length(dom_gens), j in 1:length(cod_gens)
                cval = coeff_dense[j,i]
                iszero(cval) && continue
                ui = dom_gens[i]
                vj = cod_gens[j]
                A = MD.map_leq(M, vj, ui)
                rows = (dom_offsets[i] + 1):dom_offsets[i+1]
                cols = (cod_offsets[j] + 1):cod_offsets[j+1]
                Fref_dense[rows, cols] .+= cval .* A
            end
            Fref = sparse(Fref_dense)

            F1 = DF.ExtTorSpaces._hom_on_projectives(M, dom_gens, cod_gens, dom_offsets, cod_offsets, coeff_dense)
            F2 = DF.ExtTorSpaces._hom_on_projectives(M, dom_gens, cod_gens, dom_offsets, cod_offsets, coeff_sparse)

            @test F1 == sparse(Fref_dense)
            @test F2 == sparse(Fref_dense)
            @test F1 isa SparseMatrixCSC{K,Int}
            @test F2 isa SparseMatrixCSC{K,Int}
        end

        # 3) _tensor_on_projectives: dense & sparse coeff match dense reference
        let
            dom_bases = [1,2]
            cod_bases = [2,3]

            dom_offsets = zeros(Int, length(dom_bases) + 1)
            cod_offsets = zeros(Int, length(cod_bases) + 1)
            for i in 1:length(dom_bases)
                dom_offsets[i+1] = dom_offsets[i] + M.dims[dom_bases[i]]
            end
            for j in 1:length(cod_bases)
                cod_offsets[j+1] = cod_offsets[j] + M.dims[cod_bases[j]]
            end

            coeff_dense = [
                c(0) c(1);
                c(2) c(0)
            ]
            coeff_sparse = sparse(coeff_dense)

            Bref_dense = CM.zeros(field, cod_offsets[end], dom_offsets[end])
            for i in 1:length(dom_bases), j in 1:length(cod_bases)
                cval = coeff_dense[j,i]
                iszero(cval) && continue
                u = dom_bases[i]
                v = cod_bases[j]
                A = MD.map_leq(M, u, v)
                rows = (cod_offsets[j] + 1):cod_offsets[j+1]
                cols = (dom_offsets[i] + 1):dom_offsets[i+1]
                Bref_dense[rows, cols] = cval .* A
            end
            Bref = sparse(Bref_dense)

            B1 = DF.ExtTorSpaces._tensor_on_projectives(M, dom_bases, cod_bases, dom_offsets, cod_offsets, coeff_dense)
            B2 = DF.ExtTorSpaces._tensor_on_projectives(M, dom_bases, cod_bases, dom_offsets, cod_offsets, coeff_sparse)

            @test B1 == Bref
            @test B2 == Bref
        end

        # 4) the map on summands matches the dense reference
        let
            f = IR.id_morphism(M)
            gens = [1,2,3]

            dom_offsets = zeros(Int, length(gens) + 1)
            cod_offsets = zeros(Int, length(gens) + 1)
            for i in 1:length(gens)
                dom_offsets[i+1] = dom_offsets[i] + f.dom.dims[gens[i]]
                cod_offsets[i+1] = cod_offsets[i] + f.cod.dims[gens[i]]
            end

            T = DF.ExtTorSpaces._map_on_summands(f, gens, dom_offsets, cod_offsets)

            Tref_dense = CM.zeros(field, cod_offsets[end], dom_offsets[end])
            for i in 1:length(gens)
                u = gens[i]
                rows = (cod_offsets[i] + 1):cod_offsets[i+1]
                cols = (dom_offsets[i] + 1):dom_offsets[i+1]
                Tref_dense[rows, cols] = f.comps[u]
            end
            @test T == sparse(Tref_dense)
        end
    end
end

@testset "DerivedFunctors packed active plans and lazy Ext/Hom internals" begin
    field = CM.QQField()
    K = CM.coeff_type(field)
    P = chain_poset(3)

    dims = fill(1, 3)
    edge_zero = Dict{Tuple{Int,Int},Matrix{K}}(
        (1, 2) => CM.zeros(field, 1, 1),
        (2, 3) => CM.zeros(field, 1, 1),
    )
    M = MD.PModule{K}(P, dims, edge_zero)
    N = MD.PModule{K}(P, dims, edge_zero)

    H = DF.Hom(M, N)
    @test getfield(H, :basis) === nothing
    B = DF.basis(H)
    @test length(B) == DF.dim(H)
    @test getfield(H, :basis) === B
    @test H.basis === B

    bases = [1, 3]
    plan1 = DF.Resolutions._packed_active_upset_plan(P, bases)
    @test plan1.base_pos == [1, 2]
    bases[1] = 2
    plan2 = DF.Resolutions._packed_active_upset_plan(P, bases)
    @test plan2.base_pos == [1, 2]
    @test plan1.data != plan2.data

    Einj, _, gens_at = IR._injective_hull(M; threads=false)
    basesD = [v for group in gens_at for (v, _) in group]
    @test DF.Resolutions._coeff_matrix_downsets(P, basesD, basesD, IR.id_morphism(Einj)) ==
          sparse(Matrix{K}(I, length(basesD), length(basesD)))

    df_proj = TO.DerivedFunctorOptions(maxdeg=1, model=:unified, canon=:projective)
    Eproj = DF.ExtSpace(M, N, df_proj)
    @test getfield(Eproj, :Eproj) !== nothing
    @test getfield(Eproj, :Einj) === nothing
    @test DF.dim(Eproj, 0) == DF.dim(getfield(Eproj, :Eproj), 0)
    @test getfield(Eproj, :Einj) === nothing
    Einj = DF.injective_model(Eproj)
    @test Einj === getfield(Eproj, :Einj)

    df_inj = TO.DerivedFunctorOptions(maxdeg=1, model=:unified, canon=:injective)
    Elazy = DF.ExtSpace(M, N, df_inj)
    @test getfield(Elazy, :Eproj) === nothing
    @test getfield(Elazy, :Einj) !== nothing
    @test DF.dim(Elazy, 0) == DF.dim(getfield(Elazy, :Einj), 0)
    @test getfield(Elazy, :Eproj) === nothing
    Eproj2 = DF.projective_model(Elazy)
    @test Eproj2 === getfield(Elazy, :Eproj)
end

@testset "DerivedFunctors injective resolution support-aware parity" begin
    field = CM.QQField()
    K = CM.coeff_type(field)
    P = chain_poset(4)
    edge = Dict{Tuple{Int,Int},Matrix{K}}(
        (1, 2) => CM.zeros(field, 1, 0),
        (2, 3) => CM.zeros(field, 0, 1),
        (3, 4) => CM.zeros(field, 1, 0),
    )
    M = MD.PModule{K}(P, [0, 1, 0, 1], edge)
    res = TO.ResolutionOptions(maxlen=2, minimal=false, check=false)

    function _manual_injective_resolution_fullsupport(M::MD.PModule{K}, maxlen::Int) where {K}
        n = FF.nvertices(M.Q)
        cc = MD._get_cover_cache(M.Q)
        map_memo = IR._indicator_new_array_memo(K, n)
        ws = IR._new_resolution_workspace(K)
        cokernel_cache = Vector{Any}(undef, n)
        fill!(cokernel_cache, nothing)
        full = collect(1:n)

        E0, iota0, gens0 = IR._injective_hull(
            M;
            cache=cc,
            map_memo=map_memo,
            workspace=ws,
            support_vertices=full,
            threads=false,
        )
        Emods = MD.PModule{K}[E0]
        gens = [[v for group in gens0 for (v, _) in group]]
        d_mor = MD.PMorphism{K}[]

        C0, pi0 = TO.cokernel_with_projection(iota0; cache=cc, incremental_cache=cokernel_cache)
        prevC, prevPi = C0, pi0

        for _ in 1:maxlen
            fill!(map_memo, nothing)
            En, iotan, gensn = IR._injective_hull(
                prevC;
                cache=cc,
                map_memo=map_memo,
                workspace=ws,
                support_vertices=full,
                threads=false,
            )
            push!(Emods, En)
            push!(gens, [v for group in gensn for (v, _) in group])
            push!(d_mor, DF.compose(iotan, prevPi))
            Cn, pin = TO.cokernel_with_projection(iotan; cache=cc, incremental_cache=cokernel_cache)
            prevC, prevPi = Cn, pin
        end

        return DF.InjectiveResolution{K}(M, Emods, gens, d_mor, iota0)
    end

    Rnew = DF.injective_resolution(M, res; threads=false)
    Rfull = _manual_injective_resolution_fullsupport(M, res.maxlen)

    @test Rnew.gens == Rfull.gens
    @test length(Rnew.d_mor) == length(Rfull.d_mor)
    @test Rnew.iota0.comps == Rfull.iota0.comps
    for i in eachindex(Rnew.d_mor)
        @test Rnew.d_mor[i].comps == Rfull.d_mor[i].comps
    end
end

@testset "DerivedFunctors projective Ext cochain decomposition parity" begin
    field = CM.QQField()
    K = CM.coeff_type(field)
    P = chain_poset(3)
    Hm = one_by_one_fringe(P, FF.principal_upset(P, 1), FF.principal_downset(P, 2); scalar=one(K), field=field)
    Hn = one_by_one_fringe(P, FF.principal_upset(P, 2), FF.principal_downset(P, 3); scalar=one(K), field=field)
    M = IR.pmodule_from_fringe(Hm)
    N = IR.pmodule_from_fringe(Hn)
    res = DF.projective_resolution(M, TO.ResolutionOptions(maxlen=2, minimal=false, check=false); threads=false)

    C, offs = DF.ExtTorSpaces._projective_ext_cochain_complex(res, N; threads=false)
    E = DF.Ext(res, N; threads=false)
    H = TamerOp.ChainComplexes.cohomology_data(C; degrees=0:1)

    @test C.dims == E.complex.dims
    @test C.d == E.complex.d
    @test offs == E.offsets
    @test [Ht.dimH for Ht in H] == [DF.dim(E, t) for t in 0:1]
end

@testset "DerivedFunctors injective-side comparison batching parity" begin
    field = CM.QQField()
    K = CM.coeff_type(field)
    P = chain_poset(3)
    Hm = one_by_one_fringe(P, FF.principal_upset(P, 1), FF.principal_downset(P, 2); scalar=one(K), field=field)
    Hn = one_by_one_fringe(P, FF.principal_upset(P, 2), FF.principal_downset(P, 2); scalar=one(K), field=field)
    M = IR.pmodule_from_fringe(Hm)
    N = IR.pmodule_from_fringe(Hn)

    Eproj = DF.Ext(M, N, TO.DerivedFunctorOptions(maxdeg=1, model=:projective))
    Einj = DF.ExtInjective(M, N, TO.DerivedFunctorOptions(maxdeg=1, model=:injective))
    resP = Eproj.res
    resE = Einj.res
    basesP0 = resP.gens[1]
    Eb = resE.Emods[1]
    offs0t = DF.ExtTorSpaces._block_offsets_for_gens(Eb, basesP0)
    active_lists = [findall(v -> FF.leq(P, v, u), basesP0) for u in 1:FF.nvertices(P)]
    active_plan = DF.Resolutions._packed_active_upset_plan(P, basesP0)

    H = DF.Hom(M, Eb)
    F_old = zeros(K, offs0t[end], DF.dim(H))
    for j in 1:DF.dim(H)
        psi = DF.basis(H)[j]
        comp = DF.compose(psi, resP.aug)
        for i in 1:length(basesP0)
            u = basesP0[i]
            pos = searchsortedfirst(active_lists[u], i)
            @test pos <= length(active_lists[u]) && active_lists[u][pos] == i
            F_old[(offs0t[i] + 1):offs0t[i + 1], j] = comp.comps[u][:, pos]
        end
    end

    @test !iszero(F_old)
    F_new = DF.ExtTorSpaces._precompose_to_projective_cochains_matrix(resP.aug, active_plan,
        offs0t, resE.gens[1], Einj.offsets[1])
    @test F_new == F_old

    cache = CM.ResolutionCache()
    Euni_cached = DF.Ext(M, N, TO.DerivedFunctorOptions(maxdeg=1, model=:unified, canon=:projective); cache=cache)
    P2I_cached, I2P_cached = DF.comparison_isomorphisms(Euni_cached)
    @test length(P2I_cached) == 2
    @test length(I2P_cached) == 2

    Eproj_nocache = DF.Ext(M, N, TO.DerivedFunctorOptions(maxdeg=1, model=:projective); cache=nothing)
    Eproj_cache = DF.Ext(M, N, TO.DerivedFunctorOptions(maxdeg=1, model=:projective); cache=CM.ResolutionCache())
    @test [DF.dim(Eproj_nocache, t) for t in 0:1] == [DF.dim(Eproj_cache, t) for t in 0:1]

    Einj_nocache = DF.Ext(M, N, TO.DerivedFunctorOptions(maxdeg=1, model=:injective); cache=nothing)
    Einj_cache = DF.Ext(M, N, TO.DerivedFunctorOptions(maxdeg=1, model=:injective); cache=CM.ResolutionCache())
    @test [DF.dim(Einj_nocache, t) for t in 0:1] == [DF.dim(Einj_cache, t) for t in 0:1]
end

@testset "DerivedFunctors: downset postcompose coefficient solver" begin
    with_fields(FIELDS_FULL) do field
        # Minimal regression: 1-vertex poset, so all downsets are trivial and the fiberwise equation is
        # just C * F = G at the unique vertex.

        Q = FF.FinitePoset(trues(1, 1); check = false)
        K = CM.coeff_type(field)
        c(x) = CM.coerce(field, x)

        # X(u) has dimension 3, E(u) has 3 downset summands, Ep(u) has 2 downset summands.
        X  = MD.PModule{K}(Q, [3], Dict{Tuple{Int, Int}, Matrix{K}}())
        E  = MD.PModule{K}(Q, [3], Dict{Tuple{Int, Int}, Matrix{K}}())
        Ep = MD.PModule{K}(Q, [2], Dict{Tuple{Int, Int}, Matrix{K}}())

        F1 = CM.eye(field, 3)
        G1 = [c(1) c(2) c(3);
              c(4) c(5) c(6)]

        f = MD.PMorphism(X, E,  [F1])
        g = MD.PMorphism(X, Ep, [G1])

        dom_bases = DF.Resolutions._downset_plan(E, [1, 1, 1])
        cod_bases = DF.Resolutions._downset_plan(Ep, [1, 1])

        C = DF.Resolutions._solve_downset_postcompose_coeff(f, g, dom_bases, cod_bases)
        @test C == G1
        @test C * F1 == G1

        # Inconsistent system: F = 0, G != 0 should throw.
        F0 = CM.zeros(field, 3, 3)
        f0 = MD.PMorphism(X, E, [F0])
        @test_throws FL.InconsistentSystem DF.Resolutions._solve_downset_postcompose_coeff(f0, g, dom_bases, cod_bases)
    end
end

@testset "A71 derived owner provenance identifies the finite category" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        RSL = TO.Results
        MC = TO.ModuleComplexes
        CC = TO.ChainComplexes
        P = chain_poset(2)
        Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)))
        M = MD.PModule{K}(P, [1, 1], Dict((1, 2) => ones(K, 1, 1)))
        R = MD.PModule{K}(Pop, [1, 1], Dict((2, 1) => ones(K, 1, 1)))
        H = DF.Hom(M, M)
        before = getfield(H, :basis)
        pH = RSL.provenance(H)
        @test getfield(H, :basis) === before
        @test pH.base_poset === P
        @test pH.category == :finite_poset_representations
        @test pH.argument_variance == (:contravariant, :covariant)
        @test DF.hom_summary(H).provenance == pH
        for model in (:projective, :injective, :unified)
            E = DF.Ext(M, M, OPT.DerivedFunctorOptions(; model, maxdeg=1))
            p = RSL.provenance(E)
            @test p.base_poset === P
            @test p.field === field
            @test p.degree == 0:1
            @test p.degree_convention == :cohomological
            @test p.model == model
            @test p.ambient_identification == :not_asserted
            @test DF.ext_summary(E).provenance == p
            @test DF.describe(E).provenance == p
            @test [DF.dim(E, t) for t in 0:1] == [1, 0]
        end
        for model in (:first, :second)
            T = DF.Tor(R, M, OPT.DerivedFunctorOptions(; model, maxdeg=1))
            p = RSL.provenance(T)
            @test p.base_poset === P
            @test p.base_poset !== Pop
            @test p.category == :incidence_algebra_tensor
            @test p.orientation == (right=:opposite, left=:forward)
            @test p.argument_variance == (:covariant, :covariant)
            @test p.degree_convention == :homological
            @test p.field === field
            @test DF.tor_summary(T).provenance == p
            @test [DF.dim(T, t) for t in 0:1] == [1, 0]
            A = DF.TorAlgebra(T; mu_chain=Dict((0, 0) => sparse(ones(K, 1, 1))))
            @test DF.algebra_summary(A).provenance.product == :supplied_chain_maps
            @test RSL.provenance(DF.element(A, 0, K[1])).degree == 0
        end
        A = DF.ExtAlgebra(M, OPT.DerivedFunctorOptions(maxdeg=1))
        @test DF.algebra_summary(A).provenance.product == :yoneda
        @test RSL.provenance(one(A)).base_poset === P
        for res in (DF.projective_resolution(M, OPT.ResolutionOptions(maxlen=1)),
                    DF.injective_resolution(M, OPT.ResolutionOptions(maxlen=1)))
            @test DF.resolution_summary(res).provenance.base_poset === P
            @test RSL.provenance(res).field === field
        end
        for res in (IR.upset_resolution(M; maxlen=1), IR.downset_resolution(M; maxlen=1))
            @test IR.resolution_summary(res).provenance.base_poset === P
            @test RSL.provenance(res).ambient_identification == :not_asserted
        end
        C = MC.ModuleCochainComplex([M], MD.PMorphism{K}[]; tmin=0)
        @test MC.describe(C).provenance.base_poset === P
        RH = MC.RHomComplex(C, M; maxlen=1)
        DT = MC.DerivedTensorComplex(R, C; maxlen=1)
        HX = MC.hyperExt(C, M; maxlen=1)
        HT = MC.hyperTor(R, C; maxlen=1)
        for object in (RH, DT, HX, HT)
            @test RSL.provenance(object).base_poset === P
            @test RSL.provenance(object).field === field
            @test MC.describe(object).provenance == RSL.provenance(object)
        end
        @test RSL.provenance(RH).degree_scope == :stored_resolution_prefix
        @test RSL.provenance(DT).degree_scope == :stored_resolution_prefix
        @test RSL.provenance(HX).degree_scope == :certified
        @test RSL.provenance(HT).degree_convention == :homological
        @test RSL.provenance(MC.underlying_complex(RH)).base_poset === nothing
        @test RSL.provenance(MC.underlying_complex(DT)).field_source == :stored_field
        ss = DF.ExtSpectralSequence(M, M; maxlen=1)
        @test RSL.provenance(ss).category == :vector_space_complexes
        @test RSL.provenance(ss).base_poset === nothing
        @test RSL.provenance(ss).model == :spectral_sequence_of_stored_bicomplex
        @test DF.double_complex_summary(ss.DC).provenance.base_poset === nothing
    end
end

@testset "A71 encoded Ext spectral wrappers reject uncertified abutments" begin
    field = CM.QQField()
    K = CM.coeff_type(field)
    FZ = TO.FlangeZn
    PL = TO.PLPolyhedra
    CC = TO.ChainComplexes
    face = FZ.face(1, [false])
    flange = FZ.Flange{K}(1, [FZ.IndFlat(face, [0])], [FZ.IndInj(face, [0])], ones(K, 1, 1))
    enc = OPT.EncodingOptions(backend=:zn, field=field)
    cache = CM.ResolutionCache()
    # On {0<1}, the singleton interval at 0 is not projective. Its degree-zero
    # projective prefix is therefore insufficient for a named Ext abutment.
    @test_throws ArgumentError DF.ExtSpectralSequence(flange, flange;
        method=:box, a=(0,), b=(1,), maxlen=0, cache=cache)
    @test_throws ArgumentError DF.ExtSpectralSequence(flange, flange, enc;
        method=:box, a=(0,), b=(1,), maxlen=0, cache=cache)
    @test_throws ArgumentError DF.ExtSpectralSequence(flange, flange, enc; maxlen=0, cache=cache)
    @test_throws ArgumentError DF.ExtSpectralSequence(flange, flange; method=:invalid)
    @test_throws ArgumentError DF.ExtSpectralSequence(flange, flange, enc; method=:invalid)
    for ss in (DF.ExtSpectralSequence(flange, flange; method=:box, a=(0,), b=(1,)),
               DF.ExtSpectralSequence(flange, flange, enc))
        @test only(filter(H -> H.t == 0, ss.Htot)).dimH == 1
        @test all(H -> H.t == 0 || H.dimH == 0, ss.Htot)
    end
    # Raw truncated bicomplexes remain available under their explicit contract.
    raw = DF.ExtDoubleComplex(flange, flange; method=:box, a=(0,), b=(1,), maxlen=0)
    @test CC.spectral_sequence(raw; output=:full) isa CC.SpectralSequence
    U = PL.PLUpset(PL.PolyUnion(1, [PL.make_hpoly(reshape(K[-1], 1, 1), K[0])]))
    D = PL.PLDownset(PL.PolyUnion(1, [PL.make_hpoly(reshape(K[1], 1, 1), K[1])]))
    fringe = PL.PLFringe([U], [D], ones(K, 1, 1))
    encpl = OPT.EncodingOptions(backend=:pl, field=field)
    @test_throws ArgumentError DF.ExtSpectralSequence(fringe, fringe, encpl; maxlen=0)
    ss = DF.ExtSpectralSequence(fringe, fringe, encpl)
    @test only(filter(H -> H.t == 0, ss.Htot)).dimH == 1
    @test all(H -> H.t == 0 || H.dimH == 0, ss.Htot)
end

@testset "A71 module complex chain identities" begin
    MC = TO.ModuleComplexes
    P = chain_poset(1)
    # A two-term complex and a map from k concentrated in degree zero.
    # The map condition is [1 -1+delta]*[1;1]=0 exactly when delta=0.
    for (field, delta, valid) in (
        (CM.QQField(), 0, true),
        (CM.QQField(), 1 // big(10)^20, false),
    )
        K = CM.coeff_type(field)
        one_term = MD.PModule{K}(P, [1], Dict{Tuple{Int,Int},Matrix{K}}())
        two_term = MD.PModule{K}(P, [2], Dict{Tuple{Int,Int},Matrix{K}}())
        zero_term = MD.zero_pmodule(P; field=field)
        d = MD.PMorphism(two_term, one_term, [reshape(K[1, -1 + delta], 1, 2)])
        inclusion = MD.PMorphism(one_term, two_term, [reshape(K[1, 1], 2, 1)])
        target = MC.ModuleCochainComplex([two_term, one_term], [d])
        source = MC.ModuleCochainComplex([one_term, zero_term], [MD.zero_morphism(one_term, zero_term)])
        components = [inclusion, MD.zero_morphism(zero_term, one_term)]
        if valid
            f = MC.ModuleCochainMap(source, target, components)
            @test MC.check_module_complex_map(f).valid
            @test MC.check_module_complex_map(f; throw=true).valid
            C = MC.ModuleCochainComplex([one_term, two_term, one_term], [inclusion, d])
            @test MC.check_module_complex(C).valid
            @test MC.check_module_complex(C; throw=true).valid
        else
            @test_throws ErrorException MC.ModuleCochainMap(source, target, components)
            f = MC.ModuleCochainMap(source, target, components; check=false)
            @test !MC.check_module_complex_map(f).valid
            @test_throws ArgumentError MC.check_module_complex_map(f; throw=true)
            @test_throws ErrorException MC.ModuleCochainComplex([one_term, two_term, one_term], [inclusion, d])
            C = MC.ModuleCochainComplex([one_term, two_term, one_term], [inclusion, d]; check=false)
            @test !MC.check_module_complex(C).valid
            @test_throws ArgumentError MC.check_module_complex(C; throw=true)
        end
    end
    field = CM.QQField()
    M = MD.PModule{QQ}(P, [1], Dict{Tuple{Int,Int},Matrix{QQ}}())
    I = MD.id_morphism(M)
    C = MC.ModuleCochainComplex([M, M], [I])
    other_poset = chain_poset(1)
    other_module = MD.PModule{QQ}(other_poset, [1], Dict{Tuple{Int,Int},Matrix{QQ}}())
    other_complex = MC.ModuleCochainComplex([other_module, other_module], [MD.id_morphism(other_module)])
    unchecked = MC.ModuleCochainMap(C, other_complex, [I, I]; check=false)
    @test !MC.check_module_complex_map(unchecked).valid
    @test_throws ArgumentError MC.check_module_complex_map(unchecked; throw=true)
end

@testset "A12 derived inspection preserves lazy algebra data" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        (; S1, S2) = _derived_window_chain(field)
        for canon in (:projective, :injective)
            E = DF.Ext(S1, S2, OPT.DerivedFunctorOptions(maxdeg=1, model=:unified, canon=canon))
            initial_models = (E.Eproj, E.Einj)
            initial = canon === :projective ? E.Eproj : E.Einj
            initial_representatives = map(H -> H.quotient.choice.representatives, initial.cohom)
            comparison = E.comparison
            forward, backward = DF.comparison_isomorphisms(E)
            for pass in 1:2
                @test DF.ext_summary(E).degree_dimensions == Dict(1 => 1)
                @test CC.describe(E).nonzero_degrees == (1,)
                @test DF.degree_dimensions(E) == Dict(1 => 1)
                @test DF.total_dimension(E) == 1
                @test DF.source_module(E) === S1
                @test DF.target_module(E) === S2
                @test TO.provenance(E).base_poset === S1.Q
                for object in (E, forward, backward)
                    @test !isempty(sprint(show, object))
                    @test !isempty(sprint(show, MIME"text/plain"(), object))
                end
                @test length(forward) == length(backward) == 2
                @test (E.Eproj, E.Einj) === initial_models
                @test all(isnothing, comparison.P2I)
                @test all(isnothing, comparison.I2P)
                @test !comparison.complete
                @test map(H -> H.quotient.choice.representatives, initial.cohom) == initial_representatives
            end
            # Only explicit comparison access constructs the missing model.
            p2i, i2p = forward[2], backward[2]
            @test E.Eproj !== nothing && E.Einj !== nothing
            @test size(p2i) == size(i2p) == (1, 1)
            @test i2p * p2i == ones(K, 1, 1)
            # Reuse the computed matrices internally. Each caller owns its copy.
            for (family, slots, first_copy) in ((forward, comparison.P2I, p2i),
                                                (backward, comparison.I2P, i2p))
                cached = slots[2]
                next_copy = family[2]
                @test slots[2] === cached
                @test cached == first_copy == next_copy
                @test first_copy !== cached && next_copy !== cached
                @test first_copy !== next_copy
            end
            @test comparison.P2I[1] === nothing
            @test comparison.I2P[1] === nothing
        end

        # On a point, Hom and Ext^0 are k and every positive derived group is
        # zero. Inspection must not compute their representatives or products.
        point = chain_poset(1)
        M = MD.PModule{K}(point, [1], Dict{Tuple{Int,Int},Matrix{K}}())
        hom = DF.Hom(M, M)
        @test getfield(hom, :basis) === nothing
        ext_algebra = DF.ExtAlgebra(M, OPT.DerivedFunctorOptions(maxdeg=1))
        tor = DF.Tor(M, M, OPT.DerivedFunctorOptions(maxdeg=1, model=:first))
        calls = Ref(0)
        generator = function (p, q)
            calls[] += 1
            @test (p, q) == (0, 0)
            return sparse(ones(K, 1, 1))
        end
        tor_algebra = DF.TorAlgebra(tor; mu_chain_gen=generator)
        for pass in 1:2
            @test DF.hom_summary(hom).dimension == 1
            for object in (hom, ext_algebra, tor, tor_algebra)
                @test !isempty(sprint(show, object))
                @test !isempty(sprint(show, MIME"text/plain"(), object))
                @test CC.describe(object).kind isa Symbol
                @test DF.total_dimension(object) == 1
            end
            @test getfield(hom, :basis) === nothing
            @test isempty(DF.cached_product_degrees(ext_algebra))
            @test ext_algebra.unit_coords === nothing
            @test isempty(DF.cached_product_degrees(tor_algebra))
            @test calls[] == 0
        end
        hom_basis = DF.basis(hom)
        @test length(hom_basis) == 1
        @test MD.check_morphism(hom_basis[1]).valid
        ext_class = DF.element(ext_algebra, 0, ones(K, 1))
        @test DF.element_coordinates(ext_class * ext_class) == ones(K, 1)
        @test isempty(DF.cached_product_degrees(ext_algebra))
        @test DF.multiplication_matrix(ext_algebra, 0, 0) == ones(K, 1, 1)
        @test DF.cached_product_degrees(ext_algebra) == [(0, 0)]
        @test DF.multiplication_matrix(tor_algebra, 0, 0) == ones(K, 1, 1)
        @test calls[] == 1
        @test DF.multiplication_matrix(tor_algebra, 0, 0) == ones(K, 1, 1)
        @test calls[] == 1
    end
end

@testset "A14 resolution validation controls" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        P = chain_poset(1)
        M = MD.PModule{K}(P, [1], Dict{Tuple{Int,Int},Matrix{K}}())
        larger = MD.PModule{K}(P, [2], Dict{Tuple{Int,Int},Matrix{K}}())
        checked = OPT.ResolutionOptions(maxlen=1, minimal=false, check=true)
        unchecked = OPT.ResolutionOptions(maxlen=1, minimal=false, check=false)
        for (builder, terms, validator) in (
            (DF.projective_resolution, :Pmods, DF.check_projective_resolution),
            (DF.injective_resolution, :Emods, DF.check_injective_resolution))
            cache = CM.ResolutionCache()
            res = builder(M, checked; cache=cache, threads=false)
            @test validator(res).valid
            @test length(res.gens[1]) == 1
            @test all(isempty, res.gens[2:end])
            @test builder(M, unchecked; cache=cache, threads=false) === res
            stored_terms = getfield(res, terms)
            original = stored_terms[1]
            try
                # Corrupt a cached term without changing its attached maps.
                # check=true must run even when minimal=false and on cache hits.
                stored_terms[1] = larger
                @test builder(M, unchecked; cache=cache, threads=false) === res
                @test_throws ArgumentError builder(M, checked; cache=cache, threads=false)
            finally
                stored_terms[1] = original
            end
            @test builder(M, checked; cache=cache, threads=false) === res
            for storage in (stored_terms, res.gens)
                removed = pop!(storage)
                try
                    @test !validator(res).valid
                    @test_throws ArgumentError validator(res; throw=true)
                    @test_throws ArgumentError builder(M, checked; cache=cache, threads=false)
                finally
                    push!(storage, removed)
                end
            end
        end
        @test_throws MethodError DF.ExtDoubleComplex(M, M, checked)
        @test_throws MethodError DF.ExtSpectralSequence(M, M, checked)
        @test_throws MethodError DF.ExtDoubleComplex(M, M; opts=checked)
        @test_throws MethodError DF.ExtSpectralSequence(M, M; opts=checked)
        dc = DF.ExtDoubleComplex(M, M; maxlen=1, threads=false)
        @test CC.check_bicomplex(dc).valid
    end
    @test_throws ArgumentError OPT.ResolutionOptions(maxlen=-1)
    @test_throws ArgumentError OPT.DerivedFunctorOptions(maxdeg=-1)
end

@testset "A14 derived options select coordinates or reject incompatible controls" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        fixture = _derived_window_chain(field)
        cache = CM.ResolutionCache()
        for model in (:projective, :injective)
            for canon in (:auto, :none, model)
                opts = OPT.DerivedFunctorOptions(maxdeg=1, model=model, canon=canon)
                E = DF.Ext(fixture.S1, fixture.S2, opts; cache=cache)
                # The nonsplit interval 0 -> S2 -> [1,2] -> S1 -> 0.
                @test [DF.dim(E, t) for t in 0:1] == [0, 1]
                @test DF.provenance(E).model == model
                cycle = DF.representative(E, 1, ones(K, 1))
                coords = DF.coordinates(E, 1, cycle)
                @test coords == ones(K, 1)
            end
            other = model === :projective ? :injective : :projective
            @test_throws ArgumentError DF.Ext(fixture.S1, fixture.S2,
                OPT.DerivedFunctorOptions(maxdeg=1, model=model, canon=other); cache=cache)
        end
        for canon in (:projective, :injective)
            E = DF.Ext(fixture.S1, fixture.S2,
                OPT.DerivedFunctorOptions(maxdeg=1, model=:unified, canon=canon))
            @test E.canon == canon
            @test [DF.dim(E, t) for t in 0:1] == [0, 1]
            @test DF.dim(DF.projective_model(E), 1) == DF.dim(DF.injective_model(E), 1) == 1
            p2i = DF.comparison_isomorphism(E, 1; from=:projective, to=:injective)
            i2p = DF.comparison_isomorphism(E, 1; from=:injective, to=:projective)
            @test p2i * i2p == ones(K, 1, 1)
        end
        @test_throws ArgumentError DF.ExtSpace(fixture.S1, fixture.S2,
            OPT.DerivedFunctorOptions(maxdeg=1, model=:unified, canon=:none))
        @test_throws ArgumentError DF.ExtInjective(fixture.S1, fixture.S2,
            OPT.DerivedFunctorOptions(maxdeg=1, canon=:projective); cache=cache)

        point = chain_poset(1)
        M = MD.PModule{K}(point, [1], Dict{Tuple{Int,Int},Matrix{K}}())
        B, i, _, _, p = MD.direct_sum_with_maps(M, M)
        for (constructor, model, arguments) in (
            (DF.ExtLongExactSequenceSecond, :projective, (M, M, B, M, i, p)),
            (DF.ExtLongExactSequenceFirst, :injective, (M, B, M, M, i, p)),
            (DF.TorLongExactSequenceSecond, :first, (M, i, p)),
            (DF.TorLongExactSequenceFirst, :second, (M, i, p)))
            les = constructor(arguments..., OPT.DerivedFunctorOptions(maxdeg=1, model=model))
            canonical = constructor(arguments...; opts=OPT.DerivedFunctorOptions(maxdeg=1, model=model))
            @test canonical.iH == les.iH && canonical.pH == les.pH && canonical.delta == les.delta
            @test size(les.iH[1]) == (2, 1) || size(les.pH[1]) == (2, 1)
            @test size(les.iH[1], 1) + size(les.pH[1], 1) == 3
            @test FL.rank(les.iH[1]) == FL.rank(les.pH[1]) == 1
            @test all(iszero, les.pH[1] * les.iH[1]) || all(iszero, les.iH[1] * les.pH[1])
            @test all(iszero, les.delta[1])
            @test_throws ArgumentError constructor(arguments...,
                OPT.DerivedFunctorOptions(maxdeg=1, model=:unified))
            badcanon = model === :injective ? :projective : :injective
            @test_throws ArgumentError constructor(arguments...,
                OPT.DerivedFunctorOptions(maxdeg=1, model=model, canon=badcanon))
        end
        for model in (:first, :second)
            T = DF.Tor(M, M, OPT.DerivedFunctorOptions(maxdeg=1, model=model, canon=:none); cache=cache)
            @test [DF.dim(T, s) for s in 0:1] == [1, 0]
            @test_throws ArgumentError DF.Tor(M, M,
                OPT.DerivedFunctorOptions(maxdeg=1, model=model, canon=:projective); cache=cache)
        end
        A = DF.ExtAlgebra(M, OPT.DerivedFunctorOptions(maxdeg=1, canon=:projective))
        T = DF.Tor(M, M, OPT.DerivedFunctorOptions(maxdeg=1, model=:second))
        @test DF.ext_action_on_tor(A, T, one(A), OPT.DerivedFunctorOptions(maxdeg=0, model=:second))[1] == ones(K, 1, 1)
        @test_throws ArgumentError DF.ExtAlgebra(M, OPT.DerivedFunctorOptions(maxdeg=1, canon=:injective))
        @test_throws ArgumentError DF.ext_action_on_tor(A, T, one(A), OPT.DerivedFunctorOptions(maxdeg=0, model=:first))
        @test_throws ArgumentError DF.ext_action_on_tor(A, T, one(A), OPT.DerivedFunctorOptions(maxdeg=0, canon=:injective))

        tables = []
        for Q in (FF.ProductOfChainsPoset((2,)), chain_poset(2))
            S1 = _derived_window_interval(Q, 1, 1, field)
            S2 = _derived_window_interval(Q, 2, 2, field)
            resopts = OPT.ResolutionOptions(maxlen=2, check=true, minimal=true)
            projective = DF.projective_resolution(S1, resopts; threads=false)
            injective = DF.injective_resolution(S2, resopts; threads=false)
            @test DF.check_projective_resolution(projective).valid
            @test DF.check_injective_resolution(injective).valid
            @test DF.betti(projective) == Dict((0, 1) => 1, (1, 2) => 1)
            @test DF.bass(injective) == Dict((0, 2) => 1, (1, 1) => 1)
            push!(tables, (DF.betti_table(projective), DF.bass_table(injective)))
        end
        @test tables[1] == tables[2]

        CP = TO.ChangeOfPosets
        pi = TO.Encoding.EncodingMap(point, point, [1])
        identity_map = MD.id_morphism(M)
        sc = CM.SessionCache()
        for (complex_fun, result_fun, model) in (
            (CP.pushforward_left_complex, CP.derived_pushforward_left, :projective),
            (CP.pushforward_right_complex, CP.derived_pushforward_right, :injective))
            opts = OPT.DerivedFunctorOptions(maxdeg=1, model=model, canon=model)
            objects = result_fun(pi, M, opts; session_cache=sc, threads=false)
            maps = result_fun(pi, identity_map, opts; session_cache=sc, threads=false)
            @test [N.dims for N in objects] == [[1], [0]]
            @test maps[1].comps[1] == ones(K, 1, 1)
            @test size(maps[2].comps[1]) == (0, 0)
            # Validation must also precede a populated cache hit.
            opposite = model === :projective ? :injective : :projective
            for input in (M, identity_map), fn in (complex_fun, result_fun)
                @test_throws ArgumentError fn(pi, input,
                    OPT.DerivedFunctorOptions(maxdeg=1, model=opposite); session_cache=sc)
                @test_throws ArgumentError fn(pi, input,
                    OPT.DerivedFunctorOptions(maxdeg=1, model=model, canon=opposite); session_cache=sc)
                @test_throws ArgumentError fn(pi, input,
                    OPT.DerivedFunctorOptions(-1, :auto, :auto); session_cache=sc)
            end
        end
    end
end

@testset "Unequal module Hom and Ext oracles over four exact fields" begin
    # These examples are specified here, independently of local benchmark data.
    # The fork has three incomparable sources and one common sink.
    fork_order = Matrix{Bool}(I, 4, 4)
    fork_order[1:3, 4] .= true
    fork = FF.FinitePoset(fork_order)
    diamond = diamond_poset()
    chain = chain_poset(4)

    function check_pair(M, N, expected)
        field = M.field
        K = CM.coeff_type(field)
        @test MD.check_module(M).valid && MD.check_module(N).valid
        maps = DF.basis(DF.Hom(M, N))
        @test length(maps) == expected[1]
        @test all(h -> MD.check_morphism(h).valid, maps)
        flat = zeros(K, sum(M.dims .* N.dims), length(maps))
        for (j, h) in enumerate(maps)
            flat[:, j] = vcat([vec(Matrix(MD.component(h, v))) for v in 1:M.Q.n]...)
        end
        @test FL.rank(flat) == expected[1]
        projective = nothing
        for model in (:projective, :injective)
            E = DF.Ext(M, N, OPT.DerivedFunctorOptions(maxdeg=length(expected)-1, model=model))
            model === :projective && (projective = E)
            @test [DF.dim(E, t) for t in 0:length(expected)-1] == expected
            for t in 0:length(expected)-1
                H = E.cohom[t + 1]
                reps = DF.basis(E, t)
                @test length(reps) == expected[t + 1]
                R = zeros(K, H.dimC, length(reps))
                for (j, rep) in enumerate(reps)
                    R[:, j] = rep
                    @test DF.coordinates(E, t, rep) == Matrix{K}(I, H.dimH, H.dimH)[:, j]
                end
                @test all(iszero, E.complex.d[t + 1] * R)
                @test CC.coordinates(H, R) == Matrix{K}(I, H.dimH, H.dimH)
                @test CC.coordinates(H, DF.boundaries(E, t)) == zeros(K, H.dimH, H.dimB)
                weights = K[CM.coerce(field, (-1)^j * (2j + 1)) for j in 1:H.dimH]
                mixed = R * weights
                @test DF.representative(E, t, weights) == mixed
                @test DF.coordinates(E, t, mixed) == weights
                for boundary in eachcol(DF.boundaries(E, t))
                    @test DF.coordinates(E, t, mixed + boundary) == weights
                end
                D = E.complex.d[t + 1]
                noncycle = findfirst(j -> any(!iszero, view(D, :, j)), axes(D, 2))
                if noncycle !== nothing
                    invalid = zeros(K, H.dimC)
                    invalid[noncycle] = one(K)
                    @test_throws ErrorException DF.coordinates(E, t, invalid)
                end
            end
        end
        projective
    end

    # This is a deliberate characteristic comparison, including a generic odd
    # prime beyond the specialized F2/F3 kernels, independent of runner filtering.
    for field in (CM.QQField(), CM.F2(), CM.F3(), CM.Fp(101))
        K = CM.coeff_type(field)
        interval(P, a, b) = _derived_window_interval(P, a, b, field)
        @testset "$(field)" begin
            # On a chain, Ext^1(I[a,b],I[c,d]) has dimension one exactly when
            # a < c <= b+1 <= d; here Hom is zero and higher Ext vanishes.
            check_pair(interval(chain, 1, 3), interval(chain, 2, 4), [0, 1, 0])
            S1, S2, S4 = interval(diamond, 1, 1), interval(diamond, 2, 2), interval(diamond, 4, 4)
            I12 = interval(diamond, 1, 2)
            check_pair(S1, S2, [0, 1, 0, 0])
            # The nonsplit sequence 0 -> S2 -> I[1,2] -> S1 -> 0 has no
            # section: every map S1 -> I[1,2] is zero by edge naturality.
            inclusion = MD.PMorphism(S2, I12, [v == 2 ? ones(K, 1, 1) : zeros(K, I12.dims[v], S2.dims[v]) for v in 1:4])
            projection = MD.PMorphism(I12, S1, [v == 1 ? ones(K, 1, 1) : zeros(K, S1.dims[v], I12.dims[v]) for v in 1:4])
            @test MD.check_morphism(inclusion).valid && MD.check_morphism(projection).valid
            @test isempty(DF.basis(DF.Hom(S1, I12)))
            for v in 1:4
                i, p = Matrix(MD.component(inclusion, v)), Matrix(MD.component(projection, v))
                @test all(iszero, p * i)
                @test FL.rank(i) + FL.rank(p) == I12.dims[v]
            end
            # S1 has minimal terms P1, P2+P3, P4: the diamond relation gives
            # a single degree-two extension to S4 in every characteristic.
            check_pair(S1, S4, [0, 0, 1, 0])
            constant = interval(diamond, 1, 4)
            mixed = MD.direct_sum(constant, S2)
            check_pair(interval(diamond, 2, 4), mixed, [2, 0, 0, 0])
            check_pair(mixed, interval(diamond, 1, 2), [2, 0, 0, 0])

            # C is coker(P4 -> P1+P2+P3) for relation vector (1,1,1).
            # Thus Ext^1(C,S4)=k. Each Ext^1(Si,C) has dimension 2-1=1.
            C = MD.PModule{K}(fork, [1, 1, 1, 2], Dict(
                (1, 4) => reshape(K[-1, -1], 2, 1),
                (2, 4) => reshape(K[1, 0], 2, 1),
                (3, 4) => reshape(K[0, 1], 2, 1)))
            sink = interval(fork, 4, 4)
            sources = MD.PModule{K}(fork, [1, 1, 1, 0], Dict(
                (v, 4) => zeros(K, 0, 1) for v in 1:3))
            check_pair(C, sink, [0, 1, 0])
            check_pair(sources, C, [0, 3, 0])
            # An endomorphism preserving these three distinct lines in k^2
            # is scalar, including in F2. The relation map onto C_4 has rank
            # two, so Ext^1(C,C)=0 and Ext^1(C,C+S4)=k.
            @test length(DF.basis(DF.Hom(C, C))) == 1
            check_pair(C, MD.direct_sum(C, sink), [1, 1, 0])

            # D is the cokernel of relations [1 1; 1 -1] at the sink of
            # P1+P2. Rank falls from two to one in characteristic two.
            is_two = field isa CM.PrimeField && field.p == 2
            topdim = is_two ? 1 : 0
            D = MD.PModule{K}(fork, [1, 1, 0, topdim], Dict(
                (1, 4) => ones(K, topdim, 1),
                (2, 4) => ones(K, topdim, 1),
                (3, 4) => zeros(K, topdim, 0)))
            check_pair(D, sink, [0, is_two ? 1 : 2, 0])
        end
    end

    @testset "Rational coefficient growth preserves maps and Ext" begin
        field = CM.QQField()
        K = CM.coeff_type(field)
        C = MD.PModule{K}(fork, [1, 1, 1, 2], Dict(
            (1, 4) => reshape(K[-1, -1], 2, 1),
            (2, 4) => reshape(K[1, 0], 2, 1),
            (3, 4) => reshape(K[0, 1], 2, 1)))
        sink = _derived_window_interval(fork, 4, 4, field)
        M, N = MD.direct_sum(C, C), MD.direct_sum(sink, sink)
        base = check_pair(M, N, [0, 4, 0])
        # Determinant-one upper-block gauges are invertible at every size.
        # The three families separately exercise numerator, denominator, and
        # simultaneous numerator/denominator growth without changing the module.
        for bits in (16, 64, 256), mode in (:numerator, :denominator, :both)
            q = (big(1) << bits) - 1
            a = mode === :numerator ? q // big(1) :
                mode === :denominator ? big(1) // q : q // (q - 2)
            gauges = [Matrix{K}(I, d, d) for d in M.dims]
            inverses = deepcopy(gauges)
            gauges[4][1:2, 3:4] .= a .* K[1 2; 3 5]
            inverses[4][1:2, 3:4] .= -a .* K[1 2; 3 5]
            maps = Dict((u, v) => gauges[v] * Matrix(MD.map_leq(M, u, v)) * inverses[u]
                        for (u, v) in FF.cover_edges(fork))
            changed = MD.PModule{K}(fork, copy(M.dims), maps)
            to_changed = MD.PMorphism(M, changed, gauges)
            to_original = MD.PMorphism(changed, M, inverses)
            @test MD.check_morphism(to_changed).valid && MD.check_morphism(to_original).valid
            for v in 1:4
                @test inverses[v] * gauges[v] == Matrix{K}(I, M.dims[v], M.dims[v])
            end
            E = check_pair(changed, N, [0, 4, 0])
            pullback = Matrix(DF.ext_map_first(base, E, to_changed; t=1))
            inverse_pullback = Matrix(DF.ext_map_first(E, base, to_original; t=1))
            @test pullback * inverse_pullback == Matrix{K}(I, 4, 4)
            @test inverse_pullback * pullback == Matrix{K}(I, 4, 4)
        end
    end
end

@testset "Batched Yoneda products preserve ordering units and validation" begin
    for field in (CM.QQField(), CM.PrimeField(2), CM.PrimeField(3), CM.PrimeField(101))
        K = CM.coeff_type(field)
        P = diamond_poset()
        simple(v) = _derived_window_interval(P,v,v,field)
        S1, S2, S4 = simple(1), simple(2), simple(4)
        M = MD.direct_sum(MD.direct_sum(S1,S2), S4)
        alg = DF.ExtAlgebra(M, OPT.DerivedFunctorOptions(maxdeg=2,model=:projective))
        E = DF.underlying_ext_space(alg)
        for (p,q) in ((0,0),(0,1),(1,0),(1,1))
            dp,dq = DF.dim(E,p), DF.dim(E,q)
            B = hcat(Matrix{K}(I,dp,dp), fill(-one(K),dp), zeros(K,dp))
            A = hcat(Matrix{K}(I,dq,dq), fill(one(K),dq))
            target, table, cocycles = DF.yoneda_product(E,p,B,E,q,A;ELN=E,return_cocycle=true)
            @test target === E
            @test size(table) == (DF.dim(E,p+q),dp+2,dq+1)
            for i in axes(A,2), j in axes(B,2)
                _,scalar,z = DF.yoneda_product(E,p,B[:,j],E,q,A[:,i];ELN=E,return_cocycle=true)
                @test table[:,j,i] == scalar
                @test cocycles[:,j,i] == z
                @test DF.coordinates(E,p+q,cocycles[:,j,i]) == scalar
                @test DF.multiply(alg,p,B[:,j],q,A[:,i]) == scalar
            end
            @test !((p,q) in DF.cached_product_degrees(alg))
            mu = DF.multiplication_matrix(alg,p,q)
            for i in axes(A,2), j in axes(B,2)
                @test mu * kron(B[:,j],A[:,i]) == table[:,j,i]
                @test DF.multiply(alg,p,B[:,j],q,A[:,i]) == table[:,j,i]
            end
            _, emptytable = DF.yoneda_product(E,p,zeros(K,dp,0),E,q,A;ELN=E)
            @test size(emptytable) == (DF.dim(E,p+q),0,dq+1)
            @test_throws DimensionMismatch DF.yoneda_product(E,p,zeros(K,dp+1,0),E,q,A;ELN=E)
            @test_throws DimensionMismatch DF.yoneda_product(E,p,B,E,q,zeros(K,dq+1,0);ELN=E)
        end
        @test_throws ErrorException DF.yoneda_product(E,-1,zeros(K,0,0),E,1,zeros(K,0,0);ELN=E)
        @test_throws ErrorException DF.yoneda_product(E,2,zeros(K,0,0),E,1,zeros(K,0,0);ELN=E)
        # A different middle module must be rejected even for an empty batch.
        other = DF.Ext(S1,S4,OPT.DerivedFunctorOptions(maxdeg=2,model=:projective))
        @test_throws ErrorException DF.yoneda_product(E,1,zeros(K,DF.dim(E,1),0),other,1,zeros(K,DF.dim(other,1),0))
        # Arbitrary rational coordinates (not just basis columns).
        if field isa CM.QQField
            B = K[1//3 -5//7; 2//11 0]
            A = K[7//13 2//17 -3//5; -2//19 0 1//23]
            _, table = DF.yoneda_product(E,1,B,E,1,A;ELN=E)
            for i in axes(A,2),j in axes(B,2)
                @test table[:,j,i] == last(DF.yoneda_product(E,1,B[:,j],E,1,A[:,i];ELN=E))
            end
        end
    end
end

@testset "Exact particular solves preserve free variables and inconsistency" begin
    for field in (CM.QQField(), CM.F2(), CM.F3(), CM.Fp(101))
        K = CM.coeff_type(field)
        # Independent columns 2 and 4, with a duplicate free column and two
        # independent consistency conditions. Coefficients work in every field.
        A = K[0 0 0 1 0; 0 1 1 0 1; 0 1 1 1 1; 0 0 0 0 0]
        expected = zeros(K, 5, 3)
        expected[2, :] = K[1, 0, -1]; expected[4, :] = K[0, 1, 1]
        B = A * expected
        beforeA, beforeB = copy(A), copy(B)
        for a in (A, sparse(A), view(A, :, :)), b in (B, sparse(B), view(B, :, :))
            actual = FL.solve_particular(a, b)
            @test actual == expected
            @test a * actual == b
            @test FL.solve_particular(a, zeros(K, 4, 0)) == zeros(K, 5, 0)
        end
        for i in (3, 4)
            bad = copy(B); bad[i, end] += one(K)
            @test_throws FL.InconsistentSystem FL.solve_particular(A, bad)
        end
        @test FL.solve_particular(zeros(K, 0, 3), zeros(K, 0, 2)) == zeros(K, 3, 2)
        @test FL.solve_particular(zeros(K, 2, 0), zeros(K, 2, 3)) == zeros(K, 0, 3)
        @test_throws FL.InconsistentSystem FL.solve_particular(zeros(K, 2, 0), ones(K, 2, 1))
        @test_throws DimensionMismatch FL.solve_particular(A, zeros(K, 3, 1))
        @test A == beforeA && B == beforeB
    end
end

# One-vertex augmented complexes isolate the four resolution composition
# checks. All terms are projective and injective; minimality is not assumed.
function _a48_composition_resolutions(field, A, B)
    K = CM.coeff_type(field)
    P = chain_poset(1)
    mods = [MD.PModule{K}(P,[d],Dict{Tuple{Int,Int},Matrix{K}}())
            for d in (0,size(A,1),size(A,2),size(B,2))]
    Z, X, Y, W = mods
    g, f = MD.PMorphism(Y,X,[A]), MD.PMorphism(W,Y,[B])
    tozero = MD.PMorphism(X,Z,[zeros(K,0,size(A,1))])
    fromzero = MD.PMorphism(Z,W,[zeros(K,size(B,2),0)])
    gens(M) = fill(1,only(M.dims))
    ps = (DF.ProjectiveResolution(X,[Y,W],gens.([Y,W]),[f],[sparse(B)],g),
          DF.ProjectiveResolution(Z,[X,Y,W],gens.([X,Y,W]),[g,f],[sparse(A),sparse(B)],tozero))
    ins = (DF.InjectiveResolution(W,[Y,X],gens.([Y,X]),[g],f),
           DF.InjectiveResolution(Z,[W,Y,X],gens.([W,Y,X]),[f,g],fromzero))
    return ps, ins, f, g
end

@testset "A48 resolution relations require exact vanishing" begin
    AB = TamerOp.AbelianCategories
    for (field,delta,valid) in (
        (CM.QQField(),1//10^12,false),
        (CM.F2(),1,false),(CM.F3(),1,false),(CM.Fp(101),1,false))
        K = CM.coeff_type(field)
        A, B = K[1 1], reshape(K[-1,1+CM.coerce(field,delta)],2,1)
        ps, ins, _, _ = _a48_composition_resolutions(field,A,B)
        @test all(p -> DF.check_projective_resolution(p).valid == valid,ps)
        @test all(r -> DF.check_injective_resolution(r).valid == valid,ins)
    end
    for field in (CM.QQField(),CM.F2(),CM.F3(),CM.Fp(101))
        K = CM.coeff_type(field)
        ps, ins, _, _ = _a48_composition_resolutions(field,K[1 1],reshape(K[-1,1],2,1))
        @test all(p -> DF.check_projective_resolution(p;throw=true).valid,ps)
        @test all(r -> DF.check_injective_resolution(r;throw=true).valid,ins)
    end
    field = CM.QQField()
    ps, ins, f, g = _a48_composition_resolutions(field,QQ[1 1],reshape(QQ[-1,1],2,1))
    ses = AB.short_exact_sequence(f,g)
    @test AB.is_exact(ses)
    @test AB.check_short_exact_sequence(ses).valid
    # No components may be silently omitted after mutation of stored data.
    empty!(f.comps)
    @test !DF.check_projective_resolution(ps[1]).valid
    @test !DF.check_injective_resolution(ins[1]).valid
end

# Dense naturality oracle, independent of the streaming and generator solvers.
function _a47_dense_oracle(M, N)
    K = CM.coeff_type(M.field)
    offsets = cumsum(vcat(0, M.dims .* N.dims))
    blocks = Matrix{K}[]
    for (u, v) in FF.cover_edges(M.Q)
        A = zeros(K, M.dims[u] * N.dims[v], offsets[end])
        A[:, offsets[u]+1:offsets[u+1]] +=
            kron(Matrix{K}(I, M.dims[u], M.dims[u]), Matrix(N.edge_maps[u,v]))
        A[:, offsets[v]+1:offsets[v+1]] -=
            kron(transpose(Matrix(M.edge_maps[u,v])), Matrix{K}(I, N.dims[v], N.dims[v]))
        push!(blocks, A)
    end
    equations = isempty(blocks) ? zeros(K, 0, offsets[end]) : reduce(vcat, blocks)
    return equations, Matrix(FL.nullspace(equations))
end

# Convex intervals guarantee commutative diagrams. Independent local gauges
# destroy coordinate sparsity while retaining a known isomorphism to the sum.
function _a47_interval_sum(P, field, intervals, rng; sparse_maps=false)
    K = CM.coeff_type(field)
    active = [[j for (j, (a,b)) in enumerate(intervals)
               if FF.leq(P,a,v) && FF.leq(P,v,b)] for v in 1:FF.nvertices(P)]
    dims = length.(active)
    gauges = [Matrix{K}(I,d,d) for d in dims]
    for v in eachindex(dims), i in 1:dims[v], j in i+1:dims[v]
        gauges[v][i,j] = CM.coerce(field, rand(rng, -2:2))
    end
    inverses = [FL.solve_fullcolumn(g, Matrix{K}(I,size(g,1),size(g,1))) for g in gauges]
    edges = Dict{Tuple{Int,Int},Matrix{K}}()
    for (u,v) in FF.cover_edges(P)
        A = K[one(K) * (i == j) for i in active[v], j in active[u]]
        edges[u,v] = gauges[v] * A * inverses[u]
    end
    maps = sparse_maps ? Dict(e => sparse(A) for (e,A) in edges) : edges
    return MD.PModule{K}(P,dims,maps)
end

@testset "A47 generator Hom matches independent naturality kernels" begin
    ES = DF.ExtTorSpaces
    for field in (CM.QQField(), CM.F2(), CM.F3(), CM.Fp(101))
        K = CM.coeff_type(field)
        rng = MersenneTwister(47001)
        for P0 in (chain_poset(5), diamond_poset(), boolean_lattice_B3_poset())
            perm = randperm(rng, FF.nvertices(P0))
            P = FF.FinitePoset(FF.leq_matrix(P0)[perm,perm])
            intervals = [(a,b) for a in 1:FF.nvertices(P), b in 1:FF.nvertices(P) if FF.leq(P,a,b)]
            for trial in 1:8
                source_intervals = rand(rng, intervals, rand(rng, 0:5))
                target_intervals = rand(rng, intervals, rand(rng, 0:5))
                M = _a47_interval_sum(P,field,source_intervals,rng;sparse_maps=iseven(trial))
                N = _a47_interval_sum(P,field,target_intervals,rng;sparse_maps=isodd(trial))
                @test MD.check_module(M).valid && MD.check_module(N).valid
                A, oracle = _a47_dense_oracle(M,N)
                offsets = ES._hom_offsets(M,N)
                plan = ES._hom_generator_plan(M,N)
                for v in eachindex(M.dims)
                    incoming = M.edge_maps.maps_from_pred[v]
                    image = isempty(incoming) ? zeros(K,M.dims[v],0) : reduce(hcat,incoming)
                    @test plan.offsets[v+1]-plan.offsets[v] ==
                        (M.dims[v]-FL.rank(image))*N.dims[v]
                end
                B = ES._hom_generator_basis(M,N,offsets,plan)
                @test iszero(A * B)
                @test size(B,2) == size(oracle,2)
                @test FL.rank(B) == size(B,2)
                @test FL.rank(hcat(B,oracle)) == size(B,2)
                direct = ES._hom_naturality_basis(M,N,offsets)
                @test FL.rank(hcat(B,direct)) == size(B,2)
                H = DF.Hom(M,N)
                @test getfield(H,:basis) === nothing || size(B,1) == 0
                @test DF.dim(H) == size(B,2)
                @test all(f -> MD.check_morphism(f).valid, DF.basis(H))
            end
        end
        # A relation at a merge cannot be inferred from either branch alone.
        P = diamond_poset()
        M = _a47_interval_sum(P,field,[(1,4),(2,2),(3,3)],rng)
        N = _a47_interval_sum(P,field,[(1,2),(1,3),(4,4)],rng)
        A,B = _a47_dense_oracle(M,N)
        plan = ES._hom_generator_plan(M,N)
        reduced = ES._hom_generator_basis(M,N,ES._hom_offsets(M,N),plan)
        @test iszero(A*reduced) && FL.rank(hcat(B,reduced)) == size(B,2) == size(reduced,2)
    end
end

@testset "A47 Hom routing preserves maps and cache lifecycle" begin
    ES = DF.ExtTorSpaces
    for field in (CM.QQField(), CM.F2(), CM.F3(), CM.Fp(101))
        K = CM.coeff_type(field)
        P = chain_poset(32)
        rng = MersenneTwister(47002)
        M = _a47_interval_sum(P,field,fill((1,32),3),rng)
        N = _a47_interval_sum(P,field,fill((1,32),2),rng)
        H = DF.Hom(M,N)
        @test DF.dim(H) == 6
        @test DF.hom_summary(H).algorithm == H.algorithm
        @test H.algorithm == (field isa CM.QQField ? :projective_forest : :generators)
        @test DF.hom_summary(H).variables == H.variables
        @test H.variables == 6
        @test !DF.hom_summary(H).basis_cached
        @test all(f -> MD.check_morphism(f).valid, DF.basis(H))
        @test DF.hom_summary(H).basis_cached
        f = DF.basis(DF.Hom(M,M))[1]
        g = DF.basis(DF.Hom(N,N))[end]
        cache = DF.HomSystemCache{K}()
        @test isempty(cache.hom)
        cached = DF.hom_with_cache(M,N;cache)
        @test DF.hom_with_cache(M,N;cache) === cached
        @test cached.basis_matrix == H.basis_matrix
        pre = Matrix(DF.precompose_matrix_cached(H,H,f;cache))
        post = Matrix(DF.postcompose_matrix_cached(H,H,g;cache))
        @test post*pre == pre*post
        for (j,h) in enumerate(DF.basis(H))
            actual_pre = vcat([vec(h.comps[v]*f.comps[v]) for v in 1:32]...)
            actual_post = vcat([vec(g.comps[v]*h.comps[v]) for v in 1:32]...)
            @test H.basis_matrix*pre[:,j] == actual_pre
            @test H.basis_matrix*post[:,j] == actual_post
        end
        empty!(cache.hom)
        @test DF.hom_with_cache(M,N;cache) !== cached
        @test DF.hom_with_cache(M,N;cache).basis_matrix == H.basis_matrix
        tasks = [Threads.@spawn DF.Hom(M,N) for _ in 1:8]
        @test all(T -> fetch(T).basis_matrix == H.basis_matrix, tasks)
    end
end

@testset "A47 generator gate and projective forest hypotheses" begin
    ES = DF.ExtTorSpaces
    for field in (CM.QQField(), CM.F2(), CM.F3(), CM.Fp(101))
        K = CM.coeff_type(field)
        rng = MersenneTwister(47003)
        P = chain_poset(32)
        full = _a47_interval_sum(P,field,fill((1,32),3),rng)
        later = _a47_interval_sum(P,field,fill((17,32),3),rng)
        dying = _a47_interval_sum(P,field,fill((1,16),3),rng)
        for (M,N) in ((full,later),(dying,full))
            H = DF.Hom(M,N)
            @test DF.dim(H) == 0
            @test H.algorithm in (:generators,:projective_forest)
            @test size(H.basis_matrix) == (sum(M.dims .* N.dims),0)
            @test isempty(DF.basis(H))
        end
        zero_maps = MD.PModule{K}(P,fill(3,32),
            Dict(e => zeros(K,3,3) for e in FF.cover_edges(P)))
        @test !ES._hom_generator_candidate(zero_maps,zero_maps,288)
        @test DF.Hom(zero_maps,zero_maps).algorithm == :naturality
        @test DF.dim(DF.Hom(zero_maps,zero_maps)) == 288
        # A cheap structural bound can overestimate the ranks. The exact
        # generator count must still reject the candidate after preparation.
        rank_one = MD.PModule{K}(P,fill(3,32),
            Dict(e => ones(K,3,3) for e in FF.cover_edges(P)))
        @test ES._hom_generator_candidate(rank_one,full,288)
        plan = ES._hom_generator_plan(rank_one,full)
        @test plan.offsets[end] == 195
        @test !ES._hom_projective_forest(rank_one,plan)
        H = DF.Hom(rank_one,full)
        @test H.algorithm == :naturality
        @test DF.dim(H) == 9
        @test all(f -> MD.check_morphism(f).valid,DF.basis(H))
        for (n,expected) in ((31,:naturality),(32,:generators))
            Q = chain_poset(n)
            X = _a47_interval_sum(Q,field,fill((1,n),2),rng)
            @test DF.Hom(X,X).algorithm == expected
        end
        # Even substantial compression does not pay for coordinate setup
        # when each vertex contributes very few original unknowns.
        Q = chain_poset(48)
        X = _a47_interval_sum(Q,field,[(1,48)],rng)
        Y = _a47_interval_sum(Q,field,fill((1,48),3),rng)
        @test !ES._hom_generator_candidate(X,Y,144)
        H = DF.Hom(X,Y)
        @test H.algorithm == :naturality
        @test DF.dim(H) == 3
        # Three distinct lines meeting in a plane form a noninterval
        # indecomposable. Subdivide its arms and take two copies: the
        # endomorphisms are exactly a shared 2-by-2 matrix on all arms.
        n = 31
        order = Matrix{Bool}(I,n,n)
        for arm in 0:2, i in 1:10, j in i:10
            order[10arm+i,10arm+j] = true
        end
        order[:,n] .= true
        Q = FF.FinitePoset(order)
        Id, Z = Matrix{K}(I,2,2), zeros(K,2,2)
        maps = Dict(e => (e[2] != n ? Id : e[1] == 10 ? vcat(Id,Z) :
                         e[1] == 20 ? vcat(Z,Id) : vcat(Id,Id)) for e in FF.cover_edges(Q))
        X = MD.PModule{K}(Q,vcat(fill(2,30),4),maps)
        H = DF.Hom(X,X)
        @test H.algorithm == :generators
        @test H.variables == 12
        @test DF.dim(H) == 4
        @test FL.rank(H.basis_matrix) == 4
        @test all(f -> MD.check_morphism(f).valid,DF.basis(H))
        # A projective source may acquire new generators along the chain;
        # its target can have births and deaths. No target injectivity is used.
        Q = chain_poset(8)
        M = _a47_interval_sum(Q,field,[(1,8),(1,8),(3,8),(6,8)],rng)
        N = _a47_interval_sum(Q,field,[(1,5),(2,8),(4,6)],rng)
        A,oracle = _a47_dense_oracle(M,N)
        plan = ES._hom_generator_plan(M,N)
        B = ES._hom_forest_basis(M,N,ES._hom_offsets(M,N),plan)
        @test iszero(A*B)
        @test size(B,2) == size(oracle,2) == FL.rank(hcat(B,oracle))
        @test ES._hom_projective_forest(M,plan) == (field isa CM.QQField)
        # An outward fork has independent target maps and no merge. Relabel
        # its root to 3 to exercise topological processing in the forest route.
        order = Matrix{Bool}(I,4,4)
        order[3,[1,2,4]] .= true
        fork = FF.FinitePoset(order)
        dm, dn = [5,5,3,5], [1,3,2,0]
        gauges = [Matrix{K}(I,d,d) for d in dm]
        for v in 1:4, j in 1:dm[v]-1
            gauges[v][j,j+1] = CM.coerce(field,j+v)
        end
        root_inverse = FL.solve_fullcolumn(gauges[3],Matrix{K}(I,3,3))
        source_edges = Dict((3,v) => gauges[v]*vcat(Matrix{K}(I,3,3),zeros(K,2,3))*root_inverse for v in (1,2,4))
        target_edges = Dict((3,v) => K[CM.coerce(field,rand(rng,-2:2)) for i in 1:dn[v],j in 1:2] for v in (1,2,4))
        X = MD.PModule{K}(fork,dm,source_edges)
        Y = MD.PModule{K}(fork,dn,target_edges)
        A,oracle = _a47_dense_oracle(X,Y)
        plan = ES._hom_generator_plan(X,Y)
        B = ES._hom_forest_basis(X,Y,ES._hom_offsets(X,Y),plan)
        @test iszero(A*B)
        @test size(B,2) == 14 == size(oracle,2) == FL.rank(hcat(B,oracle))
        # The rational specialization must reject merges, even if all
        # individual edge maps are injective.
        Q = diamond_poset()
        X = _a47_interval_sum(Q,field,fill((1,4),3),rng)
        @test !ES._hom_projective_forest(X,ES._hom_generator_plan(X,X))
    end
end

# Direct sums of box intervals, with an independent tensor-product resolution
# oracle: each finite upper face contributes one relation, their intersections
# give the higher syzygies. Coordinates below are logical, increasing indices.
function _a31_boxes(P, boxes, field)
    sizes=P.sizes
    orientation=P isa FF.ProductOfChainsPoset ? P.orientation : map(_->1,sizes)
    label(x)=1+sum(((orientation[i]==1 ? x[i] : sizes[i]+1-x[i])-1)*P.strides[i] for i in eachindex(sizes))
    points=collect(Iterators.product((1:s for s in sizes)...))
    active=Vector{Vector{Int}}(undef,FF.nvertices(P))
    for x in points
        active[label(x)]=[i for (i,(lo,hi)) in enumerate(boxes) if all(lo[k]<=x[k]<=hi[k] for k in eachindex(x))]
    end
    K=CM.coeff_type(field)
    maps=Dict((u,v)=>K[a==b for a in active[v],b in active[u]] for (u,v) in FF.cover_edges(P))
    M=MD.PModule{K}(P,length.(active),maps)
    expected=zeros(Int,length(sizes)+1,FF.nvertices(P))
    for (lo,hi) in boxes
        finite=[i for i in eachindex(sizes) if hi[i]<sizes[i]]
        for mask in 0:(1<<length(finite))-1
            grade=collect(lo)
            for (j,i) in enumerate(finite)
                mask & (1<<(j-1)) != 0 && (grade[i]=hi[i]+1)
            end
            expected[count_ones(mask)+1,label(grade)]+=1
        end
    end
    return M,expected
end

@testset "A31 local Koszul Betti oracle" begin
    for field in (CM.QQField(),CM.F2(),CM.F3(),CM.Fp(101))
        K=CM.coeff_type(field)
        for P in (FF.ProductOfChainsPoset((3,3)),
                  FF.ProductOfChainsPoset((3,3);orientation=(-1,1)),
                  FF.GridPoset(([0.,0.2,5.],[-2.,1.,7.])))
            M,expected=_a31_boxes(P,[((1,1),(1,1)),((1,2),(3,2)),((2,1),(3,3))],field)
            opts=OPT.ResolutionOptions(maxlen=3,minimal=true)
            reference=DF.projective_resolution(M,opts;threads=false)
            @test DF.betti_table(reference;pad_to=2)==expected
            ids=[9,1,5,2,1,7]
            for threads in (false,true)
                @test DF.betti_table(M;vertices=collect(1:9),opts,pad_to=2,threads)==expected
                @test DF.betti_table(M;vertices=ids,opts,pad_to=2,threads)==expected[:,ids]
            end
            for maxlen in 0:2
                @test DF.betti_table(M;vertices=ids,opts=OPT.ResolutionOptions(;maxlen),pad_to=3)==vcat(expected[1:maxlen+1,ids],zeros(Int,3-maxlen,length(ids)))
            end
            @test TamerOp.betti_table(M;vertices=ids,pad_to=2)==expected[:,ids]
            zero_vertex=findfirst(v->all(iszero,expected[:,v]),1:9)
            @test DF.betti_table(M;vertices=[zero_vertex])==zeros(Int,1,1)
            @test DF.betti_table(M;vertices=[1],pad_to=2)==expected[:,[1]]
            @test size(DF.betti_table(M;vertices=Int[]))==(1,0)
            @test size(DF.betti_table(M;vertices=(),pad_to=4))==(5,0)
            @test_throws ArgumentError DF.betti_table(M;vertices=[0])
            @test_throws ArgumentError DF.betti_table(M;vertices=[10])
            @test_throws ArgumentError DF.betti_table(M;vertices=[1.0])
            @test_throws ArgumentError DF.betti_table(M;vertices=[true])
            @test_throws ArgumentError DF.betti_table(M;vertices=1)
            @test_throws ArgumentError DF.betti_table(M;vertices=[1],pad_to=-1)
            # A hand-built noncommuting diamond must be caught by check=true.
            if P isa FF.ProductOfChainsPoset && P.orientation==(1,1)
                badmaps=Dict((u,v)=>ones(K,1,1) for (u,v) in FF.cover_edges(P))
                badmaps[(1,2)]=zeros(K,1,1)
                bad=MD.PModule{K}(P,ones(Int,9),badmaps)
                @test_throws ArgumentError DF.betti_table(bad;vertices=[5])
            end
        end
        # Three parameters genuinely require the top Koszul differential.
        P=FF.ProductOfChainsPoset((2,2,2);orientation=(1,-1,1))
        M,expected=_a31_boxes(P,[((1,1,1),(1,1,1))],field)
        @test sum(expected[4,:])==1
        @test DF.betti_table(M;vertices=collect(1:8),pad_to=3)==expected
        @test DF.betti_table(DF.projective_resolution(M,OPT.ResolutionOptions(maxlen=3));pad_to=3)==expected
        # Arbitrary finite-poset dispatch preserves the full-resolution oracle.
        Q=FF.FinitePoset([FF.leq(P,i,j) for i in 1:8,j in 1:8])
        N=MD.PModule{CM.coeff_type(field)}(Q,copy(M.dims),Dict((u,v)=>copy(MD.map_leq(M,u,v)) for (u,v) in FF.cover_edges(Q)))
        @test DF.betti_table(N;vertices=[8,3,1,3],pad_to=3)==expected[:,[8,3,1,3]]
    end
end

@testset "A31 presentation Betti and query locality" begin
    P=FF.ProductOfChainsPoset((3,3))
    for field in (CM.QQField(),CM.F2(),CM.F3(),CM.Fp(101))
        K=CM.coeff_type(field)
        # Nonprincipal source supports, a zero column and overlapping rows.
        U=[FF.Upset(P,BitVector([v!=1 for v in 1:9])), FF.principal_upset(P,1),FF.principal_upset(P,5)]
        E=[FF.principal_downset(P,9),FF.principal_downset(P,8),FF.principal_downset(P,6)]
        H=FF.FringeModule{K}(P,U,E,sparse(K[1 2 0;1 1 0;0 1 0]))
        M=IR.pmodule_from_fringe(H)
        expected=DF.betti_table(DF.projective_resolution(M,OPT.ResolutionOptions(maxlen=3));pad_to=3)
        @test DF.betti_table(H;vertices=collect(1:9),pad_to=3)==expected
        @test TamerOp.betti_table(H;vertices=[8,1,8],pad_to=3)==expected[:,[8,1,8]]
        localM,ids=DF._query_module(H,[2,5,6,8,9])
        @test TOA.dim_at(H,5) == TOA.dim_at(M,5)
        projected = TOA.structure_map(H;source=2,target=9)
        full = TOA.structure_map(M;source=2,target=9)
        @test projected==full
        for i in 1:5,j in 1:5
            FF.leq(localM.Q,i,j) || continue
            original=[2,5,6,8,9]
            A,B=MD.map_leq(localM,i,j),MD.map_leq(M,original[i],original[j])
            @test A==B
        end
        if Threads.nthreads()>1
            tasks=[Threads.@spawn DF.betti_table(H;vertices=[1,5,8],pad_to=3) for _ in 1:4]
            @test all(fetch(t)==expected[:,[1,5,8]] for t in tasks)
        end
    end
    @test TamerOp.betti_table === TamerOp.Workflow.betti_table
    @test TamerOp.rank_map === TamerOp.Workflow.rank_map
    @test TOA.rank_map === TamerOp.rank_map
end

@testset "A49 transported resolutions compute the diamond Ext relation" begin
    with_fields(FIELDS_FULL) do field
        P=diamond_poset();Q=FF.opposite_poset(P)
        simple(v)=IR.pmodule_from_fringe(one_by_one_fringe(P,
            FF.principal_upset(P,v),FF.principal_downset(P,v);field=field))
        M=simple(1);N=simple(4)
        R=DF.projective_resolution(M,OPT.ResolutionOptions(maxlen=3);threads=false)
        DR=MD.pointwise_dual(R;opposite=Q)
        DN=MD.pointwise_dual(N;opposite=Q)
        E=DF.Ext(R,N;maxdeg=2,threads=false)
        DE=DF.ExtInjective(DN,DR;maxdeg=2,threads=false)
        @test [DF.dim(E,t) for t=0:2]==[0,0,1]
        @test [DF.dim(DE,t) for t=0:2]==[0,0,1]
        @test DF.check_injective_resolution(DR).valid
    end
end
