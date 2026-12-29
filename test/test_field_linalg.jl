using Random
using LinearAlgebra
using SparseArrays
using TOML

# External real-number libraries commonly specialize mixed Integer equality.
# A finite-field Number must remain disjoint from those ordered scalar methods.
struct A79ExternalRealKey <: Real
    value::Int
end
Base.isequal(x::A79ExternalRealKey, y::Integer) = isequal(x.value, y)
Base.isequal(x::Integer, y::A79ExternalRealKey) = isequal(x, y.value)
Base.hash(x::A79ExternalRealKey, seed::UInt) = hash(x.value, seed)

@testset "A79 prime-field keys respect coefficient domains" begin
    for p in (2, 3, 5), value in (0, 1, p - 1)
        F = CM.Fp(p)
        K = CM.coeff_type(F)
        @test K <: Number
        @test !(K <: Real)
        @test !(K <: Integer)
        x, equivalent = K(value), K(value + p)
        @test K(x) === x
        @test convert(K, x) === x
        @test x == value + p
        @test value + p == x
        @test x + p == x
        @test isequal(x, equivalent)
        for seed in (UInt(0), UInt(17))
            @test hash(x, seed) == hash(equivalent, seed)
        end
        typed = Dict{K,Symbol}(x => :first)
        typed[equivalent] = :same_residue
        @test length(typed) == 1
        @test typed[CM.coerce(F, value + p)] == :same_residue
        @test !haskey(typed, value)
        @test_throws TypeError setindex!(typed, :ordinary, value)
        typed_set = Set{K}((x, equivalent))
        @test length(typed_set) == 1
        @test equivalent in typed_set
        @test !(value in typed_set)
        @test_throws TypeError push!(typed_set, value)
        ordinary = (value, value + p, big(value), big(value + p), Int128(value),
                    UInt(value), Float64(value), Float32(value), BigFloat(value),
                    value // 1, big(value) // big(1), complex(value, 0),
                    complex(Float64(value), 0.0), TamerOp.ExactReals.AlgebraicReal(value), A79ExternalRealKey(value), true, false, 0.0, -0.0, NaN, Inf)
        for other in ordinary
            @test !isequal(x, other)
            @test !isequal(other, x)
            for keys in ((x, other), (other, x))
                dictionary = Dict{Any,Symbol}()
                for key in keys
                    dictionary[key] = key isa CM.FpElem ? :field : :ordinary
                end
                @test length(dictionary) == 2
                @test dictionary[x] == :field
                @test dictionary[other] == :ordinary
                @test dictionary[CM.coerce(F, value + p)] == :field
                @test length(Set{Any}(keys)) == 2
            end
            @test !haskey(Dict{Any,Symbol}(x => :field), other)
            @test !haskey(Dict{Any,Symbol}(other => :ordinary), x)
        end
        for q in (2, 3, 5)
            q == p && continue
            other = CM.coeff_type(CM.Fp(q))(value)
            @test !isequal(x, other)
            @test !isequal(other, x)
            for keys in ((x, other), (other, x))
                dictionary = Dict{Any,Int}(keys[1] => 1, keys[2] => 2)
                @test length(dictionary) == 2
                @test dictionary[keys[1]] == 1
                @test dictionary[keys[2]] == 2
                @test length(Set{Any}(keys)) == 2
            end
        end
    end
    ambiguities = Test.detect_ambiguities(CM.CoeffFields, TamerOp.ExactReals, Base; recursive=false)
    @test isempty(filter(pair -> any(method -> method.name === :isequal, pair), ambiguities))
end

@testset "A79 finite-field Number matrix interoperability" begin
    for p in (2, 3, 5)
        field = CM.Fp(p)
        K = CM.coeff_type(field)
        A = K[1 1; 1 0]
        B = K[1 0; 1 1]
        expected = K[2 1; 1 0]
        @test A * B == expected
        @test sparse(A) * B == expected
        @test sparse(A) * sparse(B) == sparse(expected)
        @test adjoint(A) == transpose(A)
        @test dot(A[:, 1], B[:, 1]) == K(2)
        @test sum(A) == K(3)
        @test isfinite(K(1))
        @test CM.coerce(CM.QQField(), K(p - 1)) == (p - 1) // big(1)
        P = chain_poset(2)
        H = FF.one_by_one_fringe(P, FF.principal_upset(P, 1),
            FF.principal_downset(P, 2), K(p - 1); field=field)
        mktempdir() do directory
            path = joinpath(directory, "finite_field.fringe")
            TO.write_fringe(path, H)
            doc = TO.read_fringe(path)
            @test doc.field == field
            @test FF.fringe_coefficients(doc) == reshape(K[p - 1], 1, 1)
            @test TO.rank_map(doc, 1, 1) == 1
            @test TO.rank_map(doc, 2, 2) == 1
        end
    end
end

@testset "Exact coefficient fields and rank" begin
    for T in (Float16, Float32, Float64, BigFloat)
        @test_throws ArgumentError CM.field_from_eltype(T)
    end
    A = QQ[1 0; 0 1//(2^40)]
    @test FL.rank(A) == 2
    @test FL.rank(sparse(A)) == 2
    @test size(FL.nullspace(A)) == (2, 0)

    # Convert before elimination. In Float64
    # the product (1 - e) * (1 + e) rounds to 1 and loses the second pivot.
    e = eps(Float64)
    B = [1.0 (1 + e); (1 - e) 1.0]
    @test_throws ArgumentError FL.rank(B)
    @test FL.rank(QQ.(B)) == 2
end

@testset "Solve inputs must share a coefficient type" begin
    for field in FIELDS_FULL
        K = CM.coeff_type(field)
        A = CM.eye(field, 2)
        y = K[1, 0]
        @test FL.solve_fullcolumn(A, y) == y
        @test_throws ArgumentError FL.solve_fullcolumn([1.0 0.0; 0.0 1.0], y)
        @test_throws ArgumentError FL.solve_fullcolumn(A, [1.0, 0.0])
    end
    I3 = CM.eye(CM.F3(), 2)
    @test_throws ArgumentError FL.solve_fullcolumn(I3, CM.eye(CM.F2(), 2))
end

@testset "Exact linear algebra checks coefficients before shortcuts and routing" begin
    f5, f7 = CM.Fp(5), CM.Fp(7)
    K5, K7 = CM.coeff_type(f5), CM.coeff_type(f7)
    # The determinant is five. Reinterpreting these matrices changes rank.
    A5, A7 = K5[2 1; 1 3], K7[2 1; 1 3]
    @test FL.rank(A5) == FL.rank(sparse(A5)) == 1
    @test FL.rank(A7) == FL.rank(sparse(A7)) == 2
    @test FL.rank(A7; backend=:julia_exact) == 2
    @test FL.rank(sparse(A7); max_primes=4, small_threshold=0) == 2
    @test FL.rank(A7; backend=:julia_exact, max_primes=4) == 2
    @test_throws MethodError FL.rank(A7; field=f7)
    @test FL.rank(CM.QQ[2 1; 1 3]; backend=:julia_exact) == 2
    @test_throws ArgumentError FL.rank(zeros(Float64, 0, 2))
    @test_throws ArgumentError FL.left_inverse(zeros(Float64, 2, 0))
    @test_throws ArgumentError FL.right_inverse(zeros(Float64, 0, 2))
    @test_throws ArgumentError FL.basis_selection(zeros(Float64, 0, 0))
    @test_throws ArgumentError FL.kernel_with_retraction(spzeros(Float64, 0, 2))
    @test_throws ArgumentError FL.try_solve_particular(A5, A7)
    @test_throws ArgumentError FL.rank(A5; backend=:unknown)
    @test_throws ArgumentError FL.rank(A5; backend=:f2_bit)
    @test_throws ArgumentError FL.solve_particular(A5, A5; backend=:modular)
    structural = TamerOp.DataIngestion._StructuralInclusionMap{K7}(2, 2, [1, 2])
    @test FL.rank(structural) == 2
    for K in (K7, CM.QQ)
        inclusion = TamerOp.DataIngestion._StructuralInclusionMap{K}(2, 2, [1, 2])
        @test FL.rank(inclusion; max_primes=4, small_threshold=0) == 2
    end
    @test FL.solve_fullcolumn(structural, A7) == A7
    for A in (A7, sparse(A7), view(A7, :, :), CM.BackendMatrix(A7; backend=:nemo),
              zeros(K7, 0, 2), structural)
        for op in (FL.rank, FL.rref, FL.nullspace, FL.colspace, FL.pivot_columns,
                   FL.elimination_summary, FL.particular_solve_plan, FL.factor_fullcolumn, FL.analyze_matrix)
            @test !applicable(op, f5, A)
        end
        @test FL.rank(A; backend=:julia_exact) == FL.rank(A)
        @test FL.rank_restricted(A, Int[], Int[]) == 0
        @test FL.nullspace_restricted(A, Int[], Int[]) == zeros(K7, 0, 0)
        for op in (FL.rank_restricted_words, FL.colspace_restricted_words)
            @test !applicable(op, f5, A, UInt64[], UInt64[], 0, 0)
        end
        for op in (FL.solve_fullcolumn, FL.solve_particular)
            @test !applicable(op, f5, A, A)
            @test_throws ArgumentError op(A, zeros(K5, size(A, 1), 0))
        end
        @test_throws ArgumentError FL.solve_fullcolumn_restricted(A, Int[], Int[], A5)
        @test_throws ArgumentError FL.solve_fullcolumn_restricted_words(A, A5, UInt64[], UInt64[], 0, 0)
    end
    @test_throws ArgumentError FL.solve_particular(FL.particular_solve_plan(A5), A7)
    @test_throws ArgumentError FL.solve_fullcolumn(A7, A5, FL.factor_slot(K7))
    fac5 = FL.factor_fullcolumn(CM.eye(f5, 2))
    @test_throws ArgumentError FL.solve_fullcolumn(A7, A7; factor=fac5)
    @test_throws ArgumentError FL.solve_fullcolumn(A7, A7; analysis=FL.analyze_matrix(
        CM.eye(f5, 2); fullcolumn_factor=true))
end

@testset "Backend decisions agree with exact execution" begin
    A = Matrix{QQ}(I, 6, 6)
    # The leading entry vanishes modulo both probes. Neither deficient
    # reduction certifies the rational rank.
    A[1, 1] = 15
    A[2, 1] = 1
    @test FL.rank(A; backend=:modular, primes=[3, 5]) == 6
    @test FL.rank(A; backend=:exact, primes=[4]) == 6
    @test FL.rank(A; backend=:modular, max_primes=0, primes=[4]) == 6
    @test_throws ArgumentError FL.rank(A; backend=:modular, primes=[4])
    @test_throws ArgumentError FL.rank(A; small_threshold=35, primes=[4])
    @test FL.rank(A; small_threshold=36, primes=[4]) == 6
    @test FL._explain_backend_choice(A; small_threshold=35).chosen_backend === :modular
    @test FL._explain_backend_choice(A; small_threshold=36).chosen_backend !== :modular
    triangular = Matrix{QQ}(I, 6, 6)
    @test FL._explain_backend_choice(triangular; small_threshold=0).chosen_backend === :julia_exact
    @test FL.rank(triangular; small_threshold=0, primes=[4]) == 6
    @test_throws ArgumentError FL.rank(triangular; backend=:modular, primes=[4])
    report = FL._explain_backend_choice(A; backend=:modular)
    @test report.chosen_backend === :modular
    @test isempty(report.thresholds_consulted)
    @test FL._explain_backend_choice(A[1:2, 1:2]).chosen_backend === :tiny
    @test FL._explain_backend_choice(A[1:2, 1:2]; op=:solve).chosen_backend === :julia_exact
    @test FL._explain_backend_choice(sparse(A); small_threshold=0).chosen_backend === :julia_sparse
    @test FL.rank(sparse(A); backend=:modular, primes=[3, 5]) == 6
    @test_throws ArgumentError FL._explain_backend_choice(A; op=:unknown)
    @test_throws ArgumentError FL.rank(A; backend=:julia_sparse)
    @test_throws ArgumentError FL.rank(CM.FpElem{5}.(ones(Int, 3, 3)); backend=:fp_sparse)
    for (op, run) in ((:rref, FL.rref), (:colspace, FL.colspace), (:factor, FL.factor_fullcolumn),
                      (:summary, FL.elimination_summary), (:summary, FL.analyze_matrix))
        @test_throws ArgumentError FL._explain_backend_choice(A; op, backend=:modular)
        @test_throws ArgumentError run(A; backend=:modular)
    end
    @test_throws ArgumentError FL.solve_particular(A, A; backend=:modular)
    @test_throws ArgumentError FL.particular_solve_plan(A; backend=:modular)
    @test_throws ArgumentError FL.rank_restricted(A, Int[], Int[]; backend=:julia_sparse)

    for K in (QQ, CM.FpElem{2}, CM.FpElem{3}, CM.FpElem{7})
        M = K[0 1 2; 1 0 1; 0 0 0]
        for storage in (sparse(M), SparseMatrixCSC{K,Int32}(sparse(M)))
            R, pivots = FL.rref(storage)
            @test R == M[[2, 1, 3], :]
            @test pivots == (1, 2)
            @test FL.pivot_columns(storage) == [1, 2]
            @test FL.rank(storage) == 2
            for B in (storage, transpose(storage), adjoint(storage))
                summary = FL.elimination_summary(B)
                @test summary.rref isa FL._SparseRREF
                @test FL.rank(summary) == 2
                @test FL.rank_restricted(B, [1, 2], [1, 2]; backend=:julia_exact) == 2
                @test FL.rank_restricted_words(B, UInt64[3], UInt64[3], 2, 2) == 2
                @test FL.nullspace(summary) == FL.nullspace(B) == FL.nullspace(Matrix(B))
                @test FL.pivot_columns(B) == FL.pivot_columns(Matrix(B))
                @test FL.solve_particular(B, B) == FL.solve_particular(Matrix(B), Matrix(B))
            end
        end
    end

    for (K, be) in ((CM.FpElem{2}, :f2_bit), (CM.FpElem{3}, :f3_table))
        M = sparse(K[0 1 1; 1 0 1; 0 0 0])
        summary = FL.elimination_summary(M; backend=be)
        @test summary.rref isa Matrix{K}
        @test FL.nullspace(summary) == FL.nullspace(M)
        @test FL.solve_particular(M, M; backend=be) == FL.solve_particular(M, M)
    end

    S = TamerOp.DataIngestion._StructuralInclusionMap{QQ}(3, 4, [2, 2, 0, 1])
    @test FL._explain_backend_choice(S).chosen_backend === :structural
    @test FL.rank(S) == FL.rank(S; backend=:julia_exact) == 2
    @test FL.pivot_columns(S) == [1, 4]
    @test Matrix(FL.colspace(S)) == Matrix(S)[:, [1, 4]]
    @test iszero(Matrix(S) * FL.nullspace(S))
    for invalid in (fill(QQ(1, 0), 1, 1), sparse(fill(QQ(1, 0), 5, 5)))
        @test_throws ArgumentError FL.rank(invalid)
        @test_throws ArgumentError FL.rank(invalid; backend=:modular)
    end

    # Inspect a pinned backend and exercise a solve with exactly that factor.
    fac = FL.factor_fullcolumn(A; backend=:julia_exact, cache=false)
    chosen = FL._explain_backend_choice(A; op=:solve, factor=fac, cache=false)
    @test chosen.chosen_backend === FL.factor_backend(fac) === :julia_exact
    @test isempty(chosen.thresholds_consulted)
    @test FL.solve_fullcolumn(A, A; factor=fac, cache=false) == Matrix{QQ}(I, 6, 6)
    @test_throws ErrorException FL._explain_backend_choice(A; op=:solve, factor=fac, backend=:modular)

    # Restriction uses an indexed view. Its parent still has dense storage,
    # so it is eligible for the same prime field backend as a copy.
    if FL._have_nemo()
        threshold = FL.FP_NEMO_RANK_THRESHOLD[]
        try
            FL.FP_NEMO_RANK_THRESHOLD[] = 25
            D = Matrix{CM.FpElem{5}}(I, 10, 10)
            idx = [1, 3, 5, 7, 9]
            selected = FL._restricted_matrix(D, idx, idx)
            @test FL._choose_linalg_backend(selected) === :nemo
            mask = UInt64[0x155]
            @test FL.rank_restricted_words(D, mask, mask, 5, 5) == 5
        finally
            FL.FP_NEMO_RANK_THRESHOLD[] = threshold
        end
    end

    # An explicit modular rank must bypass Nemo on success. On failure
    # the normal exact backend may reuse the native representation.
    if FL._have_nemo()
        threshold = FL.QQ_NEMO_RANK_THRESHOLD_SQUARE[]
        try
            FL.QQ_NEMO_RANK_THRESHOLD_SQUARE[] = 100
            @test FL._explain_backend_choice(A; backend=:exact, small_threshold=35).chosen_backend === :nemo
            @test FL._explain_backend_choice(A; backend=:exact, small_threshold=36).chosen_backend === :julia_exact
            B = CM.BackendMatrix(copy(A); backend=:nemo)
            @test FL.rank(B; small_threshold=35, primes=[3, 5]) == 6
            @test CM._backend_payload(B) !== nothing
            FL.QQ_NEMO_RANK_THRESHOLD_SQUARE[] = 1
            for (primes, converted) in (([7], false), ([3, 5], true))
                B = CM.BackendMatrix(copy(A); backend=:nemo)
                @test FL.rank(B; backend=:modular, primes) == 6
                @test (CM._backend_payload(B) !== nothing) == converted
            end
            @test FL._explain_backend_choice(A; backend=:exact).chosen_backend === :nemo
        finally
            FL.QQ_NEMO_RANK_THRESHOLD_SQUARE[] = threshold
        end
    end
end

@testset "Restricted matrices preserve repeated indices" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        one_entry = sparse(ones(K, 1, 1))
        for A in (one_entry, transpose(one_entry), adjoint(one_entry))
            N = FL.nullspace_restricted(A, [1], [1, 1]; check=true)
            @test size(N) == (2, 1)
            @test !iszero(N) && iszero(K[1 1] * N)
            @test FL.solve_fullcolumn_restricted(A, [1, 1], [1], K[1]; check=true) == K[1]
        end

        # Interleave repetitions with other indices on both axes.
        A = sparse(K[1 0 2; 0 1 1; 1 1 0])
        rows, cols = [3, 1, 3, 2, 1], [2, 3, 2, 1]
        for B in (A, SparseMatrixCSC{K,Int32}(A), transpose(A), adjoint(A))
            block = Matrix(B)[rows, cols]
            selected = FL._restricted_matrix(B, rows, cols)
            @test issparse(selected) && selected == block
            N = FL.nullspace_restricted(B, rows, cols)
            @test iszero(block * N)
            @test FL.rank(N) == length(cols) - FL.rank(block)
            @test FL.rank_restricted(B, rows, cols) == FL.rank(block)
            X = K[1 0; 1 1]
            Y = Matrix(B)[:, [2, 1]] * X
            @test FL.solve_fullcolumn_restricted(B, rows, [2, 1], Y) == X
        end
    end
end

@testset "Exact linear algebra shares pivots and solve conventions" begin
    for field in FIELDS_FULL
        K = CM.coeff_type(field)
        # Pivot rows arrive out of order. Columns 2 and 4 are free.
        A = K[0 0 1 1; 1 1 0 1; 1 1 1 2; 0 0 0 0]
        expected = K[1 -1; 0 0; -1 0; 0 0]
        B = A * expected
        bad = copy(B)
        bad[end, end] = one(K)
        for input in (A, sparse(A), view(A, :, :))
            original = copy(input)
            summary = FL.elimination_summary(input)
            R, pivots = FL.rref(input)
            @test R == FL.rref(A; pivots=false)
            @test collect(pivots) == FL.pivot_columns(input) == [1, 3]
            @test FL.rank(summary) == FL.rank(input) == 2
            @test FL.colspace(summary) == FL.colspace(input) == A[:, [1, 3]]
            @test FL.nullspace(summary) == FL.nullspace(input)
            @test iszero(input * FL.nullspace(summary))
            plan = FL.particular_solve_plan(input)
            @test FF.field(summary) == FF.field(plan) == field
            for solver in (input, plan)
                @test FL.solve_particular(solver, B) == expected
                @test FL.solve_particular(solver, B[:, 1]) == expected[:, 1]
                @test FL.try_solve_particular(solver, B[:, 1]) == expected[:, 1]
                @test FL.try_solve_particular(solver, bad) === nothing
                @test_throws DimensionMismatch FL.try_solve_particular(solver, zeros(K, 3))
                @test_throws FL.InconsistentSystem FL.solve_particular(solver, bad)
                @test_throws DimensionMismatch FL.solve_particular(solver, zeros(K, 3))
            end
            @test input == original
            basis = input[:, [1, 3]]
            @test FL.left_inverse(basis) * basis == CM.eye(field, 2)
            @test transpose(basis) * FL.right_inverse(transpose(basis)) == CM.eye(field, 2)
            @test_throws ErrorException FL.left_inverse(input)
            @test_throws ErrorException FL.right_inverse(input)
            @test FL.solve_fullcolumn(basis, B) == expected[[1, 3], :]
            fac = FL.factor_fullcolumn(basis; cache=false)
            analysis = FL.analyze_matrix(basis; fullcolumn_factor=true)
            @test FL.rank(fac) == FL.rank(analysis) == 2
            @test_throws DimensionMismatch FL.solve_fullcolumn(basis[1:1, :], B[1:1, :]; factor=fac)
            @test_throws DimensionMismatch FL.solve_fullcolumn(basis[:, 1:1], B; analysis)
            @test FL.colspace(analysis) == basis
            @test FL.elimination_summary(FL.fullcolumn_factor(analysis)) === FL.elimination_summary(analysis)
            @test FL.solve_fullcolumn(basis, B; factor=fac) == expected[[1, 3], :]
            @test FL.solve_fullcolumn(basis, B; analysis) == expected[[1, 3], :]
            @test FL.rank_restricted(input, [1, 2], [1, 3]) == 2
            @test FL.nullspace_restricted(input, [1, 2], [1, 3]) == zeros(K, 2, 0)
            @test FL.solve_fullcolumn_restricted(input, [1, 2], [1, 3], B) == expected[[1, 3], :]
            @test FL.solve_fullcolumn(basis, B[:, 1]) == expected[[1, 3], 1]
        end
        for (m, n) in ((0, 0), (0, 3), (3, 0))
            A0 = zeros(K, m, n)
            for solver in (A0, sparse(A0), FL.particular_solve_plan(A0))
                @test FL.solve_particular(solver, zeros(K, m)) == zeros(K, n)
                @test FL.solve_particular(solver, zeros(K, m, 0)) == zeros(K, n, 0)
                @test FL.solve_particular(solver, zeros(K, m, 2)) == zeros(K, n, 2)
            end
        end
        N, L = FL.kernel_with_retraction(sparse(A))
        @test N == FL.nullspace(A)
        @test L * N == CM.eye(field, 2)
        @test size(FL.left_inverse(zeros(K, 3, 0))) == (0, 3)
        @test size(FL.right_inverse(zeros(K, 0, 3))) == (3, 0)
        rng = MersenneTwister(728)
        for n in 1:6, r in 0:n
            C = K.(rand(rng, -2:2, n, r))
            _, pivots = FL.rref(hcat(C, CM.eye(field, n)))
            @test FL.complement_indices(C) == FL.complement_indices(sparse(C)) ==
                  [p - r for p in pivots if p > r]
            @test FL.rank(FL.extend_to_basis(C)) == n
        end
    end
end

@testset "Unchecked solves use the first independent equations" begin
    for field in FIELDS_FULL
        K = CM.coeff_type(field)
        # Rows 2 and 4 determine the solution. The other equations disagree,
        # including a dependent row before the second pivot.
        A = K[0 0; 1 1; 1 1; 0 1; 1 0]
        X = K[1 0; 1 1]
        Y = A * X
        Y[[1, 3, 5], :] .+= one(K)
        for B in (A, sparse(A), transpose(sparse(transpose(A))))
            backends = [:auto, :julia_exact]
            K === QQ && push!(backends, :modular)
            K in (QQ, CM.FpElem{5}) && push!(backends, :nemo)
            for backend in backends, cache in (false, true)
                @test FL.solve_fullcolumn(B, Y; backend, cache, check_rhs=false) == X
                @test FL.solve_fullcolumn(B, Y[:, 1]; backend, cache, check_rhs=false) == X[:, 1]
                @test_throws ErrorException FL.solve_fullcolumn(B, Y; backend, cache)
                @test FL.solve_fullcolumn(B, zeros(K, 5, 0); backend, cache, check_rhs=false) == zeros(K, 2, 0)
                singular = B[:, [1, 1]]
                @test_throws ErrorException FL.solve_fullcolumn(singular, zeros(K, 5, 0);
                                                               backend, cache, check_rhs=false)
            end
            fac = FL.factor_fullcolumn(B)
            analysis = FL.analyze_matrix(B; fullcolumn_factor=true)
            @test FL.solve_fullcolumn(B, Y; factor=fac, check_rhs=false) == X
            @test FL.solve_fullcolumn(B, Y; analysis, check_rhs=false) == X
            @test FL.solve_fullcolumn(B, Y, FL.factor_slot(K); check_rhs=false) == X
        end
        # This system used to take a different route for a single column.
        B = reshape(K[1, 1], 2, 1)
        @test FL.solve_fullcolumn(B, K[1, 0]; cache=false, check_rhs=false) == K[1]
        @test_throws ErrorException FL.solve_fullcolumn(B, K[1, 0]; cache=false)
        @test_throws DimensionMismatch FL.solve_fullcolumn(B, K[1]; check_rhs=false)
    end

    # The early reconstruction is 1 modulo every probe, even though the
    # rational answer is much larger. An unchecked solve must still be exact.
    B = ones(QQ, 1, 1)
    y = QQ[1 + prod(BigInt, FL.DEFAULT_MODULAR_PRIMES)]
    @test FL._solve_fullcolumn_modularQQ(B, y; min_primes=1) === nothing
    @test FL.solve_fullcolumn(B, y; backend=:modular, cache=false, check_rhs=false) == y
end

@testset "A79 backend matrices check public indexing" begin
    matrix = CM.BackendMatrix([11 13; 12 14])
    @test matrix[2, 1] == 12
    @test matrix[3] == 13
    @test setindex!(matrix, 23, 1, 2) === matrix
    @test matrix[1, 2] == 23
    for (i, j) in ((3, 1), (0, 2), (-1, 2), (1, 3), (1, 0))
        before = copy(matrix.data)
        @test_throws BoundsError matrix[i, j]
        @test_throws BoundsError setindex!(matrix, 99, i, j)
        @test matrix.data == before
    end
    @test_throws BoundsError matrix[CartesianIndex(3, 1)]
    empty_matrix = CM.BackendMatrix(zeros(Int, 0, 2))
    @test_throws BoundsError empty_matrix[1, 1]
    @test_throws BoundsError setindex!(empty_matrix, 99, 1, 1)
end

@testset "A15 read-only linalg initialization and explicit profiles" begin
    FL = TamerOp.FieldLinAlg
    previous = FL._current_linalg_thresholds()
    initialized = FL._LINALG_THRESHOLDS_INITIALIZED[]
    try
        mktempdir() do root
            path = FL._linalg_thresholds_path(; root)
            @test path == joinpath(root, "linalg_thresholds.toml")
            @test FL._linalg_thresholds_path() ==
                  joinpath(dirname(dirname(pathof(TamerOp))), "linalg_thresholds.toml")

            # Importing an installed source tree with no profile must neither
            # benchmark nor create directories/files. Defaults still compute
            # the exact rank and nullspace of this rank-one map.
            FL._LINALG_THRESHOLDS_INITIALIZED[] = false
            @test_logs FL._initialize_linalg_thresholds!(path)
            @test FL._LINALG_THRESHOLDS_INITIALIZED[]
            @test isempty(readdir(root))
            @test FL._current_linalg_thresholds() == previous
            for field in (CM.QQField(), CM.F3())
                K = CM.coeff_type(field)
                A = K[1 2 3; 2 4 6]
                @test FL.rank(A) == 1
                N = FL.nullspace(A)
                @test size(N) == (3, 2)
                @test A * N == zeros(K, 2, 2)
            end

            # Saving remains explicit. A matching profile loads without
            # changing its contents; subsequent initialization is idempotent.
            @test FL._save_linalg_thresholds!(; path) == path
            saved = read(path)
            FL.FP_NEMO_RANK_THRESHOLD[] = previous["fp_nemo_rank_threshold"] + 17
            FL._LINALG_THRESHOLDS_INITIALIZED[] = false
            @test_logs FL._initialize_linalg_thresholds!(path)
            @test FL._current_linalg_thresholds() == previous
            @test read(path) == saved
            FL.FP_NEMO_RANK_THRESHOLD[] += 19
            @test_logs FL._initialize_linalg_thresholds!(path)
            @test FL.FP_NEMO_RANK_THRESHOLD[] == previous["fp_nemo_rank_threshold"] + 19
            @test FL._apply_linalg_thresholds!(previous)

            # A developer's checked-in machine profile is ordinarily irrelevant
            # on another machine, not a warning that users need to resolve.
            doc = TOML.parsefile(path)
            doc["fingerprint"]["cpu_name"] *= "-different-machine"
            open(io -> TOML.print(io, doc), path, "w")
            mismatched = read(path)
            FL._LINALG_THRESHOLDS_INITIALIZED[] = false
            @test_logs FL._initialize_linalg_thresholds!(path)
            @test FL._current_linalg_thresholds() == previous
            @test read(path) == mismatched
            @test_logs (:warn, r"threshold fingerprint mismatch") begin
                @test !FL._load_linalg_thresholds!(; path)
            end

            # Malformed explicit profiles retain useful diagnostics and cannot
            # partially apply values before a later conversion fails.
            doc["fingerprint"] = FL._current_linalg_fingerprint()
            doc["thresholds"]["nemo_threshold"] = previous["nemo_threshold"] + 31
            doc["thresholds"]["fp_nemo_nullspace_threshold"] = "not an integer"
            open(io -> TOML.print(io, doc), path, "w")
            @test_logs (:warn, r"malformed thresholds") begin
                @test !FL._load_linalg_thresholds!(; path)
            end
            @test FL._current_linalg_thresholds() == previous
            write(path, "fingerprint = 3\nthresholds = 4\n")
            @test_logs (:warn, r"must contain fingerprint and thresholds tables") begin
                @test !FL._load_linalg_thresholds!(; path)
            end
            write(path, "[unclosed\n")
            @test_logs (:warn, r"failed to parse thresholds file") begin
                @test !FL._load_linalg_thresholds!(; path)
            end
            @test FL._current_linalg_thresholds() == previous

            # Invalid explicit tuning controls fail before probing or writing.
            untuned = joinpath(root, "not-created", "thresholds.toml")
            @test_throws ErrorException FL.autotune_linalg_thresholds!(;
                path=untuned, save=false, quiet=true, profile=:unknown)
            @test !isdir(dirname(untuned))
            @test FL._current_linalg_thresholds() == previous
        end
    finally
        FL._apply_linalg_thresholds!(previous)
        FL._LINALG_THRESHOLDS_INITIALIZED[] = initialized
    end
end

@testset "FieldLinAlg engines" begin
    FL = TamerOp.FieldLinAlg
    F2 = CM.F2()
    F2Elem = CM.FpElem{2}

    function f2mat(A::AbstractMatrix{<:Integer})
        return F2Elem.(A .% 2)
    end

    function f2mat(v::AbstractVector{<:Integer})
        return F2Elem.(v .% 2)
    end

    function f2rank_naive(A::Matrix{Int})
        M = copy(A .% 2)
        m, n = size(M)
        r = 0
        c = 1
        while r < m && c <= n
            piv = 0
            for i in r+1:m
                if M[i, c] == 1
                    piv = i
                    break
                end
            end
            if piv == 0
                c += 1
                continue
            end
            r += 1
            if piv != r
                M[r, :], M[piv, :] = M[piv, :], M[r, :]
            end
            for i in 1:m
                i == r && continue
                if M[i, c] == 1
                    @inbounds for j in c:n
                        M[i, j] = xor(M[i, j], M[r, j])
                    end
                end
            end
            c += 1
        end
        return r
    end

    function _selection_words(idxs::Vector{Int}, nmax::Int)
        words = zeros(UInt64, cld(nmax, 64))
        for idx in idxs
            wd = ((idx - 1) >>> 6) + 1
            words[wd] |= UInt64(1) << ((idx - 1) & 63)
        end
        return words
    end

    @testset "F2 rank (dense)" begin
        Aint = [
            1 0 1 1 0;
            1 1 0 1 1;
            0 1 1 0 1;
            1 1 1 0 0
        ]
        A = f2mat(Aint)
        r1 = FL.rank(A)
        r2 = length(FL.pivot_columns(A))
        @test r1 == r2
        @test r1 == f2rank_naive(Aint)
    end

    @testset "F2 rank (sparse)" begin
        Aint = [
            1 0 1 0 0;
            0 1 1 0 1;
            1 1 0 1 0;
            0 0 1 1 1
        ]
        A = sparse(f2mat(Aint))
        r1 = FL.rank(A)
        r2 = length(FL.pivot_columns(A))
        @test r1 == r2
        @test r1 == f2rank_naive(Aint)
    end

    @testset "F2 nullspace + rref" begin
        Aint = [
            1 0 1 0;
            0 1 1 1;
            1 1 0 1
        ]
        A = f2mat(Aint)
        N = FL.nullspace(A)
        Z = A * N
        @test all(x -> x.val == 0, Z)

        R, pivs = FL.rref(A; pivots=true)
        @test length(pivs) == FL.rank(A)
        @test all(p -> 1 <= p <= size(A, 2), pivs)
    end

    @testset "F2 solve_fullcolumn (dense + sparse)" begin
        n = 6
        m = 10
        B = vcat(f2mat(Matrix{Int}(I, n, n)), f2mat(rand(0:1, m - n, n)))
        X = f2mat(rand(0:1, n, 3))
        Y = B * X
        Xhat = FL.solve_fullcolumn(B, Y)
        @test Xhat == X

        Bs = sparse(B)
        Y2 = Bs * X
        Xhat2 = FL.solve_fullcolumn(Bs, Y2)
        @test Xhat2 == X
    end

    @testset "F2 rank_restricted + colspace sparse" begin
        Aint = [
            1 0 1 1 0;
            0 1 1 0 1;
            1 1 0 1 1;
            0 0 1 1 0
        ]
        A = sparse(f2mat(Aint))
        rows = [1, 3, 4]
        cols = [2, 3, 5]
        sub = Matrix{Int}(Aint[rows, cols])
        @test FL.rank_restricted(A, rows, cols) == f2rank_naive(sub)

        C = FL.colspace(A)
        @test C isa SparseMatrixCSC
    end

    @testset "F2 rank_restricted dense" begin
        Aint = [
            1 0 1 1 0;
            0 1 1 0 1;
            1 1 0 1 1;
            0 0 1 1 0
        ]
        A = f2mat(Aint)
        rows = [1, 3, 4]
        cols = [2, 3, 5]
        sub = Matrix{Int}(Aint[rows, cols])
        r = FL.rank(A[rows, cols])
        @test r == f2rank_naive(sub)
    end

    @testset "F2 rref sparse pivot consistency" begin
        Aint = [
            1 0 1 0 1;
            0 1 1 1 0;
            1 1 0 1 1;
            0 0 1 1 0
        ]
        A = sparse(f2mat(Aint))
        R, pivs = FL.rref(A; pivots=true)
        @test length(pivs) == FL.rank(A)
        @test all(p -> 1 <= p <= size(A, 2), pivs)
        @test R == FL.rref(Matrix(A); pivots=false)
    end

    @testset "F2 solve_fullcolumn RHS check" begin
        B = f2mat([1 0 0;
                   0 1 0;
                   1 1 0;
                   0 0 1])
        y_bad = f2mat([1, 0, 0, 0])
        @test_throws ErrorException FL.solve_fullcolumn(B, y_bad; check_rhs=true)
        x = FL.solve_fullcolumn(B, y_bad; check_rhs=false)
        @test B * x != y_bad
    end

    @testset "F2 solve_fullcolumn cache parity" begin
        B = vcat(f2mat(Matrix{Int}(I, 3, 3)), f2mat([1 1 0; 0 1 1]))
        X = f2mat([1 0; 0 1; 1 1])
        Y = B * X

        FL._clear_f2_fullcolumn_cache!()
        x1 = FL.solve_fullcolumn(B, Y; cache=true)
        @test x1 == X
        @test haskey(FL._F2_FULLCOLUMN_FACTOR_CACHE, B)

        x2 = FL.solve_fullcolumn(B, Y; cache=true)
        @test x2 == X

        # Factor reuse via explicit factor argument
        fact = FL._F2_FULLCOLUMN_FACTOR_CACHE[B]
        x3 = FL.solve_fullcolumn(B, Y; cache=false, factor=fact)
        @test x3 == X
    end

    @testset "F2 edge cases" begin
        A0 = f2mat(zeros(Int, 0, 5))
        @test FL.rank(A0) == 0
        N0 = FL.nullspace(A0)
        @test size(N0) == (5, 5)

        A1 = f2mat(zeros(Int, 4, 0))
        @test FL.rank(A1) == 0
        N1 = FL.nullspace(A1)
        @test size(N1) == (0, 0)

        Z = f2mat(zeros(Int, 3, 4))
        N = FL.nullspace(Z)
        @test size(N) == (4, 4)
        @test Z * N == f2mat(zeros(Int, 3, 4))
    end

    @testset "F2 randomized properties" begin
        rng = MersenneTwister(20240202)

        for _ in 1:20
            m = rand(rng, 2:8)
            n = rand(rng, 2:8)
            A = f2mat(rand(rng, 0:1, m, n))

            r = FL.rank(A)
            N = FL.nullspace(A)
            @test size(N, 1) == n
            @test size(N, 2) == n - r
            @test A * N == f2mat(zeros(Int, m, size(N, 2)))

            C = FL.colspace(A)
            @test FL.rank(C) == r
        end
    end

    @testset "F2 sparse nullspace agrees with dense" begin
        rng = MersenneTwister(4242)
        for _ in 1:10
            m = rand(rng, 3:8)
            n = rand(rng, 3:8)
            nnz_target = rand(rng, 3:(m * n))
            I = rand(rng, 1:m, nnz_target)
            J = rand(rng, 1:n, nnz_target)
            V = [F2Elem(rand(rng, 0:1)) for _ in 1:nnz_target]
            A = sparse(I, J, V, m, n)
            dropzeros!(A)

            Ns = FL.nullspace(A)
            Nd = FL.nullspace(Matrix(A))

            @test size(Ns, 1) == n
            @test size(Ns, 2) == size(Nd, 2)
            @test A * Ns == f2mat(zeros(Int, m, size(Ns, 2)))
            @test FL.rank(Ns) == size(Ns, 2)
        end
    end

    @testset "FpElem scalar/coercion properties" begin
        @testset "F2 arithmetic" begin
            K2 = CM.FpElem{2}
            a = K2(1)
            b = K2(1)
            @test a + b == K2(0)
            @test a * b == K2(1)
            @test a / b == K2(1)
        end

        @testset "F3 arithmetic + inverses" begin
            K3 = CM.FpElem{3}
            a = K3(2)
            @test a + K3(2) == K3(1)
            @test a * K3(2) == K3(1)
            @test a / K3(2) == K3(1)
            @test inv(a) * a == K3(1)
        end

        @testset "Fp(5) coercion + inverses" begin
            F5 = CM.Fp(5)
            K5 = CM.FpElem{5}
            @test CM.coerce(F5, 7) == K5(2)
            @test CM.coerce(F5, -1) == K5(4)
            @test inv(K5(2)) * K5(2) == K5(1)
        end
    end

    @testset "A05 prime-field constructors and BigInt arithmetic oracles" begin
        # These include Carmichael numbers and strong pseudoprimes: checking a
        # few trial divisors or one Miller-Rabin base is not a field contract.
        composites = Sys.WORD_SIZE == 64 ?
            (4, 9, 25, 341, 561, 1105, 1729, 3215031751,
             341550071728321, 3825123056546413051, typemax(Int)) :
            (4, 9, 25, 341, 561, 1105, 1729, 1373653, 25326001)
        for p in (-7, 0, 1, composites...)
            @test_throws ArgumentError CM.Fp(p)
            @test_throws ArgumentError CM.PrimeField(p)
            @test_throws ArgumentError CM.FpElem{p}(1)
        end
        for p in (big(typemax(Int)) + 1, typemax(UInt), typemax(UInt128))
            @test_throws ArgumentError CM.Fp(p)
            @test_throws ArgumentError CM.PrimeField(p)
        end
        for p in (UInt(3), Int128(3), 3.0)
            @test_throws ArgumentError CM.FpElem{p}(1)
            @test_throws ArgumentError CM.field_from_eltype(CM.FpElem{p})
        end
        for p in (UInt(5), Int128(5), big(5))
            @test CM.Fp(p) == CM.Fp(5)
            @test CM.coeff_type(CM.Fp(p)) === CM.FpElem{5}
        end

        rng = MersenneTwister(20260920)
        primes = Sys.WORD_SIZE == 64 ?
            (2, 3, 5, 2147483647, 4294967311, 9223372036854775783) :
            (2, 3, 5, 32749, 2147483647)
        for p in primes
            @testset "characteristic $p" begin
                field = CM.Fp(p)
                K = CM.coeff_type(field)
                bp = big(p)
                @test CM.field_from_eltype(K) == field
                @test zero(field) === K(0)
                @test one(field) === K(1)
                @test (K(p - 1) * K(p - 1)).val == 1
                @test (K(p - 1) + K(p - 1)).val == p - 2
                @test_throws DomainError inv(K(0))
                @test_throws DomainError K(1) / K(0)
                @test_throws DomainError K(0)^(-1)
                @test K(0)^0 == K(1)
                @test K(0)^big(17) == K(0)
                @test K(p - 1)^true == K(p - 1)
                @test K(p - 1)^false == K(1)
                @test_throws ArgumentError K(1)^K(1)
                @test_throws ArgumentError CM.Fp(K(1))

                # Reduction must occur before conversion to the Int storage.
                inputs = (typemin(Int), typemax(Int), typemax(UInt),
                          typemin(Int128), typemax(UInt128),
                          bp^4 + 37, -(bp^4 + 37))
                for x in inputs
                    expected = Int(mod(big(x), bp))
                    @test K(x).val == expected
                    @test convert(K, x).val == expected
                    @test CM.coerce(field, x).val == expected
                    @test (K(p - 1) + big(x)).val == Int(mod(bp - 1 + big(x), bp))
                    @test (big(x) * K(p - 1)).val == Int(mod(big(x) * (bp - 1), bp))
                end
                den = p == 3 ? big(2) : big(3)
                for q in ((bp - 1) // den, (bp^3 + bp - 1) // (bp^2 + den))
                    expected = Int(mod(numerator(q) * invmod(denominator(q), bp), bp))
                    @test CM.coerce(field, q).val == expected
                end
                @test_throws ArgumentError CM.coerce(field, big(1) // bp)
                @test_throws ArgumentError CM.coerce(field, 1.5)
                other = CM.Fp(p == 2 ? 3 : 2)
                otherone = one(other)
                @test_throws ArgumentError CM.coerce(field, otherone)
                @test_throws ArgumentError K(otherone)
                @test_throws ArgumentError convert(K, otherone)
                @test_throws ArgumentError one(K) + otherone
                @test_throws ArgumentError one(K) * otherone

                residues = unique(vcat([0, 1, p - 1, p - 2, fld(p, 2)],
                                       rand(rng, 0:(p - 1), 12)))
                for x in residues, y in residues
                    a, b = K(x), K(y)
                    @test (a + b).val == Int(mod(big(x) + y, bp))
                    @test (a - b).val == Int(mod(big(x) - y, bp))
                    @test (a * b).val == Int(mod(big(x) * y, bp))
                    @test (-a).val == Int(mod(-big(x), bp))
                    if y != 0
                        @test inv(b).val == Int(invmod(big(y), bp))
                        @test (a / b).val == Int(mod(big(x) * invmod(big(y), bp), bp))
                    end
                end
                for x in residues
                    a = K(x)
                    @test a + zero(K) == a
                    @test a * one(K) == a
                    @test a + (-a) == zero(K)
                    x == 0 && continue
                    @test a * inv(a) == one(K)
                    literal_expected = Int(powermod(big(x), mod(big(typemin(Int)), bp - 1), bp))
                    @test Base.literal_pow(^, a, Val(typemin(Int))).val == literal_expected
                    for exponent in (0, 1, 2, p - 1, -1, -2, typemin(Int),
                                     big(typemin(Int)) - 1, big(p)^2 + 3)
                        # Fermat's theorem provides an independent nonnegative
                        # exponent for the arbitrary-precision reference.
                        expected = Int(powermod(big(x), mod(big(exponent), bp - 1), bp))
                        @test (a^exponent).val == expected
                    end
                end
                for _ in 1:48
                    a, b, c = K.(rand(rng, 0:(p - 1), 3))
                    @test (a + b) + c == a + (b + c)
                    @test (a * b) * c == a * (b * c)
                    @test a * (b + c) == a * b + a * c
                end
            end
        end
    end

    @testset "A05 exact prime-field linear algebra oracles" begin
        large_primes = Sys.WORD_SIZE == 64 ?
            (4294967311, 9223372036854775783) : (2147483647,)
        for p in (2, 3, 5, large_primes...)
            @testset "characteristic $p" begin
                field = CM.Fp(p)
                K = CM.coeff_type(field)
                # Third row = first + second. The first two columns form an
                # invertible minor over every field; column three is their sum.
                A = K.([-1 -1 -2; -1 0 -1; -2 -1 -3])
                expected_rref = K.([1 0 1; 0 1 1; 0 0 0])
                expected_kernel = reshape(K.([-1, -1, 1]), 3, 1)
                B = A[:, 1:2]
                X = K.([-1 2; -2 -1])
                # Build the RHS independently, not with the field operations
                # being tested. All reduction here is arbitrary precision.
                Y = K.(mod.(BigInt[-1 -1; -1 0; -2 -1] * BigInt[-1 2; -2 -1], big(p)))
                badY = copy(Y)
                badY[3, 1] += one(K)
                backends = FL._have_nemo() && p > 3 ? (:auto, :julia_exact, :nemo) : (:auto, :julia_exact)
                for storage in (identity, sparse), backend in backends
                    input = storage(A)
                    @test FL.rank(input; backend=backend) == 2
                    R, pivots = FL.rref(input; pivots=true, backend=backend)
                    @test Tuple(pivots) == (1, 2)
                    @test Matrix(R) == expected_rref
                    N = Matrix(FL.nullspace(input; backend=backend))
                    @test size(N) == (3, 1)
                    @test N[3, 1] != zero(K)
                    @test N / N[3, 1] == expected_kernel
                    @test input * N == zeros(K, 3, 1)
                    @test Matrix(FL.colspace(input; backend=backend)) == B
                    solve_input = storage(B)
                    for cached in (false, true)
                        @test FL.solve_fullcolumn(solve_input, Y; backend=backend, cache=cached) == X
                        @test vec(FL.solve_fullcolumn(solve_input, Y[:, 1]; backend=backend, cache=cached)) == X[:, 1]
                    end
                    @test FL.solve_fullcolumn(solve_input, Y; backend=backend, cache=true) == X
                    @test_throws ErrorException FL.solve_fullcolumn(solve_input, badY; backend=backend)
                end
                @test FL.rank_restricted(sparse(A), [1, 2], [1, 2]) == 2
                @test FL.rank_restricted(sparse(A), [1, 2, 3], [3]) == 1
                if p > 3 && FL._have_nemo()
                    wrapped = CM.BackendMatrix(A; backend=:nemo)
                    @test FL.rank(wrapped; backend=:nemo) == 2
                    @test FL.rref(wrapped; pivots=false, backend=:nemo) == expected_rref
                    wrappedB = CM.BackendMatrix(B; backend=:nemo)
                    @test FL.solve_fullcolumn(wrappedB, Y; backend=:nemo, cache=true) == X
                    @test FL.solve_fullcolumn(wrappedB, Y; backend=:nemo, cache=true) == X
                end
            end
        end

        # A moderate rectangular fixture has a known RREF and nullity. Its
        # entries fill the whole residue range, rather than only using 0 and 1.
        rng = MersenneTwister(20260921)
        for p in (5, large_primes...)
            field = CM.Fp(p)
            K = CM.coeff_type(field)
            bp = big(p)
            r, m, n = 5, 12, 17
            right = BigInt.(rand(rng, 0:(p - 1), r, n - r))
            lower = BigInt.(rand(rng, 0:(p - 1), m - r, r))
            factor = vcat(-Matrix{BigInt}(I, r, r), lower)
            coordinates = hcat(Matrix{BigInt}(I, r, r), right)
            A = K.(mod.(factor * coordinates, bp))
            expected_rref = K.(vcat(coordinates, zeros(BigInt, m - r, n)))
            expected_kernel = K.(vcat(-right, Matrix{BigInt}(I, n - r, n - r)))
            for input in (A, sparse(A))
                @test FL.rank(input; backend=:julia_exact) == r
                @test FL.rref(input; pivots=false, backend=:julia_exact) == expected_rref
                @test Matrix(FL.nullspace(input; backend=:julia_exact)) == expected_kernel
                @test input * expected_kernel == zeros(K, m, n - r)
                @test FL.solve_fullcolumn(input[:, 1:r], input; backend=:julia_exact) == K.(coordinates)
                if FL._have_nemo()
                    @test FL.rank(input; backend=:nemo) == r
                    N = Matrix(FL.nullspace(input; backend=:nemo))
                    @test size(N) == (n, n - r)
                    @test input * N == zeros(K, m, n - r)
                    @test FL.rank(N; backend=:julia_exact) == n - r
                    @test FL.solve_fullcolumn(input[:, 1:r], input; backend=:nemo) == K.(coordinates)
                end
            end
        end
    end

    @testset "A05 rational modular probes validate their safe prime range" begin
        field = CM.QQField()
        A = QQ[-1 -1 -2; -1 0 -1; -2 -1 -3]
        B = A[:, 1:2]
        x = QQ[-1, 2]
        y = B * x
        for p in (0, 1, 4, 9, 561)
            @test_throws ArgumentError FL._rref_modp_dense(A, p)
            @test_throws ArgumentError FL._rank_modp_dense(A, p)
            @test_throws ArgumentError FL._rank_modp_sparse(sparse(A), p)
            @test_throws ArgumentError FL.rank(A; backend=:modular, primes=[p])
            @test_throws ArgumentError FL._nullspace_modularQQ(A; primes=[p])
            @test_throws ArgumentError FL._solve_fullcolumn_modularQQ(B, y; primes=[p])
        end
        large_primes = Sys.WORD_SIZE == 64 ?
            (4294967311, 9223372036854775783) : (2147483647,)
        for p in large_primes
            @test_throws ArgumentError FL._rref_modp_dense(A, p)
            @test_throws ArgumentError FL._rank_modp_dense(A, p)
            @test_throws ArgumentError FL._rank_modp_sparse(sparse(A), p)
            # QQ probing may skip a valid large prime and use exact fallback;
            # this is independent of the full-size Fp coefficient support.
            @test FL.rank(A; backend=:modular, primes=[p]) == 2
            @test FL.rank(sparse(A); backend=:modular, primes=[p]) == 2
            @test FL._nullspace_modularQQ(A; primes=[p]) === nothing
            @test FL._solve_fullcolumn_modularQQ(B, y; primes=[p]) === nothing
        end
        safe_prime = Sys.WORD_SIZE == 64 ? 2147483647 : 32749
        for p in (5, 101, safe_prime)
            R, pivots = FL._rref_modp_dense(A, p)
            @test pivots == [1, 2]
            @test R == [1 0 1; 0 1 1; 0 0 0]
            @test FL._rank_modp_dense(A, p) == 2
            @test FL._rank_modp_sparse(sparse(A), p) == 2
            @test FL.rank(A; backend=:modular, primes=[p]) == 2
        end
        @test FL._nullspace_modularQQ(A; primes=[101], min_primes=1) == reshape(QQ[-1, -1, 1], 3, 1)
        @test FL._solve_fullcolumn_modularQQ(B, y; primes=[101], min_primes=1) == x
        @test FL._nullspace_modularQQ(A; primes=[first(large_primes), 101], min_primes=1) == reshape(QQ[-1, -1, 1], 3, 1)
        @test FL._solve_fullcolumn_modularQQ(B, y; primes=[first(large_primes), 101], min_primes=1) == x
    end

    @testset "change_field helpers" begin
        FQ = CM.QQField()
        F2 = CM.F2()
        K = CM.coeff_type(FQ)
        @inline c(x) = CM.coerce(FQ, x)

        # --- Flange ---
        flats = [FZ.IndFlat(FZ.face(1, [1]), [0])]
        inj = [FZ.IndInj(FZ.face(1, [1]), [0])]
        phi = reshape(K[c(2)], 1, 1)
        FG = FZ.Flange(1, flats, inj, phi)
        FG2 = CM.change_field(FG, F2)
        @test FG2.field == F2
        @test eltype(FG2.phi) == CM.FpElem{2}
        @test FG2.phi[1, 1] == CM.FpElem{2}(0)

        # --- FringeModule ---
        P = chain_poset(2)
        U = FF.principal_upset(P, 1)
        D = FF.principal_downset(P, 1)
        phiH = spzeros(K, 1, 1)
        phiH[1, 1] = c(1)
        H = FF.FringeModule{K}(P, [U], [D], phiH)
        H2 = CM.change_field(H, F2)
        @test H2.field == F2
        @test eltype(H2.phi) == CM.FpElem{2}
        @test H2.phi[1, 1] == CM.FpElem{2}(1)

        # --- PModule + PMorphism ---
        edge = Dict{Tuple{Int,Int}, Matrix{K}}()
        edge[(1, 2)] = reshape(K[c(2)], 1, 1)
        M = MD.PModule{K}(P, [1, 1], edge)
        M2 = CM.change_field(M, F2)
        @test M2.field == F2
        @test eltype(M2.edge_maps.maps_to_succ[1][1]) == CM.FpElem{2}
        @test M2.edge_maps.maps_to_succ[1][1][1, 1] == CM.FpElem{2}(0)

        comps = [reshape(K[c(1)], 1, 1), reshape(K[c(2)], 1, 1)]
        f = MD.PMorphism(M, M, comps)
        f2 = CM.change_field(f, F2)
        @test f2.dom.field == F2
        @test f2.cod.field == F2
        @test f2.comps[1][1, 1] == CM.FpElem{2}(1)
        @test f2.comps[2][1, 1] == CM.FpElem{2}(0)

        # --- EncodingResult ---
        enc = RES.EncodingResult(P, M, nothing; H=H, presentation=FG)
        enc2 = CM.change_field(enc, F2)
        @test enc2.M.field == F2
        @test enc2.H === nothing
        @test enc2.presentation === nothing
        @test RES.result_summary(enc2).field == RES.encoding_module(enc2).field

        # --- ResolutionResult ---
        res = RES.ResolutionResult(M; enc=enc)
        @test_throws ArgumentError CM.change_field(res, F2)

        # --- InvariantResult ---
        inv = RES.InvariantResult(enc, :dummy, 7)
        @test_throws ArgumentError CM.change_field(inv, F2)
    end

    @testset "_SparseRowAccumulator correctness" begin
        K = QQ
        acc = FL._SparseRowAccumulator{K}(12)
        row = FL.SparseRow{K}()

        FL._reset_sparse_row_accumulator!(acc)
        FL._push_sparse_row_entry!(acc, 4, QQ(2))
        FL._push_sparse_row_entry!(acc, 2, QQ(3))
        FL._push_sparse_row_entry!(acc, 4, QQ(-2)) # cancellation
        FL._push_sparse_row_entry!(acc, 7, QQ(5))
        FL._push_sparse_row_entry!(acc, 2, QQ(1))
        FL._materialize_sparse_row!(row, acc)
        @test row.idx == [2, 7]
        @test row.val == QQ[4, 5]

        FL._reset_sparse_row_accumulator!(acc)
        FL._push_sparse_row_entry!(acc, 1, QQ(1))
        FL._materialize_sparse_row!(row, acc)
        @test row.idx == [1]
        @test row.val == QQ[1]
    end

    @testset "_row_axpy! merge correctness" begin
        row = FL.SparseRow{QQ}(Int[1, 3, 6], QQ[2, 5, -1])
        other = FL.SparseRow{QQ}(Int[2, 3, 5], QQ[4, -5, 7])
        tmp_idx = Int[]
        tmp_val = QQ[]

        tmp_idx, tmp_val = FL._row_axpy!(row, QQ(2), other, tmp_idx, tmp_val)
        @test row.idx == [1, 2, 3, 5, 6]
        @test row.val == QQ[2, 8, -5, 14, -1]
        @test isempty(tmp_idx)
        @test isempty(tmp_val)

        tmp_idx, tmp_val = FL._row_axpy!(row, QQ(-1), FL.SparseRow{QQ}(Int[1, 5], QQ[2, 9]), tmp_idx, tmp_val)
        @test row.idx == [2, 3, 5, 6]
        @test row.val == QQ[8, -5, 5, -1]
        @test isempty(tmp_idx)
        @test isempty(tmp_val)

        row_one = FL.SparseRow{QQ}(Int[2, 4], QQ[3, -2])
        tmp_idx, tmp_val = FL._row_axpy!(row_one, one(QQ), FL.SparseRow{QQ}(Int[1, 4], QQ[5, 2]), tmp_idx, tmp_val)
        @test row_one.idx == [1, 2]
        @test row_one.val == QQ[5, 3]
        @test isempty(tmp_idx)
        @test isempty(tmp_val)

        row_empty = FL.SparseRow{QQ}()
        tmp_idx, tmp_val = FL._row_axpy!(row_empty, -one(QQ), FL.SparseRow{QQ}(Int[2, 5], QQ[4, -7]), tmp_idx, tmp_val)
        @test row_empty.idx == [2, 5]
        @test row_empty.val == QQ[-4, 7]
        @test isempty(tmp_idx)
        @test isempty(tmp_val)
    end

    @testset "_SparseRREF pivot incidence correctness" begin
        R = FL._SparseRREF{QQ}(6)

        @test FL._sparse_rref_push_homogeneous!(R, FL.SparseRow{QQ}(Int[1, 2], QQ[1, 1]))
        @test FL._sparse_rref_push_homogeneous!(R, FL.SparseRow{QQ}(Int[2, 5], QQ[1, 1]))
        @test FL._sparse_rref_push_homogeneous!(R, FL.SparseRow{QQ}(Int[5], QQ[1]))

        @test R.pivot_cols == [1, 2, 5]
        @test FL._row_coeff(R.pivot_rows[1], 5) == QQ(0)
        @test FL._row_coeff(R.pivot_rows[2], 5) == QQ(0)
    end

    @testset "_SparseRREF exact incidence" begin
        function exact_incidence_ok(R)
            for j in 1:R.nvars
                expected = Int[]
                for (pos, row) in pairs(R.pivot_rows)
                    if j in row.idx[2:end]
                        push!(expected, pos)
                    end
                end
                sort!(expected)
                actual = sort!(collect(R.col_rows[j]))
                actual == expected || return false
            end
            return true
        end

        rows = [
            FL.SparseRow{QQ}(Int[1, 2, 4], QQ[1, 1, 1]),
            FL.SparseRow{QQ}(Int[2, 4, 5], QQ[1, -1, 1]),
            FL.SparseRow{QQ}(Int[3, 4, 6], QQ[1, 1, 1]),
            FL.SparseRow{QQ}(Int[1, 3, 5], QQ[1, -1, 1]),
        ]

        R = FL._SparseRREF{QQ}(6)
        for row in rows
            FL._sparse_rref_push_homogeneous!(R, copy(row))
        end

        # The leading 4-by-4 minor has determinant -1, so all four rows
        # are independent (including after the recursive elimination repair).
        @test R.pivot_cols == [1, 2, 3, 4]
        @test exact_incidence_ok(R)
    end

    @testset "_SparseRREF recursive pivot elimination" begin
        R = FL._SparseRREF{QQ}(3)
        @test FL._sparse_rref_push_homogeneous!(R, FL.SparseRow{QQ}(Int[1, 2], QQ[1, 1]))
        @test FL._sparse_rref_push_homogeneous!(R, FL.SparseRow{QQ}(Int[2], QQ[1]))
        @test !FL._sparse_rref_push_homogeneous!(R, FL.SparseRow{QQ}(Int[1], QQ[1]))
        @test R.pivot_cols == [1, 2]
    end

    @testset "_SparseREF rank parity" begin
        rows = [
            FL.SparseRow{QQ}(Int[1, 3, 6], QQ[2, 1, -1]),
            FL.SparseRow{QQ}(Int[2, 4], QQ[3, 1]),
            FL.SparseRow{QQ}(Int[1, 2, 5], QQ[1, -2, 4]),
            FL.SparseRow{QQ}(Int[3, 5, 6], QQ[5, 2, 1]),
            FL.SparseRow{QQ}(Int[4, 6], QQ[1, -3]),
        ]
        RR = FL._SparseRREF{QQ}(6)
        RE = FL._SparseREF{QQ}(6)
        rank_rref = 0
        rank_ref = 0
        for row in rows
            rank_rref += FL._sparse_rref_push_homogeneous!(RR, copy(row)) ? 1 : 0
            rank_ref += FL._sparse_ref_push_homogeneous!(RE, copy(row)) ? 1 : 0
        end
        @test rank_ref == rank_rref == 5
        @test RE.pivot_cols == RR.pivot_cols
        @test length(RE.pivot_inv) == length(RE.pivot_cols)
    end

    @testset "backend matrix storage hooks" begin
        FQ = CM.QQField()
        K = CM.coeff_type(FQ)
        P = chain_poset(2)
        old_nemo = FL._NEMO_ENABLED[]
        try
            FL._NEMO_ENABLED[] = true
            A = Matrix{K}(I, 256, 256) # above default Nemo threshold (50_000 entries)
            edge = Dict{Tuple{Int,Int}, Matrix{K}}((1, 2) => A)
            M = MD.PModule{K}(P, [256, 256], edge)
            @test M.edge_maps[1, 2] isa CM.BackendMatrix{K}
            @test Matrix(M.edge_maps[1, 2]) == A

            comps = [Matrix{K}(I, 256, 256), Matrix{K}(I, 256, 256)]
            f = MD.PMorphism(M, M, comps)
            @test f.comps[1] isa CM.BackendMatrix{K}
            @test f.comps[2] isa CM.BackendMatrix{K}
            @test Matrix(f.comps[1]) == comps[1]
        finally
            FL._NEMO_ENABLED[] = old_nemo
        end
    end

    @testset "F3 rank (dense)" begin
        F3 = CM.F3()
        F3Elem = CM.FpElem{3}
        Aint = [
            1 2 0 1;
            2 1 1 0;
            1 1 2 2;
            0 2 1 1
        ]
        A = F3Elem.(Aint .% 3)
        r1 = FL.rank(A)
        r2 = length(FL.pivot_columns(A))
        @test r1 == r2
        @test 0 <= r1 <= min(size(A)...)
    end

    @testset "F3 nullspace + rref" begin
        F3 = CM.F3()
        F3Elem = CM.FpElem{3}
        Aint = [
            1 2 0 1;
            0 1 1 2;
            2 1 1 0
        ]
        A = F3Elem.(Aint .% 3)
        N = FL.nullspace(A)
        @test A * N == zeros(F3Elem, size(A, 1), size(N, 2))

        R, pivs = FL.rref(A; pivots=true)
        @test length(pivs) == FL.rank(A)
        @test all(p -> 1 <= p <= size(A, 2), pivs)
        @test size(R) == size(A)
    end

    @testset "F3 solve_fullcolumn (dense + sparse)" begin
        F3 = CM.F3()
        F3Elem = CM.FpElem{3}
        n = 4
        m = 7
        B = vcat(F3Elem.(Matrix{Int}(I, n, n)), F3Elem.(rand(0:2, m - n, n)))
        X = F3Elem.(rand(0:2, n, 2))
        Y = B * X
        Xhat = FL.solve_fullcolumn(B, Y)
        @test Xhat == X

        Bs = sparse(B)
        Y2 = Bs * X
        Xhat2 = FL.solve_fullcolumn(Bs, Y2)
        @test Xhat2 == X
    end

    @testset "F3 rank_restricted + colspace sparse" begin
        F3 = CM.F3()
        F3Elem = CM.FpElem{3}
        Aint = [
            1 2 0 1 2;
            2 1 1 0 1;
            1 1 2 2 0;
            0 2 1 1 2
        ]
        A = sparse(F3Elem.(Aint .% 3))
        rows = [1, 3, 4]
        cols = [2, 3, 5]
        r1 = FL.rank_restricted(A, rows, cols)
        r2 = FL.rank(Matrix(A)[rows, cols])
        @test r1 == r2

        C = FL.colspace(A)
        @test size(C, 1) == size(A, 1)
        @test FL.rank(C) == FL.rank(A)
    end

    @testset "F3 edge cases" begin
        F3 = CM.F3()
        F3Elem = CM.FpElem{3}
        A0 = F3Elem.(zeros(Int, 0, 5))
        @test FL.rank(A0) == 0
        N0 = FL.nullspace(A0)
        @test size(N0) == (5, 5)

        A1 = F3Elem.(zeros(Int, 4, 0))
        @test FL.rank(A1) == 0
        N1 = FL.nullspace(A1)
        @test size(N1) == (0, 0)
    end

    @testset "F3 solve_fullcolumn cache parity" begin
        F3 = CM.F3()
        F3Elem = CM.FpElem{3}
        B = vcat(F3Elem.(Matrix{Int}(I, 3, 3)), F3Elem.([1 2 0; 2 1 1]))
        X = F3Elem.([1 0; 2 1; 1 2])
        Y = B * X

        FL._clear_f3_fullcolumn_cache!()
        x1 = FL.solve_fullcolumn(B, Y; cache=true)
        @test x1 == X
        @test haskey(FL._F3_FULLCOLUMN_FACTOR_CACHE, B)

        x2 = FL.solve_fullcolumn(B, Y; cache=true)
        @test x2 == X

        fact = FL._F3_FULLCOLUMN_FACTOR_CACHE[B]
        x3 = FL.solve_fullcolumn(B, Y; cache=false, factor=fact)
        @test x3 == X
    end

    @testset "QQ vs F2 vs F3 cache parity (basic behavior)" begin
        FL._clear_fullcolumn_cache!()
        FL._clear_f2_fullcolumn_cache!()
        FL._clear_f3_fullcolumn_cache!()
        @test isempty(FL._FULLCOLUMN_FACTOR_CACHE)
        @test isempty(FL._F2_FULLCOLUMN_FACTOR_CACHE)
        @test isempty(FL._F3_FULLCOLUMN_FACTOR_CACHE)
    end

    @testset "F3 randomized properties" begin
        F3 = CM.F3()
        F3Elem = CM.FpElem{3}
        rng = MersenneTwister(20240203)

        for _ in 1:20
            m = rand(rng, 2:8)
            n = rand(rng, 2:8)
            A = F3Elem.(rand(rng, 0:2, m, n))

            r = FL.rank(A)
            N = FL.nullspace(A)
            @test size(N, 1) == n
            @test size(N, 2) == n - r
            @test A * N == zeros(F3Elem, m, size(N, 2))

            C = FL.colspace(A)
            @test FL.rank(C) == r
        end
    end

    @testset "F3 sparse nullspace agrees with dense" begin
        F3 = CM.F3()
        F3Elem = CM.FpElem{3}
        rng = MersenneTwister(4243)
        for _ in 1:10
            m = rand(rng, 3:8)
            n = rand(rng, 3:8)
            nnz_target = rand(rng, 3:(m * n))
            I = rand(rng, 1:m, nnz_target)
            J = rand(rng, 1:n, nnz_target)
            V = [F3Elem(rand(rng, 0:2)) for _ in 1:nnz_target]
            A = sparse(I, J, V, m, n)
            dropzeros!(A)

            Ns = FL.nullspace(A)
            Nd = FL.nullspace(Matrix(A))

            @test size(Ns, 1) == n
            @test size(Ns, 2) == size(Nd, 2)
            @test A * Ns == zeros(F3Elem, m, size(Ns, 2))
            @test FL.rank(Ns) == size(Ns, 2)
        end
    end

    @testset "FieldLinAlg contract tests (all fields)" begin
        rng = MersenneTwister(20250202)

        with_fields(FIELDS_FULL) do field
            K = CM.coeff_type(field)
            @testset "contracts over $(field)" begin
                m = rand(rng, 4:9)
                n = rand(rng, 4:9)
                A = CM.rand(field, m, n)

                r = FL.rank(A)
                @test r == length(FL.pivot_columns(A))

                N = FL.nullspace(A)
                @test size(N, 1) == n
                @test size(N, 2) == n - r
                @test A * N == zeros(K, m, size(N, 2))

                C = FL.colspace(A)
                @test FL.rank(C) == r

                # solve_fullcolumn for full column rank
                ncol = rand(rng, 2:5)
                nrow = ncol + rand(rng, 1:5)
                B = vcat(CM.eye(field, ncol), CM.rand(field, nrow - ncol, ncol))
                X = CM.rand(field, ncol, 2)
                Y = B * X
                Xhat = FL.solve_fullcolumn(B, Y)
                @test B * Xhat == Y
            end
        end
    end

    @testset "rank_restricted API parity (dense + sparse)" begin
        with_fields(FIELDS_FULL) do field
            @testset "restricted rank over $(field)" begin
                Aint = [
                    1 0 2 1 0 3 1;
                    0 1 1 0 2 1 0;
                    1 1 0 2 1 0 2;
                    0 0 1 1 1 2 0;
                    2 1 0 1 0 1 1;
                    1 0 1 0 1 0 1
                ]
                A = CM.coerce.(Ref(field), Aint)
                As = sparse(A)
                rows = [1, 3, 4, 6]
                cols = [1, 2, 5, 7]
                row_words = _selection_words(rows, size(A, 1))
                col_words = _selection_words(cols, size(A, 2))

                rd = FL.rank_restricted(A, rows, cols)
                rd_ref = FL.rank(A[rows, cols])
                @test rd == rd_ref

                rd_words = FL.rank_restricted_words(A, row_words, col_words, length(rows), length(cols);
                                                   nrows=size(A, 1), ncols=size(A, 2))
                @test rd_words == rd_ref

                Cd_words, cpiv_words = FL.colspace_restricted_words(A, row_words, col_words,
                                                                    length(rows), length(cols);
                                                                    nrows=size(A, 1), ncols=size(A, 2),
                                                                    pivots=true)
                @test size(Cd_words, 1) == length(rows)
                @test size(Cd_words, 2) == rd_ref
                ref_pivots = cols[collect(last(FL.rref(A[rows, cols]; pivots=true)))]
                @test cpiv_words == ref_pivots

                tiny_rows = [2, 5]
                tiny_cols = [3, 6]
                tiny_row_words = _selection_words(tiny_rows, size(A, 1))
                tiny_col_words = _selection_words(tiny_cols, size(A, 2))
                tiny_ref = FL.rank(A[tiny_rows, tiny_cols])
                @test FL.rank_restricted_words(A, tiny_row_words, tiny_col_words,
                                               length(tiny_rows), length(tiny_cols);
                                               nrows=size(A, 1), ncols=size(A, 2)) == tiny_ref
                if field isa CM.QQField
                    @test FL.rank_restricted_words(A, row_words, col_words, length(rows), length(cols);
                                                   nrows=size(A, 1), ncols=size(A, 2),
                                                   backend=:exact) == rd_ref
                    @test FL.rank_restricted_words(A, row_words, col_words, length(rows), length(cols);
                                                   nrows=size(A, 1), ncols=size(A, 2),
                                                   backend=:modular) == rd_ref
                    @test FL.rank_restricted_words(A, row_words, col_words, length(rows), length(cols);
                                                   nrows=size(A, 1), ncols=size(A, 2),
                                                   backend=:nemo) == rd_ref
                end

                rs = FL.rank_restricted(As, rows, cols)
                rs_ref = FL.rank(Matrix(As)[rows, cols])
                @test rs == rs_ref

                rs_words = FL.rank_restricted_words(As, row_words, col_words, length(rows), length(cols);
                                                   nrows=size(A, 1), ncols=size(A, 2))
                @test rs_words == rs_ref

                Cs_words, cspiv_words = FL.colspace_restricted_words(As, row_words, col_words,
                                                                     length(rows), length(cols);
                                                                     nrows=size(A, 1), ncols=size(A, 2),
                                                                     pivots=true)
                @test size(Cs_words, 1) == length(rows)
                @test size(Cs_words, 2) == rs_ref
                ref_pivots_s = cols[collect(last(FL.rref(A[rows, cols]; pivots=true)))]
                @test cspiv_words == ref_pivots_s

                @test FL.rank_restricted_words(A, row_words, zeros(UInt64, length(col_words)), length(rows), 0;
                                               nrows=size(A, 1), ncols=size(A, 2)) == 0
                @test FL.rank_restricted_words(A, zeros(UInt64, length(row_words)), col_words, 0, length(cols);
                                               nrows=size(A, 1), ncols=size(A, 2)) == 0
                @test FL.rank_restricted(A, Int[], cols) == 0
                @test FL.rank_restricted(A, rows, Int[]) == 0
                @test FL.rank_restricted(As, Int[], cols) == 0
                @test FL.rank_restricted(As, rows, Int[]) == 0
            end
        end
    end

    @testset "Restricted operations share mask coordinates across word boundaries" begin
        rows, cols = [1, 64, 65, 129], [2, 64, 66, 127, 129]
        # The bit for index 130 is padding in both masks.
        rw = _selection_words([rows; 130], 130)
        cw = _selection_words([cols; 130], 130)
        dims = (; nrows=129, ncols=129, check=true)
        for field in FIELDS_FULL
            K = CM.coeff_type(field)
            C = K[1 0; 0 1; 1 1; 0 0]
            X = K[0 1 1 0 1; 0 0 0 1 1]
            A = zeros(K, 130, 130)
            A[rows, cols] = C * X
            A[130, 130] = one(K)
            S = SparseMatrixCSC{K,Int32}(sparse(A))
            for M in (A, S, transpose(sparse(transpose(S))), adjoint(sparse(adjoint(S))))
                @test FL.rank_restricted_words(M, rw, cw, 4, 5; dims...) == 2
                if K === QQ
                    @test FL.rank_restricted_words(M, rw, cw, 4, 5; dims..., backend=:nemo) == 2
                end
                basis, pivots = FL.colspace_restricted_words(M, rw, cw, 4, 5; dims..., pivots=true)
                @test basis == C
                @test pivots == [64, 127]
                @test FL.solve_fullcolumn_restricted_words(C, M, rw, cw, 4, 5; dims...) == X
                empty_cols = zeros(UInt64, 3)
                @test FL.colspace_restricted_words(M, rw, empty_cols, 4, 0; dims..., pivots=true) ==
                      (zeros(K, 4, 0), Int[])
                @test FL.solve_fullcolumn_restricted_words(C, M, rw, empty_cols, 4, 0; dims...) == zeros(K, 2, 0)
                @test_throws ErrorException FL.solve_fullcolumn_restricted_words(zeros(K, 4, 1), M,
                                                                                 rw, empty_cols, 4, 0; dims...)
            end
            @test_throws DimensionMismatch FL.rank_restricted_words(A, rw, cw, 3, 5; nrows=129, ncols=129)
            @test_throws DimensionMismatch FL.colspace_restricted_words(A, rw, cw, 4, 6; dims...)
            @test_throws DimensionMismatch FL.solve_fullcolumn_restricted_words(C, A, rw, cw, 4, 5; nrows=131)
        end
    end

    @testset "restricted nullspace/solve API parity (dense + sparse)" begin
        rng = MersenneTwister(20260206)
        with_fields(FIELDS_FULL) do field
            K = CM.coeff_type(field)

            @testset "restricted nullspace/solve over $(field)" begin
                Aint = [
                    1 0 2 1 0;
                    0 1 1 0 2;
                    1 1 0 2 1;
                    0 0 1 1 1;
                    2 1 0 1 0
                ]
                A = CM.coerce.(Ref(field), Aint)
                As = sparse(A)
                rows = [1, 3, 4]
                cols = [1, 2, 5]

                Nd = FL.nullspace_restricted(A, rows, cols)
                Ns = FL.nullspace_restricted(As, rows, cols)
                Aref = A[rows, cols]
                @test Aref * Nd == zeros(K, length(rows), size(Nd, 2))
                @test Aref * Ns == zeros(K, length(rows), size(Ns, 2))
                @test size(Nd, 1) == length(cols)
                @test size(Ns, 1) == length(cols)

                Bn = 3
                Bm = 6
                Bfull = vcat(CM.eye(field, Bn), CM.rand(field, Bm - Bn, Bn))
                Xtrue = CM.rand(field, Bn, 2)
                Yfull = Bfull * Xtrue
                srows = [1, 2, 3, 5]
                scols = [1, 2, 3]
                ycols = collect(axes(Yfull, 2))
                Xd = FL.solve_fullcolumn_restricted(Bfull, srows, scols, Yfull)
                Xs = FL.solve_fullcolumn_restricted(sparse(Bfull), srows, scols, Yfull)
                row_words = _selection_words(srows, size(Bfull, 1))
                col_words = _selection_words(ycols, size(Yfull, 2))
                Xdw = FL.solve_fullcolumn_restricted_words(Bfull[srows, scols], Yfull,
                                                          row_words, col_words, length(srows), length(ycols);
                                                          nrows=size(Bfull, 1), ncols=size(Yfull, 2))
                Xsw = FL.solve_fullcolumn_restricted_words(sparse(Bfull[srows, scols]), Yfull,
                                                          row_words, col_words, length(srows), length(ycols);
                                                          nrows=size(Bfull, 1), ncols=size(Yfull, 2))
                @test Bfull[srows, scols] * Xd == Yfull[srows, :]
                @test Bfull[srows, scols] * Xs == Yfull[srows, :]
                @test Bfull[srows, scols] * Xdw == Yfull[srows, :]
                @test Bfull[srows, scols] * Xsw == Yfull[srows, :]

                @test size(FL.nullspace_restricted(A, Int[], cols), 2) == length(cols)
                @test size(FL.nullspace_restricted(As, rows, Int[])) == (0, 0)
            end
        end
    end

    @testset "restricted sparse exact-oracle fixtures (adversarial patterns)" begin
        exact_fields = (CM.QQField(), CM.F2(), CM.F3(), CM.Fp(5))

        function _coerce_int_mat(field, Aint::AbstractMatrix{<:Integer})
            K = CM.coeff_type(field)
            m, n = size(Aint)
            A = Matrix{K}(undef, m, n)
            @inbounds for i in 1:m, j in 1:n
                A[i, j] = CM.coerce(field, Aint[i, j])
            end
            return A
        end

        # Rows are crafted as linear combinations with disjoint supports so rank/nullity
        # are known a priori over every exact field.
        Aint = [
            1 0 0 0 1 0 0 0 0 0 0;
            0 1 0 0 0 1 0 0 0 0 0;
            0 0 1 0 0 0 1 0 0 0 0;
            0 0 0 1 0 0 0 1 0 0 0;
            1 1 0 0 1 1 0 0 0 0 0;
            0 0 1 1 0 0 1 1 0 0 0;
            1 0 1 0 1 0 1 0 0 0 0;
            0 1 0 1 0 1 0 1 0 0 0;
            0 0 0 0 0 0 0 0 0 0 0
        ]
        rows = [8, 5, 2, 7, 1, 6]
        cols = [8, 6, 4, 2, 7, 5, 3, 1]
        expected_rank = 4
        expected_nullity = length(cols) - expected_rank

        for field in exact_fields
            K = CM.coeff_type(field)
            A = _coerce_int_mat(field, Aint)
            As = sparse(A)

            rr = FL.rank_restricted(As, rows, cols)
            @test rr == expected_rank

            N = FL.nullspace_restricted(As, rows, cols)
            @test size(N) == (length(cols), expected_nullity)
            @test As[rows, cols] * N == zeros(K, length(rows), expected_nullity)
        end

        Bint = [
            0 0 0 0 0 0;
            1 0 0 0 0 0;
            0 0 0 1 0 0;
            0 0 1 0 0 0;
            1 0 1 0 0 0;
            0 1 0 1 0 0;
            0 0 0 1 0 0;
            1 0 0 1 0 0
        ]
        srows = [2, 4, 5, 7, 8]
        scols = [1, 3, 4] # restricted block has known full column rank 3
        Xint = [
            1 0 1;
            0 1 1;
            1 1 0
        ]

        for field in exact_fields
            B = _coerce_int_mat(field, Bint)
            Bs = sparse(B)
            Xtrue = _coerce_int_mat(field, Xint)
            Y = B[:, scols] * Xtrue

            Xs = FL.solve_fullcolumn_restricted(Bs, srows, scols, Y)
            Xd = FL.solve_fullcolumn_restricted(B, srows, scols, Y)
            @test Xs == Xtrue
            @test Xd == Xtrue
        end
    end

    @testset "Characteristic-sensitive rank (small matrix)" begin
        A = [2 0;
             0 0]

        rqq = FL.rank(QQ.(A))
        rf2 = FL.rank(CM.FpElem{2}.(A))
        rf3 = FL.rank(CM.FpElem{3}.(A))

        @test rqq == 1
        @test rf2 == 0
        @test rf3 == 1
    end

    let field = CM.QQField()
    @testset "QQ linear algebra (FieldLinAlg QQ engine)" begin
        # Rank test
        A = QQ[QQ(1) QQ(2);
               QQ(2) QQ(4)]
        @test FL._native_rank(A) == 1
        @test FL.rank(A) == 1

        # Nullspace test: A * v = 0
        N = FL.nullspace(A; backend=:julia_exact)
        @test size(N, 1) == 2
        @test size(N, 2) == 1
        v = N[:, 1]
        @test A * v == zeros(QQ, 2)

        # Solve full column rank system B*x = y
        B = QQ[QQ(1) QQ(0);
               QQ(0) QQ(1);
               QQ(1) QQ(1)]
        x_true = QQ[QQ(1), QQ(2)]
        y = B * x_true
        x = FL._solve_fullcolumnQQ(B, y)
        @test B * x == y
        @test FL.solve_fullcolumn(B, y) == x

        # Multiple right-hand sides
        Y = hcat(y, QQ(2) .* y)
        X = FL._solve_fullcolumnQQ(B, Y)
        @test B * X == Y

        @testset "_rrefQQ / colspace / _solve_fullcolumnQQ edge cases" begin
            A = QQ[1 2 3;
                   2 4 6;
                   1 1 1]
            R, piv = FL._rrefQQ(A)

            @test piv == (1, 2)
            @test R == QQ[1 0 -1;
                          0 1  2;
                          0 0  0]

            C = FL.colspace(A)
            @test size(C) == (3, 2)
            @test C == A[:, collect(piv)]

            B = QQ[1 2;
                   2 4;
                   3 6]
            b = QQ[1, 2, 3]
            @test_throws ErrorException FL._solve_fullcolumnQQ(B, b)
        end
    end

    @testset "QQ sparse colspace agrees with dense" begin
        A = sparse(QQ[1 0 2;
                      0 1 3;
                      0 0 0])
        Cd = FL.colspace(Matrix{QQ}(A))
        Cs = FL.colspace(A)

        @test FL._native_rank(Cd) == FL._native_rank(Cs)
        @test FL._native_rank(Cs) == FL._native_rank(A)

        B = FL.colspace(A)
        for j in 1:size(Cs,2)
            x = FL._solve_fullcolumnQQ(B, Cs[:,j])
            @test B*x == Cs[:,j]
        end
    end

    @testset "QQ FullColumnFactor + cache correctness" begin
        B = QQ[1 0;
               0 1;
               1 1]
        y = B * QQ[2, 3]

        FL._clear_fullcolumn_cache!()
        x1 = FL._solve_fullcolumnQQ(B, y; cache=true)
        @test B*x1 == y
        @test haskey(FL._FULLCOLUMN_FACTOR_CACHE, B)
        x2 = FL._solve_fullcolumnQQ(B, y; cache=true)
        @test x2 == x1
        bady = QQ[1,0,0]
        @test_throws ErrorException FL._solve_fullcolumnQQ(B, bady; cache=true)

        # Nemo factor/cache path
        FL._clear_fullcolumn_cache!()
        xn = FL.solve_fullcolumn(B, y; backend=:nemo, cache=true)
        @test B * xn == y
        @test haskey(FL._NEMO_FULLCOLUMN_FACTOR_CACHE_QQ, B)
        xn2 = FL.solve_fullcolumn(B, y; backend=:nemo, cache=true)
        @test xn2 == xn
    end

    @testset "QQ factor_fullcolumn public wrapper + multi-RHS parity" begin
        F = CM.QQField()
        B = FL._qq_sparse_fullcolumn_rand(120, 40, 0.08; rng=MersenneTwister(0xA11CE))
        X = reshape(QQ[mod1(2i + 3j, 11) for i in 1:40, j in 1:12], 40, 12)
        Y = B * X

        fac = FL.factor_fullcolumn(B; backend=:auto, cache=false)
        @test fac isa FL.FullColumnSolveFactor
        @test FL.factor_backend(fac) == :julia_sparse
        Xhat = FL.solve_fullcolumn(B, Y; factor=fac, cache=false, check_rhs=true)
        @test Xhat == X

        jfac = FL._factor_fullcolumnQQ(B)
        Xraw = FL.solve_fullcolumn(B, Y; factor=jfac, cache=false, check_rhs=true)
        @test Xraw == Xhat

        @test_throws ErrorException FL.solve_fullcolumn(B, Y; backend=:nemo, factor=fac, cache=false)
    end

    @testset "QQ factors select the same rows for every RHS shape" begin
        B = FL._qq_sparse_fullcolumn_rand(90, 30, 0.09; rng=MersenneTwister(0xBEEF))
        X = QQ[mod1(i + 2j, 7) for i in 1:30, j in 1:32]
        Y = B * X
        for backend in (:julia_exact, :nemo)
            factor = FL.factor_fullcolumn(B; backend, cache=false)
            @test FL.solve_fullcolumn(B, view(Y, :, 2); factor) == X[:, 2]
            for k in (0, 1, 8, 9, 12, 32)
                rhs = view(Y, :, 1:k)
                @test FL.solve_fullcolumn(B, rhs; factor) == X[:, 1:k]
                @test FL.solve_fullcolumn(B, sparse(rhs); factor, check_rhs=false) == X[:, 1:k]
            end
        end
    end

    @testset "QQ elimination_summary parity" begin
        F = CM.QQField()

        Ad = QQ[1 2 0;
                0 1 1;
                1 3 1;
                0 0 0]
        Sd = FL.elimination_summary(Ad; backend=:julia_exact)
        @test FL.rank(Sd) == FL.rank(Ad; backend=:julia_exact)
        @test FL.nullspace(Sd) == FL.nullspace(Ad; backend=:julia_exact)
        @test FL.colspace(Sd) == FL.colspace(Ad; backend=:julia_exact)
        @test FL._kernel_image_summary(Sd) == FL._kernel_image_summary(Ad; backend=:julia_exact)

        As = sparse(Ad)
        Ss = FL.elimination_summary(As)
        @test FL.rank(Ss) == FL.rank(As; backend=:julia_sparse)
        @test FL.nullspace(Ss) == FL.nullspace(As; backend=:julia_sparse)
        @test FL.colspace(Ss) == FL.colspace(As; backend=:julia_sparse)
        @test FL._kernel_image_summary(Ss) == FL._kernel_image_summary(As; backend=:julia_sparse)

        @test !applicable(FL.elimination_summary, CM.F3(), Ad)
    end

    @testset "Nemo conversion counters" begin
        FL._reset_conversion_counters!()
        A = CM.BackendMatrix(QQ[1 2; 3 4]; backend=:nemo)
        r1 = FL.rank(A; backend=:nemo)
        @test r1 == 2
        c1 = FL._conversion_counters()
        @test c1.qq_to_nemo >= 1

        r2 = FL.rank(A; backend=:nemo)
        @test r2 == r1
        c2 = FL._conversion_counters()
        @test c2.qq_to_nemo_cache_hits >= c1.qq_to_nemo_cache_hits
    end

    @testset "QQ vs F2 cache parity (basic behavior)" begin
        @test isdefined(FL, :_clear_f2_fullcolumn_cache!)
        FL._clear_fullcolumn_cache!()
        FL._clear_f2_fullcolumn_cache!()
        @test isempty(FL._FULLCOLUMN_FACTOR_CACHE)
        @test isempty(FL._F2_FULLCOLUMN_FACTOR_CACHE)
    end

    @testset "QQ modular certificates and exact rank fallback" begin
        qf = CM.QQField()
        A = QQ[1 2 3;
               2 4 6;
               1 0 1]
        @test FL._native_rank(A) == 2
        @test FL.rank(A; backend=:exact) == 2
        @test FL.rank(A; backend=:modular) == 2
        @test FL.rank(A; backend=:auto) == 2

        # Every default probe loses the same pivot. Agreement between modular
        # ranks is not an upper bound on the rational rank.
        bad_minor = prod(BigInt.(FL.DEFAULT_MODULAR_PRIMES[1:4]))
        bad_denominator = prod(BigInt.(FL.DEFAULT_MODULAR_PRIMES))
        fixtures = (
            (QQ[bad_minor 0; 0 1], 2),
            (QQ[bad_minor 0 0; 0 1 0; 0 0 0], 2),
            (QQ[1//bad_denominator 0; 0 1], 2),
            (QQ[1//bad_denominator 0 0; 0 1 0; 0 0 0], 2),
            (QQ[1 2 3; 2 4 6], 1),
            (QQ[1 0 2; 0 1 3], 2),
            (zeros(QQ, 3, 4), 0),
            (zeros(QQ, 0, 3), 0),
            (zeros(QQ, 3, 0), 0),
        )
        for (B, expected) in fixtures
            S = sparse(B)
            for storage in (B, S, transpose(S), adjoint(S),
                            CM.BackendMatrix(B; backend=:nemo), view(B, :, :))
                for backend in (:auto, :modular, :exact)
                    @test FL.rank(storage; backend=backend,
                                      small_threshold=0) == expected
                end
                @test FL.rank(storage; backend=:modular,
                                  max_primes=0) == expected
                @test FL.rank(storage; backend=:modular,
                                  primes=Int[]) == expected
            end
        end

        # This reaches the automatic modular route under both the built-in and
        # repository threshold profiles, without forcing a tuning switch.
        wide = zeros(QQ, 1, 20_001)
        wide[1, 1] = bad_minor
        @test FL.rank(wide) == 1
        @test FL.rank(sparse(wide)) == 1

        # Arbitrarily chosen primes can all be bad. A later usable prime can
        # certify full rank, while exhausting the budget must use exact rank.
        for (B, expected) in ((QQ[30 0; 0 1], 2), (QQ[1//30 0; 0 1], 2))
            for budget in (0, 1, 3, 4, 10)
                @test FL.rank(B; backend=:modular,
                                  primes=[2, 3, 5, 7], max_primes=budget) == expected
            end
        end
        @test FL.rank(QQ[1//2 0; 0 0]; backend=:modular,
                          primes=[2, 0], max_primes=1) == 1

        # Large custom primes would overflow Int multiplication in a modular
        # kernel. The outer product has rank one over QQ, regardless of prime.
        if Sys.WORD_SIZE == 64
            large_prime = Int(4_294_967_311)
            a = BigInt(large_prime - 1)
            outer = QQ[1 a; a a*a]
            for storage in (outer, sparse(outer), CM.BackendMatrix(outer))
                @test FL.rank(storage; backend=:modular,
                                  primes=[large_prime]) == 1
            end
        end
        # A05 makes the prime-probe contract strict, independently of whether
        # a particular composite reduction could yield useful information.
        @test_throws ArgumentError FL.rank(QQ[2 0; 0 1]; backend=:modular, primes=[4])

        @test_throws ArgumentError FL.rank(A; backend=:unknown)
        @test_throws ArgumentError FL.rank(A; max_primes=-1)
        @test_throws ArgumentError FL.rank(A; small_threshold=-1)
        @test_throws ArgumentError FL.rank(A; backend=:modular, primes=[1])
        @test_throws ArgumentError FL.rank(zeros(QQ, 0, 0); backend=:unknown)

        # Preserve the fast full-rank certificate, and let exact fallback reuse
        # the normal backend-native payload on repeated deficient queries.
        old_threshold = FL.QQ_NEMO_RANK_THRESHOLD_SQUARE[]
        try
            FL.QQ_NEMO_RANK_THRESHOLD_SQUARE[] = 1
            full = CM.BackendMatrix(Matrix{QQ}(I, 8, 8); backend=:nemo)
            FL._reset_conversion_counters!()
            @test FL.rank(full; backend=:modular) == 8
            @test FL._conversion_counters().qq_to_nemo == 0
            @test CM._backend_payload(full) === nothing
            deficient = copy(full)
            deficient[8, 8] = 0
            @test FL.rank(deficient; backend=:modular) == 7
            @test FL.rank(deficient; backend=:modular) == 7
            counts = FL._conversion_counters()
            @test counts.qq_to_nemo == 1
            @test counts.qq_to_nemo_cache_hits >= 1

            # A sparse deficient matrix should keep the sparse exact route,
            # even while dense rank routing is forced toward Nemo above.
            sparse_deficient = spdiagm(0 => vcat(ones(QQ, 19), QQ[0]))
            dropzeros!(sparse_deficient)
            FL._reset_conversion_counters!()
            for storage in (sparse_deficient, transpose(sparse_deficient), adjoint(sparse_deficient))
                @test FL.rank(storage; backend=:modular) == 19
            end
            @test FL._conversion_counters().qq_to_nemo == 0
        finally
            FL.QQ_NEMO_RANK_THRESHOLD_SQUARE[] = old_threshold
        end

        # Downstream oracle: Q -> Q^2 -> Q with maps (bad_minor,0) and
        # (0,bad_minor) is exact. Undercounted modular ranks invent cohomology.
        C = CC.CochainComplex{QQ}(0, 2, [1, 2, 1],
            [sparse(reshape(QQ[bad_minor, 0], 2, 1)),
             sparse(reshape(QQ[0, bad_minor], 1, 2))])
        @test CC.cohomology_dims(C; backend=:auto, small_threshold=0) == [0, 0, 0]
        @test CC.cohomology_dims(C; backend=:modular) == [0, 0, 0]
        @test CC.cohomology_dims(C; backend=:exact) == [0, 0, 0]
    end

    @testset "QQ modular nullspace + solve" begin
        A = QQ[1 2 3 4;
               2 4 6 8;
               1 0 1 1]
        N = FL.nullspace(A; backend=:modular)
        @test size(N, 1) == size(A, 2)
        @test A * N == zeros(QQ, size(A, 1), size(N, 2))

        B = QQ[1 0;
               0 1;
               1 1;
               2 3]
        Xtrue = QQ[2 1;
                   3 4]
        Y = B * Xtrue
        X = FL.solve_fullcolumn(B, Y; backend=:modular)
        @test B * X == Y
    end

    @testset "QQ sparse nullspace + rank_restricted" begin
        A = sparse([1, 1, 2, 3],
                   [1, 3, 2, 4],
                   QQ[1, 2, -1, 3],
                   3, 4)

        Ns = FL.nullspace(A; backend=:julia_exact)
        Nd = FL.nullspace(Matrix(A); backend=:julia_exact)
        @test size(Ns, 1) == 4
        @test size(Ns, 2) == size(Nd, 2)
        @test A * Ns == zeros(QQ, size(A, 1), size(Ns, 2))
        @test FL._native_rank(Ns) == size(Ns, 2)

        rng = MersenneTwister(123456)
        m, n = 30, 40
        nnz_target = 180
        I = rand(rng, 1:m, nnz_target)
        J = rand(rng, 1:n, nnz_target)
        V = [QQ(rand(rng, -3:3)) for _ in 1:nnz_target]
        A2 = sparse(I, J, V, m, n)
        dropzeros!(A2)

        for _ in 1:25
            rows = sort!(unique(rand(rng, 1:m, rand(rng, 1:15))))
            cols = sort!(unique(rand(rng, 1:n, rand(rng, 1:18))))
            r1 = FL.rank_restricted(A2, rows, cols)
            r2 = FL._native_rank(A2[rows, cols])
            @test r1 == r2
        end

        @test FL.rank_restricted(A2, Int[], collect(1:n)) == 0
        @test FL.rank_restricted(A2, collect(1:m), Int[]) == 0
        @test FL.rank_restricted(A2, 1:m, 1:n) == FL._native_rank(A2)
    end

    @testset "QQ rank_restricted dense" begin
        A = QQ[1 2 3 4;
               2 4 6 8;
               0 1 1 0;
               1 0 1 1]
        rows = [1, 3, 4]
        cols = [2, 3, 4]
        r1 = FL.rank_restricted(sparse(A), rows, cols)
        r2 = FL._native_rank(A[rows, cols])
        @test r1 == r2
    end

    @testset "QQ rref pivots on rectangular matrices" begin
        A = QQ[1 2 3 4;
               0 1 1 0]
        R, pivs = FL._rrefQQ(A)
        @test pivs == (1, 2)
        @test R == QQ[1 0 1 4;
                      0 1 1 0]

        B = QQ[1 0;
               0 1;
               1 1;
               0 0]
        Rb, pivs_b = FL._rrefQQ(B)
        @test pivs_b == (1, 2)
        @test Rb == QQ[1 0;
                       0 1;
                       0 0;
                       0 0]
    end

    @testset "QQ nullspace edge cases" begin
        A = Matrix{QQ}(I, 3, 3)
        N = FL.nullspace(A; backend=:julia_exact)
        @test size(N, 2) == 0

        Z = zeros(QQ, 2, 4)
        Nz = FL.nullspace(Z; backend=:julia_exact)
        @test size(Nz) == (4, 4)
        @test Z * Nz == zeros(QQ, 2, 4)
        @test FL._native_rank(Nz) == 4
    end
    end

    @testset "Fp (p>3) engine parity" begin
        F5 = CM.Fp(5)
        F5Elem = CM.FpElem{5}
        fpmat(A) = F5Elem.(A .% 5)

        @testset "rank (dense)" begin
            Aint = [
                1 2 3 4;
                2 4 1 0;
                3 1 2 3;
                4 0 3 1
            ]
            A = fpmat(Aint)
            r1 = FL.rank(A)
            r2 = length(FL.pivot_columns(A))
            @test r1 == r2
            @test 0 <= r1 <= min(size(A)...)
        end

        @testset "nullspace + rref" begin
            Aint = [
                1 2 3 4 0;
                0 1 1 2 3;
                2 1 4 0 1
            ]
            A = fpmat(Aint)
            N = FL.nullspace(A)
            @test A * N == zeros(F5Elem, size(A, 1), size(N, 2))

            R, pivs = FL.rref(A; pivots=true)
            @test length(pivs) == FL.rank(A)
            @test all(p -> 1 <= p <= size(A, 2), pivs)
            @test size(R) == size(A)
        end

        @testset "solve_fullcolumn (dense + sparse)" begin
            n = 4
            m = 7
            B = vcat(fpmat(Matrix{Int}(I, n, n)), fpmat(rand(0:4, m - n, n)))
            X = fpmat(rand(0:4, n, 2))
            Y = B * X
            Xhat = FL.solve_fullcolumn(B, Y)
            @test Xhat == X

            Bs = sparse(B)
            Y2 = Bs * X
            Xhat2 = FL.solve_fullcolumn(Bs, Y2)
            @test Xhat2 == X
        end

        @testset "rank_restricted + colspace sparse" begin
            Aint = [
                1 2 0 1 2;
                2 1 1 0 1;
                1 1 2 2 0;
                0 2 1 1 2
            ]
            A = sparse(fpmat(Aint))
            rows = [1, 3, 4]
            cols = [2, 3, 5]
            r1 = FL.rank_restricted(A, rows, cols)
            r2 = FL.rank(Matrix(A)[rows, cols])
            @test r1 == r2

            C = FL.colspace(A)
            @test size(C, 1) == size(A, 1)
            @test FL.rank(C) == FL.rank(A)
        end

        @testset "Fp full-column solves distinguish coefficient and RHS pivots" begin
            Bdef = F5Elem[1 0; 0 0; 0 0]
            Bfull = F5Elem[1 0; 0 1; 1 1]
            Xtrue = F5Elem[2 3; 4 1]
            @test FL.solve_fullcolumn(Bfull, Bfull * Xtrue; backend=:julia_exact) == Xtrue
            Bempty = zeros(F5Elem, 3, 0)
            for check_rhs in (false, true)
                # rank([Bdef Y])=2 equals ncols(Bdef), but Bdef has rank one.
                # The RHS pivot must never be used as an index into X.
                for Y in (F5Elem[0, 1, 0], F5Elem[0 1; 1 0; 0 0])
                    @test_throws ErrorException FL.solve_fullcolumn(Bdef, Y;
                        backend=:julia_exact, check_rhs=check_rhs)
                end
                @test_throws ErrorException FL.solve_fullcolumn(Bdef, F5Elem[1, 0, 0];
                    backend=:julia_exact, check_rhs=check_rhs)
                @test FL.solve_fullcolumn(Bempty, zeros(F5Elem, 3, 2);
                    backend=:julia_exact, check_rhs) == zeros(F5Elem, 0, 2)
            end
            # Only checked solves reject disagreement outside the pivot rows.
            for (B, y) in ((Bfull, F5Elem[0, 0, 1]), (Bempty, F5Elem[0, 1, 0]))
                @test_throws ErrorException FL.solve_fullcolumn(B, y; backend=:julia_exact)
                @test FL.solve_fullcolumn(B, y; backend=:julia_exact, check_rhs=false) ==
                      zeros(F5Elem, size(B, 2))
            end
        end

        @testset "edge cases" begin
            A0 = fpmat(zeros(Int, 0, 5))
            @test FL.rank(A0) == 0
            N0 = FL.nullspace(A0)
            @test size(N0) == (5, 5)

            A1 = fpmat(zeros(Int, 4, 0))
            @test FL.rank(A1) == 0
            N1 = FL.nullspace(A1)
            @test size(N1) == (0, 0)
        end

        @testset "randomized properties + sparse nullspace" begin
            rng = MersenneTwister(20240204)
            for _ in 1:20
                m = rand(rng, 2:8)
                n = rand(rng, 2:8)
                A = fpmat(rand(rng, 0:4, m, n))
                r = FL.rank(A)
                N = FL.nullspace(A)
                @test size(N, 1) == n
                @test size(N, 2) == n - r
                @test A * N == zeros(F5Elem, m, size(N, 2))
            end

            for _ in 1:10
                m = rand(rng, 3:8)
                n = rand(rng, 3:8)
                nnz_target = rand(rng, 3:(m * n))
                I = rand(rng, 1:m, nnz_target)
                J = rand(rng, 1:n, nnz_target)
                V = [F5Elem(rand(rng, 0:4)) for _ in 1:nnz_target]
                A = sparse(I, J, V, m, n)
                dropzeros!(A)

                Ns = FL.nullspace(A)
                Nd = FL.nullspace(Matrix(A))
                @test size(Ns, 1) == n
                @test size(Ns, 2) == size(Nd, 2)
                @test A * Ns == zeros(F5Elem, m, size(Ns, 2))
                @test FL.rank(Ns) == size(Ns, 2)
            end
        end

        @testset "sparse transpose/adjoint parity" begin
            A = sparse(fpmat([
                1 0 2 4;
                2 1 0 3;
                0 4 1 2
            ]))
            At = transpose(A)
            Aa = adjoint(A)
            @test FL.rank(At) == FL.rank(Matrix(At))
            @test FL.rank(Aa) == FL.rank(Matrix(Aa))

            Nt = FL.nullspace(At)
            Na = FL.nullspace(Aa)
            @test At * Nt == zeros(F5Elem, size(At, 1), size(Nt, 2))
            @test Aa * Na == zeros(F5Elem, size(Aa, 1), size(Na, 2))
        end

        @testset "Sparse prime field routing around the small matrix cutoff" begin
            cutoff = FL.TINY_LINALG_MAX_DIM[]
            for n in (cutoff, cutoff + 1)
                A = spdiagm(0 => ones(F5Elem, n))
                expected = n <= cutoff ? :tiny : :fp_sparse
                @test FL._explain_backend_choice(A; op=:rank).chosen_backend === expected
                @test FL.rank(A) == FL.rank(A; backend=:fp_sparse) == n
                @test FL._choose_linalg_backend(transpose(A); op=:nullspace) === :fp_sparse
                @test size(FL.nullspace(transpose(A))) == (n, 0)
                @test FL._explain_backend_choice(adjoint(A); op=:solve).chosen_backend === :fp_sparse
                for k in (1, cutoff + 1)
                    Y = ones(F5Elem, n, k)
                    @test FL.solve_fullcolumn(adjoint(A), Y) == Y
                end
            end
        end

        @testset "Nemo backend parity (p=5)" begin
            A = fpmat([1 2 3; 2 4 1; 3 1 2; 4 0 3])
            r = FL.rank(A)
            rn = FL.rank(A; backend=:nemo)
            @test r == rn
            Nn = FL.nullspace(A; backend=:nemo)
            @test A * Nn == zeros(F5Elem, size(A, 1), size(Nn, 2))

            B = fpmat([1 0;
                       0 1;
                       1 1;
                       2 3])
            Xtrue = fpmat([2 1;
                           3 4])
            Y = B * Xtrue
            Xn = FL.solve_fullcolumn(B, Y; backend=:nemo, cache=true)
            @test Xn == Xtrue
            @test haskey(FL._NEMO_FULLCOLUMN_FACTOR_CACHE_FP, B)
        end

        @testset "backend algorithmic oracles on larger planted-rank fixtures" begin
            function _planted_rank_int(m::Int, n::Int, r::Int, rng::AbstractRNG)
                U = zeros(Int, m, r)
                V = zeros(Int, r, n)
                @inbounds for i in 1:r
                    U[i, i] = 1
                    V[i, i] = 1
                end
                @inbounds for i in r+1:m, j in 1:r
                    U[i, j] = rand(rng, 0:1)
                end
                @inbounds for i in 1:r, j in r+1:n
                    V[i, j] = rand(rng, 0:1)
                end
                return U * V
            end

            rng = MersenneTwister(20260214)
            m, n, r = 84, 116, 42
            Aint = _planted_rank_int(m, n, r, rng)
            A = fpmat(Aint)

            rj = FL.rank(A; backend=:julia_exact)
            rn = FL.rank(A; backend=:nemo)
            ra = FL.rank(A; backend=:auto)
            @test rj == r
            @test rn == r
            @test ra == r

            Nn = FL.nullspace(A; backend=:nemo)
            @test size(Nn) == (n, n - r)
            @test A * Nn == zeros(F5Elem, m, n - r)

            Bint = _planted_rank_int(88, 40, 40, rng)
            B = fpmat(Bint)
            Xtrue = fpmat(rand(rng, 0:4, 40, 3))
            Y = B * Xtrue
            Xj = FL.solve_fullcolumn(B, Y; backend=:julia_exact)
            Xn = FL.solve_fullcolumn(B, Y; backend=:nemo)
            @test Xj == Xtrue
            @test Xn == Xtrue
        end
    end

    @testset "QQ backend algorithmic oracles on larger planted-rank fixtures" begin
        function _planted_rank_int(m::Int, n::Int, r::Int, rng::AbstractRNG)
            U = zeros(Int, m, r)
            V = zeros(Int, r, n)
            @inbounds for i in 1:r
                U[i, i] = 1
                V[i, i] = 1
            end
            @inbounds for i in r+1:m, j in 1:r
                U[i, j] = rand(rng, 0:1)
            end
            @inbounds for i in 1:r, j in r+1:n
                V[i, j] = rand(rng, 0:1)
            end
            return U * V
        end

        rng = MersenneTwister(20260215)
        m, n, r = 72, 104, 36
        Aint = _planted_rank_int(m, n, r, rng)
        A = QQ.(Aint)
        qf = CM.QQField()

        @test FL.rank(A; backend=:julia_exact) == r
        @test FL.rank(A; backend=:nemo) == r
        @test FL.rank(A; backend=:auto) == r
        @test FL.rank(A; backend=:modular) == r

        Nm = FL.nullspace(A; backend=:modular)
        @test size(Nm) == (n, n - r)
        @test A * Nm == zeros(QQ, m, n - r)

        Bint = _planted_rank_int(80, 34, 34, rng)
        B = QQ.(Bint)
        Xtrue = QQ.(rand(rng, -2:2, 34, 2))
        Y = B * Xtrue

        Xm = FL.solve_fullcolumn(B, Y; backend=:modular)
        Xn = FL.solve_fullcolumn(B, Y; backend=:nemo)
        @test B * Xm == Y
        @test B * Xn == Y
    end

    @testset "QQ vector and matrix RHS exact solve certification" begin
        F = CM.QQField()
        # The first two rows determine the solution; the last row makes a
        # nonzero final RHS entry a hand-checkable inconsistency certificate.
        B = QQ[2 0; 0 3; 1 1; 1 -1; 0 0]
        xtrue = QQ[2//3, -4//5]
        Xtrue = hcat(xtrue, QQ[-7//11, 5//13])
        y = B * xtrue
        Y = B * Xtrue
        ybad = copy(y); ybad[end] = one(QQ)
        Ybad = copy(Y); Ybad[end, end] = one(QQ)
        padded = zeros(QQ, 7, 4)
        padded[2:6, 2:3] .= B
        matrices = (B, sparse(B), view(padded, 2:6, 2:3), transpose(sparse(transpose(B))))
        backends = FL._have_nemo() ? (:auto, :julia_exact, :modular, :nemo) : (:auto, :julia_exact, :modular)

        for A in matrices
            @test FL._verify_solveQQ(A, xtrue, y)
            @test FL._verify_solveQQ(A, Xtrue, Y)
            @test !FL._verify_solveQQ(A, xtrue, ybad)
            @test !FL._verify_solveQQ(A, Xtrue, Ybad)
            @test !FL._verify_solveQQ(A, xtrue, reshape(y, :, 1))
            @test !FL._verify_solveQQ(A, reshape(xtrue, :, 1), y)
            @test !FL._verify_solveQQ(A, QQ[1], y)
            @test !FL._verify_solveQQ(A, xtrue, y[1:end-1])
            @test !FL._verify_solveQQ(A, Xtrue, Y[:, 1:1])
            @test !FL._verify_solveQQ(A, Xtrue[1:1, :], Y)
            for backend in backends, cache in (false, true)
                xv = FL.solve_fullcolumn(A, y; backend=backend, cache=cache)
                Xm = FL.solve_fullcolumn(A, reshape(y, :, 1); backend=backend, cache=cache)
                @test xv isa AbstractVector
                @test Xm isa AbstractMatrix
                @test xv == xtrue == vec(Xm)
                @test FL.solve_fullcolumn(A, Y; backend=backend, cache=cache) == Xtrue
                @test size(FL.solve_fullcolumn(A, zeros(QQ, 5, 0); backend=backend, cache=cache)) == (2, 0)
                @test_throws ErrorException FL.solve_fullcolumn(A, ybad; backend=backend, cache=cache)
                @test_throws ErrorException FL.solve_fullcolumn(A, Ybad; backend=backend, cache=cache)
                @test_throws DimensionMismatch FL.solve_fullcolumn(A, y[1:end-1]; backend=backend, cache=cache)
                @test_throws DimensionMismatch FL.solve_fullcolumn(A, Y[1:end-1, :]; backend=backend, cache=cache)
            end
            for backend in (FL._have_nemo() ? (:julia_exact, :nemo) : (:julia_exact,))
                fac = FL.factor_fullcolumn(A; backend=backend, cache=false)
                @test FL.solve_fullcolumn(A, y; factor=fac, cache=false) == xtrue
                @test FL.solve_fullcolumn(A, reshape(y, :, 1); factor=fac, cache=false) == reshape(xtrue, :, 1)
                @test FL.solve_fullcolumn(A, Y; factor=fac, cache=false) == Xtrue
                @test_throws ErrorException FL.solve_fullcolumn(A, ybad; factor=fac, cache=false)
                @test_throws ErrorException FL.solve_fullcolumn(A, Ybad; factor=fac, cache=false)
                @test FL.solve_fullcolumn(A, ybad; factor=fac, cache=false, check_rhs=false) == xtrue
                analysis = FL.analyze_matrix(A; backend=backend, cache=false, fullcolumn_factor=true)
                @test FL.solve_fullcolumn(A, y; analysis=analysis, cache=false) == xtrue
                @test FL.solve_fullcolumn(A, Y; analysis=analysis, cache=false) == Xtrue
                @test_throws ErrorException FL.solve_fullcolumn(A, ybad; analysis=analysis, cache=false)
            end
        end

        # Verification also accepts sparse RHS storage and non-owning views.
        for rhs in (sparse(y), view(y, :)), cache in (false, true)
            @test FL.solve_fullcolumn(B, rhs; backend=:julia_exact, cache=cache) == xtrue
        end
        for rhs in (sparse(Y), view(Y, :, :)), cache in (false, true)
            @test FL.solve_fullcolumn(B, rhs; backend=:julia_exact, cache=cache) == Xtrue
        end

        # Empty unknown/RHS axes preserve vector versus matrix output shape.
        # With no columns, only the zero RHS belongs to the image, including
        # on the uncached exact path that previously skipped verification.
        for m in (0, 5), A in (zeros(QQ, m, 0), spzeros(QQ, m, 0)), backend in backends, cache in (false, true)
            @test FL.solve_fullcolumn(A, zeros(QQ, m); backend=backend, cache=cache) == QQ[]
            @test size(FL.solve_fullcolumn(A, zeros(QQ, m, 1); backend=backend, cache=cache)) == (0, 1)
            @test size(FL.solve_fullcolumn(A, zeros(QQ, m, 0); backend=backend, cache=cache)) == (0, 0)
            if m != 0
                @test_throws ErrorException FL.solve_fullcolumn(A, ones(QQ, m); backend=backend, cache=cache)
                @test_throws ErrorException FL.solve_fullcolumn(A, ones(QQ, m, 2); backend=backend, cache=cache)
                @test FL.solve_fullcolumn(A, ones(QQ, m); backend=backend, cache=cache, check_rhs=false) == QQ[]
                @test size(FL.solve_fullcolumn(A, ones(QQ, m, 2); backend=backend, cache=cache, check_rhs=false)) == (0, 2)
            end
        end
        @test_throws ErrorException FL._solve_fullcolumn_elimination(zeros(QQ, 3, 0), QQ[1, 0, 0])
        @test_throws ErrorException FL._solve_fullcolumn_elimination(zeros(QQ, 3, 0), reshape(QQ[1, 0, 0], :, 1))
        @test FL._solve_fullcolumn_elimination(zeros(QQ, 3, 0), zeros(QQ, 3)) == QQ[]
        @test_throws DimensionMismatch FL._solve_fullcolumn_modularQQ(B, zeros(QQ, 4); primes=Int[])
        @test_throws DimensionMismatch FL._solve_fullcolumn_modularQQ(B, zeros(QQ, 4, 1); primes=Int[])
    end

    @testset "Fp sparse adversarial oracle families (larger)" begin
        F5 = CM.Fp(5)
        F5Elem = CM.FpElem{5}
        rng = MersenneTwister(20260216)

        function _sparse_planted_rank_fp(rng::AbstractRNG, m::Int, n::Int, r::Int)
            U = zeros(Int, m, r)
            V = zeros(Int, r, n)
            @inbounds for i in 1:r
                U[i, i] = 1
                V[i, i] = 1
            end
            # Sparse low-density fill to keep structure adversarial but controlled.
            fill_u = max(1, div((m - r) * r, 14))
            fill_v = max(1, div(r * (n - r), 14))
            for _ in 1:fill_u
                i = rand(rng, r+1:m)
                j = rand(rng, 1:r)
                U[i, j] = rand(rng, 1:4)
            end
            for _ in 1:fill_v
                i = rand(rng, 1:r)
                j = rand(rng, r+1:n)
                V[i, j] = rand(rng, 1:4)
            end
            Aint = (U * V) .% 5
            return sparse(F5Elem.(Aint))
        end

        for (m, n, r) in ((80, 120, 45), (96, 144, 51))
            A = _sparse_planted_rank_fp(rng, m, n, r)
            @test FL.rank(A; backend=:fp_sparse) == r
            @test FL.rank(A; backend=:auto) == r

            N = FL.nullspace(A; backend=:fp_sparse)
            @test size(N) == (n, n - r)
            @test A * N == zeros(F5Elem, m, n - r)

            Rt, pivs = FL.rref(transpose(A); pivots=true, backend=:fp_sparse)
            @test length(pivs) == r
            @test size(Rt) == size(transpose(A))

            C = FL.colspace(A; backend=:fp_sparse)
            @test size(C, 1) == m
            @test size(C, 2) == r
            @test FL.rank(C; backend=:fp_sparse) == r
        end
    end

    @testset "backend-forced rref/colspace oracle checks (large sparse)" begin
        # QQ sparse oracle.
        qf = CM.QQField()
        mqq, nqq, rqq = 70, 110, 37
        Aqq = sparse(vcat(Matrix{Int}(I, rqq, rqq), zeros(Int, mqq - rqq, rqq)) *
                     hcat(Matrix{Int}(I, rqq, rqq), zeros(Int, rqq, nqq - rqq)))
        Aqq = sparse(QQ.(Matrix(Aqq)))
        Rq, pivq = FL.rref(Aqq; pivots=true, backend=:julia_sparse)
        @test length(pivq) == rqq
        @test size(Rq) == size(Aqq)
        Cq = FL.colspace(Aqq; backend=:julia_sparse)
        @test size(Cq, 2) == rqq
        @test FL.rank(Cq; backend=:julia_exact) == rqq

        # Fp sparse oracle.
        F5 = CM.Fp(5)
        F5Elem = CM.FpElem{5}
        m5, n5, r5 = 76, 118, 44
        A5int = vcat(Matrix{Int}(I, r5, r5), zeros(Int, m5 - r5, r5)) *
                hcat(Matrix{Int}(I, r5, r5), zeros(Int, r5, n5 - r5))
        A5 = sparse(F5Elem.(A5int .% 5))
        R5, piv5 = FL.rref(A5; pivots=true, backend=:fp_sparse)
        @test length(piv5) == r5
        C5 = FL.colspace(A5; backend=:fp_sparse)
        @test size(C5, 2) == r5
        @test FL.rank(C5; backend=:fp_sparse) == r5
    end

    @testset "linalg threshold persistence + fingerprint gating" begin
        old = FL._current_linalg_thresholds()
        path = joinpath(mktempdir(), "linalg_thresholds.toml")

        FL._save_linalg_thresholds!(; path=path)
        FL.FP_NEMO_RANK_THRESHOLD[] = old["fp_nemo_rank_threshold"] + 111
        @test FL._load_linalg_thresholds!(; path=path, warn_on_mismatch=false)
        @test FL.FP_NEMO_RANK_THRESHOLD[] == old["fp_nemo_rank_threshold"]
        @test haskey(old, "modular_nullspace_threshold")
        @test haskey(old, "modular_solve_threshold")
        @test haskey(old, "modular_min_primes")
        @test haskey(old, "modular_max_primes")
        @test haskey(old, "rankqq_dim_small_threshold")
        @test haskey(old, "rankqq_restricted_words_nemo_threshold")
        @test haskey(old, "qq_nemo_rank_threshold_square")
        @test haskey(old, "qq_nemo_nullspace_threshold_tall")
        @test haskey(old, "qq_nemo_solve_threshold_wide")
        @test haskey(old, "qq_nemo_sparse_solve_threshold_square_low")
        @test haskey(old, "qq_nemo_sparse_solve_threshold_tall_mid")
        @test haskey(old, "qq_nemo_sparse_solve_threshold_wide_high")
        @test haskey(old, "qq_nemo_sparse_solve_policy_square_low")
        @test haskey(old, "qq_nemo_sparse_solve_policy_tall_mid")
        @test haskey(old, "qq_nemo_sparse_solve_policy_wide_high")
        @test haskey(old, "qq_modular_nullspace_threshold_square")
        @test haskey(old, "qq_modular_solve_threshold_tall")
        @test haskey(old, "zn_qq_dimat_submatrix_work_threshold")
        @test old["zn_qq_dimat_submatrix_work_threshold"] == FL.zn_qq_dimat_submatrix_work_threshold()
        @test old["zn_qq_dimat_submatrix_work_threshold"] >= 1

        doc = TOML.parsefile(path)
        doc["fingerprint"]["cpu_name"] = string(doc["fingerprint"]["cpu_name"], "_mismatch")
        open(path, "w") do io
            TOML.print(io, doc)
        end

        FL.FP_NEMO_RANK_THRESHOLD[] = old["fp_nemo_rank_threshold"] + 222
        @test !FL._load_linalg_thresholds!(; path=path, warn_on_mismatch=false)
        @test FL.FP_NEMO_RANK_THRESHOLD[] == old["fp_nemo_rank_threshold"] + 222

        @test FL._apply_linalg_thresholds!(old)
    end

    @testset "QQ backend routing uses op+shape thresholds" begin
        F = CM.QQField()
        old = FL._current_linalg_thresholds()
        try
            @test FL._apply_linalg_thresholds!(merge(
                old,
                Dict(
                    "qq_nemo_rank_threshold_square" => 10_000,
                    "qq_nemo_rank_threshold_tall" => 10_000,
                    "qq_nemo_rank_threshold_wide" => 10_000,
                    "qq_nemo_nullspace_threshold_square" => 10_000,
                    "qq_nemo_nullspace_threshold_tall" => 10_000,
                    "qq_nemo_nullspace_threshold_wide" => 10_000,
                    "qq_modular_nullspace_threshold_square" => 10_000,
                    "qq_modular_nullspace_threshold_tall" => 10_000,
                    "qq_modular_nullspace_threshold_wide" => 10_000,
                    "qq_nemo_solve_threshold_square" => 10_000,
                    "qq_nemo_solve_threshold_tall" => 10_000,
                    "qq_nemo_solve_threshold_wide" => 10_000,
                    "qq_nemo_sparse_solve_threshold_square_low" => 10_000,
                    "qq_nemo_sparse_solve_threshold_square_mid" => 10_000,
                    "qq_nemo_sparse_solve_threshold_square_high" => 10_000,
                    "qq_nemo_sparse_solve_threshold_tall_low" => 10_000,
                    "qq_nemo_sparse_solve_threshold_tall_mid" => 10_000,
                    "qq_nemo_sparse_solve_threshold_tall_high" => 10_000,
                    "qq_nemo_sparse_solve_threshold_wide_low" => 10_000,
                    "qq_nemo_sparse_solve_threshold_wide_mid" => 10_000,
                    "qq_nemo_sparse_solve_threshold_wide_high" => 10_000,
                    "qq_nemo_sparse_solve_policy_square_low" => 1,
                    "qq_nemo_sparse_solve_policy_square_mid" => 1,
                    "qq_nemo_sparse_solve_policy_square_high" => 1,
                    "qq_nemo_sparse_solve_policy_tall_low" => 1,
                    "qq_nemo_sparse_solve_policy_tall_mid" => 1,
                    "qq_nemo_sparse_solve_policy_tall_high" => 1,
                    "qq_nemo_sparse_solve_policy_wide_low" => 1,
                    "qq_nemo_sparse_solve_policy_wide_mid" => 1,
                    "qq_nemo_sparse_solve_policy_wide_high" => 1,
                    "qq_modular_solve_threshold_square" => 10_000,
                    "qq_modular_solve_threshold_tall" => 10_000,
                    "qq_modular_solve_threshold_wide" => 10_000,
                )
            ))
            A_small = fill(QQ(1), 20, 20)    # work=400 (square)
            A_tall = fill(QQ(1), 120, 40)    # work=4800 (tall)
            A_wide = fill(QQ(1), 40, 120)    # work=4800 (wide)
            As_tall = sparse(A_tall)
            As_wide = sparse(A_wide)
            @test FL._choose_linalg_backend(A_small; op=:rank) == :julia_exact
            @test FL._choose_linalg_backend(A_tall; op=:rank) == :julia_exact
            @test FL._choose_linalg_backend(A_wide; op=:rank) == :julia_exact
            @test FL._choose_linalg_backend(As_tall; op=:rank) == :julia_sparse
            @test FL._choose_linalg_backend(As_wide; op=:nullspace) == :julia_sparse
            @test FL._choose_linalg_backend(As_tall; op=:solve) == :julia_sparse

            @test FL._apply_linalg_thresholds!(merge(
                old,
                Dict(
                    "qq_nemo_rank_threshold_square" => 100,
                    "qq_nemo_rank_threshold_tall" => 100,
                    "qq_nemo_rank_threshold_wide" => 100,
                    "qq_nemo_nullspace_threshold_square" => 100,
                    "qq_nemo_nullspace_threshold_tall" => 100,
                    "qq_nemo_nullspace_threshold_wide" => 100,
                    "qq_nemo_solve_threshold_square" => 100,
                    "qq_nemo_solve_threshold_tall" => 100,
                    "qq_nemo_solve_threshold_wide" => 100,
                    "qq_nemo_sparse_solve_threshold_square_low" => 1,
                    "qq_nemo_sparse_solve_threshold_square_mid" => 1,
                    "qq_nemo_sparse_solve_threshold_square_high" => 1,
                    "qq_nemo_sparse_solve_threshold_tall_low" => 1,
                    "qq_nemo_sparse_solve_threshold_tall_mid" => 1,
                    "qq_nemo_sparse_solve_threshold_tall_high" => 1,
                    "qq_nemo_sparse_solve_threshold_wide_low" => 1,
                    "qq_nemo_sparse_solve_threshold_wide_mid" => 1,
                    "qq_nemo_sparse_solve_threshold_wide_high" => 1,
                    "qq_nemo_sparse_solve_policy_square_low" => 1,
                    "qq_nemo_sparse_solve_policy_square_mid" => 1,
                    "qq_nemo_sparse_solve_policy_square_high" => 1,
                    "qq_nemo_sparse_solve_policy_tall_low" => 1,
                    "qq_nemo_sparse_solve_policy_tall_mid" => 1,
                    "qq_nemo_sparse_solve_policy_tall_high" => 1,
                    "qq_nemo_sparse_solve_policy_wide_low" => 1,
                    "qq_nemo_sparse_solve_policy_wide_mid" => 1,
                    "qq_nemo_sparse_solve_policy_wide_high" => 1,
                )
            ))
            if FL._have_nemo()
                @test FL._choose_linalg_backend(A_small; op=:rank) == :nemo
                @test FL._choose_linalg_backend(A_tall; op=:rank) == :nemo
                @test FL._choose_linalg_backend(A_wide; op=:rank) == :nemo
                @test FL._choose_linalg_backend(As_tall; op=:rank) == :nemo
                @test FL._choose_linalg_backend(As_wide; op=:nullspace) == :nemo
                @test FL._choose_linalg_backend(As_tall; op=:solve) == :nemo
            end
        finally
            @test FL._apply_linalg_thresholds!(old)
        end
    end

    @testset "QQ restricted-words Nemo threshold persists + applies" begin
        old = FL._current_linalg_thresholds()
        path = joinpath(mktempdir(), "linalg_thresholds.toml")
        try
            @test FL._apply_linalg_thresholds!(merge(
                old,
                Dict("rankqq_restricted_words_nemo_threshold" => 37)
            ))
            @test FL.RANKQQ_RESTRICTED_WORDS_NEMO_THRESHOLD[] == 37
            FL._save_linalg_thresholds!(; path=path)
            @test FL._apply_linalg_thresholds!(merge(
                old,
                Dict("rankqq_restricted_words_nemo_threshold" => 11)
            ))
            @test FL.RANKQQ_RESTRICTED_WORDS_NEMO_THRESHOLD[] == 11
            @test FL._load_linalg_thresholds!(; path=path, warn_on_mismatch=false)
            @test FL.RANKQQ_RESTRICTED_WORDS_NEMO_THRESHOLD[] == 37
        finally
            @test FL._apply_linalg_thresholds!(old)
        end
    end

    @testset "QQ sparse solve routing uses density-bucket thresholds" begin
        F = CM.QQField()
        old = FL._current_linalg_thresholds()
        try
            B = sparse(fill(QQ(0), 90, 60))
            for i in 1:60
                B[i, i] = QQ(1)
            end
            # Moderate density pushes into :mid bucket on tall shape.
            for i in 61:90, j in 1:60
                if (i + 2j) % 5 == 0
                    B[i, j] = QQ(1)
                end
            end
            @test FL._apply_linalg_thresholds!(merge(
                old,
                Dict(
                    "qq_nemo_sparse_solve_threshold_tall_low" => 10_000,
                    "qq_nemo_sparse_solve_threshold_tall_mid" => 10_000,
                    "qq_nemo_sparse_solve_threshold_tall_high" => 10_000,
                    "qq_nemo_sparse_solve_policy_tall_low" => 1,
                    "qq_nemo_sparse_solve_policy_tall_mid" => 1,
                    "qq_nemo_sparse_solve_policy_tall_high" => 1,
                )
            ))
            @test FL._choose_linalg_backend(B; op=:solve) == :julia_sparse

            @test FL._apply_linalg_thresholds!(merge(
                old,
                Dict(
                    "qq_nemo_sparse_solve_threshold_tall_low" => 1,
                    "qq_nemo_sparse_solve_threshold_tall_mid" => 1,
                    "qq_nemo_sparse_solve_threshold_tall_high" => 1,
                    "qq_nemo_sparse_solve_policy_tall_low" => 1,
                    "qq_nemo_sparse_solve_policy_tall_mid" => 1,
                    "qq_nemo_sparse_solve_policy_tall_high" => 1,
                )
            ))
            if FL._have_nemo()
                @test FL._choose_linalg_backend(B; op=:solve) == :nemo
            else
                @test FL._choose_linalg_backend(B; op=:solve) == :julia_sparse
            end
        finally
            @test FL._apply_linalg_thresholds!(old)
        end
    end

    @testset "QQ sparse rank routing prefers julia on very sparse matrices" begin
        F = CM.QQField()
        old = FL._current_linalg_thresholds()
        try
            @test FL._apply_linalg_thresholds!(merge(
                old,
                Dict(
                    "qq_nemo_rank_threshold_square" => 100,
                    "qq_nemo_rank_threshold_tall" => 100,
                    "qq_nemo_rank_threshold_wide" => 100,
                )
            ))
            A = spzeros(QQ, 400, 300)
            for j in 1:300
                A[mod1(3j, 400), j] = QQ(1)
                j <= 100 && (A[mod1(5j + 7, 400), j] = QQ(2))
            end
            @test FL._choose_linalg_backend(A; op=:rank) == :julia_sparse
            @test FL.rank(A) == FL.rank(A; backend=:julia_sparse)
        finally
            @test FL._apply_linalg_thresholds!(old)
        end
    end

    @testset "QQ sparse colspace routing chooses the right backend by nnz regime" begin
        F = CM.QQField()
        A = spzeros(QQ, 1200, 220)
        for j in 1:220
            A[mod1(3j + 11, 1200), j] = QQ(1)
            A[mod1(7j + 19, 1200), j] = QQ(2)
        end
        @test FL._choose_linalg_backend(A; op=:colspace) == :julia_sparse
        Cauto = FL.colspace(A)
        Cj = FL.colspace(A; backend=:julia_sparse)
        @test FL.rank(Cauto) == FL.rank(Cj)

        Am = spzeros(QQ, 1200, 220)
        @inbounds for j in 1:220
            for t in 0:23
                Am[mod1(3j + 17t + 11, 1200), j] = QQ(1 + ((j + t) % 3))
            end
        end
        expected = FL._have_nemo() ? :nemo : :julia_sparse
        @test FL._choose_linalg_backend(Am; op=:colspace) == expected
        Cmod = FL.colspace(Am)
        @test FL.rank(Cmod) == FL.rank(FL.colspace(Am; backend=:julia_sparse))
        FL._have_nemo() && @test Cmod == FL.colspace(Am; backend=:nemo)
    end

    @testset "QQ sparse nullspace routing keeps Nemo on moderate-nnz sparse inputs" begin
        F = CM.QQField()
        old = FL._current_linalg_thresholds()
        try
            @test FL._apply_linalg_thresholds!(merge(
                old,
                Dict(
                    "qq_nemo_nullspace_threshold_square" => 100,
                    "qq_nemo_nullspace_threshold_tall" => 100,
                    "qq_nemo_nullspace_threshold_wide" => 100,
                )
            ))
            A = spzeros(QQ, 800, 120)
            @inbounds for j in 1:120
                for t in 0:71
                    A[mod1(j + 11t, 800), j] = QQ(1 + ((j + t) % 3))
                end
            end
            expected = FL._have_nemo() ? :nemo : :julia_sparse
            @test FL._choose_linalg_backend(A; op=:nullspace) == expected
        finally
            @test FL._apply_linalg_thresholds!(old)
        end
    end

    @testset "QQ sparse solve honors provided factor backend under auto routing" begin
        F = CM.QQField()
        Bsmall = spzeros(QQ, 800, 120)
        @inbounds for j in 1:120
            Bsmall[2j - 1, j] = QQ(1)
            Bsmall[mod1(5j + 7, 800), j] = QQ(2)
            j <= 80 && (Bsmall[mod1(7j + 13, 800), j] = QQ(3))
        end
        @test FL._choose_linalg_backend(Bsmall; op=:solve) == :julia_sparse

        B = FL._qq_sparse_fullcolumn_rand(500, 100, 0.05; rng=MersenneTwister(0x5EED))
        Xtrue = reshape(QQ[mod1(i + j, 5) for i in 1:100, j in 1:3], 100, 3)
        Y = B * Xtrue
        jfac = FL._factor_fullcolumnQQ(B)
        @test FL._choose_linalg_backend(B; op=:solve, factor=jfac) == :julia_sparse
        Xj = FL.solve_fullcolumn(B, Y; backend=:auto, cache=false, factor=jfac, check_rhs=true)
        @test Xj == Xtrue

        if FL._have_nemo()
            nfac = FL._factor_fullcolumn_nemoQQ(B)
            @test FL._choose_linalg_backend(B; op=:solve, factor=nfac) == :nemo
            Xn = FL.solve_fullcolumn(B, Y; backend=:auto, cache=false, factor=nfac, check_rhs=true)
            @test Xn == Xtrue
        end
    end

    @testset "QQ reusable analysis and factor summary" begin
        F = CM.QQField()
        A = FL._qq_sparse_rand(80, 50, 0.08; rng=MersenneTwister(0xA11CE))
        S = FL.elimination_summary(A)
        Ana = FL.analyze_matrix(A)
        @test FL.analysis_backend(Ana) in (:julia_exact, :julia_sparse, :nemo)
        @test FL.rank(Ana) == FL.rank(S)
        @test FL.nullspace(Ana) == FL.nullspace(S)
        @test FL.colspace(Ana) == FL.colspace(S)
        @test FL._kernel_image_summary(Ana) == FL._kernel_image_summary(S)

        B = FL._qq_sparse_fullcolumn_rand(120, 40, 0.06; rng=MersenneTwister(0xBEEF))
        Xtrue = reshape(QQ[CM.coerce(F, mod1(i + 2j, 7)) for i in 1:40, j in 1:6], 40, 6)
        Y = B * Xtrue
        Fac = FL.factor_fullcolumn(B; backend=:auto, cache=false)
        AnaF = FL.analyze_matrix(B; fullcolumn_factor=true, cache=false)
        @test FL.rank(Fac) == FL.rank(B)
        @test FL.colspace(Fac) == FL.colspace(B)
        @test FL.rank(AnaF) == FL.rank(B)
        @test FL.fullcolumn_factor(AnaF) !== nothing
        @test FL.solve_fullcolumn(B, Y; factor=Fac, check_rhs=true) == Xtrue
        @test FL.solve_fullcolumn(B, Y; analysis=AnaF, check_rhs=true) == Xtrue
        # Independently built summaries contain mutable elimination workspaces;
        # compare their mathematical answers, not workspace identity.
        Sfac, Sana = FL.elimination_summary(Fac), FL.elimination_summary(AnaF)
        @test FL.rank(Sfac) == FL.rank(Sana) == size(B, 2)
        @test FL.nullspace(Sfac) == FL.nullspace(Sana) == zeros(QQ, size(B, 2), 0)
        @test FL.colspace(Sfac) == FL.colspace(Sana) == B
        @test_throws ErrorException FL.solve_fullcolumn(B, Y; factor=Fac, analysis=AnaF)
    end

    @testset "Tiny <=4x4 fast-path parity" begin
        for field in FIELDS_FULL
            K = CM.coeff_type(field)

            cmat(A::AbstractMatrix{<:Integer}) = begin
                m, n = size(A)
                M = Matrix{K}(undef, m, n)
                @inbounds for i in 1:m, j in 1:n
                    M[i, j] = CM.coerce(field, A[i, j])
                end
                M
            end

            A = cmat([
                1 2 3;
                2 4 6;
                0 1 1
            ])
            r = FL.rank(A)
            R, pivs = FL.rref(A; pivots=true)
            @test r == length(pivs)
            @test size(R) == size(A)

            B = cmat([
                1 2;
                0 1;
                1 1
            ])
            Xtrue = cmat([
                1 0;
                2 1
            ])
            Y = B * Xtrue
            Xhat = FL.solve_fullcolumn(B, Y)
            @test Xhat == Xtrue

            yv = Y[:, 1]
            xv = FL.solve_fullcolumn(B, yv)
            @test xv == Xtrue[:, 1]

            L = cmat([1 2 0; 0 1 1])
            Rm = cmat([1 0; 2 1; 0 1])
            Mtiny = FL._matmul(L, Rm)
            @test Mtiny == L * Rm

            As = sparse(A)
            rows = [1, 3]
            cols = [1, 2, 3]
            rr = FL.rank_restricted(As, rows, cols)
            @test rr == FL.rank(Matrix(A)[rows, cols])
        end
    end
end

@testset "A13 coefficient reinterpretation preserves relations" begin
    relation = Bool[1 1 1 1; 0 1 0 1; 0 0 1 1; 0 0 0 1]
    diamond = FF.FinitePoset(relation)
    chain = chain_poset(2)
    point = chain_poset(1)
    rational = CM.QQField()
    for p in (2,3,5)
        field = CM.Fp(p)
        K = CM.coeff_type(field)
        # Both diamond paths are zero modulo p. Their canonical integer lifts
        # are p and zero, so reinterpretation over QQ cannot be a P-module.
        bad = MD.PModule{K}(diamond, [1,2,1,1], Dict(
            (1,2) => reshape(K[1,p-1],2,1), (2,4) => reshape(K[1,1],1,2),
            (1,3) => zeros(K,1,1), (3,4) => ones(K,1,1)))
        @test bad.edge_maps[2,4] * bad.edge_maps[1,2] == zeros(K,1,1)
        @test bad.edge_maps[3,4] * bad.edge_maps[1,3] == zeros(K,1,1)
        @test_throws ArgumentError CM.change_field(bad, rational)
        @test_throws ArgumentError CM.change_field(RES.EncodingResult(diamond,bad,nothing), rational)
        @test CM.change_field(bad, field).field == field

        good = MD.PModule{K}(diamond, [1,2,1,1], Dict(
            (1,2) => sparse(reshape(K[1,0],2,1)), (2,4) => sparse(reshape(K[1,1],1,2)),
            (1,3) => sparse(ones(K,1,1)), (3,4) => sparse(ones(K,1,1))))
        converted = CM.change_field(good, rational)
        @test converted.field == rational
        @test MD.map_leq(converted,1,4) == ones(QQ,1,1)
        @test converted.edge_maps[2,4] * converted.edge_maps[1,2] ==
              converted.edge_maps[3,4] * converted.edge_maps[1,3]
        @test good.field == field
        @test good.edge_maps[1,2] == reshape(K[1,0],2,1)

        # Domain and codomain are chain representations in every field, while
        # the morphism square only commutes in characteristic p.
        dom = MD.PModule{K}(chain,[1,1],Dict((1,2)=>zeros(K,1,1)))
        cod = MD.PModule{K}(chain,[2,1],Dict((1,2)=>reshape(K[1,1],1,2)))
        f = MD.PMorphism(dom,cod,[reshape(K[1,p-1],2,1),zeros(K,1,1)])
        @test MD.check_morphism(f).valid
        @test_throws ArgumentError CM.change_field(f,rational)
        @test MD.check_morphism(CM.change_field(f,field)).valid
        natural_complex = TamerOp.ModuleComplexes.ModuleCochainComplex([dom,cod],[f])
        @test_throws ArgumentError CM.change_field(natural_complex,rational)
        identity = CM.change_field(MD.id_morphism(good),rational)
        @test identity.dom === identity.cod
        @test MD.check_morphism(identity).valid
        @test identity.comps == [Matrix{QQ}(I,d,d) for d in good.dims]

        # A valid characteristic-p complex can cease to square to zero after
        # lifting its coefficient representatives to characteristic zero.
        one_term = MD.PModule{K}(point,[1],Dict{Tuple{Int,Int},Matrix{K}}())
        two_term = MD.PModule{K}(point,[2],Dict{Tuple{Int,Int},Matrix{K}}())
        d0 = MD.PMorphism(one_term,two_term,[reshape(K[1,p-1],2,1)])
        d1 = MD.PMorphism(two_term,one_term,[reshape(K[1,1],1,2)])
        complex = TamerOp.ModuleComplexes.ModuleCochainComplex([one_term,two_term,one_term],[d0,d1];tmin=-3)
        @test d1.comps[1] * d0.comps[1] == zeros(K,1,1)
        @test_throws ArgumentError CM.change_field(complex,rational)
        wrapped = RES.EncodedComplexResult(point,complex,nothing)
        @test CM.change_field(wrapped,field) === wrapped
        @test_throws ArgumentError CM.change_field(wrapped,rational)

        # Genuine liftable differentials remain supported, with shared endpoint
        # identities and the complete cochain degree range preserved.
        e0 = MD.PMorphism(one_term,two_term,[reshape(K[1,0],2,1)])
        e1 = MD.PMorphism(two_term,one_term,[reshape(K[0,1],1,2)])
        liftable = TamerOp.ModuleComplexes.ModuleCochainComplex([one_term,two_term,one_term],[e0,e1];tmin=-3)
        lift = CM.change_field(liftable,rational)
        @test lift.tmin == -3 && lift.tmax == -1
        @test all(term -> term.field == rational,lift.terms)
        @test lift.diffs[1].dom === lift.terms[1]
        @test lift.diffs[1].cod === lift.terms[2]
        @test lift.diffs[2].dom === lift.terms[2]
        @test lift.diffs[2].cod === lift.terms[3]
        @test lift.diffs[2].comps[1] * lift.diffs[1].comps[1] == zeros(QQ,1,1)
        @test TamerOp.ModuleComplexes.check_module_complex(lift).valid
        wrapped_lift = RES.EncodedComplexResult(point,liftable,nothing;
            meta=(presentation=:historical,provenance=(construction=:original,reconstruction=:original)))
        changed = CM.change_field(wrapped_lift,rational)
        provenance = RES.provenance(changed)
        @test provenance.field == rational
        @test provenance.degree_range == -3:-1
        @test provenance.degree_convention === :cohomological
        @test provenance.reconstruction === :stored_complex_matrix_reinterpretation
        @test provenance.coefficient_change.semantics === :reinterpret_stored_complex_matrices
        @test provenance.source.field == field
        @test !haskey(changed.meta,:presentation)
        @test changed.meta.source_meta.presentation === :historical
    end

    # Lazy and materialized encoded complexes share exactly the same field
    # conversion and provenance contract. Integral RP2 chains reduce modulo 2.
    cells = DT.GradedComplex([Int[1],Int[1],Int[1]],
        [spzeros(Int,1,1),sparse([1],[1],[2],1,1)],[(0.,),(0.,),(0.,)])
    lazy = TamerOp.encode(cells,TamerOp.DataIngestion.GradedFiltration();
        field=rational,stage=:encoded_complex)
    eager = RES.EncodedComplexResult(lazy.P,RES.encoding_complex(lazy),lazy.pi;
        meta=lazy.meta)
    for encoded in (lazy,eager)
        @test CM.change_field(encoded,rational) === encoded
        output = CM.change_field(encoded,CM.F2())
        @test output.C isa TamerOp.ModuleComplexes.ModuleCochainComplex
        @test all(term -> term.field == CM.F2(),output.C.terms)
        @test output.C.tmin == -2 && output.C.tmax == 0
        @test all(d -> all(iszero,d.comps[1]),output.C.diffs)
        @test RES.provenance(output).degree_range == -2:0
        @test RES.provenance(output).source.field == rational
        @test RES.provenance(output).coefficient_change.semantics === :reinterpret_stored_complex_matrices
        @test RES.provenance(output).construction.effective === :coefficient_reinterpretation
    end

    # Independent integer gauge oracle, on chains and branching posets. All
    # interval maps telescope to [1 b_v-b_u; 0 1] in every supported field.
    rng = MersenneTwister(71313)
    for P in (chain_poset(4),diamond), repeat in 1:3
        offsets = rand(rng,-4:4,FF.nvertices(P))
        edge = Dict((u,v)=>QQ[1 offsets[v]-offsets[u];0 1] for (u,v) in MD.cover_edges(P))
        input = MD.PModule{QQ}(P,fill(2,FF.nvertices(P)),edge)
        for field in FIELDS_FULL
            K = CM.coeff_type(field)
            output = CM.change_field(input,field)
            for u in 1:FF.nvertices(P), v in 1:FF.nvertices(P)
                FF.leq(P,u,v) || continue
                oracle = CM.coerce.(Ref(field),[1 offsets[v]-offsets[u];0 1])
                @test MD.map_leq(output,u,v) == oracle
            end
        end
        if Threads.nthreads() > 1
            tasks = [Threads.@spawn CM.change_field(input,rational) for _ in 1:8]
            outputs = fetch.(tasks)
            @test all(output -> MD.map_leq(output,1,4) == QQ[1 offsets[4]-offsets[1];0 1],outputs)
        end
    end
end

@testset "QQ direct one-shot solve oracles" begin
    field = CM.QQField()
    for n in (2, 17), rhs in (1, 4, 23)
        # Independent columns with dependent leading rows exercise rectangular
        # solving without assuming an invertible leading minor.
        B = zeros(QQ, n + 3, n)
        B[3:n+2, :] .= Matrix{QQ}(I, n, n)
        B[1, :] .= [QQ(j + 2, j + 3) for j in 1:n]
        B[2, :] .= 2 .* B[1, :]
        X = [QQ((-1)^j * (i + j), big(2)^140 + i + 2j) for i in 1:n, j in 1:rhs]
        Y = B * X
        bad = copy(Y); bad[end, end] = 1
        for A in (B, sparse(B), view(B, :, :), transpose(sparse(transpose(B)))),
            R in (Y, sparse(Y), view(Y, :, :))
            FL._clear_fullcolumn_cache!()
            oldA, oldR = deepcopy(A), deepcopy(R)
            @test FL.solve_fullcolumn(A, R; backend=:nemo, cache=false) == X
            @test FL.solve_fullcolumn(A, R; backend=:nemo, cache=false, check_rhs=false) == X
            @test FL.solve_fullcolumn(A, view(R, :, 1); backend=:nemo, cache=false) == X[:, 1]
            @test size(FL.solve_fullcolumn(A, zeros(QQ, n+3, 0); backend=:nemo, cache=false)) == (n, 0)
            @test_throws ErrorException FL.solve_fullcolumn(A, bad; backend=:nemo, cache=false)
            @test FL.solve_fullcolumn(A, bad; backend=:nemo, cache=false, check_rhs=false) == X
            @test_throws DimensionMismatch FL.solve_fullcolumn(A, Y[2:end, :]; backend=:nemo, cache=false)
            @test isempty(FL._NEMO_FULLCOLUMN_FACTOR_CACHE_QQ)
            @test A == oldA && R == oldR
        end
        # Even a consistent or empty RHS cannot excuse deficient columns.
        deficient = hcat(B, B[:, 1])
        for check_rhs in (false, true), R in (Y, zeros(QQ, n+3, 0))
            @test_throws ErrorException FL.solve_fullcolumn(deficient, R; backend=:nemo, cache=false, check_rhs)
        end
    end
    for m in (0, 5), rhs in (0, 1, 3)
        B, Y = zeros(QQ, m, 0), zeros(QQ, m, rhs)
        @test FL.solve_fullcolumn(B, Y; backend=:nemo, cache=false) == zeros(QQ, 0, rhs)
        @test FL.solve_fullcolumn(B, zeros(QQ, m); backend=:nemo, cache=false) == QQ[]
        if m > 0 && rhs > 0
            @test_throws ErrorException FL.solve_fullcolumn(B, ones(QQ, m, rhs); backend=:nemo, cache=false)
            @test FL.solve_fullcolumn(B, ones(QQ, m, rhs); backend=:nemo, cache=false, check_rhs=false) == zeros(QQ, 0, rhs)
        end
    end
    @test_throws ErrorException FL.solve_fullcolumn(ones(QQ, 2, 3), zeros(QQ, 2, 0); backend=:nemo, cache=false)
    # Unusable modular probes must fall back to exact rank, never reject a
    # rationally independent matrix because its reductions lose rank.
    p = prod(BigInt.(FL.DEFAULT_MODULAR_PRIMES[1:4]))
    for a in (QQ(p), QQ(1, p))
        B = QQ[a 0; 0 a; a a]
        @test FL.solve_fullcolumn(B, B; backend=:nemo, cache=false) == Matrix{QQ}(I, 2, 2)
    end
    B = QQ[1 0; 0 1; 0 0]
    for check_rhs in (false, true)
        invalid = copy(B); invalid[1, 1] = QQ(1, 0)
        @test_throws ArgumentError FL.solve_fullcolumn(invalid, B; backend=:nemo, cache=false, check_rhs)
        @test_throws ArgumentError FL.solve_fullcolumn(B, invalid; backend=:nemo, cache=false, check_rhs)
    end
    Y = B * QQ[1 2; 3 4]
    FL._clear_fullcolumn_cache!()
    FL.solve_fullcolumn(B, Y; backend=:nemo, cache=true)
    cached = FL._NEMO_FULLCOLUMN_FACTOR_CACHE_QQ[B]
    @test FL.solve_fullcolumn(B, Y; backend=:nemo, cache=true) == QQ[1 2; 3 4]
    @test FL._NEMO_FULLCOLUMN_FACTOR_CACHE_QQ[B] === cached
    fac = FL.factor_fullcolumn(B; backend=:nemo, cache=false)
    @test FL.solve_fullcolumn(B, Y; factor=fac, cache=false) == QQ[1 2; 3 4]
    FL._clear_fullcolumn_cache!()
end

@testset "QQ one-shot routing preserves reuse and structure" begin
    field = CM.QQField()
    previous = FL._current_linalg_thresholds()
    enabled = FL._NEMO_ENABLED[]
    try
        FL._QQ_NEMO_DIRECT_MIN_COLS[] = 16
        for n in (15, 16, 24)
            # Strictly diagonally dominant square block certifies independence.
            B = [QQ(i==j ? n+1 : 1, i+1) for i in 1:n+3, j in 1:n]
            X = [QQ(i-j, i+j+1) for i in 1:n, j in 1:3]
            Y = B * X
            @test FL._choose_linalg_backend(B; op=:solve, cache=false) == (n<16 ? :julia_exact : :nemo)
            @test FL._choose_linalg_backend(B; op=:solve, cache=true) == :julia_exact
            @test FL._explain_backend_choice(B; op=:solve, cache=false).chosen_backend == (n<16 ? :julia_exact : :nemo)
            @test FL.solve_fullcolumn(B, Y; cache=false) == X
            @test FL.solve_fullcolumn(B, Y; cache=true) == X
            fac = FL.factor_fullcolumn(B; backend=:julia_exact, cache=false)
            @test FL.solve_fullcolumn(B, Y; factor=fac, cache=false) == X
            @test FL._choose_linalg_backend(B; op=:solve, factor=fac, cache=false) == :julia_exact
            FL._QQ_NEMO_DIRECT_MIN_COLS[] = typemax(Int)
            @test FL.solve_fullcolumn(B, Y; cache=false) == X
            @test FL._choose_linalg_backend(B; op=:solve, cache=false) == :julia_exact
            FL._QQ_NEMO_DIRECT_MIN_COLS[] = 16
            for A in (sparse(B), Matrix{QQ}(I,n,n), Diagonal(fill(one(QQ),n)),
                      vcat(Matrix{QQ}(I,n,n),B))
                @test !FL._dense_QQ_solve_candidate(A, FL._QQ_NEMO_DIRECT_MIN_COLS[])
            end
        end
        B = ones(QQ, 20, 16)
        FL._NEMO_ENABLED[] = false
        @test FL._choose_linalg_backend(B; op=:solve, cache=false) == :julia_exact
        FL._NEMO_ENABLED[] = enabled
        FL._QQ_NEMO_DIRECT_MIN_COLS[] = 23
        mktempdir() do dir
            path = joinpath(dir,"thresholds.toml")
            FL._save_linalg_thresholds!(;path)
            FL._QQ_NEMO_DIRECT_MIN_COLS[] = 99
            @test FL._load_linalg_thresholds!(;path)
            @test FL._QQ_NEMO_DIRECT_MIN_COLS[] == 23
        end
    finally
        FL._NEMO_ENABLED[] = enabled
        FL._apply_linalg_thresholds!(previous)
        FL._clear_fullcolumn_cache!()
    end
end

@testset "QQ factored solve product and certification oracles" begin
    field = CM.QQField()
    for n in (2, 9, 28), rhs in (1, 7)
        # Unit lower-bidiagonal minor, independent rational coefficients, and
        # an all-zero last row give a predetermined solution and a direct
        # inconsistency certificate. Large denominators exclude float shortcuts.
        B = zeros(QQ, n + 3, n)
        for j in 1:n
            B[j, j] = 1
            j < n && (B[j + 1, j] = QQ(j + 1, j + 3))
            B[n + 1, j] = QQ(2j - 5, 3j + 2)
            B[n + 2, j] = QQ((-1)^j * j, big(2)^150 + j)
        end
        X = [QQ(2i - 3j, i + 2j + 1) for i in 1:n, j in 1:rhs]
        Y = B * X
        bad = copy(Y); bad[end, end] = QQ(1, big(2)^180 + 3)
        beforeB, beforeY, beforeX = deepcopy(B), deepcopy(Y), deepcopy(X)
        for storage in (B, sparse(B), view(B, :, :), transpose(sparse(transpose(B))))
            for backend in (:julia_exact, :nemo)
                factor = FL.factor_fullcolumn(storage; backend=backend, cache=false)
                inverse_before = deepcopy(factor.payload.invB)
                FL._reset_conversion_counters!()
                @test FL.solve_fullcolumn(storage, Y; factor=factor) == X
                backend == :julia_exact && @test FL._conversion_counters().qq_to_nemo == 0
                @test FL.solve_fullcolumn(storage, Y; factor=factor) == X
                @test FL.solve_fullcolumn(storage, view(Y, :, 1); factor=factor) == X[:, 1]
                @test_throws ErrorException FL.solve_fullcolumn(storage, bad; factor=factor)
                @test_throws ErrorException FL.solve_fullcolumn(storage, bad[:, end]; factor=factor)
                @test factor.payload.invB == inverse_before
                @test FL.solve_fullcolumn(storage, Y; factor=factor) == X
                @test_throws ErrorException FL.solve_fullcolumn(
                    storage, Y; factor=factor,
                    backend=backend == :nemo ? :julia_exact : :nemo)
            end
            @test FL._verify_solveQQ(storage, X, Y)
            @test !FL._verify_solveQQ(storage, X, bad)
        end
        @test B == beforeB
        @test X == beforeX
        @test Y == beforeY
    end

    # Scratch arithmetic, if used by a kernel, must never alias input BigInts,
    # other output entries, or a factor reused by concurrent readers.
    B = QQ[1 0 0; 2 1 0; 0 3 1; 1 -1 2; 0 0 0]
    X = QQ[1//3 1//3; 2//5 2//5; -3//7 -3//7]
    Y = B * X
    for backend in (:julia_exact, :nemo)
        factor = FL.factor_fullcolumn(B; backend=backend, cache=false)
        results = fetch.([Threads.@spawn FL.solve_fullcolumn(B, Y; factor=factor)
                          for _ in 1:8])
        @test all(==(X), results)
        results[1][1, 1] = QQ(99)
        @test results[1][1, 2] == X[1, 2]
        @test all(==(X), results[2:end])
        @test FL.solve_fullcolumn(B, Y; factor=factor) == X
    end

    # Cache lifecycle is unchanged: no eager factor on a disabled cache, reuse
    # on repeated calls, and a new factor only after an explicit reset.
    FL._clear_fullcolumn_cache!()
    @test FL.solve_fullcolumn(B, Y; backend=:julia_exact, cache=false) == X
    @test !haskey(FL._FULLCOLUMN_FACTOR_CACHE, B)
    @test FL.solve_fullcolumn(B, Y; backend=:julia_exact, cache=true) == X
    cached = FL._FULLCOLUMN_FACTOR_CACHE[B]
    @test FL.solve_fullcolumn(B, Y; backend=:julia_exact, cache=true) == X
    @test FL._FULLCOLUMN_FACTOR_CACHE[B] === cached
    FL._clear_fullcolumn_cache!()
    @test !haskey(FL._FULLCOLUMN_FACTOR_CACHE, B)
    @test FL.solve_fullcolumn(B, Y; backend=:julia_exact, cache=true) == X
    @test FL._FULLCOLUMN_FACTOR_CACHE[B] !== cached
    FL._clear_fullcolumn_cache!()
end

@testset "QQ coordinate setup elimination oracles" begin
    field = CM.QQField()
    # Prescribe the RREF first, then mix its independent rows by an explicitly
    # invertible rational matrix. The expected result and nullspace therefore
    # do not depend on another elimination implementation.
    prescribed = Tuple{Matrix{QQ},Matrix{QQ},Vector{Int}}[]
    for (r, m, n, pivots) in ((1, 5, 6, [3]), (3, 7, 10, [2, 5, 7]),
                              (4, 4, 7, [1, 2, 4, 6]), (3, 3, 3, [1, 2, 3]),
                              (2, 6, 2, [1, 2]))
        R = zeros(QQ, r, n)
        free = setdiff(collect(1:n), pivots)
        for i in 1:r
            R[i, pivots[i]] = 1
            for j in free
                j > pivots[i] || continue
                denominator = i == 1 && j == last(free) ? big(2)^137 + 13 : big(i + j + 1)
                R[i, j] = QQ((-1)^(i + j) * (i + 2j), denominator)
            end
        end
        u = QQ[i for i in 1:r]
        v = QQ[1 // (i + 2) for i in 1:r]
        U = Matrix{QQ}(I, r, r) + u * transpose(v)
        Uinverse = Matrix{QQ}(I, r, r) - u * transpose(v) / (1 + dot(v, u))
        @test U * Uinverse == Matrix{QQ}(I, r, r)
        @test Uinverse * U == Matrix{QQ}(I, r, r)
        # A leading zero row forces a swap whenever there is an extra row.
        L = if m > r
            extra = QQ[(i + j) // (i + 2j + 1) for i in 1:(m-r-1), j in 1:r]
            vcat(zeros(QQ, 1, r), U[end:-1:1, :], extra * U)
        else
            U[end:-1:1, :]
        end
        push!(prescribed, (L * R, vcat(R, zeros(QQ, m-r, n)), pivots))
    end
    # Exact unit and negative-unit pivots, with nonzero free entries to the
    # left of a later pivot, exercise elimination above the pivot as well.
    push!(prescribed, (QQ[0 0 0 0 0; 0 0 0 1 -2; 0 -1 2 0 3],
                       QQ[0 1 -2 0 -3; 0 0 0 1 -2; 0 0 0 0 0], [2, 4]))
    for (m, n) in ((0, 0), (0, 4), (5, 0), (3, 5))
        push!(prescribed, (zeros(QQ, m, n), zeros(QQ, m, n), Int[]))
    end

    for (A, expected, pivots) in prescribed
        m, n = size(A)
        free = setdiff(collect(1:n), pivots)
        expected_kernel = zeros(QQ, n, length(free))
        for (j, column) in enumerate(free)
            expected_kernel[column, j] = 1
            for (i, pivot) in enumerate(pivots)
                expected_kernel[pivot, j] = -expected[i, column]
            end
        end
        before = deepcopy(A)
        for input in (A, view(A, :, :), transpose(copy(transpose(A))),
                      adjoint(copy(adjoint(A))), sparse(A), transpose(sparse(transpose(A))))
            saved = deepcopy(input)
            reduced, actual_pivots = FL._rrefQQ(input)
            @test Tuple(actual_pivots) == Tuple(pivots)
            @test reduced == expected
            @test FL._rrefQQ(input; pivots=false) == expected
            public_reduced, public_pivots = FL.rref(input; pivots=true, backend=:julia_exact)
            @test public_reduced == expected
            @test Tuple(public_pivots) == Tuple(pivots)
            @test FL.nullspace(input; backend=:julia_exact) == expected_kernel
            @test input * expected_kernel == zeros(QQ, m, length(free))
            @test Matrix(FL.colspace(input)) == A[:, pivots]
            @test input == saved
        end
        @test A == before
    end

    # The earliest independent rows are prescribed, including interspersed
    # zero/dependent rows. Dense column mixing changes neither their indices
    # nor the known inverse of the selected minor.
    for n in (1, 3, 7)
        u = QQ[i for i in 1:n]
        v = QQ[1 // (i + 3) for i in 1:n]
        U = Matrix{QQ}(I, n, n) + u * transpose(v)
        inverseU = Matrix{QQ}(I, n, n) - u * transpose(v) / (1 + dot(v, u))
        graph = zeros(QQ, 2n + 2, n)
        selected = collect(2:2:2n)
        for j in 1:n
            graph[2j, j] = 1
            graph[2j + 1, 1:j] = QQ[(i + j) // (i + 2j + 1) for i in 1:j]
        end
        graph[end, :] = QQ[(i + 1) // (2i + 3) for i in 1:n]
        rectangular = graph * U
        swap = reverse(collect(1:n))
        cases = ((rectangular, selected, inverseU),
                 (U, collect(1:n), inverseU),
                 (U[swap, :], collect(1:n), inverseU[:, swap]),
                 (Matrix{QQ}(I, n, n), collect(1:n), Matrix{QQ}(I, n, n)),
                 (-Matrix{QQ}(I, n, n), collect(1:n), -Matrix{QQ}(I, n, n)))
        for (B, rows, expected_inverse) in cases
            X = QQ[(i - 2j) // (i + j + 1) for i in 1:n, j in 1:3]
            Y = B * X
            beforeB, beforeY = deepcopy(B), deepcopy(Y)
            for input in (B, view(B, :, :), transpose(copy(transpose(B))),
                          adjoint(copy(adjoint(B))), sparse(B))
                factor = FL._factor_fullcolumnQQ(input)
                @test factor.rows == rows
                @test factor.invB == expected_inverse
                @test factor.invB * B[rows, :] == Matrix{QQ}(I, n, n)
                @test B[rows, :] * factor.invB == Matrix{QQ}(I, n, n)
                @test FL._solve_fullcolumnQQ(input, Y; factor=factor) == X
                @test FL._solve_fullcolumnQQ(input, view(Y, :, 2); factor=factor) == X[:, 2]
                @test FL._solve_fullcolumn_elimination(input, Y) == X
                @test size(FL._solve_fullcolumnQQ(input, zeros(QQ, size(B, 1), 0);
                                                 factor=factor)) == (n, 0)
                @test input == beforeB
                @test Y == beforeY
            end
        end
    end

    # Appending an identity can make an augmented matrix full row rank even
    # when the original square matrix is singular; the factor must still fail.
    for B in (QQ[1 2; 2 4], QQ[0 1; 0 0], QQ[0 0; 0 0],
              QQ[1 2 3; 0 1 2], QQ[1 2; 2 4; 3 6], zeros(QQ, 0, 3))
        for input in (B, sparse(B), view(B, :, :))
            saved = deepcopy(input)
            @test_throws ErrorException FL._factor_fullcolumnQQ(input)
            @test_throws ErrorException FL._solve_fullcolumn_elimination(input, zeros(QQ, size(B, 1), 1))
            @test input == saved
        end
    end
    for m in (0, 4)
        B = zeros(QQ, m, 0)
        factor = FL._factor_fullcolumnQQ(B)
        @test isempty(factor.rows)
        @test size(factor.invB) == (0, 0)
        @test size(FL._solve_fullcolumnQQ(B, zeros(QQ, m, 3); factor=factor)) == (0, 3)
        if m > 0
            invalid = zeros(QQ, m)
            invalid[end] = 1
            @test_throws ErrorException FL._solve_fullcolumnQQ(B, invalid; factor=factor)
        end
    end
    # Rational{BigInt} can represent +/-1//0, but these are not elements of QQ.
    # Skipping 0*x, x/x or pivot cancellation must not turn such inputs into
    # apparently valid field reductions, including nonfinite free entries.
    for sign in (-1, 1)
        infinity = QQ(sign, 0)
        @test !isfinite(infinity)
        for A in (fill(infinity, 1, 1), QQ[1 0; infinity 1], QQ[1 infinity],
                  QQ[0 1; 0 infinity], QQ[0 infinity; 0 1],
                  QQ[1 0; 0 1; 0 infinity])
            for input in (A, view(A, :, :), transpose(copy(transpose(A))))
                saved = deepcopy(input)
                @test_throws ArgumentError FL._rrefQQ(input)
                @test_throws ArgumentError FL.rref(input; backend=:julia_exact)
                @test_throws ArgumentError FL.rref(input; pivots=false, backend=:julia_exact)
                @test_throws ArgumentError FL._factor_fullcolumnQQ(input)
                @test_throws ArgumentError FL.factor_fullcolumn(
                    input; backend=:julia_exact, cache=false)
                @test input == saved
            end
        end
    end

end

@testset "Exact products preserve dense sparse and view arithmetic" begin
    FL = TamerOp.FieldLinAlg
    K = Rational{BigInt}
    rng = MersenneTwister(7091)
    for (m, k, n) in ((0, 3, 2), (3, 0, 2), (3, 2, 0), (1, 1, 1), (5, 7, 3), (32, 24, 16))
        A = K.(rand(rng, -9:9, m, k)) ./ K.(rand(rng, 1:7, m, k))
        B = K.(rand(rng, -9:9, k, n)) ./ K.(rand(rng, 1:7, k, n))
        expected = [sum((A[i,t]*B[t,j] for t in 1:k); init=zero(K)) for i in 1:m, j in 1:n]
        for a in (A, sparse(A), transpose(copy(transpose(A))), view(A, :, :)),
            b in (B, sparse(B), transpose(copy(transpose(B))), view(B, :, :))
            @test FL._matmul(a, b) == expected
            C = fill(K(37), m+2, n+2)
            dst = view(C, 2:m+1, 2:n+1)
            @test FL._matmul!(dst, a, b) === dst
            @test dst == expected
            @test all(==(K(37)), C[[1,end], :])
            @test all(==(K(37)), C[:, [1,end]])
        end
        n == 0 && continue
        @test FL._matmul(A, B[:,1]) == expected[:,1]
        v = fill(K(37), m)
        @test FL._matmul!(v, sparse(A), view(B,:,1)) === v
        @test v == expected[:,1]
    end
    A = K[1 0; 0 1]
    @test issparse(FL._matmul(sparse(A), sparse(A)))
    dst = fill(K(17), 2, 2)
    @test_throws DimensionMismatch FL._matmul!(dst, A, zeros(K,3,2))
    @test_throws DimensionMismatch FL._matmul!(dst, A, zeros(K,2,3))
    @test dst == fill(K(17),2,2)
    # Unit and zero columns, with large numerators and denominators.
    h = big(2)^129
    A = K[h//7 0; 1//h -3//5]
    @test FL._matmul(A, Matrix{K}(I,2,2)) == A
    @test iszero(FL._matmul(A, zeros(K,2,3)))
end

@testset "Exact products reject nonfinite coefficients behind zeros" begin
    FL = TamerOp.FieldLinAlg
    MD = TamerOp.Modules
    K = Rational{BigInt}
    field = TamerOp.CoreModules.QQField()
    invalid = reshape(K[1//0], 1, 1)
    z = zeros(K,1,1)
    for A in (invalid,sparse(invalid),view(invalid,:,:)), B in (z,sparse(z),view(z,:,:))
        dst = fill(K(37),1,1)
        @test_throws ArgumentError FL._matmul(A,B)
        @test_throws ArgumentError FL._matmul(B,A)
        @test_throws ArgumentError FL._matmul!(dst,A,B)
        @test dst == fill(K(37),1,1)
        @test_throws ArgumentError MD._coefficient_product_zero(A,B)
        @test_throws ArgumentError MD._coefficient_products_equal(A,B,B,B)
    end
    @test_throws ArgumentError FL._matmul(invalid,zeros(K,1))
    @test_throws ArgumentError FL._matmul(z,K[1//0])
    @test_throws ArgumentError FL._matmul(zeros(K,0,1),invalid)
    @test_throws ArgumentError FL._matmul(invalid,zeros(K,1,0))
    # Public complex validation must not accept a differential merely because
    # its neighbor is zero; infinity is not a rational coefficient.
    Q = TamerOp.FiniteFringe.FinitePoset(trues(1,1))
    M = MD.PModule{K}(Q,[1],Dict{Tuple{Int,Int},Matrix{K}}())
    bad = MD.PMorphism(M,M,[invalid])
    zero_map = MD.PMorphism(M,M,[z])
    @test_throws ArgumentError TamerOp.ModuleComplexes.ModuleCochainComplex(
        [M,M,M],[bad,zero_map];tmin=0,check=true)
end

@testset "Exact products preserve structured multiplication and storage" begin
    FL = TamerOp.FieldLinAlg
    K = Rational{BigInt}
    n = 24
    d = K[i//(i+1) for i in 1:n]
    A = K[(i-j)//(i+j) for i in 1:n,j in 1:n]
    dense = K[(i+2j)//(i+j+1) for i in 1:n,j in 1:3]
    structured = (Diagonal(d), Bidiagonal(d,d[1:end-1],:U),
        Tridiagonal(d[1:end-1],d,d[1:end-1]), SymTridiagonal(d,d[1:end-1]),
        UpperTriangular(A),LowerTriangular(A),UnitUpperTriangular(A),UnitLowerTriangular(A),
        Symmetric(A),Hermitian(A),transpose(sparse(A)),adjoint(sparse(A)))
    for S in structured
        oracle = Matrix(S)*dense
        @test FL._matmul(S,dense) == oracle
        @test FL._matmul(transpose(dense),S) == transpose(dense)*Matrix(S)
        out=similar(dense)
        @test FL._matmul!(out,S,dense) === out
        @test out == oracle
        @test FL._matmul(S,dense[:,1]) == oracle[:,1]
    end
    D = Diagonal(d)
    @test FL._matmul(D,D) isa Diagonal
    @test FL._matmul(D,D) == D*D
    @test issparse(FL._matmul(transpose(sparse(A)),sparse(A)))
    @test FL._matmul(A,sparse(d)) == A*d
    bad = Diagonal(K[1//0;d[2:end]])
    @test_throws ArgumentError FL._matmul(bad,zeros(K,n))
    @test_throws ArgumentError FL._matmul(transpose(sparse(bad)),zeros(K,n,2))
end
@testset "Sparse rational Hom echelon preserves canonical kernel" begin
    rng = MersenneTwister(719032)
    for (m,n) in ((0,0),(0,5),(5,0),(1,1),(7,11),(24,16),(32,40)), trial in 1:6
        A = QQ[rand(rng) < 0.65 ? 0 : BigInt(rand(rng,-9:9)) // BigInt(rand(rng,1:19)) for i in 1:m,j in 1:n]
        if trial > 3 && m > 0 && n > 0
            A .*= (BigInt(2)^79 + 13) // (BigInt(2)^89 + 31)
        end
        # Dense Gaussian reduction is independent of the integer streaming path.
        expected = FL.nullspace(A; backend=:julia_exact)
        for order in (collect(1:m), randperm(rng,m))
            reducer = FL._SparseQQEchelon(n)
            rows = FL._sparse_rows(sparse(A))
            originals = deepcopy(rows)
            for i in order
                FL._sparse_kernel_push!(reducer,rows[i])
            end
            actual = FL._nullspace_from_pivots(reducer,n)
            @test actual == expected
            @test all(iszero,A*actual)
            @test all(i->rows[i].idx == originals[i].idx && rows[i].val == originals[i].val,eachindex(rows))
            @test sort(reducer.pivot_cols) == collect(last(FL.rref(A;backend=:julia_exact)))
            @test_throws DimensionMismatch FL._nullspace_from_pivots(reducer,n+1)
        end
    end
    bad = FL.SparseRow{QQ}([1],[BigInt(1)//BigInt(0)])
    @test_throws ArgumentError FL._sparse_kernel_push!(FL._SparseQQEchelon(1),bad)
end

@testset "Native prime factors preserve checked solve contracts" begin
    for p in (5,101)
        field = CM.PrimeField(p); K = CM.coeff_type(field)
        B = K[1 2 0; 0 1 1; 1 3 1; 0 0 1; 2 4 0]
        X = K[1 0 2; 3 1 0; 2 3 1]; Y = B*X
        for storage in (B,sparse(B),view(B,:,:))
            fac = FL.native_factor(storage)
            @test FL._solve_fullcolumn_factor_fp(storage,fac,Y) == X
            @test FL._solve_fullcolumn_factor_fp(storage,fac,view(Y,:,2)) == X[:,2]
            @test FL._solve_fullcolumn_factor_fp(storage,fac,sparse(Y)) == X
            @test FL._solve_fullcolumn_factor_fp(storage,fac,zeros(K,5,0)) == zeros(K,3,0)
            bad = copy(Y);bad[5,2] += one(K)
            @test_throws ErrorException FL._solve_fullcolumn_factor_fp(storage,fac,bad)
            @test_throws DimensionMismatch FL._solve_fullcolumn_factor_fp(storage,fac,Y[1:4,:])
            @test FL._solve_fullcolumn_factor_fp(storage,fac,bad;check_rhs=false) == X
        end
        @test_throws ErrorException FL.native_factor(hcat(B,B[:,1]))
        @test_throws ErrorException FL.native_factor(zeros(K,3,3))
        @test_throws ErrorException FL.native_factor(zeros(K,2,3))
        for m in (0,4)
            Z = zeros(K,m,0);fac = FL.native_factor(Z)
            @test FL._solve_fullcolumn_factor_fp(Z,fac,zeros(K,m,3)) == zeros(K,0,3)
            if m > 0
                @test_throws ErrorException FL._solve_fullcolumn_factor_fp(Z,fac,ones(K,m))
            end
        end
    end
end

@testset "QQ forward pivot selection preserves ordered bases" begin
    rng = MersenneTwister(100101)
    # Leading zeros, a dependent column between pivots, and row swaps give a
    # known lexicographically first basis. Keep the original column vectors.
    A = QQ[0 0 0 2 6; 0 3 6 0 3; 0 0 0 0 0]
    @test FL.pivot_columns(A) == [2, 4]
    @test FL.colspace(A) == A[:, [2, 4]]
    for m in (0, 1, 3, 7), n in (0, 1, 4, 9), trial in 1:3
        A = [QQ(rand(rng, -5:5), big(2)^(trial == 3 ? 80 : 2) + rand(rng, 1:7))
             for i in 1:m, j in 1:n]
        n >= 3 && (A[:, 3] = 2 .* A[:, 1])
        before = deepcopy(A)
        expected = last(FL._rrefQQ(A))
        for B in (A, view(A, :, :), copy(transpose(copy(transpose(A)))))
            @test FL.pivot_columns(B) == collect(expected)
            @test FL.colspace(B) == A[:, collect(expected)]
        end
        @test A == before
        @test FL.pivot_columns(transpose(A)) == collect(last(FL._rrefQQ(transpose(A))))
    end
    B = QQ[0 0; 2 1; 4 2; 1 -1; 0 0]
    factor = FL._factor_fullcolumnQQ(B)
    @test factor.rows == [2, 4]
    @test factor.invB * B[factor.rows, :] == Matrix{QQ}(I, 2, 2)
    X = QQ[2//7 -3; 5//11 2]
    @test FL._solve_fullcolumnQQ(B, B * X; cache=false) == X
    @test_throws ErrorException FL._factor_fullcolumnQQ(B[:, [1, 1]])
    @test_throws ArgumentError FL.pivot_columns(reshape(QQ[1//0], 1, 1))
end

@testset "F2 packed factor application preserves checked coordinates" begin
    field = CM.F2(); K = CM.coeff_type(field)
    rng = MersenneTwister(100102)
    for n in (0, 1, 7, 65, 129), rhs in (0, 1, 8)
        # A nontrivial invertible minor crossing packed-word boundaries, one
        # dependent row, and a zero row with a known inconsistency witness.
        B = zeros(K, n + 2, n)
        for i in 1:n
            B[i, i] = one(K)
            i > 1 && (B[i, i-1] = one(K))
            B[n+1, i] = K(isodd(i))
        end
        X = K.(rand(rng, 0:1, n, rhs)); Y = B * X
        savedB, savedY = copy(B), copy(Y)
        for storage in (B, sparse(B), view(B, :, :))
            FL._clear_f2_fullcolumn_cache!()
            @test FL.solve_fullcolumn(storage, Y; cache=false) == X
            @test FL.solve_fullcolumn(storage, Y; cache=true) == X
            @test FL.solve_fullcolumn(storage, Y; cache=true) == X
            if rhs > 0
                @test FL.solve_fullcolumn(storage, Y[:, 1]; cache=false) == X[:, 1]
                bad = copy(Y); bad[end, end] = one(K)
                @test_throws ErrorException FL.solve_fullcolumn(storage, bad; cache=false)
                @test FL.solve_fullcolumn(storage, bad; cache=false, check_rhs=false) == X
            end
        end
        @test B == savedB && Y == savedY
    end
    FL._clear_f2_fullcolumn_cache!()
end

@testset "Selective dense rational Nemo routing preserves exact algebra" begin
    field = CM.QQField()
    saved_thresholds = FL._current_linalg_thresholds()
    saved_enabled = FL._NEMO_ENABLED[]
    try
        FL._NEMO_ENABLED[] = true
        FL._QQ_NEMO_FACTOR_MIN_COLS[] = 16
        FL._QQ_NEMO_PRODUCT_MIN_INNER[] = 16
        FL._QQ_NEMO_PRODUCT_MIN_WORK[] = 1024
        for n in (4, 15, 16)
            I_n = Matrix{QQ}(I, n, n)
            u = QQ[i for i in 1:n]; v = QQ[1//(i+2) for i in 1:n]
            U = I_n + u * transpose(v)
            inverseU = I_n - u * transpose(v) / (1 + dot(v,u))
            G = QQ[(i+2j)//(i+j+2) for i in 1:n,j in 1:n]
            B = vcat(I_n,G)*U
            X = QQ[(i-2j)//(i+j+1) for i in 1:n,j in 1:8]
            Y = B*X
            beforeB,beforeY = deepcopy(B),deepcopy(Y)
            for input in (B, view(B,collect(1:2n),:), transpose(copy(transpose(B))),
                          U, sparse(B))
                @test FL._use_nemo_QQ_factor(input) == (n>=16 && !issparse(input))
                for backend in (:auto,:nemo,:julia_exact)
                    FL._reset_conversion_counters!()
                    fac = FL._factor_fullcolumnQQ(input;backend)
                    @test fac.rows == collect(1:n)
                    @test fac.invB == inverseU
                    @test fac.invB isa Matrix{QQ}
                    expected_nemo = backend==:nemo || (backend==:auto && FL._use_nemo_QQ_factor(input))
                    @test (FL._conversion_counters().qq_to_nemo>0) == expected_nemo
                    @test FL._solve_fullcolumn_factorQQ(input,fac,input*X;backend=:auto) == X
                end
            end
            # Same factors/answers under public explicit backend choices.
            for backend in (:julia_exact,:nemo,:auto)
                FL._reset_conversion_counters!()
                fac = FL.factor_fullcolumn(B;backend,cache=false)
                expected = backend==:auto ? (FL._use_nemo_QQ_factor(B) ? :nemo : FL._choose_linalg_backend(B; op=:solve)) : backend
                @test FL.factor_backend(fac) == expected
                @test FL.solve_fullcolumn(B,Y;factor=fac,backend=expected) == X
                expected==:julia_exact && @test FL._conversion_counters().qq_to_nemo == 0
                bad=copy(Y);bad[end,1]+=1
                @test_throws ErrorException FL.solve_fullcolumn(B,bad;factor=fac)
            end
            for A in (U,view(B,collect(1:n),:),transpose(U))
                for backend in (:auto,:nemo,:julia_exact)
                    FL._reset_conversion_counters!()
                    C=fill(QQ(-1),n,8)
                    @test FL._mulQQ!(C,A,X;backend) === C
                    @test C == A*X
                    expected_nemo = backend==:nemo || (backend==:auto && FL._use_nemo_QQ_product(A,X))
                    @test (FL._conversion_counters().qq_to_nemo>0) == expected_nemo
                end
            end
            @test !FL._use_nemo_QQ_factor(I_n)
            @test !FL._use_nemo_QQ_product(I_n,X)
            @test !FL._use_nemo_QQ_product(U,X[:,1])
            @test B==beforeB && Y==beforeY
        end
        n=16;A=QQ[(i+2j)//(i+j+1) for i in 1:n,j in 1:n];X=ones(QQ,n,8)
        for input in (sparse(A), transpose(sparse(A)), view(sparse(A),:,:),
                      Diagonal(ones(QQ,n)),UpperTriangular(A),Symmetric(A))
            @test !FL._use_nemo_QQ_factor(input)
            @test !FL._use_nemo_QQ_product(input,X)
            FL._reset_conversion_counters!()
            @test FL._matmul(input,X) == input*X
            @test FL._conversion_counters().qq_to_nemo==0
        end
        for backend in (:auto,:nemo,:julia_exact)
            invalid=copy(A);invalid[end,end]=QQ(1,0);dest=fill(QQ(-2),n,8)
            @test_throws ArgumentError FL._mulQQ!(dest,invalid,X;backend)
            @test dest==fill(QQ(-2),n,8)
            @test_throws ArgumentError FL._factor_fullcolumnQQ(invalid;backend)
            @test_throws ErrorException FL._factor_fullcolumnQQ(ones(QQ,n,n);backend)
            @test_throws DimensionMismatch FL._mulQQ!(dest,A,X[1:end-1,:];backend)
            @test_throws DimensionMismatch FL._mulQQ!(zeros(QQ,n,7),A,X;backend)
            @test FL._mulQQ(zeros(QQ,3,0),zeros(QQ,0,2);backend)==zeros(QQ,3,2)
            @test FL._mulQQ(zeros(QQ,0,3),zeros(QQ,3,2);backend)==zeros(QQ,0,2)
            @test size(FL._factor_fullcolumnQQ(zeros(QQ,3,0);backend).invB)==(0,0)
        end
        @test_throws ArgumentError FL._mulQQ(A,X;backend=:invalid)
        @test_throws ArgumentError FL._factor_fullcolumnQQ(A;backend=:invalid)
        FL._NEMO_ENABLED[]=false
        @test !FL._use_nemo_QQ_factor(A)
        @test !FL._use_nemo_QQ_product(A,X)
        FL._reset_conversion_counters!()
        @test FL._mulQQ(A,X)==A*X
        @test FL._conversion_counters().qq_to_nemo==0
        FL._NEMO_ENABLED[]=true
        beforeA,beforeX=deepcopy(A),deepcopy(X)
        answers=fetch.([Threads.@spawn FL._mulQQ(A,X) for _ in 1:8])
        @test all(==(A*X),answers)
        @test A==beforeA && X==beforeX
        # Threshold changes roundtrip through the existing persistence surface.
        mktempdir() do dir
            path=joinpath(dir,"thresholds.toml")
            FL._QQ_NEMO_FACTOR_MIN_COLS[]=17
            FL._QQ_NEMO_PRODUCT_MIN_INNER[]=18
            FL._QQ_NEMO_PRODUCT_MIN_WORK[]=2048
            FL._save_linalg_thresholds!(;path)
            FL._QQ_NEMO_FACTOR_MIN_COLS[]=99
            @test FL._load_linalg_thresholds!(;path)
            @test FL._QQ_NEMO_FACTOR_MIN_COLS[]==17
            @test FL._QQ_NEMO_PRODUCT_MIN_INNER[]==18
            @test FL._QQ_NEMO_PRODUCT_MIN_WORK[]==2048
            @test !FL._use_nemo_QQ_factor(A)
            @test !FL._use_nemo_QQ_product(A,X)
        end
    finally
        FL._apply_linalg_thresholds!(saved_thresholds)
        FL._NEMO_ENABLED[]=saved_enabled
        FL._clear_fullcolumn_cache!()
    end
end

@testset "Dense rational routing retains nonconsecutive selected rows" begin
    n=16;I_n=Matrix{QQ}(I,n,n)
    u=QQ[i for i in 1:n];v=QQ[1//(i+2) for i in 1:n]
    U=I_n+u*transpose(v);inverseU=I_n-u*transpose(v)/(1+dot(v,u))
    B=zeros(QQ,2n+2,n);rows=collect(2:2:2n)
    B[rows,:]=U
    for j in 1:n
        B[2j+1,:]=U[j,:] # Repeats the preceding independent row.
    end
    B[end,:]=vec(sum(U;dims=1))
    X=QQ[(i-2j)//(i+j+1) for i in 1:n,j in 1:4];Y=B*X
    for backend in (:julia_exact,:nemo,:auto)
        fac=FL._factor_fullcolumnQQ(B;backend)
        @test fac.rows==rows
        @test fac.invB==inverseU
        @test FL._solve_fullcolumn_factorQQ(B,fac,Y;backend)==X
        invalid=copy(Y);invalid[1,1]=1
        @test_throws ErrorException FL._solve_fullcolumn_factorQQ(B,fac,invalid;backend)
    end
    for build in (CC.HomologyData,CC.CohomologyData)
        H=build(1, CC._cycle_quotient(copy(B),B[:,2:2:n]))
        @test CC.coordinates(H,Y)==X[1:2:n,:]
        @test H.quotient.choice.checked.rows==rows
        @test CC.basis(H)==B[:,1:2:n]
        invalid=copy(Y);invalid[1,1]=1
        @test_throws ErrorException CC.coordinates(H,invalid)
    end
    canonical=vcat(I_n,QQ[(i+2j)//(i+j+2) for i in 1:n,j in 1:n])
    @test !FL._use_nemo_QQ_factor(canonical)
    FL._reset_conversion_counters!()
    fac=FL._factor_fullcolumnQQ(canonical;backend=:auto)
    @test fac.invB==I_n
    @test FL._conversion_counters().qq_to_nemo==0
    FL._clear_fullcolumn_cache!()
end

@testset "Dense certificates and leading minors preserve exact solutions" begin
    saved = FL._current_linalg_thresholds()
    enabled = FL._NEMO_ENABLED[]
    field = CM.QQField()
    try
        FL._NEMO_ENABLED[] = true
        FL._QQ_NEMO_FACTOR_MIN_COLS[] = 16
        FL._QQ_NEMO_PRODUCT_MIN_INNER[] = 16
        FL._QQ_NEMO_PRODUCT_MIN_WORK[] = 1024
        for n in (4, 15, 16)
            eye = Matrix{QQ}(I,n,n)
            u = QQ[i for i in 1:n]; v = QQ[1//(i+2) for i in 1:n]
            U = eye + u*transpose(v)
            inverseU = eye - u*transpose(v)/(1+dot(v,u))
            graph = QQ[(i+2j)//(i+j+3) for i in 1:n,j in 1:n]
            full = vcat(U,graph*U)
            # All rows of the leading block are dense, but the last repeats
            # the first. Full column rank is recovered by the following row.
            singular_leading = vcat(U[1:n-1,:],U[1:1,:],U[n:n,:],graph*U)
            @test full[1:n,:]*inverseU == eye
            for (B,rows) in ((full,collect(1:n)),
                             (singular_leading,vcat(collect(1:n-1),n+1)))
                @test FL._use_nemo_QQ_factor(B) == (n==16)
                X = QQ[(i-2j)//(i+j+1) for i in 1:n,j in 1:32]
                Y = B*X
                before = deepcopy((B,X,Y))
                for backend in (:auto,:julia_exact,:nemo)
                    fac = FL._factor_fullcolumnQQ(B;backend)
                    @test fac.rows == rows
                    @test fac.invB == inverseU
                    @test FL._solve_fullcolumn_factorQQ(B,fac,Y;backend) == X
                    @test FL._solve_fullcolumn_factorQQ(B,fac,Y[:,3];backend) == X[:,3]
                    for row in (1,size(B,1)), col in (1,size(Y,2))
                        bad = copy(Y); bad[row,col] += 1
                        @test !FL._verify_solveQQ(B,X,bad;backend)
                        @test_throws ErrorException FL._solve_fullcolumn_factorQQ(B,fac,bad;backend)
                    end
                    # Public solver, both stored-factor and uncached routes.
                    nativefac = FL.factor_fullcolumn(B;backend,cache=false)
                    @test FL.solve_fullcolumn(B,Y;factor=nativefac,backend) == X
                    @test FL.solve_fullcolumn(B,Y;cache=false,backend) == X
                    @test !FL._verify_solveQQ(B,X,Y[:,1:1];backend)
                    @test !FL._verify_solveQQ(B,X[:,1],Y[:,1:1];backend)
                    @test !FL._verify_solveQQ(B,X[:,1:1],Y[:,1];backend)
                end
                for input in (B,view(B,collect(1:size(B,1)),:),transpose(copy(transpose(B))),
                              sparse(B),transpose(sparse(transpose(B))))
                    @test FL._verify_solveQQ(input,X,Y)
                    @test !FL._verify_solveQQ(input,X,Y[1:end-1,:])
                    @test !FL._verify_solveQQ(input,X[1:end-1,:],Y)
                    @test FL._verify_solveQQ(input,zeros(QQ,n,0),zeros(QQ,size(B,1),0))
                    FL._reset_conversion_counters!()
                    @test FL._verify_solveQQ(input,X,Y;backend=:julia_exact)
                    @test FL._conversion_counters().qq_to_nemo == 0
                end
                FL._reset_conversion_counters!()
                @test FL._verify_solveQQ(B,X,Y)
                @test (FL._conversion_counters().qq_to_nemo>0) == (n==16)
                FL._NEMO_ENABLED[] = false
                FL._reset_conversion_counters!()
                @test FL._verify_solveQQ(B,X,Y)
                @test FL._conversion_counters().qq_to_nemo == 0
                FL._NEMO_ENABLED[] = true
                @test all(fetch.([Threads.@spawn FL._verify_solveQQ(B,X,Y) for _ in 1:8]))
                factors = fetch.([Threads.@spawn FL._factor_fullcolumn_nemoQQ(B) for _ in 1:8])
                @test all(f->f.rows==rows && FL._from_fmpq_mat(f.invB)==inverseU,factors)
                @test (B,X,Y) == before
            end
            for B in (ones(QQ,2n,n),U[1:n-1,:])
                @test_throws ErrorException FL._factor_fullcolumn_nemoQQ(B)
            end
            X = ones(QQ,n,32)
            for B in (eye,Diagonal(ones(QQ,n)),sparse(eye))
                FL._reset_conversion_counters!()
                @test FL._verify_solveQQ(B,X,X)
                @test FL._conversion_counters().qq_to_nemo == 0
            end
        end
        @test FL._verify_solveQQ(zeros(QQ,3,0),zeros(QQ,0,4),zeros(QQ,3,4))
        @test !FL._verify_solveQQ(zeros(QQ,3,0),zeros(QQ,0,4),ones(QQ,3,4))
        @test FL._verify_solveQQ(zeros(QQ,0,16),ones(QQ,16,4),zeros(QQ,0,4))
        for B in (ones(QQ,2,1),sparse(ones(QQ,2,1))), X in (ones(QQ,1),ones(QQ,1,4))
            @test_throws ArgumentError FL._verify_solveQQ(B,X,B*X;backend=:invalid)
        end
    finally
        FL._apply_linalg_thresholds!(saved)
        FL._NEMO_ENABLED[] = enabled
        FL._clear_fullcolumn_cache!()
    end
end

@testset "A49 rational nullspace basis has prescribed free coordinates" begin
    field=CM.QQField();K=CM.coeff_type(field);m=8;nfree=12
    for dense in (false,true)
        R=[dense || mod(i+2j,7)==0 ? CM.coerce(field,(i+1)//(j+1)) : zero(K)
           for i=1:m,j=1:nfree]
        A=hcat(CM.eye(field,m),R)
        expected=vcat(-R,CM.eye(field,nfree))
        for input in (A,transpose(permutedims(A)),sparse(A))
            N = FL.nullspace(input; backend=:julia_exact)
            @test N==expected
            @test input*N==zeros(K,m,nfree)
            # The identity block in the free coordinates proves independence.
            @test N[m+1:end,:]==CM.eye(field,nfree)
        end
        @test A*FL.nullspace(A)==zeros(K,m,nfree)
    end
    @test FL.nullspace(CM.eye(field, m); backend=:julia_exact) == zeros(K, m, 0)
    @test FL.nullspace(zeros(K, 0, nfree); backend=:julia_exact) == CM.eye(field, nfree)
end
