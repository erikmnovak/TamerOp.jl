# Shared fields, owner aliases and fixtures are provided by test/prelude.jl.

# Build an endomorphism of M that is the identity everywhere except at vertex u,
# where it is replaced by the matrix A (assumes A has size M.dims[u] x M.dims[u]).
function endo_at_vertex(M::MD.PModule{K}, u::Int, A::AbstractMatrix{K}) where {K}
    comps = Vector{Matrix{K}}(undef, M.Q.n)
    for v in 1:M.Q.n
        dv = M.dims[v]
        comps[v] = CM.eye(M.field, dv)
    end
    comps[u] = Matrix{K}(A)
    return MD.PMorphism(M, M, comps)
end

# Compose morphisms fiberwise: (g o f)_u = g_u * f_u.
function compose_morphism(g::MD.PMorphism{K}, f::MD.PMorphism{K}) where {K}
    @assert f.cod === g.dom
    n = f.dom.Q.n
    comps = [g.comps[u] * f.comps[u] for u in 1:n]
    return MD.PMorphism(f.dom, g.cod, comps)
end

# Scalar endomorphism s*id on each fiber.
function scalar_endo(M::MD.PModule{K}, s::K) where {K}
    comps = Vector{Matrix{K}}(undef, M.Q.n)
    for u in 1:M.Q.n
        d = M.dims[u]
        comps[u] = d == 0 ? CM.zeros(M.field, 0, 0) : s .* CM.eye(M.field, d)
    end
    return MD.PMorphism(M, M, comps)
end

# Helper: build a chain-poset module with a single cover edge map.
# We intentionally keep this tiny; it is enough to test connecting morphisms by hand.
function _chain_module(P, dims::Vector{Int}, edge_map::AbstractMatrix{K}, field::CM.AbstractCoeffField) where {K}
    CM.coeff_type(field) == K || error("_chain_module: coeff_type(field) != eltype(edge_map)")
    edges = FF.cover_edges(P)
    D = Dict{Tuple{Int, Int}, Matrix{K}}()
    for (u, v) in edges
        D[(u, v)] = CM.zeros(field, dims[v], dims[u])
    end
    @assert length(edges) == 1
    D[first(edges)] = edge_map
    return MD.PModule{K}(P, dims, D)
end

@testset "A74 rationally transported Tor products and natural maps" begin
    # This is the dual-number DGA C0=<u,v>, C1=<h,z>, d(h)=v,
    # d(z)=0, v^2=0, vh=hv=z, and C1*C1=0. Rational changes of basis
    # make its nonzero differential dense and nonintegral while retaining a
    # known one-dimensional H0 and H1.
    fieldQ = CM.QQField()
    B0 = QQ[1 1//3; 1//4 1]
    B1 = QQ[1 1//5; 1//7 1]
    D = B0 * QQ[0 0; 1 0] * inv(B1)
    P = chain_poset(2)
    Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)))
    RQ = _chain_module(Pop, [0, 1], zeros(QQ, 0, 1), fieldQ)
    LQ = _chain_module(P, [2, 2], D, fieldQ)
    options = OPT.DerivedFunctorOptions(maxdeg=2, model=:first)
    TQ = DF.Tor(RQ, LQ, options)
    @test [DF.dim(TQ, s) for s in 0:2] == [1, 1, 0]
    # The simple right-module resolution can choose either orientation.
    # Determine it once over QQ and retain exactly the same chain coordinates.
    pivot = findfirst(x -> !iszero(x), D)
    sign = TQ.bd[1][pivot] / D[pivot]
    @test sign in (QQ(-1), QQ(1))
    bases = (B0, sign .* B1)
    dual_product = QQ[1 0 0 0; 0 1 1 0]
    productsQ = Dict((p, q) => sparse(bases[p+q+1] * dual_product *
        kron(inv(bases[p+1]), inv(bases[q+1]))) for (p, q) in ((0, 0), (0, 1), (1, 0)))
    u, v, h, z = B0[:, 1], B0[:, 2], bases[2][:, 1], bases[2][:, 2]
    AQ = DF.TorAlgebra(TQ; mu_chain=productsQ, unit_coords=DF.coordinates(TQ, 0, u))
    @test FL.rank(D) == 1
    unit_class = DF.coordinates(TQ, 0, u)
    positive_class = DF.coordinates(TQ, 1, z)
    @test DF.check_tor_algebra(AQ; algebraic=true).valid
    @test TQ.bd[1] * h == v
    @test TQ.bd[1] * z == zeros(QQ, 2)
    @test one(AQ).coords == unit_class
    for (p, q) in ((0, 0), (0, 1), (1, 0))
        x = p == 0 ? unit_class : positive_class
        y = q == 0 ? unit_class : positive_class
        expected = p + q == 0 ? unit_class : positive_class
        @test DF.multiply(AQ, DF.element(AQ, p, x), DF.element(AQ, q, y)).coords == expected
    end

    # The two nonzero terms in the odd degree Leibniz rule cancel.
    left_term = productsQ[(0, 1)] * kron(v, h)
    right_term = productsQ[(1, 0)] * kron(h, v)
    @test left_term == z
    @test right_term == z
    @test left_term - right_term == zeros(QQ, 2)
    for alpha in QQ[0, 1//3, -2//5], beta in QQ[0, 2//7, -1//2]
        changed = productsQ[(0, 0)] * kron(u + alpha*v, u + beta*v)
        @test DF.coordinates(TQ, 0, changed) == unit_class
    end

    for a in QQ[0, 2//3, -3//2]
        G0 = bases[1] * QQ[1 0; 0 a] * inv(bases[1])
        G1 = bases[2] * QQ[a 0; 0 a*a] * inv(bases[2])
        @test G0 * TQ.bd[1] == TQ.bd[1] * G1
        fQ = MD.PMorphism(LQ, LQ, [G1, G0])
        mapsQ = [DF.tor_map_second(TQ, TQ, fQ; s) for s in 0:1]
        @test mapsQ[1] == ones(QQ, 1, 1)
        @test mapsQ[2] == fill(a*a, 1, 1)
        @test mapsQ[1] * one(AQ).coords == one(AQ).coords
        for (p, q) in ((0, 0), (0, 1), (1, 0))
            product = DF.multiplication_matrix(AQ, p, q)
            @test mapsQ[p+q+1] * product == product * kron(mapsQ[p+1], mapsQ[q+1])
        end
    end
end


# A matrix wrapper supplies real yield/nesting/error points inside composition,
# without adding a production-only test hook to the algebra kernels.
struct _A10CallbackMatrix{K,F} <: AbstractMatrix{K}
    data::Matrix{K}
    callback::F
end
Base.size(A::_A10CallbackMatrix) = size(A.data)
Base.getindex(A::_A10CallbackMatrix, i::Int, j::Int) = (A.callback(); A.data[i, j])

function _a10_callback_morphism(M::MD.PModule{K}, matrices, callback) where {K}
    blocks = [_A10CallbackMatrix(Matrix(A), callback) for A in matrices]
    return MD.PMorphism{K,eltype(blocks)}(M, M, blocks)
end

function _a10_spawn(f, job::Int)
    if iseven(job) && Base.Threads.nthreads(:interactive) > 0
        return Base.Threads.@spawn :interactive f()
    end
    return Base.Threads.@spawn :default f()
end

@testset "A10 Hom leases isolate concurrent, nested and failing calls" begin
    functor = DF.Functoriality
    old_plan = functor._FUNCTORIALITY_USE_HOM_BASIS_SOLVE_PLAN_CACHE[]
    old_scratch = functor._FUNCTORIALITY_USE_HOM_SOLVE_WORKSPACE_CACHE[]
    try
        with_fields(FIELDS_FULL) do field
            K = CM.coeff_type(field)
            P = chain_poset(1)
            M = MD.PModule{K}(P, [2], Dict{Tuple{Int,Int},Matrix{K}}())
            cache = DF.HomSystemCache(K)
            # Tensor/complex consumers attach their memo stores to this owner
            # through weak keys; distinct empty caches must retain identities.
            weak_owners = WeakKeyDict{Any,Int}(cache => 1)
            other_cache = DF.HomSystemCache(K)
            weak_owners[other_cache] = 2
            @test weak_owners[cache] == 1
            @test weak_owners[other_cache] == 2
            @test length(weak_owners) == 2
            H = DF.hom_with_cache(M, M; cache=cache)
            @test DF.dim(H) == 4
            I2 = CM.eye(field, 2)
            values = [K[1 CM.coerce(field, j); CM.coerce(field, j + 1) 1] for j in 1:12]
            # Column vectorization gives vec(X*A)=(A^T tensor I)vec(X)
            # and vec(A*X)=(I tensor A)vec(X), independently of Hom basis choice.
            for (use_plan, use_scratch) in ((true, true), (false, true), (false, false))
                functor._FUNCTORIALITY_USE_HOM_BASIS_SOLVE_PLAN_CACHE[] = use_plan
                functor._FUNCTORIALITY_USE_HOM_SOLVE_WORKSPACE_CACHE[] = use_scratch
                functor._clear_functoriality_caches!()
                DF.clear_hom_system_cache!(cache)
                tasks = [_a10_spawn(j) do
                    A = values[j]
                    f = _a10_callback_morphism(M, [A], yield)
                    pre = DF.precompose_matrix_cached(H, H, f; cache=cache)
                    post = DF.postcompose_matrix_cached(H, H, f; cache=cache)
                    # Repeated hits must preserve the same cached result.
                    @assert DF.precompose_matrix_cached(H, H, f; cache=cache) === pre
                    @assert DF.postcompose_matrix_cached(H, H, f; cache=cache) === post
                    (pre, post)
                end for j in eachindex(values)]
                results = fetch.(tasks)
                for (j, (pre, post)) in enumerate(results)
                    @test H.basis_matrix * pre == kron(transpose(values[j]), I2) * H.basis_matrix
                    @test H.basis_matrix * post == kron(I2, values[j]) * H.basis_matrix
                end
            end

            functor._FUNCTORIALITY_USE_HOM_BASIS_SOLVE_PLAN_CACHE[] = true
            functor._FUNCTORIALITY_USE_HOM_SOLVE_WORKSPACE_CACHE[] = true
            functor._clear_functoriality_caches!()
            outer = values[1]
            inner = MD.PMorphism(M, M, [values[2]])
            for induce in (functor._precompose_matrix, functor._postcompose_matrix)
                expected = induce(H, H, MD.PMorphism(M, M, [outer]))
                entered = Ref(false)
                nested_value = Ref{Matrix{K}}()
                function nested()
                    if !entered[]
                        entered[] = true
                        nested_value[] = induce(H, H, inner)
                    end
                    yield()
                end
                nested_map = _a10_callback_morphism(M, [outer], nested)
                @test induce(H, H, nested_map) == expected
                @test nested_value[] == induce(H, H, inner)
                # The failing invocation has already leased and initialized its
                # RHS. Both exceptional and normal exits must return that lease.
                failure = _a10_callback_morphism(M, [outer], () -> error("A10 injected coefficient failure"))
                pool = functor._hom_solve_workspace_entry(H)
                before = (length(pool.pre), length(pool.post))
                @test_throws ErrorException induce(H, H, failure)
                @test (length(pool.pre), length(pool.post)) == before
                @test induce(H, H, inner) == induce(H, H, inner)
                @test expected == induce(H, H, MD.PMorphism(M, M, [outer]))
            end

            # A live lease remains private across clear; returning it does not
            # attach it to the fresh pool. Nested acquisition cannot alias it.
            for W in (functor._PrecomposeWorkspace{K}, functor._PostcomposeWorkspace{K})
                functor._with_hom_workspace(H, W) do held
                    held.rhs = fill(one(K), 3, 3)
                    functor._clear_functoriality_caches!()
                    functor._with_hom_workspace(H, W) do nested
                        @test nested !== held
                        nested.rhs = zeros(K, 3, 3)
                        yield()
                        @test held.rhs == fill(one(K), 3, 3)
                    end
                    pool = functor._hom_solve_workspace_entry(H)
                    @test all(ws -> ws !== held, functor._hom_idle_workspaces(pool, W))
                end
            end
            @test fieldnames(typeof(functor._hom_solve_plan_entry(H))) == (:plan,)
            DF.clear_hom_system_cache!(cache)
            @test isempty(cache.hom) && isempty(cache.precompose) && isempty(cache.postcompose)
            rebuilt = DF.hom_with_cache(M, M; cache=cache)
            @test rebuilt !== H
            @test DF.hom_with_cache(M, M; cache=cache) === rebuilt
        end
    finally
        functor._FUNCTORIALITY_USE_HOM_BASIS_SOLVE_PLAN_CACHE[] = old_plan
        functor._FUNCTORIALITY_USE_HOM_SOLVE_WORKSPACE_CACHE[] = old_scratch
        functor._clear_functoriality_caches!()
    end
end

@testset "A10 derived caches reject recycled identity and pattern keys" begin
    F = DF.Functoriality
    try
        with_fields(FIELDS_FULL) do field
            F._clear_functoriality_caches!()
            K = CM.coeff_type(field)
            P = chain_poset(1)
            M = MD.PModule{K}(P, [2], Dict{Tuple{Int,Int},Matrix{K}}())
            cache = DF.HomSystemCache(K)
            H = DF.hom_with_cache(M, M; cache=cache)
            identity = CM.eye(field, 2)
            swap = K[0 1; 1 0]
            f = MD.PMorphism(M, M, [identity])
            g = MD.PMorphism(M, M, [swap])
            # Simulate an object-ID collision by putting the old live entry
            # under the new key. No garbage-collector timing is involved.
            for (store, action, expected) in
                ((cache.precompose, DF.precompose_matrix_cached, kron(transpose(swap), identity)),
                 (cache.postcompose, DF.postcompose_matrix_cached, kron(identity, swap)))
                action(H, H, f; cache=cache)
                store[DF._cache_key3(H, H, g)] = store[DF._cache_key3(H, H, f)]
                actual = action(H, H, g; cache=cache)
                @test H.basis_matrix * actual == expected * H.basis_matrix
                @test action(H, H, g; cache=cache) === actual
                @test store[DF._cache_key3(H, H, g)].value === actual
            end
            # Replacing a basis leaves the HomSpace object's identity intact,
            # but changes the coordinate matrix that the cache must return.
            H.basis_matrix = H.basis_matrix[:, [2,1,3,4]]
            actual = DF.precompose_matrix_cached(H, H, g; cache=cache)
            @test H.basis_matrix * actual == kron(transpose(swap), identity) * H.basis_matrix

            bases, offsets = [1,1], [0,2,4]
            ca, cb = sparse(identity), sparse(swap)
            tensor(coeff; gens=bases) = DF.ExtTorSpaces._tensor_on_projectives(
                M, gens, gens, offsets, offsets, coeff; cache=cache)
            @test tensor(ca) == kron(identity, identity)
            tensor_key_a = map(objectid, (M, bases, bases, offsets, offsets, ca))
            # A collision must not return a map from another owner.
            for gens in (bases, copy(bases))
                tensor_key_b = map(objectid, (M, gens, gens, offsets, offsets, cb))
                store = cache.tensor
                store[tensor_key_b] = store[tensor_key_a]
                result = tensor(cb; gens=gens)
                @test result == kron(swap, identity)
                @test tensor(cb; gens=gens) === result
            end
            # A stored zero must never request a structure map.
            explicit_zero = copy(ca)
            explicit_zero.nzval[1] = zero(K)
            @test tensor(explicit_zero) == kron(Matrix(explicit_zero), identity)
            # Distinct coefficient matrices can have the same sparsity
            # pattern but different scales.
            @test tensor(-cb) == kron(-swap, identity)
            # Immutable module wrappers may be reboxed at every function call.
            # Force collection while their mutable storage remains live: a hit
            # must keep returning the already-published matrix, not rebuild it.
            pre_gc = DF.precompose_matrix_cached(H, H, g; cache=cache)
            post_gc = DF.postcompose_matrix_cached(H, H, g; cache=cache)
            tensor_gc = tensor(cb)
            GC.@preserve M H g cb bases offsets begin
                GC.gc(true)
                @test DF.precompose_matrix_cached(H, H, g; cache=cache) === pre_gc
                @test DF.postcompose_matrix_cached(H, H, g; cache=cache) === post_gc
                @test tensor(cb) === tensor_gc
            end
            module_entry = DF._identity_cache_entry((M,), nothing, nothing)
            other_poset = chain_poset(1)
            changed_fields = map(fieldnames(typeof(M))) do name
                name === :Q ? other_poset : getfield(M, name)
            end
            changed_poset_module = typeof(M)(changed_fields...)
            @test changed_poset_module.map_compose === M.map_compose
            @test !DF._identity_cache_matches(module_entry, (changed_poset_module,))
            # Matrix views are also immutable and share a parent; their exact
            # view identity, not just the parent's identity, distinguishes maps.
            parent = K[1 0 0 1; 0 1 1 0]
            left_view = @view parent[:,1:2]
            right_view = @view parent[:,3:4]
            left_tensor, right_tensor = tensor(left_view), tensor(right_view)
            @test left_tensor == kron(identity, identity)
            @test right_tensor == kron(swap, identity)
            GC.@preserve M parent left_view right_view begin
                GC.gc(true)
                @test tensor(left_view) === left_tensor
                @test tensor(right_view) === right_tensor
            end
            DF.clear_hom_system_cache!(cache)
            @test isempty(cache.precompose) && isempty(cache.postcompose)
            @test isempty(cache.tensor)
        end
    finally
        F._clear_functoriality_caches!()
    end
end

@testset "Injective Ext cochains agree with general Hom and pointwise duality" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        P = diamond_poset()
        A, B = K[1 2 0; 0 1 1], K[1 1]
        M = MD.PModule{K}(P, [3, 2, 2, 1], Dict((1,2)=>A, (1,3)=>A, (2,4)=>B, (3,4)=>B))
        ns = [0, 0, 0, 2]
        N = MD.PModule{K}(P, ns, Dict((u,v)=>zeros(K, ns[v], ns[u]) for (u,v) in FF.cover_edges(P)))
        R = DF.injective_resolution(N, OPT.ResolutionOptions(maxlen=3))
        E = DF.ExtInjective(M, R; maxdeg=2, threads=true)
        Q = FF.opposite_poset(P)
        D = DF.Ext(MD.pointwise_dual(R; opposite=Q), MD.pointwise_dual(M; opposite=Q);
                   maxdeg=2, threads=false)
        @test [DF.dim(E, t) for t in 0:2] == [0, 2, 2]
        @test E.complex.d == D.complex.d
        @test DF.ExtInjective(M, R; maxdeg=0, threads=false).complex.d == E.complex.d[1:1]

        # Recover each functional by evaluating a general natural transformation
        # at the end of that downset. Count active rows independently of the
        # resolution code, including repeated copies at the same vertex.
        H = [DF.Hom(M, term) for term in R.Emods]
        changes = Matrix{K}[]
        for (gens, space) in zip(R.gens, H)
            T = zeros(K, sum((M.dims[v] for v in gens); init=0), DF.dim(space))
            offset = 0
            for (j, v) in enumerate(gens)
                row = count(w -> FF.leq(P, v, w), gens[1:j])
                for (k, psi) in enumerate(DF.basis(space))
                    T[offset+1:offset+M.dims[v], k] = psi.comps[v][row, :]
                end
                offset += M.dims[v]
            end
            @test size(T, 1) == size(T, 2)
            @test isempty(T) || FL.rank(T) == size(T, 1)
            push!(changes, T)
        end
        for q in eachindex(R.d_mor)
            post = DF._postcompose_matrix(H[q+1], H[q], R.d_mor[q])
            @test E.complex.d[q] * changes[q] == changes[q+1] * post
        end

        # The lift must solve the coaugmentation and every square, including
        # components away from the vertices used to determine the lift.
        g = endo_at_vertex(N, 4, K[0 1; 1 1])
        phis = DF.lift_injective_chainmap(g, R, R)
        for i in eachindex(phis)
            d = i == 1 ? R.iota0 : R.d_mor[i-1]
            prev = i == 1 ? g : phis[i-1]
            @test DF.compose(phis[i], d).comps == DF.compose(d, prev).comps
            i == length(phis) && continue
            post = DF._postcompose_matrix(H[i], H[i], phis[i])
            action = DF.ext_map_second(E, E, g; t=i-1)
            for x in DF.basis(E, i-1)
                y = changes[i] * post * FL.solve_fullcolumn(changes[i], reshape(x, :, 1))
                @test DF.coordinates(E, i-1, vec(y)) == action * DF.coordinates(E, i-1, x)
            end
        end
    end
end

@testset "Injective summand order, nonminimal resolutions and checked lifts" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        P = chain_poset(2)
        # Resolve I_2 by adding the contractible pair I_1 -> I_1.
        N = _chain_module(P, [1, 1], ones(K, 1, 1), field)
        S = _chain_module(P, [1, 0], zeros(K, 0, 1), field)
        B = _chain_module(P, [2, 1], K[0 1], field)
        iota = MD.PMorphism(N, B, [reshape(K[0, 1], 2, 1), ones(K, 1, 1)])
        d = MD.PMorphism(B, S, [K[1 0], zeros(K, 0, 1)])
        R = DF.InjectiveResolution{K}(N, [B, S], [[1, 2], [1]], [d], iota)
        @test DF.check_injective_resolution(R).valid
        E = DF.ExtInjective(N, R; maxdeg=0)
        @test only(E.complex.d) == K[1 0]
        @test DF.dim(E, 0) == 1
        @test DF.ext_map_second(E, E, MD.id_morphism(N); t=0) == ones(K, 1, 1)
        @test last(DF.lift_injective_chainmap(MD.id_morphism(N), R, R)).comps == MD.id_morphism(S).comps
        # Reordering labels without changing the projection keeps all stalk
        # dimensions but identifies the wrong row at vertex 1.
        wrong = DF.InjectiveResolution{K}(N, [B, S], [[2, 1], [1]], [d], iota)
        @test !DF.check_injective_resolution(wrong).valid
        @test_throws ArgumentError DF.ExtInjective(N, wrong; maxdeg=0)

        # The equation at the end of I_2 holds for the zero lift, but a
        # non-natural input can violate the same equation lower down.
        bad = MD.PMorphism(N, N, [ones(K, 1, 1), zeros(K, 1, 1)])
        @test_throws FL.InconsistentSystem DF.lift_injective_chainmap(bad, R, R; upto=0)
    end
end

@testset "Connecting maps on a rectangular extension and its dual" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        P = chain_poset(2)
        U = K[1 0 -1; 1 1 0]
        A = _chain_module(P, [0, 2], zeros(K, 2, 0), field)
        B = _chain_module(P, [3, 2], U, field)
        C = _chain_module(P, [3, 0], zeros(K, 0, 3), field)
        i = MD.PMorphism(A, B, [zeros(K, 3, 0), CM.eye(field, 2)])
        p = MD.PMorphism(B, C, [CM.eye(field, 3), zeros(K, 0, 2)])
        les = DF.ExtLongExactSequenceFirst(A, B, C, A, i, p,
            OPT.DerivedFunctorOptions(maxdeg=0, model=:injective))
        # Extend each row of X at vertex 2 to B. At vertex 1 this gives
        # X*U, followed by the first differential of the chosen resolution.
        D = les.EA.res.d_mor[1].comps[1]
        for X in (reshape(e, 2, 2) for e in eachcol(CM.eye(field, 4)))
            x = DF.coordinates(les.EA, 0, vec(transpose(X)))
            y = DF.coordinates(les.EC, 1, vec(transpose(D * X * U)))
            @test only(les.delta) * x == y
        end
        ses = TamerOp.AbelianCategories.short_exact_sequence(i, p)
        @test only(les.delta) == DF.connecting_hom_first(les.EA, les.EB, les.EC, ses; t=0)
        @test only(les.iH) == DF.ext_map_first(les.EA, les.EB, i; t=0)
        @test only(les.pH) == DF.ext_map_first(les.EB, les.EC, p; t=0)

        # For the simple at vertex 1 the projective resolution has just
        # one generator in each of degrees 0 and 1. Up to its orientation,
        # the connecting matrix is the edge U itself.
        S1 = _chain_module(P, [1, 0], zeros(K, 0, 1), field)
        ext = DF.ExtLongExactSequenceSecond(S1, ses; opts=OPT.DerivedFunctorOptions(maxdeg=1))
        @test ext.delta[1] == only(ext.EA.res.d_mat[1]) .* U
        for t in 0:1
            @test ext.iH[t+1] == DF.ext_map_second(ext.EA, ext.EB, i; t)
            @test ext.pH[t+1] == DF.ext_map_second(ext.EB, ext.EC, p; t)
            @test ext.delta[t+1] == DF.connecting_hom(ext.EA, ext.EB, ext.EC, i, p; t)
        end

        # Tensoring the resolution of the right simple at 2 gives U.
        # Dualizing the extension interchanges the roles of 1 and 2.
        Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)))
        R2 = _chain_module(Pop, [0, 1], zeros(K, 0, 1), field)
        Aop, Bop, Cop = MD.pointwise_dual.((C, B, A); opposite=Pop)
        iop = MD.PMorphism(Aop, Bop, [CM.eye(field, 3), zeros(K, 2, 0)])
        pop = MD.PMorphism(Bop, Cop, [zeros(K, 0, 3), CM.eye(field, 2)])
        dual = TamerOp.AbelianCategories.short_exact_sequence(iop, pop)
        opts = OPT.DerivedFunctorOptions(maxdeg=1)
        second = DF.TorLongExactSequenceSecond(R2, ses; opts)
        first = DF.TorLongExactSequenceFirst(S1, dual; opts)
        @test second.delta[2] == only(second.TorA.resRop.d_mat[1]) .* U
        @test first.delta[2] == only(first.TorA.resL.d_mat[1]) .* transpose(U)
        for (seq, induced) in ((second, DF.tor_map_second), (first, DF.tor_map_first))
            @test size(seq.delta[1]) == (0, DF.dim(seq.TorC, 0))
            for s in 0:1
                entry = DF.sequence_entry(seq; degree=s)
                @test entry.i == induced(seq.TorA, seq.TorB, seq.i; s)
                @test entry.p == induced(seq.TorB, seq.TorC, seq.p; s)
                @test entry.delta === seq.delta[s+1]
            end
        end
    end
end

@testset "A10 Ext maps share a resolution with independent inputs" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        P = chain_poset(2)
        M = _chain_module(P, [2, 0], zeros(K, 0, 2), field)
        N = _chain_module(P, [0, 2], zeros(K, 2, 0), field)
        resolution_cache = CM.ResolutionCache()
        E = DF.ExtInjective(M, N, TO.DerivedFunctorOptions(maxdeg=1, model=:injective); cache=resolution_cache)
        @test DF.dim(E, 0) == 0
        @test DF.dim(E, 1) == 4
        values = [K[1 CM.coerce(field, j); CM.coerce(field, j + 1) 1] for j in 1:8]
        serial = [DF.ext_map_first(E, E, MD.PMorphism(M, M, [A, zeros(K, 0, 0)]); t=1) for A in values]
        tasks = [_a10_spawn(j) do
            f = _a10_callback_morphism(M, [values[j], zeros(K, 0, 0)], yield)
            DF.ext_map_first(E, E, f; t=1)
        end for j in eachindex(values)]
        actual = fetch.(tasks)
        for j in eachindex(values)
            @test actual[j] == serial[j]
            # On this quiver Ext^1(S1^2,S2^2)=Hom(K^2,K^2), with
            # first-argument action X -> X*A. Check representatives directly.
            # Each row of X occupies one consecutive block.
            reps = E.cohom[2].Hrep
            @test reps * actual[j] == kron(CM.eye(field, 2), transpose(values[j])) * reps
        end

        # A cocycle given by the augmentation exercises the ordinary solve
        # even when the module identity has a shortcut.
        res = DF.projective_resolution(M, TO.ResolutionOptions(maxlen=1))
        active = [[findall(v -> FF.leq(P, v, u), res.gens[k]) for u in 1:2] for k in 1:2]
        model = DF.Ext(res, M; maxdeg=0)
        alpha = DF.ExtTorSpaces._cochain_vector_from_morphism(model, 0, res.aug)
        F0, F1 = DF.Functoriality._lift_cocycle_to_chainmap_coeff(res, res, model, 0, alpha, 0:1)
        @test Matrix(F0) == CM.eye(field, 2)
        @test Matrix(F1) == CM.eye(field, 2)
        for u in 1:2
            @test res.aug.comps[u] * F0[active[1][u], active[1][u]] == res.aug.comps[u]
        end
        @test !iszero(res.d_mat[1])
        @test res.d_mat[1] * F1 == F0 * res.d_mat[1]
    end
end

@testset "Projective lifts of maps and cocycles share the same equations" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        P = chain_poset(2)
        # Resolve two copies of S1 with an extra contractible pair P1 -> P1.
        # The two copies of P2 in degree one are separated by the extra P1.
        M = _chain_module(P, [2,0], zeros(K,0,2), field)
        P0 = _chain_module(P, [3,3], CM.eye(field,3), field)
        P1 = _chain_module(P, [1,3], reshape(K[0,1,0],3,1), field)
        Z = MD.zero_pmodule(P; field)
        A = K[1 1 0; 0 0 1]
        D = K[1 1 0; 0 -1 0; 0 0 1]
        aug = MD.PMorphism(P0, M, [A, zeros(K,0,3)])
        d = MD.PMorphism(P1, P0, [D[:,2:2], D])
        R = DF.ProjectiveResolution{K}(M, [P0,P1,Z], [[1,1,1],[2,1,2],Int[]],
            [d, MD.zero_morphism(Z,P1)], [sparse(D),spzeros(K,3,0)], aug)
        @test DF.check_projective_resolution(R; throw=true).valid
        W = K[1 1; 1 0]
        f = endo_at_vertex(M, 1, W)
        E = DF.Ext(R, M; maxdeg=0)
        alpha = vec(W * A)
        lift = DF.Functoriality._lift_cocycle_to_chainmap_coeff
        F = DF.Functoriality.lift_chainmap(R,R,f; maxlen=2)
        @test all(issparse, F)
        @test F == lift(R,R,E,0,alpha, 0:2)
        @test F == lift(R,R,E,0,reshape(alpha,:,1), 0:2)
        for t in 0:2
            @test only(DF.Functoriality._lift_chainmap(R, R, f, t:t; check=true)) == F[t+1]
            @test only(lift(R, R, E, 0, alpha, t:t)) == F[t+1]
        end
        @test lift(R, R, E, 0, alpha, 1:2) == F[2:3]
        @test size(F[3]) == (0,0)
        identity_lift = DF.Functoriality.lift_chainmap(R,R,MD.id_morphism(M); maxlen=2)
        @test identity_lift[1] == identity_lift[2] == CM.eye(field,3)
        @test only(DF.Functoriality._lift_chainmap(R, R, MD.id_morphism(M), 1:1)) == identity_lift[2]
        @test lift(R,R,E,0,vec(A), 0:1)[1] != identity_lift[1]
        @test A * F[1] == W * A
        @test D * F[2] == F[1] * D
        @test iszero(F[1][2,:])
        @test iszero(F[2][[1,3],2])
        # A different solution of the augmentation equation also extends.
        H = sparse([2], [1], K[1], 3, 3)
        G0, G1 = F[1] + D*H, F[2] + H*D
        @test G0 != F[1] && A * G0 == W * A
        @test D * G1 == G0 * D
        bad = DF.ProjectiveResolution{K}(M, R.Pmods, R.gens, R.d_mor,
            [spzeros(K,3,3), spzeros(K,3,0)], aug)
        @test_throws ErrorException DF.Functoriality.lift_chainmap(R,bad,f; maxlen=1)
        # Check every intermediate equation even when its component is discarded.
        @test_throws ErrorException DF.Functoriality._lift_chainmap(R, bad, f, 2:2; check=true)
        @test_throws ArgumentError lift(R,R,E,0,hcat(alpha,alpha), 0:1)
        @test_throws DimensionMismatch lift(R,R,E,0,alpha[2:end], 0:1)
        # Changing only one of two equal columns violates alpha*d = 0.
        broken = copy(alpha)
        broken[1] += one(K)
        @test_throws FL.InconsistentSystem lift(R,R,E,0,broken, 0:1)

        # In positive degree, read every basis image in the original order.
        N = _chain_module(P, [2,2], CM.eye(field,2), field)
        T = DF.projective_resolution(N, OPT.ResolutionOptions(maxlen=1))
        EN = DF.Ext(R, N; maxdeg=1)
        beta = K[1,0, 1,1, 0,1]
        B0, B1 = lift(R,T,EN,1,beta, 0:1)
        @test T.aug.comps[2] * B0 == reshape(beta,2,3)
        @test T.d_mat[1] * B1 == B0 * R.d_mat[2]
        # With no target summands in degree one, a nonzero right hand
        # side must still be detected, even in just one column.
        @test isempty(T.gens[2])
        @test_throws FL.InconsistentSystem lift(R,T,EN,0,alpha, 0:1)
    end
end

@testset "A11 derived caches and nested threaded constructors preserve oracles" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        P = chain_poset(2)
        Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)))
        sources = [_chain_module(P, [r, 0], zeros(K, 0, r), field) for r in 1:3]
        targets = [_chain_module(P, [0, r], zeros(K, r, 0), field) for r in 1:3]
        rights = [_chain_module(Pop, [0, r], zeros(K, 0, r), field) for r in 1:3]
        rc = CM.ResolutionCache()
        hc = DF.HomSystemCache(K)
        tasks = [_a10_spawn(j) do
            r = mod1(j, 3)
            M, N, R = sources[r], targets[r], rights[r]
            yield()
            H = DF.hom_with_cache(M, M; cache=hc)
            proj = DF.Ext(M, N, TO.DerivedFunctorOptions(maxdeg=1, model=:projective); cache=rc)
            inj = DF.ExtInjective(M, N, TO.DerivedFunctorOptions(maxdeg=1, model=:injective); cache=rc)
            tor = DF.Tor(R, M, TO.DerivedFunctorOptions(maxdeg=1); cache=rc)
            (DF.dim(H), DF.dim(proj, 0), DF.dim(proj, 1), DF.dim(inj, 1), DF.dim(tor, 1))
        end for j in 1:12]
        for (j, result) in enumerate(fetch.(tasks))
            r = mod1(j, 3)
            @test result == (r*r, 0, r*r, r*r, r*r)
        end
        DF.clear_hom_system_cache!(hc)
        @test isempty(hc.hom)
        @test DF.dim(DF.hom_with_cache(sources[3], sources[3]; cache=hc)) == 9
        # 70 diagonal resolution coefficients force the inner parallel Hom
        # differential assembly, invoked from an already spawned constructor.
        # Ext^1(S1^70,S2)=K^70; the other displayed degrees vanish.
        large_source = _chain_module(P, [70, 0], zeros(K, 0, 70), field)
        nested = fetch(_a10_spawn(2) do
            E = DF.Ext(large_source, targets[1],
                       TO.DerivedFunctorOptions(maxdeg=1, model=:projective); cache=rc)
            (DF.dim(E, 0), DF.dim(E, 1))
        end)
        @test nested == (0, 70)
    end
end

@testset "A11 algebra caches publish concurrent products and survive replacement" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)

        # Algebra products share these lazy additive models. This quotient has
        # cycles (e1+e4,e2,e3), boundary e1+e4 and quotient basis (e2,e3).
        CC = TO.ChainComplexes
        Z = K[1 0 0; 0 1 0; 0 0 1; 1 0 0]
        boundary = Z[:, 1:1]
        coh = CC.CohomologyData(1, CC._cycle_quotient(Z, boundary; lazy_reps=true))
        hom = CC.HomologyData(1, CC._cycle_quotient(Z, boundary; lazy_reps=true))
        @test coh.quotient.choice.representatives === nothing
        @test hom.quotient.choice.representatives === nothing
        model_tasks = [_a10_spawn(j) do
            a, b = CM.coerce(field, j), CM.coerce(field, j + 1)
            z = Z * K[CM.coerce(field, 3), a, b]
            yield()
            cohc = vec(CC.coordinates(coh, z))
            homc = vec(CC.coordinates(hom, z))
            fastc = CC._project_known(coh.quotient, z)
            plan = field isa CM.QQField ? CC._quotient_projection(coh.quotient) : nothing
            (CC.basis(coh), CC.basis(hom), cohc, homc, fastc, K[a, b], plan)
        end for j in 1:12]
        for (cohreps, homreps, cohc, homc, fastc, expected, plan) in fetch.(model_tasks)
            @test cohreps == Z[:, 2:3]
            @test homreps == Z[:, 2:3]
            @test cohreps === CC.basis(coh)
            @test homreps === CC.basis(hom)
            @test cohc == expected
            @test homc == expected
            @test fastc == expected
            if plan !== nothing
                @test plan.rows === CC._quotient_projection(coh.quotient).rows
                @test plan.proj === CC._quotient_projection(coh.quotient).proj
            end
        end

        P = chain_poset(2)
        M = _chain_module(P, [1, 1], zeros(K, 1, 1), field)
        A = DF.ExtAlgebra(M, TO.DerivedFunctorOptions(maxdeg=2))
        # M=S1+S2 on 1<2: Ext dimensions are (2,1,0). Multiples of
        # the unit act by scalar multiplication on the degree-one generator.
        @test Tuple(DF.dim(A, t) for t in 0:2) == (2, 1, 0)
        pairs = [(0, 0), (0, 1), (1, 0), (1, 1)]
        @test isempty(DF.cached_product_degrees(A))
        ext_tasks = [_a10_spawn(j) do
            p, q = pairs[mod1(j, length(pairs))]
            a, b = CM.coerce(field, j), CM.coerce(field, j + 1)
            u = DF.element_coordinates(one(A))
            x, y = p == 0 ? a .* u : K[a], q == 0 ? b .* u : K[b]
            yield()
            actual = DF.multiply(A, p, x, q, y)
            expected = p + q == 0 ? (a * b) .* u : p + q == 1 ? K[a * b] : K[]
            table = DF.multiplication_matrix(A, p, q)
            valid = DF.check_ext_algebra(A).valid
            count = DF.algebra_summary(A).cached_products
            (p, q, actual, expected, table, valid, count)
        end for j in 1:12]
        for (p, q, actual, expected, table, valid, count) in fetch.(ext_tasks)
            @test actual == expected
            @test table === DF.multiplication_matrix(A, p, q)
            @test valid
            @test 1 <= count <= 4
        end
        @test DF.cached_product_degrees(A) == pairs
        # Returned unit coordinates belong to the element, not the memo entry.
        u = one(A)
        saved_unit = copy(DF.element_coordinates(u))
        fill!(DF.element_coordinates(u), zero(K))
        @test DF.element_coordinates(one(A)) == saved_unit

        # An independent noncommutative oracle: Ext^0(K^2,K^2)=Mat_2(K).
        # The Yoneda product is ordinary composition F*G, in any Ext basis.
        Q = chain_poset(1)
        V = MD.PModule{K}(Q, [2], Dict{Tuple{Int,Int},Matrix{K}}())
        B = DF.ExtAlgebra(V, TO.DerivedFunctorOptions(maxdeg=0))
        function endomorphism_coordinates(F)
            aug = B.E.res.aug
            f = MD.PMorphism(aug.dom, V, [F * aug.comps[1]])
            cocycle = DF.ExtTorSpaces._cochain_vector_from_morphism(B.E, 0, f)
            return DF.coordinates(B.E, 0, cocycle)
        end
        matrix_inputs = map(1:8) do j
            F = K[1 CM.coerce(field, j); 1 0]
            G = K[0 1; CM.coerce(field, j + 1) 1]
            (endomorphism_coordinates(F), endomorphism_coordinates(G),
             endomorphism_coordinates(F * G))
        end
        matrix_tasks = [_a10_spawn(j) do
            x, y, expected = matrix_inputs[j]
            yield()
            (DF.multiply(B, 0, x, 0, y), expected)
        end for j in eachindex(matrix_inputs)]
        for (actual, expected) in fetch.(matrix_tasks)
            @test actual == expected
        end
        @test DF.algebra_summary(B).cached_products == 0

        # Resolving S2 on the opposite chain against S1+S2 gives C0=C1=K,
        # C2=0 and zero differential. Supply K[epsilon]/(epsilon^2), deg(epsilon)=1.
        Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)))
        Rop = _chain_module(Pop, [0, 1], zeros(K, 0, 1), field)
        T = DF.Tor(Rop, M, TO.DerivedFunctorOptions(maxdeg=2))
        @test Tuple(DF.dim(T, t) for t in 0:2) == (1, 1, 0)
        @test Tuple(T.dims[1:3]) == (1, 1, 0)
        @test all(iszero, T.dims[3:end])
        function dual_number_product(p, q)
            yield()
            return sparse(ones(K, T.dims[p + q + 1], T.dims[p + 1] * T.dims[q + 1]))
        end
        C = DF.TorAlgebra(T; mu_chain_gen=dual_number_product)
        @test isempty(DF.cached_product_degrees(C))
        tor_tasks = [_a10_spawn(j) do
            p, q = pairs[mod1(j, length(pairs))]
            a, b = CM.coerce(field, j), CM.coerce(field, j + 1)
            table = DF.multiplication_matrix(C, p, q)
            actual = DF.element_coordinates(DF.multiply(C, DF.element(C, p, K[a]),
                                                          DF.element(C, q, K[b])))
            expected = p + q < 2 ? K[a * b] : K[]
            valid = DF.check_tor_algebra(C).valid
            summary = DF.algebra_summary(C)
            (p, q, table, actual, expected, valid, summary)
        end for j in 1:12]
        for (p, q, table, actual, expected, valid, summary) in fetch.(tor_tasks)
            @test actual == expected
            @test table === DF.multiplication_matrix(C, p, q)
            @test valid
            @test 1 <= summary.cached_chain_products <= 4
            @test 1 <= summary.cached_homology_products <= 4
        end
        @test DF.cached_product_degrees(C) == pairs

        # Generators may query another degree, including from a child task.
        # Holding the algebra lock across the callback would deadlock this call.
        nested = DF.TorAlgebra(T)
        DF.set_chain_product_generator!(nested, (p, q) -> begin
            if (p, q) == (0, 0)
                inner = fetch(_a10_spawn(() -> DF.multiplication_matrix(nested, 0, 1), 2))
                @assert inner == ones(K, 1, 1)
            end
            dual_number_product(p, q)
        end)
        @test DF.multiplication_matrix(nested, 0, 0) == ones(K, 1, 1)
        @test DF.cached_product_degrees(nested) == [(0, 0), (0, 1)]

        DF.set_chain_product_generator!(nested, (p, q) -> error("A11 injected Tor generator failure"))
        @test_throws ErrorException DF.multiplication_matrix(nested, 0, 0)
        @test isempty(DF.cached_product_degrees(nested))
        DF.set_chain_product_generator!(nested, dual_number_product)
        @test DF.multiplication_matrix(nested, 0, 0) == ones(K, 1, 1)

        # Replacement while a generator is suspended: the old active query may
        # finish, but it must not repopulate either cache in the new generation.
        started, resume = Channel{Nothing}(1), Channel{Nothing}(1)
        changing = DF.TorAlgebra(T; mu_chain_gen=(p, q) -> begin
            put!(started, nothing)
            take!(resume)
            dual_number_product(p, q)
        end)
        old_query = _a10_spawn(() -> DF.multiplication_matrix(changing, 0, 0), 1)
        take!(started)
        two = CM.coerce(field, 2)
        DF.set_chain_product_generator!(changing, (p, q) -> two .* dual_number_product(p, q))
        replacement = DF.multiplication_matrix(changing, 0, 0)
        put!(resume, nothing)
        @test fetch(old_query) == ones(K, 1, 1)
        @test replacement == fill(two, 1, 1)
        @test DF.multiplication_matrix(changing, 0, 0) === replacement
        @test changing.mu_chain[(0, 0)] == fill(two, 1, 1)
        DF.set_chain_product!(changing, 0, 0, spzeros(K, 1, 1))
        replaced = DF.multiplication_matrix(changing, 0, 0)
        @test iszero(replaced)
        @test DF.multiplication_matrix(changing, 0, 0) === replaced

        # Each algebra owns its map dictionary, even if initialized from the
        # same input. Read-only matrix payloads may still be shared.
        maps = Dict((0, 0) => sparse(ones(K, 1, 1)))
        left, right = DF.TorAlgebra(T; mu_chain=maps), DF.TorAlgebra(T; mu_chain=maps)
        DF.set_chain_product!(left, 0, 0, spzeros(K, 1, 1))
        @test iszero(DF.multiplication_matrix(left, 0, 0))
        @test DF.multiplication_matrix(right, 0, 0) == ones(K, 1, 1)
        @test maps[(0, 0)] == ones(K, 1, 1)
    end
end

@testset "A70 Tor products descend, satisfy DGA identities and respect induced maps" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        P = chain_poset(2)
        Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)))
        R = _chain_module(Pop, [0, 1], zeros(K, 0, 1), field)
        edge = K[1 0; -1 0]
        L = _chain_module(P, [2, 2], edge, field)
        T = DF.Tor(R, L, TO.DerivedFunctorOptions(model=:first, maxdeg=2))
        @test Tuple(T.dims[1:3]) == (2, 2, 0)
        @test Tuple(DF.dim(T, s) for s in 0:2) == (1, 1, 0)
        D = Matrix(T.bd[1])
        @test D == edge || D == -edge

        # An explicitly supplied DGA, not a purported canonical Tor product:
        # C0 = K[v]/(v^2), C1 its regular bimodule with basis h,z=v*h=h*v;
        # d(h)=v and d(z)=0. Products of degree-one elements vanish.
        # u=e2 and v=e1-e2 in C0; orient h so that d(h)=v.
        u, v = K[0, 1], K[1, -1]
        h, z = K[D[1, 1], 0], K[0, 1]
        bases = (hcat(u, v), hcat(h, z))
        inverse_bases = (K[1 1; 1 0], K[D[1, 1] 0; 0 1])
        @test D * h == v
        @test D * z == zeros(K, 2)
        function product(p, q, x, y; wrong_sign=false)
            p + q > 1 && return zeros(K, T.dims[p + q + 1])
            a, b = inverse_bases[p + 1] * x
            c, d = inverse_bases[q + 1] * y
            # Reversing the right action of v leaves the homology product
            # unchanged, but violates Leibniz on (h,h) in odd characteristic.
            second = wrong_sign && (p, q) == (1, 0) ? -a*d + b*c : a*d + b*c
            return bases[p + q + 1] * K[a*c, second]
        end
        function product_matrix(p, q; wrong_sign=false)
            out = zeros(K, T.dims[p + q + 1], T.dims[p + 1] * T.dims[q + 1])
            for i in 1:T.dims[p + 1], j in 1:T.dims[q + 1]
                x, y = zeros(K, T.dims[p + 1]), zeros(K, T.dims[q + 1])
                x[i], y[j] = one(K), one(K)
                out[:, (i - 1) * length(y) + j] = product(p, q, x, y; wrong_sign)
            end
            return sparse(out)
        end
        maps = Dict((p, q) => product_matrix(p, q) for p in 0:2 for q in 0:(2-p))
        unit_coords = DF.coordinates(T, 0, u)
        A = DF.TorAlgebra(T; mu_chain=maps, unit_coords=unit_coords)
        @test DF.check_tor_algebra(A).valid
        report = DF.check_tor_algebra(A; algebraic=true)
        @test report.valid
        @test report.checks == :algebraic
        @test report.verified_through == 2
        @test DF.element_coordinates(one(A)) == unit_coords
        @test DF.element_coordinates(DF.unit(A)) == unit_coords
        for (p, q) in ((0, 0), (0, 1), (1, 0), (1, 1))
            x, y = DF.element(A, p, K[1]), DF.element(A, q, K[1])
            @test DF.element_coordinates(DF.multiply(A, x, y)) == (p + q < 2 ? K[1] : K[])
        end
        @test DF.algebra_summary(A).cached_homology_products == 0
        for (p, q) in ((0, 0), (0, 1), (1, 0), (1, 1))
            expected = p + q < 2 ? ones(K, 1, 1) : zeros(K, 0, 1)
            @test DF.multiplication_matrix(A, p, q) == expected
        end

        # Check the supplied structure independently on every basis vector.
        # In particular d(h*h)=v*h-h*v=z-z checks a nonzero sign cancellation.
        for p in 0:1, q in 0:1, x in eachcol(bases[p + 1]), y in eachcol(bases[q + 1])
            lhs = p + q == 1 ? D * product(p, q, x, y) : zeros(K, 2)
            rhs = zeros(K, 2)
            p == 1 && (rhs += product(p - 1, q, D * x, y))
            q == 1 && (rhs += (isodd(p) ? -one(K) : one(K)) .* product(p, q - 1, x, D * y))
            @test lhs == rhs
        end
        for p in 0:1, q in 0:1, r in 0:1
            p + q + r > 2 && continue
            for x in eachcol(bases[p + 1]), y in eachcol(bases[q + 1]), w in eachcol(bases[r + 1])
                lhs = product(p + q, r, product(p, q, x, y), w)
                rhs = product(p, q + r, x, product(q, r, y, w))
                @test lhs == rhs
            end
        end
        for p in 0:1, x in eachcol(bases[p + 1])
            @test product(0, p, u, x) == x
            @test product(p, 0, x, u) == x
        end

        # Change both degree-zero representatives by independent boundaries.
        # Check mixed products as well as the nonzero degree-zero product.
        for a in (zero(K), one(K), -one(K)), b in (zero(K), one(K), -one(K))
            @test DF.coordinates(T, 0, product(0, 0, u + a*v, u + b*v)) == unit_coords
            @test DF.coordinates(T, 1, product(0, 1, u + a*v, z)) == DF.coordinates(T, 1, z)
            @test DF.coordinates(T, 1, product(1, 0, z, u + b*v)) == DF.coordinates(T, 1, z)
        end

        # Actual module morphisms inducing algebra maps: u->u, v->a*v,
        # h->a*h, z->a^2*z. Zero also gives a noninvertible algebra map.
        for a in (zero(K), -one(K), CM.coerce(field, 2))
            G0 = bases[1] * K[1 0; 0 a] * inverse_bases[1]
            G1 = bases[2] * K[a 0; 0 a*a] * inverse_bases[2]
            @test G0 * D == D * G1
            g = MD.PMorphism(L, L, [G1, G0])
            induced = [DF.tor_map_second(T, T, g; s=s) for s in 0:2]
            @test induced[1] == ones(K, 1, 1)
            @test induced[2] == fill(a*a, 1, 1)
            @test induced[1] * unit_coords == unit_coords
            for p in 0:1, q in 0:1
                mu = DF.multiplication_matrix(A, p, q)
                @test induced[p+q+1] * mu == mu * kron(induced[p+1], induced[q+1])
            end
        end

        # A bad supplied unit must not be accepted merely because its size fits.
        bad_unit = DF.TorAlgebra(T; mu_chain=maps, unit_coords=zeros(K, 1))
        @test !DF.check_tor_algebra(bad_unit; algebraic=true).valid
        @test_throws ArgumentError DF.check_tor_algebra(bad_unit; algebraic=true, throw=true)
        @test_throws ArgumentError one(bad_unit)
        @test_throws ArgumentError one(DF.TorAlgebra(T; mu_chain=maps))

        if !iszero(CM.coerce(field, 2))
            bad_sign_maps = copy(maps)
            bad_sign_maps[(1, 0)] = product_matrix(1, 0; wrong_sign=true)
            bad_sign = DF.TorAlgebra(T; mu_chain=bad_sign_maps, unit_coords=unit_coords)
            # Descent succeeds, so only checking homology cannot detect this.
            @test DF.multiplication_matrix(bad_sign, 1, 0) == ones(K, 1, 1)
            @test !DF.check_tor_algebra(bad_sign; algebraic=true).valid
            @test_throws ArgumentError DF.check_tor_algebra(bad_sign; algebraic=true, throw=true)
        end

        # Explicitly test each descent condition rather than relying on d^2=0.
        diagonal = sparse(K[1 0 0 0; 0 0 0 1])
        bad_diagonal = DF.TorAlgebra(T; mu_chain=Dict((0, 0) => diagonal))
        @test diagonal * kron(v, u) == -u
        @test !iszero(sum(diagonal * kron(v, u)))
        @test_throws ArgumentError DF.multiplication_matrix(bad_diagonal, 0, 0)
        @test isempty(bad_diagonal.mu_H_cache)
        bad_generated = DF.TorAlgebra(T; mu_chain_gen=(p, q) -> diagonal)
        @test_throws ArgumentError DF.multiplication_matrix(bad_generated, 0, 0)
        @test isempty(bad_generated.mu_H_cache)
        DF.set_chain_product!(A, 0, 0, diagonal)
        @test_throws ArgumentError DF.multiplication_matrix(A, 0, 0)
        DF.set_chain_product!(A, 0, 0, maps[(0, 0)])
        @test DF.multiplication_matrix(A, 0, 0) == ones(K, 1, 1)
        # mu(x,y)=epsilon(x)*y_1*u kills B x Z but not Z x B.
        right_bad_map = sparse(u * transpose(kron(K[1, 1], K[1, 0])))
        @test right_bad_map * kron(v, u) == zeros(K, 2)
        @test right_bad_map * kron(u, v) == u
        right_bad = DF.TorAlgebra(T; mu_chain=Dict((0, 0) => right_bad_map))
        @test_throws ArgumentError DF.multiplication_matrix(right_bad, 0, 0)
        # A product sending the cycles (u,z) to h fails cycle preservation.
        cycle_bad_map = sparse(h * transpose(kron(K[1, 1], K[0, 1])))
        @test cycle_bad_map * kron(u, z) == h
        cycle_bad = DF.TorAlgebra(T; mu_chain=Dict((0, 1) => cycle_bad_map))
        @test_throws ArgumentError DF.multiplication_matrix(cycle_bad, 0, 1)
        # Even 0 * 0 must reject a map that does not descend on other inputs.
        for (bad, q) in ((bad_diagonal, 0), (bad_generated, 0), (right_bad, 0), (cycle_bad, 1))
            @test_throws ArgumentError DF.multiply(bad, DF.element(bad, 0, K[0]), DF.element(bad, q, K[0]))
            @test DF.algebra_summary(bad).cached_homology_products == 0
        end

        # Requesting only H0 still requires the incoming C1 boundary. This is
        # the originally reported counterexample with its guard degree intact.
        Lsmall = _chain_module(P, [1, 2], reshape(v, 2, 1), field)
        short = DF.Tor(R, Lsmall, TO.DerivedFunctorOptions(model=:first, maxdeg=0))
        @test DF.dim(short, 0) == 1
        @test short.dims[1:2] == [2, 1]
        @test_throws ArgumentError DF.multiplication_matrix(
            DF.TorAlgebra(short; mu_chain=Dict((0, 0) => diagonal)), 0, 0)
        truncated = DF.Tor(R, L, TO.DerivedFunctorOptions(model=:first, maxdeg=0))
        partial = DF.TorAlgebra(truncated; mu_chain=Dict((0, 0) => maps[(0, 0)]))
        @test DF.multiplication_matrix(partial, 0, 0) == ones(K, 1, 1)
        @test !DF.check_tor_algebra(partial; algebraic=true).valid
        guarded = DF.TorAlgebra(truncated; mu_chain=Dict(key => maps[key] for key in ((0, 0), (0, 1), (1, 0))),
                               unit_coords=DF.coordinates(truncated, 0, u))
        @test DF.check_tor_algebra(guarded; algebraic=true).valid
    end
end

@testset "A70 Tor tensor order and strict algebra axioms on matrix algebras" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        P = chain_poset(1)
        U = MD.PModule{K}(P, [1], Dict{Tuple{Int,Int},Matrix{K}}())
        V = MD.PModule{K}(P, [4], Dict{Tuple{Int,Int},Matrix{K}}())
        matrix_basis = [reshape(CM.eye(field, 4)[:, i], 2, 2) for i in 1:4]
        mu = zeros(K, 4, 16)
        for i in 1:4, j in 1:4
            mu[:, (i - 1)*4 + j] = vec(matrix_basis[i] * matrix_basis[j])
        end
        X, Y = K[1 2; 3 4], K[0 1; 1 1]
        @test !(X*Y == Y*X)
        G, Ginv = K[1 1; 0 1], K[1 -1; 0 1]
        conjugation = kron(transpose(Ginv), G)
        g = MD.PMorphism(V, V, [conjugation])
        # Both arguments give actual Tor functorial maps, not arbitrary matrices
        # merely declared to act on homology. Use both resolution models too.
        for model in (:first, :second), argument in (:first, :second)
            R, L = argument == :first ? (V, U) : (U, V)
            T = DF.Tor(R, L, TO.DerivedFunctorOptions(; model, maxdeg=0))
            e = DF.coordinates(T, 0, vec(CM.eye(field, 2)))
            A = DF.TorAlgebra(T; mu_chain=Dict((0, 0) => sparse(mu)), unit_coords=e)
            @test DF.check_tor_algebra(A; algebraic=true).valid
            x, y = DF.element(A, 0, DF.coordinates(T, 0, vec(X))), DF.element(A, 0, DF.coordinates(T, 0, vec(Y)))
            @test DF.element_coordinates(DF.multiply(A, x, y)) == DF.coordinates(T, 0, vec(X*Y))
            @test DF.element_coordinates(DF.multiply(A, y, x)) == DF.coordinates(T, 0, vec(Y*X))
            @test DF.element_coordinates(DF.multiply(A, one(A), x)) == DF.element_coordinates(x)
            @test DF.element_coordinates(DF.multiply(A, x, one(A))) == DF.element_coordinates(x)
            F = argument == :first ? DF.tor_map_first(T, T, g; s=0) : DF.tor_map_second(T, T, g; s=0)
            @test DF.algebra_summary(A).cached_homology_products == 0
            M = DF.multiplication_matrix(A, 0, 0)
            @test DF.element_coordinates(DF.multiply(A, x, y)) == DF.coordinates(T, 0, vec(X*Y))
            @test F*M == M*kron(F, F)
            @test F*e == e
            @test F*DF.element_coordinates(x) == DF.coordinates(T, 0, vec(G*X*Ginv))
        end

        # A bilinear operation always descends on a complex concentrated at 0,
        # but need not be associative: (e*e)*e=e, e*(e*e)=0.
        W = MD.PModule{K}(P, [2], Dict{Tuple{Int,Int},Matrix{K}}())
        T = DF.Tor(U, W, TO.DerivedFunctorOptions(maxdeg=0))
        nonassoc = sparse(K[0 0 1 0; 1 0 0 0])
        A = DF.TorAlgebra(T; mu_chain=Dict((0, 0) => nonassoc))
        @test DF.multiplication_matrix(A, 0, 0) == nonassoc
        @test !DF.check_tor_algebra(A; algebraic=true).valid
        @test_throws ArgumentError DF.check_tor_algebra(A; algebraic=true, throw=true)
    end
end

@testset "A70 Tor product input contracts" begin
    @test !isdefined(DF, :trivial_tor_product_generator)
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        P = chain_poset(1)
        U = MD.PModule{K}(P, [1], Dict{Tuple{Int,Int},Matrix{K}}())
        T = DF.Tor(U, U, OPT.DerivedFunctorOptions(maxdeg=0))
        mu = sparse(ones(K, 1, 1))
        @test_throws ArgumentError DF.TorAlgebra(T; mu_chain=Dict((-1, 0) => mu))
        @test_throws ArgumentError DF.TorAlgebra(T; mu_chain=Dict((0, 0) => spzeros(K, 2, 1)))
        @test_throws ArgumentError DF.TorAlgebra(T; unit_coords=K[])
        A = DF.TorAlgebra(T; mu_chain=Dict((0, 0) => mu), unit_coords=K[1])
        before = DF.cached_product_degrees(A)
        @test DF.check_tor_algebra(A; algebraic=true).valid
        @test DF.cached_product_degrees(A) == before
        @test isempty(A.mu_H_cache)
        @test DF.check_tor_algebra(A).checks == :structural
        @test DF.check_tor_algebra(A).verified_through === nothing
        stale = DF.TorAlgebra(T; mu_chain=Dict((0, 0) => mu))
        stale.mu_H_cache[(0, 0)] = zeros(K, 1, 1)
        @test DF.check_tor_algebra(stale).valid
        @test !DF.check_tor_algebra(stale; algebraic=true).valid
        x = one(A)
        x.coords[1] = zero(K)
        @test DF.unit(A).coords == K[1]
        @test_throws ArgumentError DF.element(A, -1, K[1])
        @test_throws DimensionMismatch DF.element(A, 0, K[])
        @test_throws ArgumentError DF.multiplication_matrix(A, 1, 0)
        @test_throws ArgumentError DF.set_chain_product!(A, -1, 0, mu)
        @test_throws ArgumentError DF.set_chain_product!(A, 0, 0, spzeros(K, 2, 1))
        @test_throws ArgumentError DF.multiply(A, one(A), DF.element(DF.TorAlgebra(T), 0, K[1]))
        @test_throws ArgumentError DF.multiplication_matrix(DF.TorAlgebra(T), 0, 0)
        @test_throws ArgumentError DF.multiplication_matrix(
            DF.TorAlgebra(T; mu_chain_gen=(p,q) -> ones(K, 1, 1)), 0, 0)
        malformed = DF.TorAlgebra(T)
        malformed.mu_H_cache[(-1, 0)] = ones(K, 1, 1)
        @test !DF.check_tor_algebra(malformed).valid
        @test_throws ArgumentError DF.check_tor_algebra(malformed; throw=true)
    end
end

@testset "A58 particular solve consumers preserve field and residual contracts" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        s = one(K)
        A = K[s 0; s s; 0 0]
        X = K[1 -1; -1 1]
        Y = A * X
        plan = FL.particular_solve_plan(A)
        for solve in (B -> FL.solve_particular(A, B),
                      B -> FL.solve_particular(plan, B))
            @test solve(Y) == X
            @test solve(zeros(K, 3, 2)) == zeros(K, 2, 2)
            @test size(solve(zeros(K, 3, 0))) == (2, 0)
            bad = copy(Y)
            bad[3, 2] = one(K)
            @test_throws FL.InconsistentSystem solve(bad)
        end

        # A free coefficient variable remains free even if a RHS has a larger
        # column norm. Both direct and cached-plan routes solve all RHS columns.
        U = K[s 1 0; 0 0 0]
        B = K[1 -1; 0 0]
        Xdirect = FL.solve_particular(U, B)
        Xplanned = FL.solve_particular(
            FL.particular_solve_plan(U), B)
        @test U * Xdirect == B
        @test Xplanned == Xdirect
        @test iszero(Xdirect[3, :])
        @test count(row -> !iszero(row), eachrow(Xdirect)) == 1
    end
end

with_fields(FIELDS_FULL) do field
K = CM.coeff_type(field)
c(x) = CM.coerce(field, x)

@testset "Ext functoriality (projective model) in both arguments" begin
    P = chain_poset(2)
    # Simple at 1 and simple at 2 on P.
    S1 = IR.pmodule_from_fringe(one_by_one_fringe(P, FF.principal_upset(P, 1), FF.principal_downset(P, 1); scalar=one(K), field=field))
    S2 = IR.pmodule_from_fringe(one_by_one_fringe(P, FF.principal_upset(P, 2), FF.principal_downset(P, 2); scalar=one(K), field=field))

    # Build M = S1 oplus S1 so End(M) is noncommutative (Mat_2).
    M = MD.direct_sum(S1, S1)

    # Build N = S2 oplus S2 so End(N) is noncommutative (Mat_2).
    N = MD.direct_sum(S2, S2)

    EMN = DF.Ext(M, N, TO.DerivedFunctorOptions(maxdeg=2))

    # Nonvacuous check: Ext^1 should be 4 = 2*2 times Ext^1(S1,S2) (which is 1 on this poset).
    @test [TO.dim(EMN, t) for t in 0:2] == [0, 4, 0]

    # Two noncommuting endomorphisms of M at vertex 1 (dims there are 2).
    A = [c(1) c(1); c(0) c(1)]
    B = [c(1) c(0); c(1) c(1)]
    fA = endo_at_vertex(M, 1, A)
    fB = endo_at_vertex(M, 1, B)

    # Contravariant functoriality in the first argument:
    # Ext(fB o fA) = Ext(fA) o Ext(fB).
    F_A = TO.ext_map_first(EMN, EMN, fA; t=1)
    F_B = TO.ext_map_first(EMN, EMN, fB; t=1)
    F_BA = TO.ext_map_first(EMN, EMN, compose_morphism(fB, fA); t=1)
    @test F_BA == F_A * F_B

    # Two noncommuting endomorphisms of N at vertex 2 (dims there are 2).
    C = [c(2) c(1); c(0) c(1)]
    D = [c(1) c(0); c(1) c(2)]
    gC = endo_at_vertex(N, 2, C)
    gD = endo_at_vertex(N, 2, D)

    # Covariant functoriality in the second argument:
    # Ext(gD o gC) = Ext(gD) o Ext(gC).
    G_C = TO.ext_map_second(EMN, EMN, gC; t=1)
    G_D = TO.ext_map_second(EMN, EMN, gD; t=1)
    G_DC = TO.ext_map_second(EMN, EMN, compose_morphism(gD, gC); t=1)
    @test G_DC == G_D * G_C
end


@testset "Tor functoriality in both arguments" begin
    P = chain_poset(2)
    Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)))

    # L = simple at 1 on P (as in existing Tor-by-hand test).
    L = IR.pmodule_from_fringe(one_by_one_fringe(P, FF.principal_upset(P, 1), FF.principal_downset(P, 1); scalar=one(K), field=field))

    # Rop = simple at 2 on P^op (as in existing Tor-by-hand test).
    Rop = IR.pmodule_from_fringe(one_by_one_fringe(Pop, FF.principal_upset(Pop, 2), FF.principal_downset(Pop, 2); scalar=one(K), field=field))

    # Make direct sums to get noncommuting endomorphisms.
    R2 = MD.direct_sum(Rop, Rop)
    L2 = MD.direct_sum(L, L)

    # Tor should be additive in each argument, so Tor_1 doubles here.
    T_R2_L = DF.Tor(R2, L, TO.DerivedFunctorOptions(maxdeg=3))
    T_R2_L2 = DF.Tor(R2, L2, TO.DerivedFunctorOptions(maxdeg=3))

    @test TO.dim(T_R2_L, 1) == 2
    @test TO.dim(T_R2_L2, 1) == 4

    # Noncommuting endomorphisms of R2 at vertex 2 (dims there are 2).
    A = [c(1) c(1); c(0) c(1)]
    B = [c(1) c(0); c(1) c(1)]
    fA = endo_at_vertex(R2, 2, A)
    fB = endo_at_vertex(R2, 2, B)

    # Covariant functoriality in the first argument:
    # Tor(fB o fA) = Tor(fB) o Tor(fA).
    F_A = TO.tor_map_first(T_R2_L, T_R2_L, fA; s=1)
    F_B = TO.tor_map_first(T_R2_L, T_R2_L, fB; s=1)
    F_BA = TO.tor_map_first(T_R2_L, T_R2_L, compose_morphism(fB, fA); s=1)
    @test F_BA == F_B * F_A

    # Noncommuting endomorphisms of L2 at vertex 1 (dims there are 2).
    C = [c(2) c(1); c(0) c(1)]
    D = [c(1) c(0); c(1) c(2)]
    gC = endo_at_vertex(L2, 1, C)
    gD = endo_at_vertex(L2, 1, D)

    # Covariant functoriality in the second argument:
    # Tor(gD o gC) = Tor(gD) o Tor(gC).
    G_C = TO.tor_map_second(T_R2_L2, T_R2_L2, gC; s=1)
    G_D = TO.tor_map_second(T_R2_L2, T_R2_L2, gD; s=1)
    G_DC = TO.tor_map_second(T_R2_L2, T_R2_L2, compose_morphism(gD, gC); s=1)
    @test G_DC == G_D * G_C
end

# Helper: build a tiny chain poset and some simple modules.
# The existing tests already use chain_poset and one_by_one_fringe etc.
# We reuse that style for consistency.

@testset "TorLongExactSequenceSecond" begin
    P = chain_poset(3)
    # Choose a genuine short exact sequence 0 -> A -> B -> C -> 0:
    # A = [2,2], B = [1,2], C = [1,1] as interval modules on the chain.
    A = IR.pmodule_from_fringe(one_by_one_fringe(P,
            FF.principal_upset(P, 2), FF.principal_downset(P, 2); scalar=one(K), field=field))
    B = IR.pmodule_from_fringe(one_by_one_fringe(P,
            FF.principal_upset(P, 1), FF.principal_downset(P, 2); scalar=one(K), field=field))
    C = IR.pmodule_from_fringe(one_by_one_fringe(P,
            FF.principal_upset(P, 1), FF.principal_downset(P, 1); scalar=one(K), field=field))

    # Explicit inclusion i: A -> B and projection p: B -> C (components per vertex).
    # dims(A) = (0,1,0), dims(B) = (1,1,0), dims(C) = (1,0,0).
    i = MD.PMorphism(A, B, [CM.zeros(field, 1, 0), CM.ones(field, 1, 1),         CM.zeros(field, 0, 0)])
    p = MD.PMorphism(B, C, [CM.ones(field, 1, 1),         CM.zeros(field, 0, 1), CM.zeros(field, 0, 0)])

    # Opposite poset
    Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)))

    # Right module on P^op (simple at vertex 2).
    Rop = IR.pmodule_from_fringe(one_by_one_fringe(Pop,
            FF.principal_upset(Pop, 2), FF.principal_downset(Pop, 2); scalar=one(K), field=field))

    LES = DF.TorLongExactSequenceSecond(Rop, i, p, TO.DerivedFunctorOptions(maxdeg=2))

    TorRA = DF.Tor(Rop, A, TO.DerivedFunctorOptions(maxdeg=2))
    TorRB = DF.Tor(Rop, B, TO.DerivedFunctorOptions(maxdeg=2))
    TorRC = DF.Tor(Rop, C, TO.DerivedFunctorOptions(maxdeg=2))
    @test LES.maxdeg == 2
    @test length(LES.iH) == 3
    @test length(LES.pH) == 3
    @test length(LES.delta) == 3

    @test [TO.dim(LES.TorA, s) for s in 0:LES.maxdeg] == [TO.dim(TorRA, s) for s in 0:LES.maxdeg] == [1, 0, 0]
    @test [TO.dim(LES.TorB, s) for s in 0:LES.maxdeg] == [TO.dim(TorRB, s) for s in 0:LES.maxdeg] == [0, 0, 0]
    @test [TO.dim(LES.TorC, s) for s in 0:LES.maxdeg] == [TO.dim(TorRC, s) for s in 0:LES.maxdeg] == [0, 1, 0]

end

@testset "hyperTor_map_first/second: induced maps on Tor_n" begin
    P = chain_poset(2)
    Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)))

    # L = simple at vertex 1 on P.
    L = IR.pmodule_from_fringe(one_by_one_fringe(P,
            FF.principal_upset(P, 1), FF.principal_downset(P, 1); scalar=one(K), field=field))

    # Rop = simple at vertex 2 on P^op.
    Rop = IR.pmodule_from_fringe(one_by_one_fringe(Pop,
            FF.principal_upset(Pop, 2), FF.principal_downset(Pop, 2); scalar=one(K), field=field))

    # Complex concentrated in degree 0.
    C = TO.ModuleCochainComplex([L], MD.PMorphism{K}[]; tmin=0, check=true)

    HT = TO.hyperTor(Rop, C; maxlen=2)
    T  = DF.Tor(Rop, L, TO.DerivedFunctorOptions(maxdeg=2))

    # Tor_1 is known nonzero in this classical example.
    @test TO.dim(HT, 1) == TO.dim(T, 1)
    d1 = TO.dim(HT, 1)
    @test d1 == 1

    f2 = scalar_endo(Rop, c(2))
    f3 = scalar_endo(Rop, c(3))
    g2 = scalar_endo(L,   c(2))
    g3 = scalar_endo(L,   c(3))

    gC2 = TO.ModuleCochainMap(C, C, [g2]; check=true)
    gC3 = TO.ModuleCochainMap(C, C, [g3]; check=true)

    # --- Compare to Tor maps for degree-0 complexes ---
    F2h = TO.hyperTor_map_first(f2, HT, HT; n=1)
    F2t = TO.tor_map_first(f2, T, T; n=1)
    @test F2h == F2t
    @test F2h == c(2) .* CM.eye(field, d1)
    F2full = TO.ModuleComplexes.induced_map_on_cohomology(
        TO.derived_tensor_map_first(f2, HT.T, HT.T; check=true),
        HT.cohom,
        HT.cohom,
        -1,
    )
    @test F2h == F2full
    hcache = DF.HomSystemCache(K)
    F2full_cached = TO.ModuleComplexes.induced_map_on_cohomology(
        TO.derived_tensor_map_first(f2, HT.T, HT.T; check=true, cache=hcache),
        HT.cohom,
        HT.cohom,
        -1,
    )
    @test F2full_cached == F2full
    F2map_cached1 = TO.derived_tensor_map_first(f2, HT.T, HT.T; check=true, cache=hcache)
    F2map_cached2 = TO.derived_tensor_map_first(f2, HT.T, HT.T; check=true, cache=hcache)
    @test F2map_cached1 === F2map_cached2
    @test TO.ChainComplexes.is_cochain_map(F2map_cached1)
    @test TO.hyperTor_map_first(f2, HT, HT; n=1, check=true, cache=hcache) == F2h
    @test TO.tor_map_first(T, T, f2; n=1, cache=hcache) == F2t

    G2h = TO.hyperTor_map_second(gC2, HT, HT; n=1)
    G2t = TO.tor_map_second(g2, T, T; n=1)
    @test G2h == G2t
    @test G2h == c(2) .* CM.eye(field, d1)
    G2full = TO.ModuleComplexes.induced_map_on_cohomology(
        TO.derived_tensor_map_second(gC2, HT.T, HT.T; check=true),
        HT.cohom,
        HT.cohom,
        -1,
    )
    @test G2full == G2h
    G2full_cached = TO.ModuleComplexes.induced_map_on_cohomology(
        TO.derived_tensor_map_second(gC2, HT.T, HT.T; check=true, cache=hcache),
        HT.cohom,
        HT.cohom,
        -1,
    )
    @test G2full_cached == G2full
    G2map_cached1 = TO.derived_tensor_map_second(gC2, HT.T, HT.T; check=true, cache=hcache)
    G2map_cached2 = TO.derived_tensor_map_second(gC2, HT.T, HT.T; check=true, cache=hcache)
    @test G2map_cached1 === G2map_cached2
    @test TO.tor_map_second(g2, T, T; n=1, cache=hcache) == G2t

    # Use the same summand coordinates for the requested degree and full map.
    upto_cached = 1
    coeffs_cached = TO.ModuleComplexes._projective_lift(
        f2, HT.T.resR, HT.T.resR; upto=upto_cached, cache=hcache)
    gens = HT.T.resR.gens[2]
    offsets = HT.T.offsets[end-1,1]
    tensor_block() = DF.ExtTorSpaces._tensor_on_projectives(
        L, gens, gens, offsets, offsets, coeffs_cached[2]; cache=hcache)
    @test tensor_block() === tensor_block()
    @test tensor_block() == CC.component(F2map_cached1, -1)
    DF.clear_hom_system_cache!(hcache)
    @test isempty(hcache.derived)
    @test TO.derived_tensor_map_first(f2, HT.T, HT.T; cache=hcache) !== F2map_cached1
    @test TO.derived_tensor_map_second(gC2, HT.T, HT.T; cache=hcache) !== G2map_cached1

    coeffs_scalar = TO.ModuleComplexes._projective_lift(
        f2, HT.T.resR, HT.T.resR; upto=upto_cached
    )
    for a in 0:upto_cached
        n = length(HT.T.resR.gens[a + 1])
        idxs = collect(1:n)
        expect = sparse(idxs, idxs, fill(c(2), n), n, n)
        @test coeffs_scalar[a + 1] == expect
    end

    # --- Identity behavior ---
    Fid = TO.hyperTor_map_first(IR.id_morphism(Rop), HT, HT; n=1)
    @test Fid == CM.eye(field, d1)

    Gid = TO.hyperTor_map_second(TO.ModuleComplexes.idmap(C), HT, HT; n=1)
    @test Gid == CM.eye(field, d1)

    # --- Functoriality in first variable ---
    f32 = compose_morphism(f3, f2)   # f3 o f2 = 6*id
    F32 = TO.hyperTor_map_first(f32, HT, HT; n=1)
    F3  = TO.hyperTor_map_first(f3,  HT, HT; n=1)
    @test F32 == F3 * F2h

    # --- Functoriality in second variable ---
    g32 = compose_morphism(g3, g2)
    gC32 = TO.ModuleCochainMap(C, C, [g32]; check=true)
    G32 = TO.hyperTor_map_second(gC32, HT, HT; n=1)
    G3  = TO.hyperTor_map_second(gC3,  HT, HT; n=1)
    @test G32 == G3 * G2h

    # --- Bifunctorial commutativity (natural in both vars) ---
    @test G3 * F2h == F2h * G3
end


@testset "Total tensor maps on repeated summands and individual degrees" begin
    P = chain_poset(2)
    Q = FF.opposite_poset(P)
    R = _chain_module(Q, [0,2], zeros(K,0,2), field)
    S = _chain_module(Q, [0,1], zeros(K,0,1), field)
    X = _chain_module(P, [2,1], zeros(K,1,2), field)
    Y = _chain_module(P, [1,2], zeros(K,2,1), field)
    C = TO.ModuleCochainComplex([X,X], [MD.zero_morphism(X,X)])
    D = TO.ModuleCochainComplex([Y,Y], [MD.zero_morphism(Y,Y)])
    A = K[1 -1]
    B = reshape(K[1,1],2,1)
    f = MD.PMorphism(R, S, [zeros(K,0,0),A])
    g = MD.PMorphism(X, Y, sparse.([A,B]))
    h = TO.ModuleCochainMap(C, D, [g,g])
    H = TO.hyperTor(R, C; maxlen=1)
    Hf = TO.hyperTor(S, C; maxlen=1)
    Hg = TO.hyperTor(R, D; maxlen=1)
    F = TO.derived_tensor_map_first(f, H.T, Hf.T; threads=false)
    G = TO.derived_tensor_map_second(h, H.T, Hg.T; threads=false)
    @test CC.is_cochain_map(F) && CC.is_cochain_map(G)
    @test all(issparse, F.maps) && all(issparse, G.maps)
    @test TO.derived_tensor_map_first(f, H.T, Hf.T; threads=true).maps == F.maps
    @test TO.derived_tensor_map_second(h, H.T, Hg.T; threads=true).maps == G.maps

    # S2 resolves by P1 -> P2. In total degree zero, (-1,1) precedes
    # (0,0), so the two copies of the first stalk precede the second.
    I2 = CM.eye(field,2)
    @test CC.component(F,0) == [kron(A,I2) zeros(K,2,2); zeros(K,1,4) A]
    @test CC.component(G,0) == [kron(I2,A) zeros(K,2,2); zeros(K,4,4) kron(I2,B)]
    for n in -1:1
        @test TO.hyperTor_map_first(f, H, Hf; n) ==
            CC.induced_map_on_cohomology(F, H.cohom, Hf.cohom, -n)
        @test TO.hyperTor_map_second(h, H, Hg; n) ==
            CC.induced_map_on_cohomology(G, H.cohom, Hg.cohom, -n)
    end
    # In degree t=1 only q=0 can occur. Do not build the other lift or
    # evaluate the tensor blocks in other degrees.
    cache = DF.HomSystemCache(K)
    @test TO.hyperTor_map_first(f, H, Hf; n=-1, cache) == A
    @test length(cache.tensor) == 1
    @test !any(v -> v isa CC.CochainMap, values(cache.derived))
    @test TO.hyperTor_map_first(f, H, Hf; n=1, cache) == kron(A,I2)
    @test length(cache.tensor) == 2

    # A leading target block with no matching source still takes up rows.
    short = TO.ModuleCochainComplex([X], MD.PMorphism{K}[])
    Hshort = TO.hyperTor(R, short; maxlen=1)
    inc = TO.ModuleCochainMap(short, D, [g])
    J = TO.derived_tensor_map_second(inc, Hshort.T, Hg.T)
    @test CC.component(J,0) == vcat(zeros(K,2,2), kron(I2,B))
    @test TO.hyperTor_map_second(inc, Hshort, Hg; n=0) == CC.component(J,0)

    # Changing the augmentation by a swap leaves all generator labels
    # intact, but the identity on coefficients no longer lifts the identity.
    res = H.T.resR
    aug = MD.PMorphism(res.Pmods[1], R,
        [res.aug.comps[1], K[0 1; 1 0] * res.aug.comps[2]])
    other = DF.ProjectiveResolution{K}(R, res.Pmods, res.gens, res.d_mor, res.d_mat, aug)
    @test DF.check_projective_resolution(other; throw=true).valid
    alt = TO.DerivedTensorComplex(R, C, other, H.T.DC, H.T.tot)
    @test_throws ErrorException TO.derived_tensor_map_second(TO.ModuleComplexes.idmap(C), H.T, alt)
end

@testset "Tor by hand on chain of length 2" begin
    P = chain_poset(2)
    Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)))

    # L = simple at 1 on P
    Lfr = one_by_one_fringe(P, FF.principal_upset(P, 1), FF.principal_downset(P, 1); scalar=one(K), field=field)
    L = IR.pmodule_from_fringe(Lfr)

    # Rop = simple at 2 on Pop (= P^op)
    Rfr = one_by_one_fringe(Pop, FF.principal_upset(Pop, 2), FF.principal_downset(Pop, 2); scalar=one(K), field=field)
    Rop = IR.pmodule_from_fringe(Rfr)

    T = DF.Tor(Rop, L, TO.DerivedFunctorOptions(maxdeg=3))

    @test TO.dim(T, 0) == 0
    @test TO.dim(T, 1) == 1
    @test TO.dim(T, 2) == 0
    @test TO.dim(T, 3) == 0
end

@testset "Tor extra structure: LES, actions, bicomplex" begin
    # Poset: chain 1 < 2
    P = chain_poset(2)
    Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)))  # opposite

    # Left modules on P
    S1 = _chain_module(P, [1, 0], CM.zeros(field, 0, 1), field)
    S2 = _chain_module(P, [0, 1], CM.zeros(field, 1, 0), field)
    P1 = _chain_module(P, [1, 1], CM.ones(field, 1, 1), field)  # projective at 1

    # Right modules (as P^op-modules) on Pop
    S1op = _chain_module(Pop, [1, 0], CM.zeros(field, 1, 0), field)
    S2op = _chain_module(Pop, [0, 1], CM.zeros(field, 0, 1), field)
    P2op = _chain_module(Pop, [1, 1], CM.ones(field, 1, 1), field)  # projective at 2 (in Pop)

    # Short exact sequence in the second variable: 0 -> S2 -> P1 -> S1 -> 0
    i = MD.PMorphism(S2, P1, [CM.zeros(field, 1, 0), CM.ones(field, 1, 1)])
    p = MD.PMorphism(P1, S1, [CM.ones(field, 1, 1), CM.zeros(field, 0, 1)])

    les2 = DF.TorLongExactSequenceSecond(S2op, i, p, TO.DerivedFunctorOptions(maxdeg=1))

    # Connecting map delta: Tor_1(S2op, S1) -> Tor_0(S2op, S2)
    # In this toy example it is nonzero (this is the standard non-split SES).
    @test size(les2.delta[1], 1) == 0
    @test size(les2.delta[2]) == (TO.dim(les2.TorA, 0), TO.dim(les2.TorC, 1))
    @test FL.rank(les2.delta[2]) == 1

    # Short exact sequence in the first variable: 0 -> S1op -> P2op -> S2op -> 0
    i1 = MD.PMorphism(S1op, P2op, [CM.ones(field, 1, 1), CM.zeros(field, 1, 0)])
    p1 = MD.PMorphism(P2op, S2op, [CM.zeros(field, 0, 1), CM.ones(field, 1, 1)])

    les1 = TO.TorLongExactSequenceFirst(S1, i1, p1, TO.DerivedFunctorOptions(maxdeg=1))

    @test size(les1.delta[2]) == (TO.dim(les1.TorA, 0), TO.dim(les1.TorC, 1))
    @test FL.rank(les1.delta[2]) == 1

    # Ext action on Tor via the resolve-second model:
    # The Ext^0 unit should act as identity on Tor_1.
    EA = TO.ExtAlgebra(S1, TO.DerivedFunctorOptions(maxdeg=2))
    Tsec = DF.Tor(S2op, S1, TO.DerivedFunctorOptions(maxdeg=2, model=:second); res=EA.E.res)
    u = DF.unit(EA)
    act = DF.ext_action_on_tor(EA, Tsec, u; s=1)
    @test size(act) == (TO.dim(Tsec, 1), TO.dim(Tsec, 1))
    @test act[1, 1] == c(1)

    # Tor double complex total cohomology agrees with Tor groups (degree reindexing).
    # Using small lengths is enough for this example.
    DC = TO.TorDoubleComplex(S2op, S1; maxlen=1)
    Tot = CC.total_complex(DC)

    # Tor_n corresponds to H^{-n} of the total cochain complex.
    Tfirst = DF.Tor(S2op, S1, TO.DerivedFunctorOptions(maxdeg=2))
    @test CC.cohomology_data(Tot, 0).dimH == TO.dim(Tfirst, 0)
    @test CC.cohomology_data(Tot, -1).dimH == TO.dim(Tfirst, 1)
    @test CC.cohomology_data(Tot, -2).dimH == TO.dim(Tfirst, 2)

    # TorAlgebra infrastructure smoke test: a trivial degree-0 product.
    # Choose a projective right module so Tor_0 is 1-dim and higher Tor vanishes.
    T0 = DF.Tor(P2op, S2, TO.DerivedFunctorOptions(maxdeg=0))
    @test TO.dim(T0, 0) == 1

    Alg = DF.TorAlgebra(T0)
    DF.set_chain_product!(Alg, 0, 0, sparse(CM.ones(field, 1, 1)))
    M00 = DF.multiplication_matrix(Alg, 0, 0)
    @test size(M00) == (1, 1)
    @test M00[1, 1] == c(1)

    x = DF.element(Alg, 0, [c(1)])
    y = DF.multiply(Alg, x, x)
    @test y.deg == 0
    @test y.coords[1] == c(1)
end
end

@testset "A70 Ext action: nonzero products, units, naturality and model contracts" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        # The diamond's sum of all four simples has Ext dimensions (4,4,1).
        # Tensoring its minimal resolution with the right simple at the top
        # gives Tor dimensions (1,2,1). The two length-two paths give nonzero
        # Ext products and nonzero successive cap actions, so the composition
        # identity below cannot pass merely because every product vanishes.
        P = FF.FinitePoset(Bool[1 1 1 1; 0 1 0 1; 0 0 1 1; 0 0 0 1])
        Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)))
        M = MD.PModule{K}(P, ones(Int, 4),
            Dict((u, v) => zeros(K, 1, 1) for (u, v) in FF.cover_edges(P)))
        rdims = [0, 0, 0, 1]
        R = MD.PModule{K}(Pop, rdims,
            Dict((u, v) => zeros(K, rdims[v], rdims[u]) for (u, v) in FF.cover_edges(Pop)))
        A = DF.ExtAlgebra(M, TO.DerivedFunctorOptions(maxdeg=2))
        T = DF.Tor(R, M, TO.DerivedFunctorOptions(model=:second, maxdeg=2); res=A.E.res)
        @test [DF.dim(A, t) for t in 0:2] == [4, 4, 1]
        @test [DF.dim(T, s) for s in 0:2] == [1, 2, 1]
        for s in 0:2
            @test DF.ext_action_on_tor(A, T, one(A); s=s) == CM.eye(field, DF.dim(T, s))
        end
        xs = DF.basis(A, 1)
        action1 = [DF.ext_action_on_tor(A, T, x; s=1) for x in xs]
        action2 = [DF.ext_action_on_tor(A, T, x; s=2) for x in xs]
        @test count(F -> !iszero(F), action1) == 2
        @test count(F -> !iszero(F), action2) == 2
        opts = OPT.DerivedFunctorOptions(model=:second, maxdeg=2)
        for (j, x) in enumerate(xs)
            expected = [zeros(K, 0, 1), action1[j], action2[j]]
            @test DF.ext_action_on_tor(A, T, x; opts) == expected
            @test DF.ext_action_on_tor(A, T, x, opts) == expected
            @test DF.ext_action_on_tor(A, T, x; opts=OPT.DerivedFunctorOptions(maxdeg=0)) == expected[1:1]
        end
        @test_throws ArgumentError DF.ext_action_on_tor(A, T, one(A); s=1, opts)
        @test_throws ArgumentError DF.ext_action_on_tor(A, T, one(A);
            opts=OPT.DerivedFunctorOptions(maxdeg=1, model=:first))
        nonzero_products = 0
        for (i, x) in enumerate(xs), (j, y) in enumerate(xs)
            xy = x * y
            nonzero_products += !iszero(xy)
            composite = action1[i] * action2[j]
            @test DF.ext_action_on_tor(A, T, xy; s=2) == composite
            @test iszero(xy) == iszero(composite)
        end
        @test nonzero_products == 2
        @test size(DF.ext_action_on_tor(A, T, first(xs); s=0)) == (0, 1)

        # Naturality in the right module uses a rectangular, nonzero diagonal
        # inclusion R -> R + R; no multiplicative hypothesis on R is needed.
        R2 = MD.direct_sum(R, R)
        f = MD.PMorphism(R, R2,
            [u == 4 ? reshape(K[1, 1], 2, 1) : zeros(K, 0, 0) for u in 1:4])
        T2 = DF.Tor(R2, M, TO.DerivedFunctorOptions(model=:second, maxdeg=2); res=A.E.res)
        @test [DF.dim(T2, s) for s in 0:2] == [2, 4, 2]
        induced = [DF.tor_map_first(T, T2, f; s=s) for s in 0:2]
        for x in xs, s in 1:2
            @test induced[s] * DF.ext_action_on_tor(A, T, x; s=s) ==
                      DF.ext_action_on_tor(A, T2, x; s=s) * induced[s+1]
        end

        # Independently held storage is allowed when all chain coordinates
        # agree, but equal generator labels alone are insufficient.
        res = A.E.res
        res_copy = DF.ProjectiveResolution{K}(res.M, copy(res.Pmods), deepcopy(res.gens),
            copy(res.d_mor), copy(res.d_mat), res.aug)
        Tcopy = DF.Tor(R, M, TO.DerivedFunctorOptions(model=:second, maxdeg=2); res=res_copy)
        @test DF.ext_action_on_tor(A, Tcopy, first(xs); s=2) == first(action2)
        altered_d = copy(res.d_mat)
        altered_d[1] = copy(altered_d[1])
        altered_d[1][1, 1] += one(K)
        badres = DF.ProjectiveResolution{K}(res.M, res.Pmods, res.gens,
            res.d_mor, altered_d, res.aug)
        badT = DF.TorSpaceSecond{K}(badres, T.Rop, T.bd, T.dims, T.offsets, T.homol)
        @test_throws ArgumentError DF.ext_action_on_tor(A, badT, one(A); s=1)
        @test_throws ArgumentError DF.ext_action_on_tor(A, badT, first(xs); s=0)
        otherA = DF.ExtAlgebra(M, TO.DerivedFunctorOptions(maxdeg=2))
        @test_throws ArgumentError DF.ext_action_on_tor(A, T, one(otherA); s=1)
        @test_throws ArgumentError DF.ext_action_on_tor(A, T, first(DF.basis(otherA, 1)); s=0)
        @test_throws ArgumentError DF.ext_action_on_tor(A, T, one(A); s=-1)
        @test_throws ArgumentError DF.ext_action_on_tor(A, T, one(A); s=3)
        @test_throws ArgumentError DF.ext_action_on_tor(A, T, one(A), TO.DerivedFunctorOptions(maxdeg=-1))
        @test_throws ArgumentError DF.ext_action_on_tor(A, T, one(A), TO.DerivedFunctorOptions(maxdeg=3))
        batched_unit = DF.ext_action_on_tor(A, T, one(A), TO.DerivedFunctorOptions(maxdeg=2))
        @test DF.ext_action_on_tor(A, T, one(A); opts) == batched_unit
        @test_throws ArgumentError DF.ext_action_on_tor(A, T, one(A); opts=OPT.DerivedFunctorOptions(maxdeg=3))
        @test all(batched_unit[s+1] == CM.eye(field, DF.dim(T, s)) for s in 0:2)
        invalid_degree = DF.ExtElement{K}(A, -1, K[])
        @test_throws ArgumentError DF.ext_action_on_tor(A, T, invalid_degree; s=0)
        invalid_coords = DF.ExtElement{K}(A, 1, zeros(K, DF.dim(A, 1) + 1))
        @test_throws DimensionMismatch DF.ext_action_on_tor(A, T, invalid_coords; s=0)
    end
end

@testset "A75 lazy Ext maps preserve rectangular functoriality and comparisons" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        P = chain_poset(2)
        simple_copies = function (vertex, multiplicity)
            dims = vertex == 1 ? [multiplicity, 0] : [0, multiplicity]
            MD.PModule{K}(P, dims, Dict((1, 2) => zeros(K, dims[2], dims[1])))
        end
        M, Mp = simple_copies(1, 2), simple_copies(1, 3)
        N, Np = simple_copies(2, 2), simple_copies(2, 1)
        fmatrix = K[1 0; -1 1; 0 1]
        gmatrix = K[1 -1]
        f = MD.PMorphism(M, Mp, [fmatrix, zeros(K, 0, 0)])
        g = MD.PMorphism(N, Np, [zeros(K, 0, 0), gmatrix])
        # On the arrow 1 -> 2, Ext^1(S1^m,S2^n) = Mat(n,m).
        # The induced maps are independently known: X |-> X*f and X |-> g*X.
        expected_first = kron(transpose(fmatrix), Matrix{K}(I, 2, 2))
        expected_second = kron(Matrix{K}(I, 2, 2), gmatrix)
        expected_both = kron(transpose(fmatrix), gmatrix)
        for canon in (:projective, :injective), reuse in (false, true)
            cache = reuse ? CM.ResolutionCache() : nothing
            opts = OPT.DerivedFunctorOptions(maxdeg=1, model=:unified, canon=canon)
            E = DF.Ext(M, N, opts; cache=cache)
            F = DF.Ext(Mp, N, opts; cache=cache)
            G = DF.Ext(M, Np, opts; cache=cache)
            H = DF.Ext(Mp, Np, opts; cache=cache)
            for space in (E, F, G, H)
                @test (canon === :projective ? space.Einj : space.Eproj) === nothing
            end
            # This must work before any explicit comparison or eager model
            # access. Prior code passed the absent realization as `nothing`.
            alternate = canon === :projective ? :injective : :projective
            first_map = DF.ext_map_first(E, F, f; t=1, backend=alternate)
            second_map = DF.ext_map_second(E, G, g; t=1, backend=alternate)
            @test size(first_map) == (4, 6)
            @test size(second_map) == (2, 4)
            @test first_map == DF.ext_map_first(E, F, f; t=1, backend=canon)
            @test second_map == DF.ext_map_second(E, G, g; t=1, backend=canon)
            # Explicit identification with matrix coordinates, using the
            # projective cocycles of the simple modules. No basis equality
            # between independently eliminated models is assumed.
            transports = map((E, F, G, H)) do space
                proj = DF.projective_model(space)
                dim = DF.dim(space, 1)
                @test proj.res.gens[2] == fill(2, space.M.dims[1])
                @test size(proj.complex.d[1], 1) == dim
                transport = hcat((DF.coordinates(space, 1,
                    Matrix{K}(I, dim, dim)[:, j]; model=:projective) for j in 1:dim)...)
                @test TamerOp.FieldLinAlg.rank(transport) == dim
                transport
            end
            JE, JF, JG, JH = transports
            @test first_map * JF == JE * expected_first
            @test second_map * JE == JG * expected_second
            left = DF.ext_map_second(F, H, g; t=1, backend=alternate)
            right = DF.ext_map_first(G, H, f; t=1, backend=alternate)
            @test right * left == second_map * first_map
            @test right * left * JF == JG * expected_both
            # Eager realization and cached repeated queries induce the same
            # maps, including a rectangular contravariant map.
            for space in (E, F, G, H)
                forward, backward = DF.comparison_isomorphisms(space)
                @test forward[2] * backward[2] == Matrix{K}(I, DF.dim(space, 1), DF.dim(space, 1))
                @test DF.projective_model(space).M.field === field
                @test DF.injective_model(space).M.field === field
            end
            @test DF.ext_map_first(E, F, f; t=1) == first_map
            @test DF.ext_map_second(E, G, g; t=1) == second_map
            @test DF.ext_map_first(E, F, f; t=0) == zeros(K, 0, 0)
            @test_throws ErrorException DF.ext_map_first(E, F, f; t=1, backend=:invalid)
            if reuse
                @test DF.Ext(M, N, opts; cache=cache) === E
            else
                @test DF.injective_model(E).res !== DF.injective_model(F).res
            end
        end
        # Change coordinates in a chosen injective resolution, including the
        # coaugmentation. This forces the no-cache comparison to be a real
        # chain map rather than an identification of equal-sized storage.
        base = DF.ExtInjective(M, N, OPT.DerivedFunctorOptions(maxdeg=1, model=:injective))
        res = base.res
        gauge0, gauge1 = K[1 0; 1 1], K[1 1; 0 1]
        inverses = (K[1 0; -1 1], K[1 -1; 0 1])
        changed_d = [MD.PMorphism(morphism.dom, morphism.cod,
            [(morphism.cod.dims[v] == 0 ? zeros(K, 0, 0) : gauge1) *
                morphism.comps[v] *
                (morphism.dom.dims[v] == 0 ? zeros(K, 0, 0) : inverses[min(t, 2)])
             for v in 1:P.n]) for (t, morphism) in enumerate(res.d_mor)]
        changed_iota = MD.PMorphism(N, first(res.Emods),
            [gauge0 * component for component in res.iota0.comps])
        changed_res = DF.InjectiveResolution{K}(N, res.Emods, res.gens, changed_d, changed_iota)
        @test DF.check_injective_resolution(changed_res).valid
        changed = DF.ExtInjective(Mp, changed_res; maxdeg=1)
        action = DF.ext_map_first(base, changed, f; t=1)
        Jbase = hcat((DF.coordinates(base, 1, Matrix{K}(I, 4, 4)[:, j]) for j in 1:4)...)
        Jchanged = hcat((DF.coordinates(changed, 1, Matrix{K}(I, 6, 6)[:, j]) for j in 1:6)...)
        @test action * Jchanged == Jbase * kron(inverses[2], transpose(fmatrix))
    end
end

@testset "Tor maps keep the other module fixed" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        P = chain_poset(2)
        Q = FF.opposite_poset(P)
        cache = DF.HomSystemCache(K)
        # Tensoring with the two representables evaluates the fixed module
        # at the two vertices. The induced map is its structure map.
        for (op, variable, fixed, dims) in ((DF.tor_map_first, Q, P, [1,0]),
                                            (DF.tor_map_second, P, Q, [0,1]))
            X = _chain_module(variable, dims, zeros(K, 1, 0), field)
            Y = _chain_module(variable, [1,1], ones(K, 1, 1), field)
            f = MD.PMorphism(X, Y, [ones(K, 1, d) for d in dims])
            @test MD.check_morphism(f).valid
            A = _chain_module(fixed, [1,1], zeros(K, 1, 1), field)
            B = _chain_module(fixed, [1,1], ones(K, 1, 1), field)
            Bcopy = _chain_module(fixed, [1,1], ones(K, 1, 1), field)
            for model in (:first, :second)
                function tor(M, N, maxdeg=0)
                    R, L = op === DF.tor_map_first ? (M, N) : (N, M)
                    return DF.Tor(R, L, OPT.DerivedFunctorOptions(; maxdeg, model))
                end
                XA, XB, YA, YB = tor(X,A), tor(X,B), tor(Y,A), tor(Y,B)
                @test op(XA, YA, f; s=0) == zeros(K, 1, 1)
                @test op(XB, YB, f; s=0) == ones(K, 1, 1)
                @test op(XB, tor(Y, Bcopy), f; s=0) == ones(K, 1, 1)
                @test op(f, XB, YB; n=0, cache) == ones(K, 1, 1)
                @test op(XB, YB, f; s=0, n=0) == ones(K, 1, 1)
                # The dimensions agree, but no map from A to B was given.
                @test_throws ArgumentError op(XA, YB, f; s=0)
                @test_throws ArgumentError op(XA, XB, MD.id_morphism(X); s=0)
                @test_throws ArgumentError op(tor(X,A,1), tor(Y,B,1), f; s=1)
                @test_throws ArgumentError op(XB, YB, MD.id_morphism(X); s=0)
                @test_throws ArgumentError op(XB, YB, MD.id_morphism(Y); s=0)
                @test_throws ArgumentError op(XB, YB, f)
                @test_throws ArgumentError op(XB, YB, f; s=0, n=1)
                @test_throws ArgumentError op(XB, YB, f; n=-1)
                @test_throws ArgumentError op(XB, tor(Y,B,1), f; s=1)
                @test_throws ArgumentError op(tor(X,B,1), YB, f; n=1)
            end
        end
    end
end

@testset "A75 independent projective resolution coordinates preserve Ext and Tor maps" begin
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        P = chain_poset(2)
        Pop = FF.FinitePoset(transpose(FF.leq_matrix(P)))
        simple_copies = function (Q, vertex, multiplicity)
            dims = vertex == 1 ? [multiplicity, 0] : [0, multiplicity]
            u, v = only(FF.cover_edges(Q))
            MD.PModule{K}(Q, dims, Dict((u, v) => zeros(K, dims[v], dims[u])))
        end
        M, N, Np = simple_copies(P, 1, 2), simple_copies(P, 2, 2), simple_copies(P, 2, 1)
        R, Rp = simple_copies(Pop, 2, 2), simple_copies(Pop, 2, 1)
        L, Lp = simple_copies(P, 1, 2), simple_copies(P, 1, 1)
        gauge0, gauge1 = K[1 0; 1 1], K[1 1; 0 1]
        inverse0, inverse1 = K[1 0; -1 1], K[1 -1; 0 1]
        regauge = function (res)
            gauges = [d == 0 ? gauge0 : gauge1 for d in 0:length(res.Pmods)-1]
            inverses = [d == 0 ? inverse0 : inverse1 for d in 0:length(res.Pmods)-1]
            maps = [MD.PMorphism(morphism.dom, morphism.cod,
                [(morphism.cod.dims[v] == 0 ? zeros(K, 0, 0) : gauges[t]) * morphism.comps[v] *
                 (morphism.dom.dims[v] == 0 ? zeros(K, 0, 0) : inverses[t+1])
                 for v in 1:P.n]) for (t, morphism) in enumerate(res.d_mor)]
            coefficients = [sparse((size(D, 1) == 0 ? zeros(K, 0, 0) : gauges[t]) * D *
                (size(D, 2) == 0 ? zeros(K, 0, 0) : inverses[t+1])) for (t, D) in enumerate(res.d_mat)]
            augmentation = MD.PMorphism(first(res.Pmods), res.M,
                [component * inverse0 for component in res.aug.comps])
            changed = DF.ProjectiveResolution{K}(res.M, res.Pmods, res.gens, maps, coefficients, augmentation)
            @test DF.check_projective_resolution(changed).valid
            changed
        end
        resolution = DF.projective_resolution(M, OPT.ResolutionOptions(maxlen=2))
        changed = regauge(resolution)
        E, Echanged = DF.Ext(resolution, N; maxdeg=1), DF.Ext(changed, Np; maxdeg=1)
        g = MD.PMorphism(N, Np, [zeros(K, 0, 0), K[1 -1]])
        J = hcat((DF.coordinates(E, 1, Matrix{K}(I, 4, 4)[:, j]) for j in 1:4)...)
        Jchanged = hcat((DF.coordinates(Echanged, 1, Matrix{K}(I, 2, 2)[:, j]) for j in 1:2)...)
        actual = DF.ext_map_second(E, Echanged, g; t=1)
        @test actual * J == Jchanged * kron(transpose(inverse1), K[1 -1])
        @test_throws AssertionError DF.ext_map_second(E, Echanged, g; t=-1)
        @test_throws AssertionError DF.ext_map_second(E, Echanged, g; t=2)

        options = OPT.DerivedFunctorOptions(maxdeg=1, model=:second)
        T, Tchanged = DF.Tor(R, M, options; res=resolution), DF.Tor(Rp, M, options; res=changed)
        f = MD.PMorphism(R, Rp, [zeros(K, 0, 0), K[1 -1]])
        JT = hcat((DF.coordinates(T, 1, Matrix{K}(I, 4, 4)[:, j]) for j in 1:4)...)
        JTchanged = hcat((DF.coordinates(Tchanged, 1, Matrix{K}(I, 2, 2)[:, j]) for j in 1:2)...)
        @test DF.tor_map_first(T, Tchanged, f; s=1) * JT == JTchanged * kron(gauge1, K[1 -1])
        @test_throws ArgumentError DF.tor_map_first(T, Tchanged, f; s=-1)
        @test_throws ArgumentError DF.tor_map_first(T, Tchanged, f; s=2)

        right_resolution = DF.projective_resolution(R, OPT.ResolutionOptions(maxlen=2))
        right_changed = regauge(right_resolution)
        options = OPT.DerivedFunctorOptions(maxdeg=1, model=:first)
        U, Uchanged = DF.Tor(R, L, options; res=right_resolution), DF.Tor(R, Lp, options; res=right_changed)
        h = MD.PMorphism(L, Lp, [K[1 -1], zeros(K, 0, 0)])
        JU = hcat((DF.coordinates(U, 1, Matrix{K}(I, 4, 4)[:, j]) for j in 1:4)...)
        JUchanged = hcat((DF.coordinates(Uchanged, 1, Matrix{K}(I, 2, 2)[:, j]) for j in 1:2)...)
        @test DF.tor_map_second(U, Uchanged, h; s=1) * JU == JUchanged * kron(gauge1, K[1 -1])
        @test_throws ArgumentError DF.tor_map_second(U, Uchanged, h; s=-1)
        @test_throws ArgumentError DF.tor_map_second(U, Uchanged, h; s=2)
    end
end

@testset "A62 long-chain Hom and tensor coefficient maps preserve composition" begin
    for field in (CM.QQField(),CM.F2(),CM.F3(),CM.Fp(5))
        K = CM.coeff_type(field)
        for dimension in (2,6)
            P = chain_poset(5)
            edge = CM.eye(field,dimension)
            edge[1,dimension] = one(K)
            M = MD.PModule{K}(P,fill(dimension,5),
                Dict((i,i+1)=>copy(edge) for i in 1:4))
            # Repeated projectives give 32 independent blocks.
            # N^2=0 gives (I+N)^r=I+rN by hand.
            generators(v) = fill(v,32)
            offsets = collect(0:dimension:32dimension)
            coefficients = sparse(CM.eye(field,32))
            power(r) = begin
                A = CM.eye(field,dimension)
                A[1,dimension] = CM.coerce(field,r)
                A
            end
            expected = kron(coefficients,sparse(power(4)))
            # Hom(P_1^32,M) -> Hom(P_5^32,M), induced by P_5^32 -> P_1^32.
            direct_hom = DF.ExtTorSpaces._hom_on_projectives(
                M,generators(5),generators(1),offsets,offsets,coefficients)
            @test direct_hom == expected
            @test MD.map_leq(M,1,5) == power(4) # assembly must not pollute this memo
            first_hom = DF.ExtTorSpaces._hom_on_projectives(
                M,generators(3),generators(1),offsets,offsets,coefficients)
            second_hom = DF.ExtTorSpaces._hom_on_projectives(
                M,generators(5),generators(3),offsets,offsets,coefficients)
            @test second_hom*first_hom == direct_hom
            MD._clear_map_leq_memo!(M)
            MD._clear_map_leq_many_plan_cache!(M)
            # The covariant tensor map has the same independently known blocks.
            direct_tensor = DF.ExtTorSpaces._tensor_on_projectives(
                M,generators(1),generators(5),offsets,offsets,coefficients)
            @test direct_tensor == expected
            first_tensor = DF.ExtTorSpaces._tensor_on_projectives(
                M,generators(1),generators(3),offsets,offsets,coefficients)
            second_tensor = DF.ExtTorSpaces._tensor_on_projectives(
                M,generators(3),generators(5),offsets,offsets,coefficients)
            @test second_tensor*first_tensor == direct_tensor
        end
    end
end

@testset "Projective maps on rectangular blocks and their duals" begin
    ET = DF.ExtTorSpaces
    with_fields(FIELDS_FULL) do field
        K = CM.coeff_type(field)
        P = chain_poset(3)
        M = MD.PModule{K}(P, [2, 2, 3],
            Dict((1, 2) => K[1 1; 0 1], (2, 3) => K[1 0; 0 1; -1 1]))
        R = MD.pointwise_dual(M)
        # The composite 1 -> 3 is A. For P_3^n -> P_1^m with matrix C,
        # Hom gives transpose(C) kron A, and tensor with R gives its dual.
        A = K[1 1; 0 1; -1 0]
        for C in (K[1 -1 0; 0 1 1], K[1 1 -1 0; 1 1 0 1; -1 1 1 1],
                  zeros(K, 0, 3), zeros(K, 2, 0), zeros(K, 2, 3))
            m, n = size(C)
            dom, cod = fill(3, n), fill(1, m)
            u, v = collect(0:3:3n), collect(0:2:2m)
            for coeff in (C, sparse(C), SparseMatrixCSC{K,Int32}(sparse(C)))
                H = ET._hom_on_projectives(M, dom, cod, u, v, coeff)
                B = ET._tensor_on_projectives(R, dom, cod, u, v, coeff)
                @test H isa SparseMatrixCSC{K,Int}
                @test B isa SparseMatrixCSC{K,Int}
                @test H == kron(Matrix(transpose(C)), A)
                @test B == kron(C, Matrix(transpose(A)))
                @test H == transpose(B)

                # A cocycle and a Tor representative use the same blocks
                # without forming their sparse matrix.
                x = K[isodd(i) ? 1 : 0 for i in 1:v[end]]
                y = K[isodd(i) ? 0 : 1 for i in 1:u[end]]
                @test ET._apply_blocks(M, ET._hom_blocks(dom, cod, coeff), v, u, x) == H * x
                @test ET._apply_blocks(R, ET._tensor_blocks(dom, cod, coeff), u, v, y) == B * y
            end
        end

        # The zero coefficients correspond to invalid pairs on the chain.
        # One is explicitly stored. It cannot contribute a query or a block.
        C = sparse([1, 2], [1, 2], K[1, 0], 2, 2)
        dom, cod = [3, 1], [1, 3]
        u, v = [0, 3, 5], [0, 2, 5]
        expected = zeros(K, 5, 5)
        expected[1:3, 1:2] = A
        @test ET._hom_on_projectives(M, dom, cod, u, v, C) == expected
        @test ET._tensor_on_projectives(R, dom, cod, u, v, C) == transpose(expected)
        @test nnz(C) == 2
        @test_throws DimensionMismatch ET._apply_blocks(M, ET._hom_blocks(dom, cod, C), v, u, K[])
        @test_throws DimensionMismatch ET._hom_on_projectives(
            M, dom, cod, u, v, zeros(K, 2, 1))
        @test_throws DimensionMismatch ET._tensor_on_projectives(
            R, dom, cod, u, v, spzeros(K, 1, 2))
    end
end
