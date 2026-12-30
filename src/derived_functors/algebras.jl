# algebras.jl -- Yoneda/ext/tor algebra structures

"""
Algebras: multiplicative structures (Yoneda products, Ext/Tor algebras, actions).
"""
module Algebras
    import ...FieldLinAlg
    import ..DerivedFunctors: provenance, _validate_native_derived_options
    using LinearAlgebra
    using SparseArrays

    using ...CoreModules: _CoefficientObject, coerce
    using ...Options: DerivedFunctorOptions
    using ...Modules: PModule
    using ...ChainComplexes
    using ...FiniteFringe: FringeModule
    using ...IndicatorResolutions: pmodule_from_fringe

    import ..Resolutions: _same_projective_resolution_model, _check_projective_coordinates
    import ..ExtTorSpaces:
        Ext, ExtSpaceProjective, _same_pmodule,
        TorSpace, TorSpaceSecond,
        _cochain_vector_from_morphism, _Ext_projective,
        _hom_blocks, _tensor_blocks, _apply_blocks
    import ..Functoriality: _lift_cocycle_to_chainmap_coeff, _projective_comparison

    # Graded-space interface (shared function objects).
    import ..GradedSpaces: degree_range, dim, basis, representative, coordinates, cycles, boundaries

    import ..DerivedFunctors: nonzero_degrees, generator_degrees, algebra_field,
                              total_dimension, algebra_summary, parent_algebra,
                              element_degree, element_coordinates, check_ext_algebra,
                              check_tor_algebra, underlying_ext_space, underlying_tor_space,
                              cached_product_degrees, _derived_validation_report,
                              _throw_invalid_derived_functor

    # The factors need classes in degrees p and q. Lifting the right one
    # uses P(L) through r = p+q. Only the target needs cohomology in degree r.
    function _yoneda_target(left, p, right, q, target)
        p in degree_range(left) || error("yoneda_product: missing left class in degree $p.")
        q in degree_range(right) || error("yoneda_product: missing right class in degree $q.")
        r = p + q
        res = right.res
        _assert_same_pmodule_structure(right.N, left.M, "middle module")
        if target === nothing
            r < length(res.d_mor) || error(
                "yoneda_product: computing the target needs a resolution through degree $(r+1).")
            return Ext(res, left.N; maxdeg=r), nothing
        end

        _assert_same_pmodule_structure(target.M, right.M, "target source")
        _assert_same_pmodule_structure(target.N, left.N, "target codomain")
        r in degree_range(target) || error("yoneda_product: missing target in degree $r.")
        _same_projective_resolution_model(res, target.res) && return target, nothing

        # Ext checked the right resolution only through right.tmax + 1.
        # A longer lift must also check the previously unused differentials.
        r > right.tmax + 1 && _check_projective_coordinates(res, r)
        comparison = _projective_comparison(target.res, res, r)
        return target, last(comparison)
    end

    function _assert_same_pmodule_structure(A, B, role)
        A === B || _same_pmodule(A, B) || error("yoneda_product: incompatible $role.")
    end

    # Compose P_target(L)[p+q] -> P(L)[p+q] -> P(M)[p] before applying Hom.
    # The first map is the comparison over id_L when the resolutions differ.
    function _yoneda_cocycle(left, p, beta, right, q, alpha, target, comparison)
        lift = _lift_cocycle_to_chainmap_coeff(right.res, left.res, right, q, alpha; upto=p)
        coeff = comparison === nothing ? last(lift) : last(lift) * comparison
        k = p + q + 1
        blocks = _hom_blocks(target.res.gens[k], left.res.gens[p+1], coeff)
        return _apply_blocks(left.N, blocks, left.offsets[p+1], target.offsets[k], beta)
    end

    """
        yoneda_product(E_MN, p, beta, E_LM, q, alpha; ELN=nothing, return_cocycle=false)

    Compose a class in `Ext^p(M,N)` with one in `Ext^q(L,M)`, in that order.
    Supply coordinate vectors in the bases of the projective Ext spaces.
    The result is `(target, coords)` in degree `p+q` of `Ext(L,N)`. Set
    `return_cocycle=true` to receive `(target, coords, cocycle)` in the same
    target resolution. No extra sign is inserted.

    Compute the two inputs through degrees `p` and `q` respectively. The
    resolution of `L` in `E_LM` must reach degree `p+q` for the lift.
    Supply `ELN` computed through degree `p+q`, possibly in a different
    resolution of `L`. If omitted, the target is computed from the right
    resolution, which then needs the next differential in degree `p+q+1`.
    """
    function yoneda_product(E_MN::ExtSpaceProjective{K}, p::Int, beta_coords::AbstractVector{K},
                            E_LM::ExtSpaceProjective{K}, q::Int, alpha_coords::AbstractVector{K};
                            ELN::Union{Nothing,ExtSpaceProjective{K}}=nothing,
                            return_cocycle::Bool=false) where {K}
        target, comparison = _yoneda_target(E_MN, p, E_LM, q, ELN)
        beta = representative(E_MN, p, beta_coords)
        alpha = representative(E_LM, q, alpha_coords)
        z = _yoneda_cocycle(E_MN, p, beta, E_LM, q, alpha, target, comparison)
        coords = coordinates(target, p + q, z)
        return return_cocycle ? (target, coords, z) : (target, coords)
    end

    # Each right class gives one lift acting on all the left representatives.
    # Both batch results and explicit multiplication tables use this ordering.
    function _yoneda_columns!(products, cocycles, left, p, betas, right, q, alphas, target, comparison)
        for (i, alpha) in enumerate(eachcol(alphas))
            z = _yoneda_cocycle(left, p, betas, right, q, alpha, target, comparison)
            products[:, :, i] = ChainComplexes.cohomology_coordinates(target.cohom[p+q+1], z)
            cocycles === nothing || (cocycles[:, :, i] = z)
        end
        return products
    end

    """
        yoneda_product(E_MN, p, B::AbstractMatrix, E_LM, q, A::AbstractMatrix;
                       ELN=nothing, return_cocycle=false)

    Compose each column of `B` with each column of `A`. The result is
    `(target, C)`, where `C[:, j, i]` represents `B[:, j]` after `A[:, i]`.
    The dimensions are `(dim(target,p+q), size(B,2), size(A,2))`.

    Each right class is lifted once. With `return_cocycle=true`, the third
    result stores target cocycles in the same order. Empty column collections
    are allowed and the degree, module and coordinate checks still apply.
    """
    function yoneda_product(E_MN::ExtSpaceProjective{K}, p::Int, B::AbstractMatrix{K},
                            E_LM::ExtSpaceProjective{K}, q::Int, A::AbstractMatrix{K};
                            ELN::Union{Nothing,ExtSpaceProjective{K}}=nothing,
                            return_cocycle::Bool=false) where {K}
        target, comparison = _yoneda_target(E_MN, p, E_LM, q, ELN)
        size(B, 1) == dim(E_MN, p) || throw(DimensionMismatch("yoneda_product: wrong number of rows in beta coordinates"))
        size(A, 1) == dim(E_LM, q) || throw(DimensionMismatch("yoneda_product: wrong number of rows in alpha coordinates"))
        nb, na = size(B, 2), size(A, 2)
        products = Array{K}(undef, dim(target, p+q), nb, na)
        cocycles = return_cocycle ? Array{K}(undef, target.offsets[p+q+1][end], nb, na) : nothing
        if nb > 0 && na > 0
            betas = ChainComplexes.cohomology_representative(E_MN.cohom[p+1], B)
            alphas = ChainComplexes.cohomology_representative(E_LM.cohom[q+1], A)
            _yoneda_columns!(products, cocycles, E_MN, p, betas, E_LM, q, alphas, target, comparison)
        end
        return return_cocycle ? (target, products, cocycles) : (target, products)
    end

    """
        ExtAlgebra(M; opts=DerivedFunctorOptions())

    Compute the graded algebra `Ext^*(M,M)` in a single projective resolution.
    The product `x * y` composes the two classes directly unless a table for
    their degrees is already cached. To build tables for repeated products,
    call `multiplication_matrix(A, p, q)` for one pair or `precompute!(A)`
    for all pairs within the truncation.
    """
    mutable struct ExtAlgebra{K} <: _CoefficientObject{K}
        lock::ReentrantLock
        E::ExtSpaceProjective{K}
        mult_cache::Dict{Tuple{Int,Int}, Matrix{K}}
        unit_coords::Union{Nothing, Vector{K}}
        tmin::Int
        tmax::Int
    end

    """
        degree_range(A::ExtAlgebra) -> UnitRange{Int}
    """
    degree_range(A::ExtAlgebra) = A.tmin:A.tmax

    @inline nonzero_degrees(A::ExtAlgebra) = [t for t in degree_range(A) if dim(A, t) != 0]

    @inline function generator_degrees(A::ExtAlgebra)
        out = Int[]
        for t in degree_range(A)
            append!(out, fill(t, dim(A, t)))
        end
        return out
    end

    @inline algebra_field(A::ExtAlgebra) = A.field
    @inline total_dimension(A::ExtAlgebra) = sum(dim(A, t) for t in degree_range(A))

    """
        algebra_summary(A::ExtAlgebra) -> NamedTuple

    Cheap-first summary of an `ExtAlgebra`.

    This reports the graded support, total graded dimension, and current
    multiplication-cache state without forcing any new Yoneda products.

    Use this before asking for `basis(A, t)`, products of homogeneous elements,
    or explicit `ExtElement`s when you are exploring an algebra interactively.
    """
    @inline function algebra_summary(A::ExtAlgebra)
        return (
            kind=:ext_algebra,
            provenance=provenance(A),
            field=algebra_field(A),
            degree_range=degree_range(A),
            nonzero_degrees=Tuple(nonzero_degrees(A)),
            total_dimension=total_dimension(A),
            cached_products=lock(() -> length(A.mult_cache), A.lock),
        )
    end

    """
        underlying_ext_space(A::ExtAlgebra)

    Return the underlying graded Ext-space model carried by `A`.

    This is the owner-level accessor to the canonical additive model used for
    coordinates, bases, and representatives. Use it only when you need the full
    graded-space interface; for ordinary inspection start with
    `algebra_summary(A)`.
    """
    @inline underlying_ext_space(A::ExtAlgebra) = A.E

    """
        cached_product_degrees(A::ExtAlgebra)

    Return the currently cached Yoneda-product degree pairs for `A`.

    Only explicit requests via `multiplication_matrix` or `precompute!`
    populate the cache. Inspecting it does no multiplication.
    """
    @inline cached_product_degrees(A::ExtAlgebra) = lock(() -> sort!(collect(keys(A.mult_cache))), A.lock)

    function Base.show(io::IO, A::ExtAlgebra)
        d = algebra_summary(A)
        print(io, "ExtAlgebra(nonzero_degrees=", repr(d.nonzero_degrees),
              ", cached_products=", d.cached_products, ")")
    end

    function Base.show(io::IO, ::MIME"text/plain", A::ExtAlgebra)
        d = algebra_summary(A)
        print(io, "ExtAlgebra",
              "\n  field: ", d.field,
              "\n  degree_range: ", repr(d.degree_range),
              "\n  nonzero_degrees: ", repr(d.nonzero_degrees),
              "\n  total_dimension: ", d.total_dimension,
              "\n  cached_product_degrees: ", repr(cached_product_degrees(A)))
    end

    """
        representative(A::ExtAlgebra, t::Int, coords::AbstractVector; model=:canonical)

    Delegate to the underlying ExtSpaceProjective model stored in `A.E`.
    """
    function representative(A::ExtAlgebra, t::Int, coords::AbstractVector; model::Symbol = :canonical)
        return representative(A.E, t, coords; model=model)
    end

    """
        coordinates(A::ExtAlgebra, t::Int, cocycle; model=:canonical)

    Delegate to the underlying ExtSpaceProjective model stored in `A.E`.
    """
    function coordinates(A::ExtAlgebra, t::Int, cocycle; model::Symbol = :canonical)
        return coordinates(A.E, t, cocycle; model=model)
    end


    """
        ExtElement(A::ExtAlgebra{K}, deg::Int, coords::Vector{K})

    A homogeneous element of Ext^deg(M,M), expressed in the basis chosen by `A.E`.

    This is deliberately lightweight: it is just (algebra handle, degree, coordinate vector).
    Use:
    - `element(A, deg, coords)` to construct,
    - `basis(A, deg)` or `A[deg, i]` for basis elements,
    - multiplication via `*`.
    """
    struct ExtElement{K} <: _CoefficientObject{K}
        A::ExtAlgebra{K}
        deg::Int
        coords::Vector{K}
    end

    @inline function _element_summary(kind::Symbol, x)
        coords = element_coordinates(x)
        return (
            kind=kind,
            provenance=provenance(x),
            field=algebra_field(parent_algebra(x)),
            degree=element_degree(x),
            coordinate_length=length(coords),
            nonzero_coordinates=count(y -> !iszero(y), coords),
            is_zero=all(iszero, coords),
        )
    end

    """
        parent_algebra(x::ExtElement)

    Return the `ExtAlgebra` that owns `x`.
    """
    @inline parent_algebra(x::ExtElement) = x.A

    """
        element_degree(x::ExtElement)

    Return the homogeneous cohomological degree of `x`.
    """
    @inline element_degree(x::ExtElement) = x.deg

    """
        element_coordinates(x::ExtElement)

    Return the coordinate vector of `x` in the basis carried by its parent
    `ExtAlgebra`.

    This is the semantic accessor preferred over direct field access in user
    code. It is equivalent to `coordinates(x)`.
    """
    @inline element_coordinates(x::ExtElement) = x.coords

    function Base.show(io::IO, x::ExtElement)
        d = _element_summary(:ext_element, x)
        print(io, "ExtElement(degree=", d.degree,
              ", nnz=", d.nonzero_coordinates, ")")
    end

    function Base.show(io::IO, ::MIME"text/plain", x::ExtElement)
        d = _element_summary(:ext_element, x)
        print(io, "ExtElement",
              "\n  field: ", d.field,
              "\n  degree: ", d.degree,
              "\n  coordinate_length: ", d.coordinate_length,
              "\n  nonzero_coordinates: ", d.nonzero_coordinates,
              "\n  is_zero: ", d.is_zero)
    end

    # ----------------------------
    # Construction
    # ----------------------------

    """
        ExtAlgebra(M, df::DerivedFunctorOptions) -> ExtAlgebra{K}
        ExtAlgebra(M::FringeModule{K}, df::DerivedFunctorOptions) -> ExtAlgebra{K}

    Construct the (truncated) graded Ext algebra Ext^*(M,M) up to degree df.maxdeg.

    Internally this chooses (once) a projective resolution and computes Ext using the
    projective-resolution model. Multiplication is via Yoneda products.

    Use `multiplication_matrix(A, p, q)` to cache a table for repeated products.
    Concurrent requests share the first completed table for each degree pair.

    Cheap-first workflow
    - Start with `algebra_summary(A)`, `nonzero_degrees(A)`, and
      `generator_degrees(A)`.
    - Ask for `basis(A, t)`, products of homogeneous elements, or explicit
      `ExtElement`s only when you need multiplicative coordinates.
    """
    function ExtAlgebra(M::PModule{K}, df::DerivedFunctorOptions) where {K}
        _validate_native_derived_options(df, "ExtAlgebra", :projective)
        E = _Ext_projective(M, M; maxdeg=df.maxdeg)
        return ExtAlgebra{K}(ReentrantLock(), E, Dict{Tuple{Int,Int}, Matrix{K}}(), nothing, E.tmin, E.tmax)
    end

    function ExtAlgebra(M::FringeModule{K}, df::DerivedFunctorOptions) where {K}
        return ExtAlgebra(pmodule_from_fringe(M), df)
    end




    # ----------------------------
    # Basic queries and constructors for elements
    # ----------------------------

    "Dimension of Ext^deg(M,M) in the basis chosen by the underlying Ext space."
    dim(A::ExtAlgebra{K}, deg::Int) where {K} = dim(A.E, deg)

    """
        element(A::ExtAlgebra{K}, deg::Int, coords::AbstractVector{K}) -> ExtElement{K}

    Construct a homogeneous Ext element in degree `deg` with the given coordinate vector.
    """
    function element(A::ExtAlgebra{K}, deg::Int, coords::AbstractVector{K}) where {K}
        if deg < 0 || deg > A.tmax
            error("element: degree must satisfy 0 <= deg <= tmax.")
        end
        d = dim(A, deg)
        if length(coords) != d
            error("element: expected coordinate vector of length $d in degree $deg, got length $(length(coords)).")
        end
        return ExtElement{K}(A, deg, Vector{K}(coords))
    end


    """
        basis(A::ExtAlgebra{K}, deg::Int) -> Vector{ExtElement{K}}

    Return the standard coordinate basis of Ext^deg(M,M) as ExtElement objects.
    """
    function basis(A::ExtAlgebra{K}, deg::Int) where {K}
        d = dim(A, deg)
        out = Vector{ExtElement{K}}(undef, d)
        for i in 1:d
            c = zeros(K, d)
            c[i] = one(K)
            out[i] = ExtElement{K}(A, deg, c)
        end
        return out
    end


    """
        A[deg, i] -> ExtElement

    Indexing convenience: the i-th basis element in degree `deg`.
    """
    function Base.getindex(A::ExtAlgebra{K}, deg::Int, i::Int) where {K}
        d = dim(A, deg)
        if i < 1 || i > d
            error("ExtAlgebra getindex: basis index i=$i out of range 1:$d in degree $deg.")
        end
        c = zeros(K, d)
        c[i] = one(K)
        return ExtElement{K}(A, deg, c)
    end


    "Return the coordinate vector of an ExtElement."
    coordinates(x::ExtElement{K}) where {K} = element_coordinates(x)

    """
        representative(x::ExtElement{K}) -> Vector{K}

    Return a cocycle representative (in the internal cochain model) for the Ext class.
    This is useful for debugging and for users who want explicit representatives.
    """
    representative(x::ExtElement{K}) where {K} = representative(x.A.E, x.deg, x.coords)


    # ----------------------------
    # Linear structure on ExtElement
    # ----------------------------

    function _assert_same_algebra(x::ExtElement{K}, y::ExtElement{K}, ctx::String) where {K}
        if x.A !== y.A
            error("$ctx: elements live in different ExtAlgebra objects.")
        end
        if x.deg != y.deg
            error("$ctx: degrees differ (deg(x)=$(x.deg), deg(y)=$(y.deg)).")
        end
        return nothing
    end

    Base.:+(x::ExtElement{K}, y::ExtElement{K}) where {K} = (_assert_same_algebra(x, y, "ExtElement +");
                                                    ExtElement{K}(x.A, x.deg, x.coords + y.coords))

    Base.:-(x::ExtElement{K}, y::ExtElement{K}) where {K} = (_assert_same_algebra(x, y, "ExtElement -");
                                                    ExtElement{K}(x.A, x.deg, x.coords - y.coords))

    Base.:-(x::ExtElement{K}) where {K} = ExtElement{K}(x.A, x.deg, -x.coords)

    Base.:*(c::K, x::ExtElement{K}) where {K} =
        ExtElement{K}(x.A, x.deg, c .* x.coords)
    Base.:*(x::ExtElement{K}, c::K) where {K} = c * x

    Base.:*(c::Integer, x::ExtElement{K}) where {K} =
        coerce(x.field, c) * x
    Base.:*(x::ExtElement{K}, c::Integer) where {K} = c * x

    Base.iszero(x::ExtElement{K}) where {K} = all(x.coords .== 0)


    # ----------------------------
    # Unit element in Ext^0(M,M)
    # ----------------------------


    """
        unit(A::ExtAlgebra{K}) -> ExtElement{K}

    Return the multiplicative identity in Ext^0(M,M).

    Mathematically, Ext^0(M,M) = Hom(M,M), and the unit is id_M.
    In the projective-resolution model
        ... -> P_1 -> P_0 -> M -> 0,
    the inclusion Hom(M,M) -> Hom(P_0,M) sends id_M to the augmentation map P_0 -> M.
    That augmentation is a cocycle in C^0 and represents the unit class in H^0.
    """
    function unit(A::ExtAlgebra{K}) where {K}
        coords = lock(() -> A.unit_coords, A.lock)
        if coords === nothing
            computed = if dim(A, 0) == 0
                # Zero module edge case: Ext^0(0,0) is 0 as a vector space.
                zeros(K, 0)
            else
                cocycle = _cochain_vector_from_morphism(A.E, 0, A.E.res.aug)
                coordinates(A.E, 0, cocycle)
            end
            coords = lock(A.lock) do
                A.unit_coords === nothing && (A.unit_coords = computed)
                A.unit_coords
            end
        end
        return ExtElement{K}(A, 0, copy(coords))
    end

    Base.one(A::ExtAlgebra{K}) where {K} = unit(A)

    """
        check_ext_algebra(A; throw=false) -> NamedTuple

    Validate the cheap structural contracts of an `ExtAlgebra`.

    This checks cached multiplication matrix sizes, unit-coordinate dimensions,
    and graded dimension bookkeeping without forcing any new multiplication work.
    """
    function check_ext_algebra(A::ExtAlgebra{K}; throw::Bool=false) where {K}
        return lock(A.lock) do
            issues = String[]
            for ((p, q), MU) in A.mult_cache
                expected = (dim(A, p + q), dim(A, p) * dim(A, q))
                size(MU) == expected ||
                    push!(issues, "cached multiplication matrix for degrees ($p,$q) has size $(size(MU)) but expected $expected.")
            end
            if A.unit_coords !== nothing
                length(A.unit_coords) == dim(A, 0) ||
                    push!(issues, "unit coordinates must have length $(dim(A, 0)).")
            end
            length(generator_degrees(A)) == total_dimension(A) ||
                push!(issues, "generator degree list must match the total graded dimension.")
            report = _derived_validation_report(
                :ext_algebra,
                isempty(issues);
                field=algebra_field(A),
                degree_range=degree_range(A),
                total_dimension=total_dimension(A),
                cached_products=length(A.mult_cache),
                issues=issues,
            )
            throw && !report.valid && _throw_invalid_derived_functor(:check_ext_algebra, issues)
            return report
        end
    end

    @inline _product_degrees(p::Int, q::Int, n::Int) = 0 <= p <= n && 0 <= q <= n - p

    function _cached_product(A::ExtAlgebra, p, q)
        _product_degrees(p, q, A.tmax) ||
            throw(ArgumentError("Yoneda product degrees exceed the computed range $(degree_range(A))."))
        return lock(() -> get(A.mult_cache, (p, q), nothing), A.lock)
    end

    """
        multiplication_matrix(A::ExtAlgebra, p, q)

    Compute or reuse the Yoneda structure constants for one degree pair.
    Column `(i-1)*dim(A,q)+j` is the product of left basis vector `i` with
    right basis vector `j`, so the matrix acts on `kron(left, right)`.
    Both degrees and their sum must lie in the computed range. Copy the
    returned matrix before editing it as the algebra shares this cache.
    """
    function multiplication_matrix(A::ExtAlgebra{K}, p::Int, q::Int) where {K}
        cached = _cached_product(A, p, q)
        cached === nothing || return cached
        dp, dq, dr = dim(A, p), dim(A, q), dim(A, p+q)
        table = Matrix{K}(undef, dr, dp * dq)
        if !isempty(table)
            E = A.E
            betas = ChainComplexes.basis(E.cohom[p+1])
            alphas = ChainComplexes.basis(E.cohom[q+1])
            # Write directly into the table. The right index varies fastest
            # in kron(x, y), while batches are indexed by (output, left, right).
            products = PermutedDimsArray(reshape(table, dr, dq, dp), (1, 3, 2))
            _yoneda_columns!(products, nothing, E, p, betas, E, q, alphas, E, nothing)
        end
        return lock(() -> get!(A.mult_cache, (p, q), table), A.lock)
    end

    """
        multiply(A::ExtAlgebra, p, x, q, y)

    Multiply the coordinate vectors of two homogeneous classes. Use an
    existing multiplication matrix if available. Otherwise lift only `y`
    and compose with `x`, leaving the table cache unchanged.
    """
    function multiply(A::ExtAlgebra{K}, p::Int, x::AbstractVector{K}, q::Int, y::AbstractVector{K}) where {K}
        table = _cached_product(A, p, q)
        dp, dq, dr = dim(A, p), dim(A, q), dim(A, p+q)
        length(x) == dp || error("multiply: expected $dp left coordinates, got $(length(x)).")
        length(y) == dq || error("multiply: expected $dq right coordinates, got $(length(y)).")
        (dp == 0 || dq == 0 || dr == 0) && return zeros(K, dr)
        table === nothing && return last(yoneda_product(A.E, p, x, A.E, q, y; ELN=A.E))
        return Vector{K}(FieldLinAlg._matmul(table, kron(x, y)))
    end

    """
        precompute!(A::ExtAlgebra)

    Compute and cache all multiplication matrices with `p+q <= A.tmax`.
    """
    function precompute!(A::ExtAlgebra)
        for p in 0:A.tmax, q in 0:(A.tmax - p)
            multiplication_matrix(A, p, q)
        end
        return A
    end

    function Base.:*(x::ExtElement{K}, y::ExtElement{K}) where {K}
        x.A === y.A || error("ExtElement *: elements live in different ExtAlgebra objects.")
        coords = multiply(x.A, x.deg, x.coords, y.deg, y.coords)
        return ExtElement{K}(x.A, x.deg + y.deg, coords)
    end

    # Tensor the component P_s -> P_{s-m} with the right module.
    function _tor_action(T::TorSpaceSecond{K}, s, m, coeffs) where {K}
        s < m && return zeros(K, 0, dim(T, s))
        j, k = s + 1, s - m + 1
        blocks = _tensor_blocks(T.resL.gens[j], T.resL.gens[k], coeffs[k])
        reps = ChainComplexes.basis(T.homol[j])
        images = _apply_blocks(T.Rop, blocks, T.offsets[j], T.offsets[k], reps)
        return ChainComplexes.homology_coordinates(T.homol[k], images)
    end

    """
        ext_action_on_tor(A, T, x; s)
        ext_action_on_tor(A, T, x; opts=DerivedFunctorOptions())
        ext_action_on_tor(A, T, x, opts)

    For a class `x` in degree `m` of `A = Ext^*(L,L)`, return the matrix
    from `Tor_s(Rop,L)` to `Tor_{s-m}(Rop,L)` in the homology bases of `T`.
    The matrix has zero rows for `s < m`. Construct Tor in the second
    variable with `res=A.E.res` to use the same resolution coordinates.

    Specify either one source degree `s` or options for the range
    `0:opts.maxdeg`. The range form returns a vector indexed by `s+1`
    and shares a single lift of `x`. All source degrees must exist in `T`.

    The unit acts by the identity. The action of `x*y` applies `y` first,
    then `x` in degree `s-deg(y)`. No Tor multiplication is required.
    """
    function ext_action_on_tor(A::ExtAlgebra{K}, T::TorSpaceSecond{K}, x::ExtElement{K};
                               s::Union{Nothing,Int}=nothing,
                               opts::Union{Nothing,DerivedFunctorOptions}=nothing) where {K}
        maxdeg = if s === nothing
            df = isnothing(opts) ? DerivedFunctorOptions() : opts
            _validate_native_derived_options(df, "ext_action_on_tor", :second)
            df.maxdeg
        else
            opts === nothing || throw(ArgumentError("ext_action_on_tor: specify either s or opts."))
            s
        end
        maxdeg in degree_range(T) || throw(ArgumentError(
            "ext_action_on_tor: source degree $maxdeg is outside $(degree_range(T))."))
        x.A === A || throw(ArgumentError("ext_action_on_tor: x must belong to the supplied Ext algebra."))
        m = x.deg
        m in degree_range(A) || throw(ArgumentError(
            "ext_action_on_tor: Ext degree m=$m is outside $(degree_range(A))."))
        length(x.coords) == dim(A, m) || throw(DimensionMismatch(
            "ext_action_on_tor: expected $(dim(A, m)) Ext coordinates, got $(length(x.coords))."))
        _same_projective_resolution_model(A.E.res, T.resL) || throw(ArgumentError(
            "ext_action_on_tor: the resolution models differ; construct Tor with res=A.E.res."))

        coeffs = if maxdeg >= m
            alpha = representative(A.E, m, x.coords)
            _lift_cocycle_to_chainmap_coeff(A.E.res, A.E.res, A.E, m, alpha; upto=maxdeg-m)
        end
        s === nothing || return _tor_action(T, s, m, coeffs)
        return [_tor_action(T, t, m, coeffs) for t in 0:maxdeg]
    end

    ext_action_on_tor(A::ExtAlgebra{K}, T::TorSpaceSecond{K}, x::ExtElement{K},
                      df::DerivedFunctorOptions) where {K} = ext_action_on_tor(A, T, x; opts=df)

    # ============================================================
    # TorAlgebra with lazy mu_chain generation (generator + cache)
    # ============================================================

    """
        TorAlgebra(T; mu_chain=Dict(), mu_chain_gen=nothing, unit_coords=nothing)

    Equip a computed Tor space with explicitly supplied multiplication data.
    Arbitrary right and left modules do not determine a canonical Tor algebra.

    Mathematical input:
    - `T` is a Tor computation object (either TorSpace or TorSpaceSecond).
    - A chain-level product is given by matrices

        mu_chain[(p,q)] : C_p tensor C_q -> C_{p+q}

    in the chosen chain bases, with input coordinates `kron(x, y)` for
    `x in C_p` and `y in C_q` (the right factor varies fastest).
    Products must preserve cycles and boundaries. Every induced product checks
    these conditions before returning or caching a homology multiplication.

    Practical API:
    - You may supply all maps explicitly via `mu_chain`.
    - Or, supply a lazy generator `mu_chain_gen(p,q)` that returns the required sparse matrix.
    The result is cached in `A.mu_chain` automatically on first use.

    Cache publication is synchronized; product construction runs outside the cache
    lock. A generator must therefore support concurrent independent calls, including
    repeated calls for one degree pair, and return the same product until replaced
    with a setter. Mutating captured generator state is unsupported.
    Supplied and cached matrices are treated as
    read-only; use the setters below to replace products.

    Use `check_tor_algebra(A; algebraic=true)` to additionally check the chain
    Leibniz rule, associativity on homology, and both unit identities when
    `unit_coords` is supplied. A unit is an H_0 class, not a chosen strict chain
    unit. Associativity is checked through the computed Tor degree range; no
    assertion is made about uncomputed products. Leibniz checks also require
    chain products in the extra incoming-boundary degree `maxdeg + 1`.
    Missing products are not assumed zero unless their source or target chain
    group is zero. Without `unit_coords`, the algebra may be nonunital.
    """
    mutable struct TorAlgebra{K} <: _CoefficientObject{K}
        lock::ReentrantLock
        generation::UInt
        T::Union{TorSpace{K},TorSpaceSecond{K}}
        mu_chain::Dict{Tuple{Int,Int}, SparseMatrixCSC{K, Int}}
        mu_chain_gen::Union{Nothing, Function}
        mu_H_cache::Dict{Tuple{Int,Int}, Matrix{K}}
        unit_coords::Union{Nothing, Vector{K}}
    end

    """
        TorAlgebra(T; mu_chain=Dict(), mu_chain_gen=nothing, unit_coords=nothing)

    Constructor with optional lazy generator.
    """
    function TorAlgebra(T::Union{TorSpace{K},TorSpaceSecond{K}};
        mu_chain::Dict{Tuple{Int,Int}, SparseMatrixCSC{K,Int}}=Dict{Tuple{Int,Int}, SparseMatrixCSC{K,Int}}(),
        mu_chain_gen::Union{Nothing,Function}=nothing,
        unit_coords::Union{Nothing,Vector{K}}=nothing) where {K}
        A = TorAlgebra{K}(ReentrantLock(), UInt(0), T, copy(mu_chain), mu_chain_gen,
                         Dict{Tuple{Int,Int}, Matrix{K}}(),
                         unit_coords === nothing ? nothing : copy(unit_coords))
        check_tor_algebra(A; throw=true)
        return A
    end

    function TorAlgebra(T::Any; kwargs...)
        error("TorAlgebra: expected TorSpace{K} or TorSpaceSecond{K}, got $(typeof(T))")
    end

    degree_range(A::TorAlgebra) = degree_range(A.T)
    dim(A::TorAlgebra, deg::Int) = dim(A.T, deg)
    @inline nonzero_degrees(A::TorAlgebra) = [t for t in degree_range(A) if dim(A.T, t) != 0]

    @inline function generator_degrees(A::TorAlgebra)
        out = Int[]
        for t in degree_range(A)
            append!(out, fill(t, dim(A.T, t)))
        end
        return out
    end

    @inline algebra_field(A::TorAlgebra) = A.field
    @inline total_dimension(A::TorAlgebra) = sum(dim(A, t) for t in degree_range(A))

    """
        algebra_summary(A::TorAlgebra) -> NamedTuple

    Cheap-first summary of a `TorAlgebra`.

    This reports the graded support, total graded dimension, and the currently
    cached chain- and homology-level products without generating new
    multiplication data.

    Use this before asking for explicit `TorElement`s or multiplication
    matrices.
    """
    @inline function algebra_summary(A::TorAlgebra)
        return lock(A.lock) do
            return (
                kind=:tor_algebra,
                provenance=provenance(A),
                field=algebra_field(A),
                degree_range=degree_range(A),
                nonzero_degrees=Tuple(nonzero_degrees(A)),
                total_dimension=total_dimension(A),
                cached_chain_products=length(A.mu_chain),
                cached_homology_products=length(A.mu_H_cache),
                has_lazy_generator=A.mu_chain_gen !== nothing,
                has_unit=A.unit_coords !== nothing,
            )
        end
    end

    """
        underlying_tor_space(A::TorAlgebra)

    Return the graded Tor-space model carried by `A`.

    This is the additive model underlying Tor coordinates and representatives.
    Use it when you need chain-level or graded-space access; for ordinary
    inspection start with `algebra_summary(A)`.
    """
    @inline underlying_tor_space(A::TorAlgebra) = A.T

    """
        cached_product_degrees(A::TorAlgebra)

    Return the currently cached degree pairs for chain- or homology-level Tor
    products.

    The result is cheap and purely inspectable: it does not trigger generation
    of new chain products or induced homology products.
    """
    @inline function cached_product_degrees(A::TorAlgebra)
        return lock(A.lock) do
            sort!(collect(union(Set(keys(A.mu_chain)), Set(keys(A.mu_H_cache)))))
        end
    end

    function Base.show(io::IO, A::TorAlgebra)
        d = algebra_summary(A)
        print(io, "TorAlgebra(nonzero_degrees=", repr(d.nonzero_degrees),
              ", cached_products=", repr(cached_product_degrees(A)), ")")
    end

    function Base.show(io::IO, ::MIME"text/plain", A::TorAlgebra)
        d = algebra_summary(A)
        print(io, "TorAlgebra",
              "\n  field: ", d.field,
              "\n  degree_range: ", repr(d.degree_range),
              "\n  nonzero_degrees: ", repr(d.nonzero_degrees),
              "\n  total_dimension: ", d.total_dimension,
              "\n  cached_product_degrees: ", repr(cached_product_degrees(A)),
              "\n  has_lazy_generator: ", d.has_lazy_generator)
    end

    """
        check_tor_algebra(A; algebraic=false, throw=false) -> NamedTuple

    Validate the cheap structural contracts of a `TorAlgebra`.

    This checks cached chain-level and homology-level product sizes and the
    degree bookkeeping of the underlying Tor space without forcing any new
    product computations.

    With `algebraic=true`, use a consistent snapshot of the product data to
    check descent, the chain Leibniz rule through the extra incoming-boundary
    degree, associativity on homology through `last(degree_range(A))`, and
    both unit identities if a unit was supplied. This may generate every
    needed product and is intentionally opt-in. It does not fill the original
    algebra's product caches. Strict associativity or a strict unit on chains
    is not required.

    The report distinguishes `checks=:structural` from `checks=:algebraic`
    and gives `verified_through` only for a successful algebraic check.
    A structural success alone does not certify an algebra.
    """
    function check_tor_algebra(A::TorAlgebra{K}; algebraic::Bool=false, throw::Bool=false) where {K}
        snapshot = _tor_algebra_snapshot(A)
        issues = String[]
        T = snapshot.T
        n = last(degree_range(snapshot))
        original_pairs = Tuple(cached_product_degrees(snapshot))
        for ((p, q), MU) in snapshot.mu_H_cache
            if !_product_degrees(p, q, n)
                push!(issues, "cached homology product ($p,$q) is outside degrees 0:$n.")
            else
                expected = (dim(snapshot, p + q), dim(snapshot, p) * dim(snapshot, q))
                size(MU) == expected || push!(issues, "cached homology product ($p,$q) has size $(size(MU)); expected $expected.")
            end
        end
        for ((p, q), mu) in snapshot.mu_chain
            try
                _tor_check_chain_product(T, p, q, mu)
            catch err
                err isa ArgumentError || rethrow()
                push!(issues, sprint(showerror, err))
            end
        end
        u = snapshot.unit_coords
        if u !== nothing
            length(u) == dim(snapshot, 0) || push!(issues, "unit coordinates must have length $(dim(snapshot, 0)).")
        end
        if algebraic && isempty(issues)
            # Recompute from chain data, so stale/hand-built homology tables do
            # not conceal an invalid product in the underlying chain model.
            stored_products = copy(snapshot.mu_H_cache)
            empty!(snapshot.mu_H_cache)
            try
                _check_tor_algebraic!(issues, snapshot)
                for (pair, stored) in stored_products
                    stored == snapshot.mu_H_cache[pair] ||
                        push!(issues, "cached homology product $pair disagrees with the supplied chain product.")
                end
            catch err
                (err isa ArgumentError || err isa ErrorException || err isa DimensionMismatch) || rethrow()
                push!(issues, sprint(showerror, err))
            end
        end
        report = _derived_validation_report(
            :tor_algebra, isempty(issues); field=algebra_field(snapshot),
            degree_range=degree_range(snapshot), total_dimension=total_dimension(snapshot),
            cached_product_degrees=original_pairs,
            checks=algebraic ? :algebraic : :structural,
            verified_through=algebraic && isempty(issues) ? n : nothing,
            unit_supplied=u !== nothing, issues=issues)
        throw && !report.valid && _throw_invalid_derived_functor(:check_tor_algebra, issues)
        return report
    end

    function _tor_algebra_snapshot(A::TorAlgebra{K}) where {K}
        return lock(A.lock) do
            TorAlgebra{K}(ReentrantLock(), A.generation, A.T, copy(A.mu_chain),
                          A.mu_chain_gen, copy(A.mu_H_cache),
                          A.unit_coords === nothing ? nothing : copy(A.unit_coords))
        end
    end

    function _tor_check_chain_product(T, p::Int, q::Int, mu)
        n = length(T.dims) - 1
        _product_degrees(p, q, n) ||
            throw(ArgumentError("Tor chain product ($p,$q) is outside available chain degrees 0:$n."))
        expected = (T.dims[p + q + 1], T.dims[p + 1] * T.dims[q + 1])
        size(mu) == expected || throw(ArgumentError("Tor chain product ($p,$q) has size $(size(mu)); expected $expected."))
        return nothing
    end

    # For fixed x, stream the right columns. The right index varies
    # fastest, as in kron(x, y). No tensor product of basis matrices is needed.
    function _tor_product_columns(H, mu::AbstractMatrix{K}, x, Y, p, q) where {K}
        images = Matrix{K}(undef, H.dimC, size(Y, 2))
        for (j, y) in enumerate(eachcol(Y))
            images[:, j] = mu * kron(x, y)
        end
        return try
            ChainComplexes.homology_coordinates(H, images)
        catch err
            (err isa ErrorException || err isa ArgumentError) || rethrow()
            throw(ArgumentError("Tor product ($p,$q) does not preserve cycles: $(sprint(showerror, err))"))
        end
    end

    function _tor_product_coordinates(T, p, q, mu::AbstractMatrix{K}, factors) where {K}
        _tor_check_chain_product(T, p, q, mu)
        Hp, Hq, Hr = T.homol[p+1], T.homol[q+1], T.homol[p+q+1]
        Rp, Rq = ChainComplexes.basis(Hp), ChainComplexes.basis(Hq)
        # Z = B + span(R). These two conditions check independence of
        # representatives on both sides, even for a single requested product.
        for (X, Y) in ((Hp.B, Hq.Z), (Rp, Hq.B))
            size(Y, 2) == 0 && continue
            for x in eachcol(X)
                iszero(_tor_product_columns(Hr, mu, x, Y, p, q)) ||
                    throw(ArgumentError("Tor product ($p,$q) does not preserve boundaries."))
            end
        end

        if factors === nothing
            # Projection of every column below also checks that it is a cycle.
            X, Y = Rp, Rq
        else
            # Certify the whole map without computing all its coordinates.
            # If every chain in the target is a cycle this is automatic.
            if Hr.dimZ < Hr.dimC
                d = T.bd[p+q]
                for x in eachcol(Rp), y in eachcol(Rq)
                    iszero(d * (mu * kron(x, y))) ||
                        throw(ArgumentError("Tor product ($p,$q) does not preserve cycles."))
                end
            end
            a, b = factors
            X = ChainComplexes.homology_representative(Hp, a)
            Y = ChainComplexes.homology_representative(Hq, b)
        end
        n = size(Y, 2)
        out = Matrix{K}(undef, Hr.dimH, size(X, 2) * n)
        for (i, x) in enumerate(eachcol(X))
            out[:, (i-1)*n+1:i*n] = _tor_product_columns(Hr, mu, x, Y, p, q)
        end
        return out
    end

    function _check_tor_algebraic!(issues, A::TorAlgebra{K}) where {K}
        T = A.T
        n = last(degree_range(A))
        # One additional degree is essential: boundaries in H_n come from C_{n+1}.
        for s in 1:(n + 1), p in 0:s
            q = s - p
            mu, _ = _get_mu_chain(A, p, q)
            lhs = T.bd[s] * mu
            rhs = zeros(K, size(lhs))
            if p > 0
                lower, _ = _get_mu_chain(A, p - 1, q)
                Iq = spdiagm(0 => fill(one(K), T.dims[q + 1]))
                rhs .+= lower * kron(T.bd[p], Iq)
            end
            if q > 0
                lower, _ = _get_mu_chain(A, p, q - 1)
                Ip = spdiagm(0 => fill(one(K), T.dims[p + 1]))
                rhs .+= (isodd(p) ? -one(K) : one(K)) .* (lower * kron(Ip, T.bd[q]))
            end
            lhs == rhs || push!(issues, "chain Leibniz identity fails in degrees ($p,$q).")
        end
        for s in 0:n, p in 0:s
            multiplication_matrix(A, p, s - p)
        end
        for s in 0:n, p in 0:s, q in 0:(s - p)
            r = s - p - q
            pq = multiplication_matrix(A, p, q)
            qr = multiplication_matrix(A, q, r)
            Ip = Matrix{K}(I, dim(A, p), dim(A, p))
            Ir = Matrix{K}(I, dim(A, r), dim(A, r))
            lhs = multiplication_matrix(A, p + q, r) * kron(pq, Ir)
            rhs = multiplication_matrix(A, p, q + r) * kron(Ip, qr)
            lhs == rhs || push!(issues, "homology associativity fails in degrees ($p,$q,$r).")
        end
        _check_tor_unit!(issues, A)
        return nothing
    end

    function _check_tor_unit!(issues, A::TorAlgebra{K}) where {K}
        u = A.unit_coords
        u === nothing && return nothing
        for p in degree_range(A)
            Ip = Matrix{K}(I, dim(A, p), dim(A, p))
            lhs = _tor_products(A, 0, p, (u, Ip))
            rhs = _tor_products(A, p, 0, (Ip, u))
            lhs == Ip || push!(issues, "left unit identity fails in degree $p.")
            rhs == Ip || push!(issues, "right unit identity fails in degree $p.")
        end
        return nothing
    end

    # Internal: obtain a chain-level multiplication map, generating it if needed.
    function _get_mu_chain(A::TorAlgebra{K}, p::Int, q::Int) where {K}
        _product_degrees(p, q, length(A.T.dims) - 1) ||
            throw(ArgumentError("Tor chain product degrees ($p,$q) are outside the available range."))
        key = (p,q)
        cached, generator, generation = lock(A.lock) do
            (get(A.mu_chain, key, nothing), A.mu_chain_gen, A.generation)
        end
        cached === nothing || return (cached, generation)
        rows, cols = A.T.dims[p + q + 1], A.T.dims[p + 1] * A.T.dims[q + 1]
        M = if rows == 0 || cols == 0
            spzeros(K, rows, cols)
        elseif generator === nothing
            throw(ArgumentError("TorAlgebra: supply a chain product or generator for degrees ($p,$q); a generic Tor space has no canonical multiplication."))
        else
            generator(p,q)
        end
        isa(M, SparseMatrixCSC{K,Int}) || throw(ArgumentError("mu_chain_gen must return SparseMatrixCSC{$K,Int}."))
        _tor_check_chain_product(A.T, p, q, M)
        return lock(A.lock) do
            # An overlapping setter invalidates publication, not the private
            # result already being computed by this invocation.
            A.generation == generation ? (get!(A.mu_chain, key, M), generation) : (M, generation)
        end
    end

    """
        TorElement(A, deg, coords)

    A Tor class in degree `deg`, expressed in the basis used by `A.T`.
    """
    struct TorElement{K} <: _CoefficientObject{K}
        A::TorAlgebra{K}
        deg::Int
        coords::Vector{K}
    end

    """
        parent_algebra(x::TorElement)

    Return the `TorAlgebra` that owns `x`.
    """
    @inline parent_algebra(x::TorElement) = x.A

    """
        element_degree(x::TorElement)

    Return the homogeneous homological degree of `x`.
    """
    @inline element_degree(x::TorElement) = x.deg

    """
        element_coordinates(x::TorElement)

    Return the coordinate vector of `x` in the basis carried by its parent
    `TorAlgebra`.

    This is the semantic accessor preferred over direct field access in user
    code. It is equivalent to `coordinates(x)`.
    """
    @inline element_coordinates(x::TorElement) = x.coords

    "Return the coordinate vector of a TorElement."
    coordinates(x::TorElement{K}) where {K} = element_coordinates(x)

    function Base.show(io::IO, x::TorElement)
        d = _element_summary(:tor_element, x)
        print(io, "TorElement(degree=", d.degree,
              ", nnz=", d.nonzero_coordinates, ")")
    end

    function Base.show(io::IO, ::MIME"text/plain", x::TorElement)
        d = _element_summary(:tor_element, x)
        print(io, "TorElement",
              "\n  field: ", d.field,
              "\n  degree: ", d.degree,
              "\n  coordinate_length: ", d.coordinate_length,
              "\n  nonzero_coordinates: ", d.nonzero_coordinates,
              "\n  is_zero: ", d.is_zero)
    end

    function element(A::TorAlgebra{K}, deg::Int, coords::AbstractVector{K}) where {K}
        deg in degree_range(A) || throw(ArgumentError("Tor element degree $deg is outside $(degree_range(A))."))
        length(coords) == dim(A, deg) || throw(DimensionMismatch("Tor element expects $(dim(A, deg)) coordinates in degree $deg."))
        return TorElement{K}(A, deg, collect(coords))
    end

    """
        unit(A::TorAlgebra)
        one(A::TorAlgebra)

    Return the supplied H_0 unit after checking its left and right identities
    in every computed degree. No unit is inferred from the chain basis.
    Product data are checked on a consistent snapshot; returned coordinates
    are owned by the element and can be edited without changing the algebra.
    """
    function unit(A::TorAlgebra{K}) where {K}
        snapshot = _tor_algebra_snapshot(A)
        snapshot.unit_coords === nothing && throw(ArgumentError("TorAlgebra has no supplied unit_coords."))
        check_tor_algebra(snapshot; throw=true)
        issues = String[]
        _check_tor_unit!(issues, snapshot)
        isempty(issues) || _throw_invalid_derived_functor(:unit, issues)
        return TorElement{K}(A, 0, copy(snapshot.unit_coords))
    end
    Base.one(A::TorAlgebra) = unit(A)

    """
        set_chain_product!(A, p, q, mu)

    Set the chain-level product map for degrees (p,q).
    This overrides any lazily generated value.
    An overlapping query may finish with its previously captured product, but cannot
    restore that old result to the cache after this setter returns.
    """
    function set_chain_product!(A::TorAlgebra{K}, p::Int, q::Int, mu::SparseMatrixCSC{K,Int}) where {K}
        _tor_check_chain_product(A.T, p, q, mu)
        lock(A.lock) do
            A.mu_chain[(p,q)] = mu
            empty!(A.mu_H_cache)
            A.generation += UInt(1)
        end
        return A
    end

    """
        set_chain_product_generator!(A, gen)

    Attach a lazy generator `gen(p,q)` to supply mu_chain maps on demand.
    Clears caches.
    An overlapping query may finish with its previously captured generator, but its
    result cannot populate the replacement generator's caches.
    """
    function set_chain_product_generator!(A::TorAlgebra{K}, gen::Function) where {K}
        lock(A.lock) do
            A.mu_chain_gen = gen
            empty!(A.mu_chain)
            empty!(A.mu_H_cache)
            A.generation += UInt(1)
        end
        return A
    end

    """
        multiplication_matrix(A, p, q)

    Return the induced multiplication matrix on Tor homology:

        Tor_p x Tor_q -> Tor_{p+q}

    The returned matrix has size:
        dim(Tor_{p+q}) x (dim(Tor_p)*dim(Tor_q)),

    and its column ordering matches `kron(x.coords, y.coords)`, exactly as for
    the supplied chain product. Before publishing a newly computed matrix,
    all cycle products and both boundary-ideal conditions are checked. Thus
    invalid products cannot silently depend on the chosen representatives.
    Associativity and unit identities can be checked separately with
    `check_tor_algebra(A; algebraic=true)`.
    The returned matrix is cached and must be treated as read-only. Copy it before
    editing its entries.
    """
    multiplication_matrix(A::TorAlgebra, p::Int, q::Int) = _tor_products(A, p, q, nothing)

    # Only an explicit request for all basis pairs publishes a homology table.
    function _tor_products(A::TorAlgebra, p, q, factors)
        _product_degrees(p, q, length(A.T.homol) - 1) ||
            throw(ArgumentError("Tor product ($p,$q) is outside computed homology degrees $(degree_range(A))."))
        key = (p, q)
        cached = lock(() -> get(A.mu_H_cache, key, nothing), A.lock)
        if cached !== nothing
            return factors === nothing ? cached : cached * kron(factors...)
        end

        mu, generation = _get_mu_chain(A, p, q)
        out = _tor_product_coordinates(A.T, p, q, mu, factors)
        factors === nothing || return out
        return lock(A.lock) do
            A.generation == generation ? get!(A.mu_H_cache, key, out) : out
        end
    end

    """
        multiply(A, x, y)

    Multiply Tor elements using the registered chain product. If no table
    is cached, check that the product descends to homology and compute the
    requested coordinates. Use `multiplication_matrix` to retain a table
    and avoid repeating the checks for the same degrees.
    """
    function multiply(A::TorAlgebra{K}, x::TorElement{K}, y::TorElement{K}) where {K}
        x.A === A && y.A === A || throw(ArgumentError("Tor factors must belong to the supplied algebra."))
        p, q = x.deg, y.deg
        p in degree_range(A) && q in degree_range(A) || throw(ArgumentError("Tor factor degree is outside the computed range."))
        length(x.coords) == dim(A, p) && length(y.coords) == dim(A, q) ||
            throw(DimensionMismatch("Tor factor coordinate lengths do not match their degrees."))
        out = _tor_products(A, p, q, (x.coords, y.coords))
        return TorElement{K}(A, p + q, vec(out))
    end

end
