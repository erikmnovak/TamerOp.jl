# Hom on the common product, with lazy translation of the basis.

import ..DerivedFunctors: basis_matrix

"""
    CommonRefinementHomSpace{K}

Lazy common-refinement Hom space for modules on different ambient posets.

Mathematically, this represents `Hom(M, N)` after translating `M` and `N` to a
shared refinement poset, currently a product-poset refinement.
This is the abstract Cartesian product of the finite target posets. It does
not use geometric region intersections or identify the computed Hom space
with Hom in an ambient persistence category.

Source/target conventions:
- `dom0` is the original source module before translation,
- `cod0` is the original target module before translation.

Cached versus canonical data:
- `dim_cached` is the cached dimension of the degree-0 Hom space,
- `translated`, `basis_matrix`, and `hom` are lazy caches for the translated
  refinement modules, dense basis matrix, and materialized `HomSpace`,
- users should inspect this object via `describe(H)`, `source(H)`, `target(H)`,
  `dim(H)`, `basis(H)`, and [`basis_matrix`](@ref) rather than by reading cache
  fields directly.

# Examples

```jldoctest
julia> using TamerOp

julia> const FF = TamerOp.FiniteFringe;

julia> const IR = TamerOp.IndicatorResolutions;

julia> field = TamerOp.CoreModules.QQField();

julia> P1 = FF.FinitePoset(Bool[1 1; 0 1]);

julia> P2 = FF.FinitePoset(Bool[1;;]);

julia> M1 = IR.pmodule_from_fringe(FF.one_by_one_fringe(P1,
                                                       FF.principal_upset(P1, 1),
                                                       FF.principal_downset(P1, 2),
                                                       1//1; field=field));

julia> M2 = IR.pmodule_from_fringe(FF.one_by_one_fringe(P2,
                                                       FF.principal_upset(P2, 1),
                                                       FF.principal_downset(P2, 1),
                                                       1//1; field=field));

julia> H = TamerOp.ChangeOfPosets.hom_common_refinement(M1, M2);

julia> TamerOp.describe(H).kind
:common_refinement_hom_space

julia> TamerOp.Advanced.dim(H)
1
```
"""
mutable struct CommonRefinementHomSpace{K}
    dom0::PModule{K}
    cod0::PModule{K}
    dim_cached::Int
    method::Symbol
    check_poset::Bool
    cache_cover_edges::Bool
    use_cache::Bool
    session_cache::Union{Nothing,SessionCache}
    rref::Union{Nothing,_SparseRREF{K}}
    offsets::Union{Nothing,Vector{Int}}
    basis_matrix::Union{Nothing,Matrix{K}}
    translated::Any
    hom::Union{Nothing,HomSpace{K}}
end

"""
    CommonRefinementHomBasis{K}

Lazy basis view for a [`CommonRefinementHomSpace`](@ref).

This behaves like a vector of `PMorphism`s. `length(B)` is cheap, while indexed
access or `collect(B)` may materialize the translated refinement modules and the
underlying `HomSpace` basis.

Inspect this wrapper via `describe(B)`, `length(B)`, `source(B)`, and
`target(B)` before collecting explicit morphisms.
"""
struct CommonRefinementHomBasis{K} <: AbstractVector{PMorphism{K}}
    parent::CommonRefinementHomSpace{K}
end

function Base.getproperty(H::CommonRefinementHomSpace, s::Symbol)
    if s === :basis
        return DerivedFunctors.basis(H)
    end
    return getfield(H, s)
end

function Base.show(io::IO, H::CommonRefinementHomSpace{K}) where {K}
    d = describe(H)
    print(io, "CommonRefinementHomSpace(field=", d.field,
          ", dimension=", d.dimension,
          ", translated=", d.translated_materialized, ")")
end

function Base.show(io::IO, B::CommonRefinementHomBasis{K}) where {K}
    d = describe(B)
    print(io, "CommonRefinementHomBasis(field=", d.field,
          ", dimension=", d.dimension,
          ", hom_materialized=", d.hom_materialized, ")")
end

function Base.show(io::IO, ::MIME"text/plain", H::CommonRefinementHomSpace)
    d = describe(H)
    print(io, "CommonRefinementHomSpace",
          "\n  field: ", d.field,
          "\n  dimension: ", d.dimension,
          "\n  source_nvertices: ", d.source_nvertices,
          "\n  target_nvertices: ", d.target_nvertices,
          "\n  source_total_dim: ", d.source_total_dim,
          "\n  target_total_dim: ", d.target_total_dim,
          "\n  translated_materialized: ", d.translated_materialized,
          "\n  basis_matrix_materialized: ", d.basis_matrix_materialized,
          "\n  hom_materialized: ", d.hom_materialized)
end

function Base.show(io::IO, ::MIME"text/plain", B::CommonRefinementHomBasis)
    d = describe(B)
    print(io, "CommonRefinementHomBasis",
          "\n  field: ", d.field,
          "\n  dimension: ", d.dimension,
          "\n  source_nvertices: ", d.source_nvertices,
          "\n  target_nvertices: ", d.target_nvertices,
          "\n  hom_materialized: ", d.hom_materialized,
          "\n  basis_matrix_materialized: ", d.basis_matrix_materialized)
end

Base.IndexStyle(::Type{<:CommonRefinementHomBasis}) = IndexLinear()
Base.size(B::CommonRefinementHomBasis) = (getfield(B.parent, :dim_cached),)
Base.length(B::CommonRefinementHomBasis) = getfield(B.parent, :dim_cached)
Base.axes(B::CommonRefinementHomBasis) = (Base.OneTo(length(B)),)
Base.eltype(::Type{CommonRefinementHomBasis{K}}) where {K} = PMorphism{K}

DerivedFunctors.degree_range(::CommonRefinementHomSpace) = 0:0
DerivedFunctors.dim(H::CommonRefinementHomSpace) = H.dim_cached
function DerivedFunctors.dim(H::CommonRefinementHomSpace, t::Int)
    t == 0 || throw(DomainError(t, "CommonRefinementHomSpace is concentrated in degree 0"))
    return H.dim_cached
end

function _densify_module_if_needed(M::PModule{K}) where {K}
    P = M.Q
    if P isa FinitePoset
        return M
    end
    Pd = FinitePoset(leq_matrix(P); check=false)
    return PModule(Pd, M.dims, M.edge_maps)
end

function _ensure_common_refinement_translation!(H::CommonRefinementHomSpace{K}) where {K}
    cached = getfield(H, :translated)
    cached === nothing || return cached
    M1 = _densify_module_if_needed(getfield(H, :dom0))
    M2 = _densify_module_if_needed(getfield(H, :cod0))
    out = encode_pmodules_to_common_poset(M1, M2;
                                          method=getfield(H, :method),
                                          check_poset=getfield(H, :check_poset),
                                          cache_cover_edges=getfield(H, :cache_cover_edges),
                                          use_cache=getfield(H, :use_cache),
                                          session_cache=getfield(H, :session_cache))
    T1, T2 = out.Ms
    data = (out = out, dom = T1, cod = T2)
    setfield!(H, :translated, data)
    return data
end

function _ensure_common_refinement_basis_matrix!(H::CommonRefinementHomSpace{K}) where {K}
    cached = getfield(H, :basis_matrix)
    cached === nothing || return cached
    offs = getfield(H, :offsets)
    R = getfield(H, :rref)
    nvars = offs[end]
    hs = getfield(H, :hom)
    B = if hs !== nothing
        basis_matrix(hs)
    elseif iszero(nvars)
        zeros(K, 0, 0)
    else
        _nullspace_from_pivots(R, nvars)
    end
    setfield!(H, :basis_matrix, B)
    return B
end

function _materialize_common_refinement_hom!(H::CommonRefinementHomSpace{K}) where {K}
    cached = getfield(H, :hom)
    cached === nothing || return cached
    data = _ensure_common_refinement_translation!(H)
    T1 = data.dom
    T2 = data.cod
    # The translated modules use the same dense product ordering as the
    # equations. One column needs only those equations, even on a refinement.
    B = getfield(H, :basis_matrix)
    offs = getfield(H, :offsets)
    hs = DerivedFunctors.ExtTorSpaces._hom_space(T1, T2, offs, getfield(H, :rref); matrix=B)
    setfield!(H, :hom, hs)
    return hs
end

function DerivedFunctors.basis(H::CommonRefinementHomSpace, t::Int)
    t == 0 || throw(DomainError(t, "CommonRefinementHomSpace is concentrated in degree 0"))
    return CommonRefinementHomBasis(H)
end
DerivedFunctors.basis(H::CommonRefinementHomSpace) = CommonRefinementHomBasis(H)

@inline source(H::CommonRefinementHomSpace) = H.dom0
@inline target(H::CommonRefinementHomSpace) = H.cod0
@inline source(B::CommonRefinementHomBasis) = source(B.parent)
@inline target(B::CommonRefinementHomBasis) = target(B.parent)

@inline function _module_total_dim(M::PModule)
    s = 0
    @inbounds for d in M.dims
        s += d
    end
    return s
end

@inline function _common_refinement_describe(H::CommonRefinementHomSpace)
    translated = getfield(H, :translated)
    return (;
        kind=:common_refinement_hom_space,
        category=:finite_poset_representations,
        refinement=:abstract_product,
        ambient_identification=:not_asserted,
        field=H.dom0.field,
        method=H.method,
        dimension=H.dim_cached,
        source_nvertices=nvertices(H.dom0.Q),
        target_nvertices=nvertices(H.cod0.Q),
        source_total_dim=_module_total_dim(H.dom0),
        target_total_dim=_module_total_dim(H.cod0),
        translated_materialized=translated !== nothing,
        refinement_nvertices=translated === nothing ? nothing : nvertices(translated.dom.Q),
        basis_matrix_materialized=getfield(H, :basis_matrix) !== nothing,
        hom_materialized=getfield(H, :hom) !== nothing,
        provenance=provenance(H),
    )
end

@inline function _common_refinement_basis_describe(B::CommonRefinementHomBasis)
    H = B.parent
    return (;
        kind=:common_refinement_hom_basis,
        category=:finite_poset_representations,
        refinement=:abstract_product,
        ambient_identification=:not_asserted,
        field=source(H).field,
        dimension=length(B),
        source_nvertices=nvertices(source(H).Q),
        target_nvertices=nvertices(target(H).Q),
        source_total_dim=_module_total_dim(source(H)),
        target_total_dim=_module_total_dim(target(H)),
        basis_matrix_materialized=getfield(H, :basis_matrix) !== nothing,
        hom_materialized=getfield(H, :hom) !== nothing,
        provenance=provenance(H),
    )
end

describe(H::CommonRefinementHomSpace) = _common_refinement_describe(H)
describe(B::CommonRefinementHomBasis) = _common_refinement_basis_describe(B)
function provenance(H::CommonRefinementHomSpace)
    translated = getfield(H, :translated)
    return (;
        category=:finite_poset_representations,
        base_poset=translated === nothing ? nothing : translated.dom.Q,
        base_poset_spec=(construction=:cartesian_product, left=H.dom0.Q, right=H.cod0.Q),
        field=H.dom0.field, degree=0:0, degree_convention=:cohomological,
        refinement=:abstract_product,
        ambient_identification=:not_asserted,
    )
end
provenance(B::CommonRefinementHomBasis) = provenance(B.parent)

"""
    common_refinement_summary(H) -> NamedTuple

Owner-local summary alias for common-refinement Hom objects.

Use this as the obvious `ChangeOfPosets` entrypoint for cheap-first inspection
before materializing explicit basis morphisms.
"""
@inline common_refinement_summary(H::CommonRefinementHomSpace) = describe(H)
@inline common_refinement_summary(B::CommonRefinementHomBasis) = describe(B)
@inline common_refinement_summary(res::ProductPosetResult) = describe(res)
@inline common_refinement_summary(res::CommonRefinementTranslationResult) = describe(res)

"""
    basis_matrix(H::CommonRefinementHomSpace) -> Matrix

Return the dense basis matrix whose columns encode a basis of the common-
refinement Hom space.

This is a heavier accessor than `dim(H)` or `basis(H)`. Prefer those cheap
inspection surfaces first.
"""
@inline basis_matrix(H::CommonRefinementHomSpace) = _ensure_common_refinement_basis_matrix!(H)
@inline basis_matrix(B::CommonRefinementHomBasis) = basis_matrix(B.parent)

"""
    hom_dimension(H::CommonRefinementHomSpace) -> Int

Owner-local scalar alias for `dim(H)`.
"""
@inline hom_dimension(H::CommonRefinementHomSpace) = DerivedFunctors.dim(H)

"""
    check_common_refinement_hom(H; throw=false) -> CommonRefinementHomValidationSummary

Validate the cached state and basic mathematical contract of a
[`CommonRefinementHomSpace`](@ref).
"""
function check_common_refinement_hom(H::CommonRefinementHomSpace; throw::Bool=false)
    issues = String[]
    source(H).field == target(H).field ||
        push!(issues, "source and target modules must live over the same coefficient field.")
    H.dim_cached >= 0 || push!(issues, "cached dimension must be nonnegative.")
    H.method == :product || push!(issues, "unsupported common-refinement method $(H.method).")

    offs = getfield(H, :offsets)
    R = getfield(H, :rref)
    B = getfield(H, :basis_matrix)
    hs = getfield(H, :hom)
    translated = getfield(H, :translated)

    # With no coordinates, the constructor keeps offsets but needs no reduction.
    zero_coordinates = offs !== nothing && !isempty(offs) && iszero(offs[end])
    ((R === nothing) == (offs === nothing) || (R === nothing && zero_coordinates)) ||
        push!(issues, "rref and offsets caches should be populated together.")
    if B !== nothing
        offs === nothing && push!(issues, "basis_matrix is populated but offsets are missing.")
        offs !== nothing && size(B, 1) == offs[end] ||
            offs === nothing || push!(issues, "basis_matrix row count does not match the vectorization offsets.")
        size(B, 2) == H.dim_cached || push!(issues, "basis_matrix column count does not match the cached Hom dimension.")
    end
    if translated !== nothing
        translated.dom.field == source(H).field ||
            push!(issues, "translated source module changed coefficient field unexpectedly.")
        translated.cod.field == target(H).field ||
            push!(issues, "translated target module changed coefficient field unexpectedly.")
        poset_equal(translated.dom.Q, translated.cod.Q) ||
            push!(issues, "translated common-refinement modules do not share the same ambient poset.")
    end
    if hs !== nothing
        DerivedFunctors.dim(hs) == H.dim_cached ||
            push!(issues, "materialized HomSpace dimension does not match the cached dimension.")
    end

    report = (;
        kind=:common_refinement_hom_space,
        valid=isempty(issues),
        method=H.method,
        dimension=H.dim_cached,
        source_nvertices=nvertices(source(H).Q),
        target_nvertices=nvertices(target(H).Q),
        translated_materialized=translated !== nothing,
        basis_matrix_materialized=B !== nothing,
        hom_materialized=hs !== nothing,
        issues=issues,
    )
    if throw && !report.valid
        Base.throw(ArgumentError("check_common_refinement_hom: " * join(report.issues, " ")))
    end
    return common_refinement_hom_validation_summary(report)
end

@inline check_common_refinement_hom(B::CommonRefinementHomBasis; throw::Bool=false) =
    check_common_refinement_hom(B.parent; throw=throw)

function Base.getindex(B::CommonRefinementHomBasis{K}, j::Int) where {K}
    @boundscheck checkbounds(B, j)
    hs = _materialize_common_refinement_hom!(getfield(B, :parent))
    return DerivedFunctors.basis(hs)[j]
end

function Base.iterate(B::CommonRefinementHomBasis, state::Int=1)
    state > length(B) && return nothing
    return B[state], state + 1
end

function Base.collect(B::CommonRefinementHomBasis{K}) where {K}
    hs = _materialize_common_refinement_hom!(getfield(B, :parent))
    return collect(DerivedFunctors.basis(hs))
end

# The basis is materialized on the dense product, where j varies first.
@inline _prod_linear_index(i, j, n2) = (i - 1) * n2 + j

function _hom_product_common_refinement_rref(
    M1::PModule{K},
    M2::PModule{K},
) where {K}
    P1 = M1.Q
    P2 = M2.Q
    n1 = nvertices(P1)
    n2 = nvertices(P2)
    n = n1 * n2
    offs = zeros(Int, n + 1)
    for i in 1:n1, j in 1:n2
        k = _prod_linear_index(i, j, n2)
        offs[k+1] = offs[k] + M1.dims[i]*M2.dims[j]
    end
    nvars = offs[end]
    nvars == 0 && return nothing, offs, nvars

    C1 = cover_edges(P1).edges
    C2 = cover_edges(P2).edges
    R = _SparseRREF{K}(nvars)
    row = SparseRow{K}()
    acc = _SparseRowAccumulator{K}(nvars)
    fullrank = false

    @inbounds for (i1, i2) in C1
        A = M1.edge_maps[i1, i2]
        du = M1.dims[i1]
        dv = M1.dims[i2]
        du == 0 && continue
        for j in 1:n2
            dN = M2.dims[j]
            dN == 0 && continue
            u = _prod_linear_index(i1, j, n2)
            v = _prod_linear_index(i2, j, n2)
            offu = offs[u]
            offv = offs[v]
            for ii in 1:dN, jj in 1:du
                _reset_sparse_row_accumulator!(acc)
                _push_sparse_row_entry!(acc, offu + ii + (jj - 1) * dN, one(K))
                if A isa SparseMatrixCSC
                    for ptr in A.colptr[jj]:(A.colptr[jj + 1] - 1)
                        l = A.rowval[ptr]
                        c = A.nzval[ptr]
                        _push_sparse_row_entry!(acc, offv + ii + (l - 1) * dN, -c)
                    end
                else
                    for l in 1:dv
                        c = A[l, jj]
                        iszero(c) && continue
                        _push_sparse_row_entry!(acc, offv + ii + (l - 1) * dN, -c)
                    end
                end
                _materialize_sparse_row!(row, acc)
                isempty(row.idx) && continue
                _sparse_rref_push_homogeneous!(R, row)
                if length(R.pivot_cols) == nvars
                    fullrank = true
                    break
                end
            end
            fullrank && break
        end
        fullrank && break
    end

    if !fullrank
        @inbounds for (j1, j2) in C2
            B = M2.edge_maps[j1, j2]
            dNu = M2.dims[j1]
            dNv = M2.dims[j2]
            dNv == 0 && continue
            for i in 1:n1
                du = M1.dims[i]
                du == 0 && continue
                u = _prod_linear_index(i, j1, n2)
                v = _prod_linear_index(i, j2, n2)
                offu = offs[u]
                offv = offs[v]
                for ii in 1:dNv, jj in 1:du
                    _reset_sparse_row_accumulator!(acc)
                    if B isa SparseMatrixCSC
                        for k in 1:dNu
                            for ptr in B.colptr[k]:(B.colptr[k + 1] - 1)
                                r = B.rowval[ptr]
                                r == ii || continue
                                c = B.nzval[ptr]
                                _push_sparse_row_entry!(acc, offu + k + (jj - 1) * dNu, c)
                            end
                        end
                    else
                        for k in 1:dNu
                            c = B[ii, k]
                            iszero(c) && continue
                            _push_sparse_row_entry!(acc, offu + k + (jj - 1) * dNu, c)
                        end
                    end
                    _push_sparse_row_entry!(acc, offv + ii + (jj - 1) * dNv, -one(K))
                    _materialize_sparse_row!(row, acc)
                    isempty(row.idx) && continue
                    _sparse_rref_push_homogeneous!(R, row)
                    if length(R.pivot_cols) == nvars
                        fullrank = true
                        break
                    end
                end
                fullrank && break
            end
            fullrank && break
        end
    end

    return R, offs, nvars
end

"""
    hom_common_refinement(M1::PModule, M2::PModule; kwargs...)

Compute `Hom(M1, M2)` after moving both modules to a common refinement poset.

The unequal-poset case uses the abstract product of the finite module posets.
It is not a geometric joint classifier and supplies no identification with
ambient Hom/Ext/Tor. Equal labelled posets are identified directly instead.

For product refinements this returns a lazy Hom-like object whose `dim` is
computed directly from the product constraints without eagerly materializing the
two translated modules. `basis(...)` returns a lazy vector-like view; taking
its length is cheap, while indexing/collecting basis elements materializes the
translated common-refinement modules as needed.

Cheap-first workflow:
- start with `common_refinement_summary(H)` or `describe(H)`,
- use `dim(H)` / `hom_dimension(H)` before asking for an explicit basis,
- materialize `basis_matrix(H)` or `collect(basis(H))` only when you need
  coordinates or explicit morphisms.
"""
function hom_common_refinement(
    M1::PModule{K},
    M2::PModule{K};
    method::Symbol = :product,
    check_poset::Bool = false,
    cache_cover_edges::Bool = true,
    use_cache::Bool = true,
    session_cache::Union{Nothing,SessionCache}=nothing,
) where {K}
    method == :product || throw(ArgumentError("hom_common_refinement: only method=:product is implemented."))
    M1.field == M2.field || throw(ArgumentError("hom_common_refinement: coefficient fields must agree."))
    P1 = M1.Q
    P2 = M2.Q
    if P1 === P2 || (nvertices(P1) == nvertices(P2) && poset_equal(P1, P2))
        return Hom(M1, _rebase_translation(M2, P1))
    end
    # Use the dense product ordering even for structured inputs so the cached
    # constraint basis can be reused if `basis(H)` later materializes to a
    # dense common-refinement HomSpace.
    R, offs, nvars = _hom_product_common_refinement_rref(M1, M2)
    d = R === nothing ? 0 : (nvars - length(R.pivot_cols))
    return CommonRefinementHomSpace{K}(M1, M2, d, method, check_poset, cache_cover_edges,
                                       use_cache, session_cache, R, offs, nothing, nothing, nothing)
end

hom_dim_common_refinement(M1::PModule, M2::PModule; kwargs...) =
    DerivedFunctors.dim(hom_common_refinement(M1, M2; kwargs...))

has_nonzero_hom_common_refinement(M1::PModule, M2::PModule; kwargs...) =
    hom_dim_common_refinement(M1, M2; kwargs...) > 0

function hom_bidim_common_refinement(M1::PModule, M2::PModule; kwargs...)
    return (forward = hom_dim_common_refinement(M1, M2; kwargs...),
            reverse = hom_dim_common_refinement(M2, M1; kwargs...))
end
