module ModuleComplexes
using ..DerivedFunctors

using LinearAlgebra
using SparseArrays
import Base.Threads

using ..CoreModules: _foreach_workchunk, _CoefficientObject, _append_scaled_triplets!, AbstractCoeffField, coeff_type
import ..CoreModules: change_field
using ..Options: ResolutionOptions
using ..FieldLinAlg
using ..FiniteFringe
using ..FiniteFringe: AbstractPoset, FinitePoset, cover_edges, nvertices
using ..Modules: PModule, PMorphism, id_morphism,
                 zero_pmodule, zero_morphism,
                 direct_sum, direct_sum_with_maps,
                 check_morphism,
                 _coerce_morphism_on_modules,
                 _coefficient_products_equal, _coefficient_product_zero

import ..Modules: pointwise_dual, _pointwise_dual, _dual_morphism
import ..IndicatorResolutions
import ..AbelianCategories
import ..ChainComplexes
import ..Results: provenance, _result_payload_poset
using ..AbelianCategories: kernel_with_inclusion, image_with_inclusion, cokernel_with_projection


import ..ChainComplexes:
    shift, extend_range, mapping_cone, mapping_cone_triangle,
    induced_map_on_cohomology, _map_at, describe,
    source, target, component, differential
using ..ChainComplexes:
    CochainComplex, DoubleComplex, CochainMap,
    total_complex, cohomology_data, spectral_sequence,
    cohomology_coordinates, cohomology_representative

using ..DerivedFunctors:
    HomSpace, HomSystemCache, ProjectiveResolution, InjectiveResolution,
    injective_resolution, projective_resolution
import ..DerivedFunctors:
    source_module, target_module, nonzero_degrees, degree_dimensions, total_dimension

using ..DerivedFunctors.Resolutions: _resolution_is_complete, _lift_injective_coefficients, _coeff_matrix_downsets
using ..DerivedFunctors.ExtTorSpaces:
    _tensor_on_projectives, _tensor_differentials!, _block_offsets_for_gens,
    _resolution_grid!, _resolution_block, _complex_block, _hom_blocks
using ..DerivedFunctors.Functoriality: _lift_pmodule_map_to_projective_resolution_chainmap_coeff

import ..AbelianCategories: connecting_map

# Extend the DerivedFunctors.GradedSpaces interface for the "hyper" derived objects
# computed in this file (HyperExtSpace and HyperTorSpace).
import ..DerivedFunctors.GradedSpaces:
    degree_range, dim, basis, representative, coordinates, cycles, boundaries


import Base.Threads

const IR = IndicatorResolutions
const FF = FiniteFringe

"""
    source_map(H::ModuleCochainHomotopy)

Return the first cochain map in a module-valued cochain homotopy.

Use this accessor instead of reaching into raw homotopy fields when you want to
inspect or validate the source side of `H : f => g`.
"""
function source_map end

"""
    target_map(H::ModuleCochainHomotopy)

Return the second cochain map in a module-valued cochain homotopy.

This is the semantic companion to [`source_map`](@ref) for cheap-first
inspection of homotopy data.
"""
function target_map end

"""
    triangle_objects(T::ModuleDistinguishedTriangle)

Return the three module complexes appearing in a distinguished triangle as the
named tuple `(; source, target, cone)`.

Prefer this accessor over raw field inspection when exploring a triangle at the
REPL or in notebooks.
"""
function triangle_objects end

"""
    triangle_maps(T::ModuleDistinguishedTriangle)

Return the structure maps of a distinguished triangle as the named tuple
`(; morphism, inclusion, projection)`.

This is the cheap inspection surface for triangle data before looking at the
individual component maps degree-by-degree.
"""
function triangle_maps end

"""
    underlying_complex(X)

Return the ordinary cochain complex underlying a module-derived construction.

Current methods are provided for [`RHomComplex`](@ref) and
[`DerivedTensorComplex`](@ref). Use this when you need the chain-level object
that supports cohomology, spectral-sequence, or map-level inspection.
"""
function underlying_complex end

struct ModuleComplexValidationSummary{R}
    report::R
end

"""
    module_complex_validation_summary(report) -> ModuleComplexValidationSummary

Wrap a raw validation report returned by `check_module_*` in a compact
display-oriented object.
"""
@inline module_complex_validation_summary(report::NamedTuple) = ModuleComplexValidationSummary(report)

@inline function _module_complex_report(
    kind::Symbol,
    valid::Bool;
    issues::AbstractVector{<:AbstractString}=String[],
    kwargs...,
)
    return (; kind, valid, issues=Tuple(String.(issues)), kwargs...)
end

@inline function _throw_invalid_module_complex(fname::Symbol, issues::AbstractVector{<:AbstractString})
    msg = isempty(issues) ? "invalid object" : " - " * join(issues, "\n - ")
    Base.throw(ArgumentError(string(fname, ": validation failed\n", msg)))
end

function Base.show(io::IO, summary::ModuleComplexValidationSummary)
    r = summary.report
    print(io, "ModuleComplexValidationSummary(kind=", r.kind,
          ", valid=", r.valid,
          ", issues=", length(r.issues), ")")
end

function Base.show(io::IO, ::MIME"text/plain", summary::ModuleComplexValidationSummary)
    r = summary.report
    println(io, "ModuleComplexValidationSummary")
    println(io, "  kind: ", r.kind)
    println(io, "  valid: ", r.valid)
    for key in propertynames(r)
        key in (:kind, :valid, :issues) && continue
        println(io, "  ", key, ": ", repr(getproperty(r, key)))
    end
    if isempty(r.issues)
        print(io, "  issues: []")
    else
        println(io, "  issues:")
        for issue in r.issues
            println(io, "    - ", issue)
        end
    end
end

struct _TensorMapFirstDegreePlan{K}
    row_off::Vector{Int}
    col_off::Vector{Int}
    adeg::Vector{Int}
    terms::Vector{PModule{K}}
    dom_gens::Vector{Vector{Int}}
    cod_gens::Vector{Vector{Int}}
    dom_offsets::Vector{Vector{Int}}
    cod_offsets::Vector{Vector{Int}}
end

struct _TensorMapSecondDegreePlan{K}
    block_pdeg::Vector{Int}
    block_u::Vector{Int}
    block_row0::Vector{Int}
    block_col0::Vector{Int}
    col_owner::Vector{Int}
    col_local::Vector{Int}
end

struct _TensorMapPlan{P}
    tmin::Int
    tmax::Int
    dims_src::Vector{Int}
    dims_tgt::Vector{Int}
    degrees::Vector{P}
end

@inline function _tensor_map_second_col_nnz(block::AbstractMatrix, j::Int)
    if issparse(block)
        return length(nzrange(block, j))
    end
    c = 0
    @inbounds for i in axes(block, 1)
        iszero(block[i, j]) || (c += 1)
    end
    return c
end

@inline function _fill_tensor_map_second_col!(
    rowval::Vector{Int},
    nzval::Vector{K},
    pos::Int,
    block::AbstractMatrix{K},
    j::Int,
    row0::Int,
) where {K}
    if issparse(block)
        @inbounds for ptr in nzrange(block, j)
            rowval[pos] = row0 + rowvals(block)[ptr]
            nzval[pos] = nonzeros(block)[ptr]
            pos += 1
        end
        return pos
    end
    @inbounds for i in axes(block, 1)
        v = block[i, j]
        iszero(v) && continue
        rowval[pos] = row0 + i
        nzval[pos] = v
        pos += 1
    end
    return pos
end

function _assemble_tensor_map_second_degree(
    g,
    dplan::_TensorMapSecondDegreePlan{K},
    dim_tgt::Int,
    dim_src::Int,
) where {K}
    blocks = Vector{AbstractMatrix{K}}(undef, length(dplan.block_u))
    isempty(blocks) && return spzeros(K, dim_tgt, dim_src)
    @inbounds for b in eachindex(blocks)
        blocks[b] = _map(g, dplan.block_pdeg[b]).comps[dplan.block_u[b]]
    end
    colptr = Vector{Int}(undef, dim_src + 1)
    colptr[1] = 1
    nnz_total = 0
    @inbounds for j in 1:dim_src
        owner = dplan.col_owner[j]
        if owner != 0
            nnz_total += _tensor_map_second_col_nnz(blocks[owner], dplan.col_local[j])
        end
        colptr[j + 1] = nnz_total + 1
    end

    rowval = Vector{Int}(undef, nnz_total)
    nzval = Vector{K}(undef, nnz_total)
    pos = 1
    @inbounds for j in 1:dim_src
        owner = dplan.col_owner[j]
        owner == 0 && continue
        pos = _fill_tensor_map_second_col!(
            rowval,
            nzval,
            pos,
            blocks[owner],
            dplan.col_local[j],
            dplan.block_row0[owner],
        )
    end
    return SparseMatrixCSC{K,Int}(dim_tgt, dim_src, colptr, rowval, nzval)
end


# Cache by the actual inputs. Holding the owners in the key prevents a new
# object from reusing an old identity. Do the algebra outside the cache lock.
function _derived_cached(build, cache, key)
    cache === nothing && return build()
    cached = lock(cache.lock) do
        get(cache.derived, key, nothing)
    end
    cached === nothing || return cached
    value = build()
    return lock(cache.lock) do
        get!(cache.derived, key, value)
    end
end

# Both tensor and Hom use this lift. Tensor acts on it covariantly and
# Hom acts by precomposition in the opposite direction.
function _projective_lift(f::PMorphism{K}, dom::ProjectiveResolution{K}, cod::ProjectiveResolution{K};
                          upto::Int, cache=nothing, check::Bool=true) where {K}
    return _derived_cached(cache, (f, dom, cod, upto, check)) do
        coeffs = _lift_pmodule_map_to_projective_resolution_chainmap_coeff(dom, cod, f; upto)
        if check
            for i in 1:upto
                cod.d_mat[i] * coeffs[i+1] == coeffs[i] * dom.d_mat[i] ||
                    error("projective lift does not commute with the differential in degree $i")
            end
        end
        coeffs
    end::Vector{SparseMatrixCSC{K,Int}}
end

# ============================================================
# Module cochain complexes + maps
# ============================================================

struct ModuleCochainComplex{K} <: _CoefficientObject{K}
    tmin::Int
    tmax::Int
    terms::Vector{PModule{K}}      # length = tmax-tmin+1
    diffs::Vector{PMorphism{K}}    # length = tmax-tmin
end

"""
    ModuleCochainComplex(tmin, tmax, terms, diffs)

Internal positional constructor that normalizes abstract vector inputs into the
concrete storage used by `ModuleCochainComplex{K}`.
"""
function ModuleCochainComplex(
    tmin::Int,
    tmax::Int,
    terms::AbstractVector{<:PModule{K}},
    diffs::AbstractVector{<:PMorphism{K}},
) where {K}
    terms_vec = PModule{K}[]
    append!(terms_vec, terms)
    diffs_vec = PMorphism{K}[]
    append!(diffs_vec, diffs)
    return ModuleCochainComplex{K}(tmin, tmax, terms_vec, diffs_vec)
end

poset(C::ModuleCochainComplex) = C.terms[1].Q
_result_payload_poset(C::ModuleCochainComplex) = isempty(C.terms) ? nothing : first(C.terms).Q

"""
    change_field(C::ModuleCochainComplex, field)

Reinterpret the stored module and differential matrices over `field`. Validate
path independence of every term, naturality of every differential, and `d*d=0`
in the target field. This does not identify the old and new homology groups.
"""
function change_field(C::ModuleCochainComplex, field::AbstractCoeffField)
    isempty(C.terms) && throw(ArgumentError("change_field: complex terms must be nonempty."))
    length(C.terms) == C.tmax - C.tmin + 1 && length(C.diffs) == length(C.terms) - 1 ||
        throw(ArgumentError("change_field: inconsistent complex degree range or differential count."))
    Q = first(C.terms).Q
    all(M -> M.Q === Q, C.terms) ||
        throw(ArgumentError("change_field: complex terms must share one poset."))
    for (i, d) in enumerate(C.diffs)
        _pmodule_equal(d.dom, C.terms[i]) && _pmodule_equal(d.cod, C.terms[i + 1]) ||
            throw(ArgumentError("change_field: differential endpoints disagree with complex terms."))
    end
    K = coeff_type(field)
    terms = PModule{K}[change_field(M, field) for M in C.terms]
    diffs = PMorphism{K}[_coerce_morphism_on_modules(d, terms[i], terms[i + 1])
                        for (i, d) in enumerate(C.diffs)]
    for i in 1:(length(diffs) - 1), u in 1:nvertices(Q)
        _coefficient_product_zero(diffs[i + 1].comps[u], diffs[i].comps[u]) ||
            throw(ArgumentError("change_field: coefficient reinterpretation breaks d*d=0 in degree $(C.tmin + i - 1), vertex $u."))
    end
    return ModuleCochainComplex(terms, diffs; tmin=C.tmin, check=false)
end

# Max cohomological degree stored in a module cochain complex.
maxdeg_of_complex(C::ModuleCochainComplex) = C.tmax

@inline function _eye(::Type{K}, n::Int) where {K}
    M = zeros(K, n, n)
    for i in 1:n
        M[i, i] = one(K)
    end
    return M
end

# Internal structural equality for PModules used in validation.
# We avoid defining `==` globally. This is needed because zero modules are
# often constructed on the fly, so pointer-identity is too strict.
@inline function _pmodule_equal(M::PModule{K}, N::PModule{K}) where {K}
    M === N && return true
    M.Q === N.Q || return false
    M.dims == N.dims || return false
    # Compare cover-edge maps using store-aligned traversal (succs + maps_to_succ)
    # to avoid keyed lookups in the common validation path.
    storeM = M.edge_maps
    storeN = N.edge_maps
    succs = storeM.succs
    mapsM = storeM.maps_to_succ
    mapsN = storeN.maps_to_succ

    @inbounds for u in 1:nvertices(M.Q)
        Mu = mapsM[u]
        Nu = mapsN[u]
        for j in eachindex(succs[u])
            if Mu[j] != Nu[j]
                return false
            end
        end
    end
    return true
end

"""
    ModuleCochainComplex(terms, diffs; tmin=0, check=true)

Construct a bounded cochain complex of PModules

    C^tmin --d--> C^(tmin+1) --d--> ... --d--> C^tmax

with `terms[i] = C^(tmin + i - 1)` and `diffs[i] = d^(tmin + i - 1)`.

If `check=true`, we validate:
  * all terms live over the same poset;
  * each differential has the correct domain/codomain;
  * d^(t+1) circ d^t = 0 in every degree (fiberwise, vertex-by-vertex).
"""
function ModuleCochainComplex(
    terms::AbstractVector{<:PModule{K}},
    diffs::AbstractVector{<:PMorphism{K}};
    tmin::Int=0,
    check::Bool=true,
) where {K}
    @assert length(diffs) == length(terms) - 1
    tmax = tmin + length(terms) - 1

    if check
        Q = terms[1].Q
        for (i, T) in enumerate(terms)
            if T.Q !== Q
                error("ModuleCochainComplex: term $i lives over a different poset")
            end
        end

        # Check each differential's endpoints.
        for i in 1:length(diffs)
            d = diffs[i]
            if !_pmodule_equal(d.dom, terms[i]) || !_pmodule_equal(d.cod, terms[i+1])
                t = tmin + (i - 1)
                error("ModuleCochainComplex: differential at degree $t has wrong domain/codomain")
            end
        end

        # Check d^(t+1) * d^t = 0 fiberwise.
        Qn = nvertices(Q)
        for i in 1:(length(diffs) - 1)
            t = tmin + (i - 1)
            d1 = diffs[i]
            d2 = diffs[i+1]
            for u in 1:Qn
                if !_coefficient_product_zero(d2.comps[u], d1.comps[u])
                    error("ModuleCochainComplex: d^(t+1)*d^t != 0 at degree $t, vertex $u")
                end
            end
        end
    end

    return ModuleCochainComplex{K}(tmin, tmax, terms, diffs)
end

function ModuleCochainComplex(
    terms::AbstractVector{<:PModule},
    diffs::AbstractVector{<:PMorphism};
    tmin::Int=0,
    check::Bool=true,
)
    isempty(terms) && throw(ArgumentError("ModuleCochainComplex: terms must be nonempty"))
    K = typeof(terms[1]).parameters[1]
    return ModuleCochainComplex(
        Vector{PModule{K}}(terms),
        Vector{PMorphism{K}}(diffs);
        tmin = tmin,
        check = check,
    )
end




_term(C::ModuleCochainComplex{K}, t::Int) where {K} =
    (t < C.tmin || t > C.tmax) ? zero_pmodule(poset(C); field=C.field) : C.terms[t - C.tmin + 1]

_diff(C::ModuleCochainComplex{K}, t::Int) where {K} =
    (t < C.tmin || t >= C.tmax) ? zero_morphism(_term(C,t), _term(C,t+1)) : C.diffs[t - C.tmin + 1]

@inline degree_range(C::ModuleCochainComplex) = C.tmin:C.tmax
@inline component(C::ModuleCochainComplex{K}, t::Int) where {K} = _term(C, t)
@inline differential(C::ModuleCochainComplex{K}, t::Int) where {K} = _diff(C, t)

function provenance(C::ModuleCochainComplex)
    return (category=:finite_poset_representations, base_poset=poset(C),
            field=C.field, degree=degree_range(C),
            degree_convention=:cohomological, model=:module_complex,
            orientation=:forward, ambient_identification=:not_asserted)
end

@inline function describe(C::ModuleCochainComplex)
    return (
        kind=:module_cochain_complex,
        provenance=provenance(C),
        field=C.field,
        nvertices=nvertices(poset(C)),
        degree_range=degree_range(C),
        term_dimensions=Tuple(sum(M.dims) for M in C.terms),
        ndifferentials=length(C.diffs),
    )
end

function Base.show(io::IO, C::ModuleCochainComplex)
    d = describe(C)
    print(io, "ModuleCochainComplex(degrees=", repr(d.degree_range),
          ", term_dimensions=", repr(d.term_dimensions), ")")
end

function Base.show(io::IO, ::MIME"text/plain", C::ModuleCochainComplex)
    d = describe(C)
    print(io, "ModuleCochainComplex",
          "\n  field: ", d.field,
          "\n  nvertices: ", d.nvertices,
          "\n  degree_range: ", repr(d.degree_range),
          "\n  term_dimensions: ", repr(d.term_dimensions),
          "\n  ndifferentials: ", d.ndifferentials)
end

"""
    ModuleCochainComplex(
        Hs::AbstractVector{<:FF.FringeModule},
        ds::AbstractVector{<:IR.PMorphism{K}};
        tmin::Integer = 0,
        check::Bool = true,
    )

Convenience constructor for building a cochain complex from finite fringe modules.

This is a mathematician-facing API feature: if you naturally specify terms using
"upset/downset + matrix" (finite fringe data), you should not have to manually
convert each term to an `IndicatorResolutions.PModule`.

Implementation details:
- Each `FringeModule` term is converted to a `PModule{K}` using
  `IndicatorResolutions.pmodule_from_fringe`.
- We then call the standard `ModuleCochainComplex(::Vector{PModule}, ::Vector{PMorphism}; ...)`
  constructor.
- The coefficient field is taken from each fringe module (and preserved by
  `pmodule_from_fringe`).

Parameters
- `Hs`: terms of the cochain complex as fringe modules.
- `ds`: differentials as `PMorphism{K}`. (Same convention as the PModule constructor.)
- `tmin`: cohomological starting degree (term `Hs[1]` is placed in degree `tmin`).
- `check`: if true, run structural checks (same meaning as in the PModule constructor).
"""
function ModuleCochainComplex(
    Hs::AbstractVector{<:FF.FringeModule},
    ds::AbstractVector{<:IR.PMorphism{K}};
    tmin::Integer = 0,
    check::Bool = true,
 ) where {K}
    # Convert each fringe module into a PModule{K}.
    Ms = Vector{IR.PModule{K}}(undef, length(Hs))
    for i in eachindex(Hs)
        Ms[i] = IR.pmodule_from_fringe(Hs[i])
    end

    # Delegate to the existing, fully-checked constructor.
    return ModuleCochainComplex(
        Ms,
        Vector{IR.PMorphism{K}}(ds);
        tmin = Int(tmin),
        check = check,
    )
end

function ModuleCochainComplex(
    Hs::AbstractVector{<:FF.FringeModule},
    ds::AbstractVector{<:IR.PMorphism};
    tmin::Integer = 0,
    check::Bool = true,
)
    isempty(Hs) && throw(ArgumentError("ModuleCochainComplex: Hs must be nonempty"))
    K = eltype(Hs[1].phi)
    Ms = Vector{IR.PModule{K}}(undef, length(Hs))
    for i in eachindex(Hs)
        Ms[i] = IR.pmodule_from_fringe(Hs[i])
    end
    return ModuleCochainComplex(
        Ms,
        Vector{IR.PMorphism{K}}(ds);
        tmin = Int(tmin),
        check = check,
    )
end

"""
    ModuleCochainMap(C, D, comps; tmin, tmax, check=true)

A cochain map f : C -> D, i.e. degreewise morphisms

    f^t : C^t -> D^t

such that for every degree t:

    d_D^t circ f^t = f^(t+1) circ d_C^t

Outside the provided range `[tmin, tmax]`, the map is taken to be zero.

If `check=true`, we verify the chain-map equation in *all relevant degrees*,
including the boundary degrees where one side uses the implicit zero map.
"""
struct ModuleCochainMap{K} <: _CoefficientObject{K}
    C::ModuleCochainComplex{K}
    D::ModuleCochainComplex{K}
    tmin::Int
    tmax::Int
    comps::Vector{PMorphism{K}}
end

_map(f::ModuleCochainMap{K}, t::Int) where {K} =
    (t < f.tmin || t > f.tmax) ?
        zero_morphism(_term(f.C, t), _term(f.D, t)) :
        f.comps[t - f.tmin + 1]

@inline degree_range(f::ModuleCochainMap) = f.tmin:f.tmax
@inline source(f::ModuleCochainMap) = f.C
@inline target(f::ModuleCochainMap) = f.D
@inline component(f::ModuleCochainMap{K}, t::Int) where {K} = _map(f, t)
provenance(f::ModuleCochainMap) = merge(provenance(f.C),
    (degree=degree_range(f), model=:module_cochain_map))

@inline function describe(f::ModuleCochainMap)
    return (
        kind=:module_cochain_map,
        provenance=provenance(f),
        field=f.field,
        degree_range=degree_range(f),
        source_degree_range=degree_range(f.C),
        target_degree_range=degree_range(f.D),
        ncomponents=length(f.comps),
    )
end

function Base.show(io::IO, f::ModuleCochainMap)
    d = describe(f)
    print(io, "ModuleCochainMap(degrees=", repr(d.degree_range),
          ", ncomponents=", d.ncomponents, ")")
end

function Base.show(io::IO, ::MIME"text/plain", f::ModuleCochainMap)
    d = describe(f)
    print(io, "ModuleCochainMap",
          "\n  field: ", d.field,
          "\n  degree_range: ", repr(d.degree_range),
          "\n  source_degree_range: ", repr(d.source_degree_range),
          "\n  target_degree_range: ", repr(d.target_degree_range),
          "\n  ncomponents: ", d.ncomponents)
end

function ModuleCochainMap(
    C::ModuleCochainComplex{K},
    D::ModuleCochainComplex{K},
    comps::Vector{PMorphism{K}};
    tmin=nothing,
    tmax=nothing,
    check::Bool=true,
) where {K}
    tmin = isnothing(tmin) ? C.tmin : tmin
    tmax = isnothing(tmax) ? C.tmax : tmax
    @assert length(comps) == tmax - tmin + 1

    if check
        if poset(C) !== poset(D)
            error("ModuleCochainMap: domain and codomain complexes live over different posets")
        end

        # Degreewise domain/codomain checks (structural, not pointer-only).
        for t in tmin:tmax
            ft = comps[t - tmin + 1]
            if !_pmodule_equal(ft.dom, _term(C, t)) || !_pmodule_equal(ft.cod, _term(D, t))
                error("ModuleCochainMap: component f^$t has wrong domain/codomain")
            end
        end

        # Chain-map equation must also hold at boundary degrees:
        # we check t in [tmin-1, tmax].
        Q = poset(C)
        for t in (tmin - 1):tmax
            dD = _diff(D, t)
            dC = _diff(C, t)

            ft  = (t < tmin)  ? zero_morphism(_term(C, t), _term(D, t)) :
                                comps[t - tmin + 1]
            ftp = (t + 1 > tmax) ? zero_morphism(_term(C, t+1), _term(D, t+1)) :
                                  comps[t + 1 - tmin + 1]

            for u in 1:nvertices(Q)
                if !_coefficient_products_equal(dD.comps[u], ft.comps[u],
                                           ftp.comps[u], dC.comps[u])
                    error("ModuleCochainMap: chain map equation fails at degree $t, vertex $u")
                end
            end
        end
    end

    return ModuleCochainMap{K}(C, D, tmin, tmax, comps)
end

function ModuleCochainMap(
    C::ModuleCochainComplex{K},
    D::ModuleCochainComplex{K},
    comps::AbstractVector{<:PMorphism};
    tmin=nothing,
    tmax=nothing,
    check::Bool=true,
) where {K}
    return ModuleCochainMap(
        C,
        D,
        Vector{PMorphism{K}}(comps);
        tmin = tmin,
        tmax = tmax,
        check = check,
    )
end

# Identity cochain map on a module complex.
function idmap(C::ModuleCochainComplex{K}) where {K}
    comps = [id_morphism(_term(C, t)) for t in C.tmin:C.tmax]
    return ModuleCochainMap(C, C, comps; tmin=C.tmin, tmax=C.tmax, check=true)
end


# ============================================================
# Cochain homotopies
# ============================================================

"""
    ModuleCochainHomotopy(f, g, hcomps; tmin, tmax, check=true)

A cochain homotopy between cochain maps f,g : C -> D.

The data is morphisms
    h^t : C^t -> D^(t-1)
such that for all t:

    f^t - g^t = d_D^(t-1) circ h^t + h^(t+1) circ d_C^t

Outside `[tmin,tmax]`, h^t is interpreted as 0.

If `check=true`, validation is performed fiberwise.
"""
struct ModuleCochainHomotopy{K} <: _CoefficientObject{K}
    f::ModuleCochainMap{K}
    g::ModuleCochainMap{K}
    tmin::Int
    tmax::Int
    comps::Vector{PMorphism{K}}
end

_hcomp(H::ModuleCochainHomotopy{K}, t::Int) where {K} =
    (t < H.tmin || t > H.tmax) ?
        zero_morphism(_term(H.f.C, t), _term(H.f.D, t-1)) :
        H.comps[t - H.tmin + 1]

@inline degree_range(H::ModuleCochainHomotopy) = H.tmin:H.tmax
@inline source_map(H::ModuleCochainHomotopy) = H.f
@inline target_map(H::ModuleCochainHomotopy) = H.g
@inline component(H::ModuleCochainHomotopy{K}, t::Int) where {K} = _hcomp(H, t)
provenance(H::ModuleCochainHomotopy) = merge(provenance(H.f.C),
    (degree=degree_range(H), model=:module_cochain_homotopy))

@inline function describe(H::ModuleCochainHomotopy)
    return (
        kind=:module_cochain_homotopy,
        provenance=provenance(H),
        field=H.field,
        degree_range=degree_range(H),
        source_map_range=degree_range(H.f),
        target_map_range=degree_range(H.g),
        ncomponents=length(H.comps),
    )
end

function Base.show(io::IO, H::ModuleCochainHomotopy)
    d = describe(H)
    print(io, "ModuleCochainHomotopy(degrees=", repr(d.degree_range),
          ", ncomponents=", d.ncomponents, ")")
end

function Base.show(io::IO, ::MIME"text/plain", H::ModuleCochainHomotopy)
    d = describe(H)
    print(io, "ModuleCochainHomotopy",
          "\n  field: ", d.field,
          "\n  degree_range: ", repr(d.degree_range),
          "\n  source_map_range: ", repr(d.source_map_range),
          "\n  target_map_range: ", repr(d.target_map_range),
          "\n  ncomponents: ", d.ncomponents)
end

"""
    is_cochain_homotopy(H)

Return true iff H satisfies the cochain homotopy identity.
"""
function is_cochain_homotopy(H::ModuleCochainHomotopy{K}) where {K}
    f = H.f
    g = H.g
    C = f.C
    D = f.D

    Q = poset(C)
    tcheck_min = min(f.tmin, g.tmin, H.tmin) - 1
    tcheck_max = max(f.tmax, g.tmax, H.tmax)

    for t in tcheck_min:tcheck_max
        ft = _map(f, t)
        gt = _map(g, t)

        dD_prev = _diff(D, t-1)
        dC_t    = _diff(C, t)

        ht   = _hcomp(H, t)
        htp1 = _hcomp(H, t+1)

        for u in 1:nvertices(Q)
            left  = ft.comps[u] - gt.comps[u]
            right = dD_prev.comps[u] * ht.comps[u] + htp1.comps[u] * dC_t.comps[u]
            if left != right
                return false
            end
        end
    end

    return true
end

function ModuleCochainHomotopy(
    f::ModuleCochainMap{K},
    g::ModuleCochainMap{K},
    comps::Vector{PMorphism{K}};
    tmin=nothing,
    tmax=nothing,
    check::Bool=true,
) where {K}
    if f.C !== g.C || f.D !== g.D
        error("ModuleCochainHomotopy: maps must have the same domain and codomain complexes")
    end

    tmin = isnothing(tmin) ? f.C.tmin : tmin
    tmax = isnothing(tmax) ? f.C.tmax : tmax
    @assert length(comps) == tmax - tmin + 1

    if check
        for t in tmin:tmax
            ht = comps[t - tmin + 1]
            if !_pmodule_equal(ht.dom, _term(f.C, t)) || !_pmodule_equal(ht.cod, _term(f.D, t-1))
                error("ModuleCochainHomotopy: component h^$t has wrong domain/codomain")
            end
        end
    end

    H = ModuleCochainHomotopy{K}(f, g, tmin, tmax, comps)

    if check && !is_cochain_homotopy(H)
        error("ModuleCochainHomotopy: homotopy identity does not hold")
    end

    return H
end

function ModuleCochainHomotopy(
    f::ModuleCochainMap{K},
    g::ModuleCochainMap{K},
    comps::AbstractVector{<:PMorphism};
    tmin=nothing,
    tmax=nothing,
    check::Bool=true,
) where {K}
    return ModuleCochainHomotopy(
        f,
        g,
        Vector{PMorphism{K}}(comps);
        tmin = tmin,
        tmax = tmax,
        check = check,
    )
end



# ============================================================
# shift / extend_range for module complexes
# ============================================================

"""
    shift(C::ModuleCochainComplex, k::Int) -> ModuleCochainComplex

Return the cohomological shift `C[k]`, with `(C[k])^t = C^(t+k)` and
`d_(C[k])^t = (-1)^k d_C^(t+k)`. Positive `k` lowers the stored degree range
by `k`, exactly as for `ChainComplexes.CochainComplex`. The module terms are
reused; odd shifts negate their differentials without changing the input.

For example, a module concentrated in degree zero moves to degree `-1` under
`shift(C, 1)`. Cohomology satisfies `H^t(C[k]) = H^(t+k)(C)`.
"""
function shift(C::ModuleCochainComplex{K}, k::Int) where {K}
    if k == 0
        return C
    end
    diffs = C.diffs
    if isodd(k)
        diffs = [PMorphism(d.dom, d.cod, [-M for M in d.comps]) for d in diffs]
    end
    return ModuleCochainComplex{K}(C.tmin - k, C.tmax - k, C.terms, diffs)
end

function extend_range(C::ModuleCochainComplex{K}, tmin::Int, tmax::Int) where {K}
    Q = poset(C)
    terms = PModule{K}[]
    diffs = PMorphism{K}[]
    for t in tmin:tmax
        push!(terms, _term(C,t))
    end
    for t in tmin:(tmax-1)
        push!(diffs, _diff(C,t))
    end
    return ModuleCochainComplex{K}(tmin,tmax,terms,diffs)
end

# ============================================================
# mapping cone for module cochain maps
# ============================================================

"""
    mapping_cone(f::ModuleCochainMap) -> ModuleCochainComplex

Construct the module-valued mapping cone of a cochain map `f : C -> D`.

The convention agrees with the scalar cochain cone:
`Cone(f)^t = D^t + C^(t+1)`, with differential blocks
`[d_D^t f^(t+1); 0 -d_C^(t+1)]`. Its supporting degree interval is
`min(D.tmin, C.tmin-1):max(D.tmax, C.tmax-1)`.

The returned complex represents the standard cone object `Cone(f)` in the
derived category. It is the canonical module-level path when you want the cone
itself, not just its cohomology. For cheap-first inspection, call
[`module_complex_summary`](@ref) on the result before exploring individual
terms or differentials.
"""
function mapping_cone(f::ModuleCochainMap{K}) where {K}
    C = f.C
    D = f.D
    tmin = min(D.tmin, C.tmin - 1)
    tmax = max(D.tmax, C.tmax - 1)

    terms = PModule{K}[]
    diffs = PMorphism{K}[]

    for t in tmin:tmax
        push!(terms, direct_sum(_term(D,t), _term(C,t+1)))
    end

    for t in tmin:(tmax-1)
        dom = terms[t - tmin + 1]
        cod = terms[t - tmin + 2]
        Dt  = _term(D,t); Dt1 = _term(D,t+1)
        Ct1 = _term(C,t+1); Ct2 = _term(C,t+2)

        dD  = _diff(D,t)
        dC  = _diff(C,t+1)
        ft1 = _map(f,t+1)

        comps = Vector{Matrix{K}}(undef, poset(C).n)
        for u in 1:poset(C).n
            a = Dt.dims[u]; b = Ct1.dims[u]
            c = Dt1.dims[u]; d = Ct2.dims[u]
            M = zeros(K, c+d, a+b)
            if c>0 && a>0; M[1:c, 1:a] .= dD.comps[u]; end
            if c>0 && b>0; M[1:c, a+1:a+b] .= ft1.comps[u]; end
            if d>0 && b>0; M[c+1:c+d, a+1:a+b] .= -dC.comps[u]; end
            comps[u] = M
        end
        push!(diffs, PMorphism(dom,cod,comps))
    end

    return ModuleCochainComplex{K}(tmin,tmax,terms,diffs)
end

"""
    ModuleDistinguishedTriangle

The module cochain triangle `C -> D -> Cone(f) -> C[1]`, where
`C[1]^t = C^(t+1)`. Construct it with [`mapping_cone_triangle`](@ref), inspect
its objects and maps with [`triangle_objects`](@ref) and [`triangle_maps`](@ref),
and validate canonical cone packaging with [`check_module_triangle`](@ref).
"""
struct ModuleDistinguishedTriangle{K} <: _CoefficientObject{K}
    C::ModuleCochainComplex{K}
    D::ModuleCochainComplex{K}
    Cone::ModuleCochainComplex{K}
    f::ModuleCochainMap{K}
    i::ModuleCochainMap{K}
    p::ModuleCochainMap{K}
end

@inline triangle_objects(T::ModuleDistinguishedTriangle) = (; source=T.C, target=T.D, cone=T.Cone)
@inline triangle_maps(T::ModuleDistinguishedTriangle) = (; morphism=T.f, inclusion=T.i, projection=T.p)
@inline connecting_map(T::ModuleDistinguishedTriangle) = T.p
provenance(T::ModuleDistinguishedTriangle) = merge(provenance(T.C),
    (degree=(source=degree_range(T.C), target=degree_range(T.D), cone=degree_range(T.Cone)),
     model=:mapping_cone_triangle))

@inline function describe(T::ModuleDistinguishedTriangle)
    return (
        kind=:module_distinguished_triangle,
        provenance=provenance(T),
        field=T.field,
        source_degree_range=degree_range(T.C),
        target_degree_range=degree_range(T.D),
        cone_degree_range=degree_range(T.Cone),
    )
end

function Base.show(io::IO, T::ModuleDistinguishedTriangle)
    d = describe(T)
    print(io, "ModuleDistinguishedTriangle(cone_degrees=", repr(d.cone_degree_range), ")")
end

function Base.show(io::IO, ::MIME"text/plain", T::ModuleDistinguishedTriangle)
    d = describe(T)
    print(io, "ModuleDistinguishedTriangle",
          "\n  field: ", d.field,
          "\n  source_degree_range: ", repr(d.source_degree_range),
          "\n  target_degree_range: ", repr(d.target_degree_range),
          "\n  cone_degree_range: ", repr(d.cone_degree_range))
end

"""
    mapping_cone_triangle(f::ModuleCochainMap) -> ModuleDistinguishedTriangle

Return the canonical distinguished triangle

`C --f--> D -> Cone(f) -> C[1]`

attached to a module-valued cochain map. The inclusion is `y -> (y, 0)` and
the projection is `(y, x) -> x` in each degree; the latter lands in
`C[1]^t = C^(t+1)`, whose differential is `-d_C^(t+1)`.

Use this when the categorical triangle is the object of interest. For quick
inspection, prefer [`triangle_summary`](@ref) or [`describe`](@ref) before
descending into the component maps.
"""
function mapping_cone_triangle(f::ModuleCochainMap{K}) where {K}
    C, D = f.C, f.D
    Cone = mapping_cone(f)
    # maps D -> Cone and Cone -> C[1]
    tmin = Cone.tmin
    tmax = Cone.tmax
    i_comps = PMorphism{K}[]
    p_comps = PMorphism{K}[]
    for t in tmin:tmax
        Dt = _term(D,t)
        Ct1 = _term(C,t+1)
        S = _term(Cone,t)
        # injection D^t -> D^t oplus C^{t+1}
        comps_i = Vector{Matrix{K}}(undef, poset(C).n)
        comps_p = Vector{Matrix{K}}(undef, poset(C).n)
        for u in 1:poset(C).n
            a = Dt.dims[u]; b = Ct1.dims[u]
            inj = zeros(K, a+b, a)
            proj = zeros(K, b, a+b)
            if a > 0
                inj[1:a, 1:a] .= _eye(K, a)
            end
            if b > 0
                proj[1:b, a+1:a+b] .= _eye(K, b)
            end
            comps_i[u] = inj
            comps_p[u] = proj
        end
        push!(i_comps, PMorphism(Dt,S,comps_i))
        push!(p_comps, PMorphism(S,Ct1,comps_p))
    end
    i = ModuleCochainMap(D,Cone,i_comps; tmin=tmin, tmax=tmax)
    p = ModuleCochainMap(Cone,shift(C,1),p_comps; tmin=tmin, tmax=tmax)
    return ModuleDistinguishedTriangle{K}(C,D,Cone,f,i,p)
end

# ============================================================
# Cohomology as PModules
# ============================================================

"""
    cohomology_module_data(C, t)

Return the module-valued cohomology data in degree `t` for a
[`ModuleCochainComplex`](@ref).

The result is the named tuple `(Z, iZ, B, iB, j, H, q)` where:
- `Z = ker d^t`,
- `iZ : Z -> C^t` is the kernel inclusion,
- `B = im d^{t-1}`,
- `iB : B -> C^t` is the image inclusion,
- `j : B -> Z` is the induced inclusion into cycles,
- `H = Z / B` is the cohomology module,
- `q : Z -> H` is the quotient map.

This is the heavy path when you need the full submodule/quotient structure.
If you only need the cohomology module object, use [`cohomology_module`](@ref)
instead.
"""
function cohomology_module_data(C::ModuleCochainComplex{K}, t::Int) where {K}
    M  = _term(C,t)
    d0 = _diff(C,t-1)
    d1 = _diff(C,t)

    Z, iZ = kernel_with_inclusion(d1)
    B, iB = image_with_inclusion(d0)

    # j: B -> Z such that iZ circ j = iB
    Q = poset(C)
    jcomps = Vector{Matrix{K}}(undef, nvertices(Q))
    for u in 1:nvertices(Q)
        if B.dims[u] == 0
            jcomps[u] = zeros(K, Z.dims[u], 0)
        elseif Z.dims[u] == 0
            jcomps[u] = zeros(K, 0, B.dims[u])
        else
            jcomps[u] = FieldLinAlg.solve_fullcolumn(iZ.comps[u], iB.comps[u]; check_rhs=false)
        end
    end
    j = PMorphism(B,Z,jcomps)

    H, q = cokernel_with_projection(j)

    return (Z=Z, iZ=iZ, B=B, iB=iB, j=j, H=H, q=q)
end

function _cohomology_cycle_coordinates(Z, rows, Y; check_rhs::Bool=false)
    (rows === nothing || check_rhs) && return FieldLinAlg.solve_fullcolumn(Z, Y; check_rhs)
    return Matrix(Y[rows,:])
end

function _cohomology_stalk(A::AbstractMatrix{K}, B::AbstractMatrix{K}, n::Int) where {K}
    n == 0 && return (Z=zeros(K,0,0), q=zeros(K,0,0), lift=zeros(K,0,0), rows=Int[])
    cycles = AbelianCategories._kernel_stalk(B)
    Z, cycle_rows = cycles.basis, cycles.rows
    J = if cycle_rows === nothing
        boundaries = FieldLinAlg.colspace(A)
        _cohomology_cycle_coordinates(Z, cycle_rows, boundaries)
    else
        # The quotient only needs generators for the boundary image. Reading
        # their exact coordinates preserves sparse incidences and avoids a
        # separate column-space elimination; dependent generators are valid.
        A[cycle_rows,:]
    end
    quotient = AbelianCategories._cokernel_stalk(J)
    q, rows = copy(transpose(quotient.basis)), quotient.rows
    lift = rows === nothing ? FieldLinAlg._matmul(Z,FieldLinAlg.right_inverse(q)) : Z[:,rows]
    return (Z=Z, q=q, lift=lift, rows=cycle_rows)
end

function _cohomology_module_frames(C::ModuleCochainComplex{K}, t::Int) where {K}
    M = _term(C,t)
    A, B = _diff(C,t-1), _diff(C,t)
    frames = [_cohomology_stalk(A.comps[v], B.comps[v], M.dims[v])
              for v in 1:nvertices(M.Q)]
    dims = [size(F.q,1) for F in frames]
    maps = Dict{Tuple{Int,Int},Matrix{K}}()
    for (u,v) in cover_edges(M.Q)
        maps[u,v] = if dims[u] == 0 || dims[v] == 0
            zeros(K,dims[v],dims[u])
        else
            coordinates = _cohomology_cycle_coordinates(frames[v].Z, frames[v].rows,
                FieldLinAlg._matmul(M.edge_maps[u,v],frames[u].lift))
            FieldLinAlg._matmul(frames[v].q, coordinates)
        end
    end
    return PModule{K}(M.Q, dims, maps), frames
end

"""
    cohomology_module(C, t) -> PModule

Return the cohomology module `H^t(C)` in degree `t`.

This is the cheap canonical path for module-valued cohomology when you do not
need cycle, boundary, or quotient witness maps. Use
[`cohomology_module_data`](@ref) only when the heavier quotient data is
mathematically necessary. Coordinates are chosen internally;
`induced_map_on_cohomology_modules` uses the same choices. Compare separately
constructed quotient models through their maps, rather than assuming identical
basis coordinates.
"""
cohomology_module(C::ModuleCochainComplex, t::Int) = first(_cohomology_module_frames(C,t))

# Use the same stalk frames as cohomology_module, including for the endpoints.
function induced_map_on_cohomology_modules(f::ModuleCochainMap{K}, t::Int) where {K}
    return _induced_cohomology_map(f.C, f.D, _map(f,t), t)
end

# Derived pushforwards can supply validated term maps without constructing a
# second cochain-map wrapper. Keep their quotient coordinates identical.
function _induced_cohomology_map(C::ModuleCochainComplex{K}, D::ModuleCochainComplex{K},
                                 ft::PMorphism{K}, t::Int) where {K}
    H, Cframes = _cohomology_module_frames(C,t)
    J, Dframes = _cohomology_module_frames(D,t)
    comps = [FieldLinAlg._matmul(Dframes[v].q,_cohomology_cycle_coordinates(Dframes[v].Z,Dframes[v].rows,FieldLinAlg._matmul(ft.comps[v],Cframes[v].lift)))
             for v in 1:nvertices(H.Q)]
    return PMorphism(H, J, comps)
end

"""
    pointwise_dual(C::ModuleCochainComplex; opposite=opposite_poset(poset(C)))

Return the cochain complex with `(D C)^t = D(C^(-t))` and
`d_(DC)^t = transpose(d_C^(-t-1))`. This unsigned degree-reversal convention
squares to the original complex. Its cohomology is naturally dual to
`H^(-t)(C)` over the opposite finite poset; no ambient grading shift is used.
"""
function pointwise_dual(C::ModuleCochainComplex{K};
                        opposite::AbstractPoset=FiniteFringe.opposite_poset(poset(C))) where {K}
    FiniteFringe._check_opposite_poset(poset(C), opposite)
    terms = [_pointwise_dual(M, opposite) for M in reverse(C.terms)]
    diffs = [_dual_morphism(C.diffs[end-i+1], terms[i], terms[i+1])
             for i in eachindex(C.diffs)]
    return ModuleCochainComplex(terms, PMorphism{K}[diffs...]; tmin=-C.tmax, check=false)
end

function pointwise_dual(f::ModuleCochainMap{K};
                        opposite::AbstractPoset=FiniteFringe.opposite_poset(poset(f.C))) where {K}
    C = pointwise_dual(f.D; opposite=opposite)
    D = f.C === f.D ? C : pointwise_dual(f.C; opposite=opposite)
    comps = PMorphism{K}[_dual_morphism(_map(f,-t), _term(C,t), _term(D,t))
                         for t in -f.tmax:-f.tmin]
    return ModuleCochainMap(C, D, comps; tmin=-f.tmax, tmax=-f.tmin, check=false)
end

"""
    cohomology_duality(C::ModuleCochainComplex, t; opposite=opposite_poset(poset(C)))

Return the natural evaluation isomorphism
`H^(-t)(pointwise_dual(C)) -> pointwise_dual(H^t(C))` as a `PMorphism`.
It pairs cocycles with cycles, so its matrix accounts for the independently
chosen cohomology bases. The hypothesis is finite-dimensional stalks over a
field.
This statement concerns the finite poset and uses no global graded duality.
"""
function cohomology_duality(C::ModuleCochainComplex{K}, t::Int;
                            opposite::AbstractPoset=FiniteFringe.opposite_poset(poset(C))) where {K}
    D = pointwise_dual(C; opposite=opposite)
    H, frames = _cohomology_module_frames(C,t)
    J, dualframes = _cohomology_module_frames(D,-t)
    DH = _pointwise_dual(H,opposite)
    return PMorphism(J,DH,[FieldLinAlg._matmul(transpose(frames[v].lift),dualframes[v].lift)
                             for v in 1:nvertices(opposite)])
end

# quasi-isomorphism check
function is_isomorphism(f::PMorphism{K}) where {K}
    Q = f.dom.Q
    for u in 1:nvertices(Q)
        if f.dom.dims[u] != f.cod.dims[u]
            return false
        end
        if FieldLinAlg.rank(f.comps[u]) != f.dom.dims[u]
            return false
        end
    end
    return true
end

"""
    is_quasi_isomorphism(f::ModuleCochainMap) -> Bool

Return `true` exactly when `f` induces isomorphisms on all module-valued
cohomology groups in its supported degree range.

This is the cheap-first predicate for testing whether a module cochain map is a
quasi-isomorphism. When it returns `false` and you need more detail, inspect
the induced maps from [`induced_map_on_cohomology_modules`](@ref) degree by
degree.
"""
function is_quasi_isomorphism(f::ModuleCochainMap{K}) where {K}
    tmin = min(f.C.tmin, f.D.tmin)
    tmax = max(f.C.tmax, f.D.tmax)
    for t in tmin:tmax
        hf = induced_map_on_cohomology_modules(f,t)
        if !is_isomorphism(hf)
            return false
        end
    end
    return true
end

# ============================================================
# RHom and derived tensor (bicomplex + total complex)
# ============================================================

"""
    RHomComplex(C, N; maxlen=3, resN=nothing, cache=nothing, threads=true)
    RHomComplex(M, C; maxlen=3, resM=nothing, cache=nothing, threads=true)

Compute derived Hom over a finite poset. With the complex `C` first, resolve
`N` by injectives. With `C` second, resolve `M` by projectives. A supplied
resolution must have exactly `maxlen` differentials.

In degree `q-p`, each summand of the injective term in degree `q` ending at
`v` contributes a functional on `C^p(v)`. In degree `q+p`, a projective
summand starting at `v` contributes a vector in that stalk. Both lists
follow the summand order, including repetitions. Use [`hyperExt`](@ref)
for cohomology in the degrees certified by the resolution.
"""
struct RHomComplex{K,R<:Union{InjectiveResolution{K},ProjectiveResolution{K}}} <: _CoefficientObject{K}
    C::ModuleCochainComplex{K}
    coefficient::PModule{K}
    res::R
    offsets::Matrix{Vector{Int}}
    DC::DoubleComplex{K}
    tot::CochainComplex{K}
end

const _InjectiveRHom{K} = RHomComplex{K,InjectiveResolution{K}}
const _ProjectiveRHom{K} = RHomComplex{K,ProjectiveResolution{K}}

"""
    source_module(R::RHomComplex)
    target_module(R::RHomComplex)
    underlying_complex(R::RHomComplex)

Return the first argument, second argument and total complex respectively.
The total complex includes the boundary of the stored resolution prefix.
"""
source_module(R::_InjectiveRHom) = R.C
target_module(R::_InjectiveRHom) = R.coefficient
source_module(R::_ProjectiveRHom) = R.coefficient
target_module(R::_ProjectiveRHom) = R.C
underlying_complex(R::RHomComplex) = R.tot

function provenance(R::RHomComplex)
    model = R isa _InjectiveRHom ? :injective_rhom : :projective_rhom
    return merge(provenance(R.C),
        (degree=R.tot.tmin:R.tot.tmax, model=model, degree_scope=:stored_resolution_prefix,
         argument_variance=(:contravariant, :covariant)))
end

function describe(R::RHomComplex)
    inputs = R isa _InjectiveRHom ?
        (source_degree_range=degree_range(R.C), target_total_dim=sum(R.coefficient.dims)) :
        (source_total_dim=sum(R.coefficient.dims), target_degree_range=degree_range(R.C))
    return (; kind=:rhom_complex, provenance=provenance(R), field=R.field, inputs...,
            block_shape=size(R.DC.dims), total_degree_range=R.tot.tmin:R.tot.tmax)
end

function Base.show(io::IO, R::RHomComplex)
    d = describe(R)
    print(io, "RHomComplex(total_degrees=", repr(d.total_degree_range),
          ", block_shape=", repr(d.block_shape), ")")
end

function Base.show(io::IO, ::MIME"text/plain", R::RHomComplex)
    d = describe(R)
    print(io, "RHomComplex",
          "\n  field: ", d.field,
          "\n  model: ", d.provenance.model,
          "\n  complex_degree_range: ", repr(degree_range(R.C)),
          "\n  block_shape: ", repr(d.block_shape),
          "\n  total_degree_range: ", repr(d.total_degree_range))
end

_rhom_module(M::PModule, cache) = M
_rhom_module(H::FF.FringeModule, cache) =
    _derived_cached(() -> IR.pmodule_from_fringe(H), cache, H)

# Both Hom models use resolution degree q in increasing order. In the
# injective model the complex is contravariant, so reverse its terms and
# exchange the axes to retain bidegrees (-p,q). Projectives use (q,p).
_rhom_degrees(::_InjectiveRHom, a, b) = (-a, b)
_rhom_degrees(::_ProjectiveRHom, a, b) = (b, a)

function _rhom_grid(C, res::InjectiveResolution, dv, dh; threads)
    gens = res.gens
    offsets = _resolution_grid!(PermutedDimsArray(dv, (2,1)), PermutedDimsArray(dh, (2,1)),
            res, 0:length(res.d_mor), @view(C.terms[end:-1:1]), @view(C.diffs[end:-1:1]); threads) do q
        coeff = _coeff_matrix_downsets(res.N.Q, gens[q+1], gens[q+2], res.d_mor[q+1])
        _hom_blocks(gens[q+1], gens[q+2], coeff)
    end
    return permutedims(offsets)
end

function _rhom_grid(C, res::ProjectiveResolution, dv, dh; threads)
    return _resolution_grid!(dh, dv, res, 0:length(res.d_mor), C.terms, C.diffs; threads) do q
        _hom_blocks(res.gens[q+2], res.gens[q+1], res.d_mat[q+1])
    end
end

# The total complexes store zero maps at the upper and right edges.
function _bounded_bicomplex(amin, bmin, dims, dv::Matrix{SparseMatrixCSC{K,Int}}, dh) where {K}
    na, nb = size(dims)
    for i in 1:na
        dv[i, nb] = spzeros(K, 0, dims[i, nb])
    end
    for j in 1:nb
        dh[na, j] = spzeros(K, 0, dims[na, j])
    end
    return DoubleComplex{K}(amin, amin+na-1, bmin, bmin+nb-1, dims, dv, dh)
end

_rhom_axes(C, res::InjectiveResolution) = (-C.tmax:-C.tmin, 0:length(res.d_mor))
_rhom_axes(C, res::ProjectiveResolution) = (0:length(res.d_mor), C.tmin:C.tmax)

function _rhom(C::ModuleCochainComplex{K}, M::PModule{K}, resolve, supplied, maxlen, cache, threads) where {K}
    maxlen >= 0 || throw(ArgumentError("maxlen must be nonnegative."))
    FF.poset_equal(poset(C), M.Q) || throw(ArgumentError("RHom arguments must have the same poset"))
    cache === nothing || cache isa HomSystemCache{HomSpace{K}} ||
        throw(ArgumentError("RHom cache scalar type mismatch"))
    res = if supplied === nothing
        _derived_cached(cache, (resolve, M, maxlen)) do
            resolve(M, ResolutionOptions(; maxlen); threads)
        end
    else
        length(supplied.d_mor) == maxlen || throw(ArgumentError("expected $maxlen resolution differentials"))
        if supplied isa InjectiveResolution
            _pmodule_equal(supplied.N, M) || throw(ArgumentError("resN must resolve N"))
            DerivedFunctors.check_injective_resolution(supplied; throw=true)
            # Evaluation on generators determines a map only by naturality.
            for d in supplied.d_mor
                check_morphism(d; throw=true)
            end
        else
            _pmodule_equal(supplied.M, M) || throw(ArgumentError("resM must resolve M"))
            DerivedFunctors.check_projective_resolution(supplied; throw=true)
        end
        supplied
    end
    return _derived_cached(cache, (C, M, res)) do
        a, b = _rhom_axes(C, res)
        dv = Matrix{SparseMatrixCSC{K,Int}}(undef, length(a), length(b))
        dh = similar(dv)
        offsets = _rhom_grid(C, res, dv, dh; threads)
        DC = _bounded_bicomplex(first(a), first(b), last.(offsets), dv, dh)
        RHomComplex(C, M, res, offsets, DC, total_complex(DC))
    end
end

function RHomComplex(C::ModuleCochainComplex{K}, N::Union{PModule{K},FF.FringeModule{K}};
                     maxlen::Int=3, resN::Union{Nothing,InjectiveResolution{K}}=nothing,
                     cache::Union{Nothing,HomSystemCache}=nothing,
                     threads::Bool=Threads.nthreads()>1) where {K}
    return _rhom(C, _rhom_module(N, cache), injective_resolution, resN, maxlen, cache, threads)
end

function RHomComplex(M::Union{PModule{K},FF.FringeModule{K}}, C::ModuleCochainComplex{K};
                     maxlen::Int=3, resM::Union{Nothing,ProjectiveResolution{K}}=nothing,
                     cache::Union{Nothing,HomSystemCache}=nothing,
                     threads::Bool=Threads.nthreads()>1) where {K}
    return _rhom(C, _rhom_module(M, cache), projective_resolution, resM, maxlen, cache, threads)
end

"""
    RHom(C, N; maxlen=3, ...)
    RHom(M, C; maxlen=3, ...)

Return the total cochain complex of [`RHomComplex`](@ref). Its cohomology
near a truncated boundary can differ from hyper-Ext. Use [`hyperExt`](@ref)
for certified groups and retain the container for maps and provenance.
"""
RHom(C::ModuleCochainComplex, N::Union{PModule,FF.FringeModule}; kwargs...) =
    RHomComplex(C, N; kwargs...).tot
RHom(M::Union{PModule,FF.FringeModule}, C::ModuleCochainComplex; kwargs...) =
    RHomComplex(M, C; kwargs...).tot

@inline function _cc_dim_at(C::CochainComplex, t::Int)
    if t < C.tmin || t > C.tmax
        return 0
    end
    return C.dims[t - C.tmin + 1]
end

function _tot_block_offsets(DC::DoubleComplex, t::Int)
    d = Dict{Tuple{Int,Int},Int}()
    off = 1
    for a in DC.amin:DC.amax
        b = t - a
        if DC.bmin <= b <= DC.bmax
            ai = a - DC.amin + 1
            bi = b - DC.bmin + 1
            d[(a,b)] = off
            off += DC.dims[ai,bi]
        end
    end
    return d
end

# On a fixed total degree the map preserves bidegrees. Intersect the
# diagonals because a cochain map can have different endpoints of support.
function _rhom_total_map(block, src::RHomComplex{K}, tgt::RHomComplex{K}; check, threads) where {K}
    tmin = min(src.tot.tmin, tgt.tot.tmin)
    tmax = max(src.tot.tmax, tgt.tot.tmax)
    maps = Vector{SparseMatrixCSC{K,Int}}(undef, tmax-tmin+1)
    _foreach_workchunk(length(maps); threads) do indices, _
        for i in indices
            t = tmin+i-1
            rows = _tot_block_offsets(tgt.DC, t)
            I, J, V = Int[], Int[], K[]
            for ((a,b), col) in _tot_block_offsets(src.DC, t)
                row = get(rows, (a,b), 0)
                row == 0 && continue
                u = src.offsets[a-src.DC.amin+1, b-src.DC.bmin+1]
                v = tgt.offsets[a-tgt.DC.amin+1, b-tgt.DC.bmin+1]
                (iszero(last(u)) || iszero(last(v))) && continue
                p, q = _rhom_degrees(src, a, b)
                F = block(p, q+1, u, v)
                _append_scaled_triplets!(I, J, V, F, row-1, col-1)
            end
            maps[i] = sparse(I, J, V, _cc_dim_at(tgt.tot, t), _cc_dim_at(src.tot, t))
        end
    end
    return CochainMap(src.tot, tgt.tot, maps; tmin, tmax, check)
end

function _rhom_complex_map(f, src, tgt; check::Bool=true,
                           cache::Union{Nothing,HomSystemCache}=nothing, threads::Bool=Threads.nthreads()>1)
    src.res === tgt.res || throw(ArgumentError("use a shared resolution for a map of complexes"))
    return _derived_cached(cache, (f, src, tgt, check)) do
        _rhom_total_map(src, tgt; check, threads) do p, i, u, v
            _complex_block(src.res, _map(f, p), src.res.gens[i], u, v)
        end
    end
end

function _rhom_lift(g::PMorphism{K}, dom::InjectiveResolution, cod::InjectiveResolution,
                    check, cache) where {K}
    return _derived_cached(cache, (g,dom,cod,check)) do
        coeffs = SparseMatrixCSC{K,Int}[]
        _lift_injective_coefficients(g, dom, cod, length(dom.d_mor); check, coeffs)
        coeffs
    end
end

_rhom_lift(g, dom::ProjectiveResolution, cod::ProjectiveResolution, check, cache) =
    _projective_lift(g, dom, cod; upto=length(dom.d_mor), check, cache)

function _rhom_module_map(g, src, tgt, dom, cod; check::Bool=true,
                          cache::Union{Nothing,HomSystemCache}=nothing, threads::Bool=Threads.nthreads()>1)
    src.C === tgt.C || throw(ArgumentError("the complex must be fixed for a map of modules"))
    length(dom.gens) == length(cod.gens) || throw(ArgumentError("resolution lengths differ"))
    # A supplied resolution may use an equal copy of the coefficient module.
    X, Y = source_module(dom), source_module(cod)
    map = g.dom === X && g.cod === Y ? g : PMorphism(X, Y, g.comps)
    coeffs = _rhom_lift(map, dom, cod, check, cache)
    blocks = [_hom_blocks(dom.gens[i], cod.gens[i], coeffs[i]) for i in eachindex(coeffs)]
    return _rhom_total_map(src, tgt; check, threads) do p, i, u, v
        _resolution_block(src.res, _term(src.C,p), blocks[i], u, v)
    end
end

"""
    rhom_map_first(f, src, tgt; check=true, cache=nothing, threads=true)

Precompose by `f : X -> Y`, from `src = RHomComplex(Y, Z)` to
`tgt = RHomComplex(X, Z)`. For a map of complexes use the same injective
resolution of `Z`. For a module map the lift uses both projective resolutions.
"""
function rhom_map_first(f::ModuleCochainMap{K}, src::_InjectiveRHom{K}, tgt::_InjectiveRHom{K};
                        kwargs...) where {K}
    f.C === tgt.C && f.D === src.C || throw(ArgumentError("wrong complexes for precomposition"))
    return _rhom_complex_map(f, src, tgt; kwargs...)
end

function rhom_map_first(f::PMorphism{K}, src::_ProjectiveRHom{K}, tgt::_ProjectiveRHom{K};
                        kwargs...) where {K}
    f.dom === tgt.coefficient && f.cod === src.coefficient ||
        throw(ArgumentError("wrong modules for precomposition"))
    return _rhom_module_map(f, src, tgt, tgt.res, src.res; kwargs...)
end

"""
    rhom_map_second(g, src, tgt; check=true, cache=nothing, threads=true)

Postcompose by `g : Y -> Z`, from `src = RHomComplex(X, Y)` to
`tgt = RHomComplex(X, Z)`. For a map of complexes use the same projective
resolution of `X`. For a module map the lift uses both injective resolutions.
"""
function rhom_map_second(g::PMorphism{K}, src::_InjectiveRHom{K}, tgt::_InjectiveRHom{K};
                         kwargs...) where {K}
    g.dom === src.coefficient && g.cod === tgt.coefficient ||
        throw(ArgumentError("wrong modules for postcomposition"))
    return _rhom_module_map(g, src, tgt, src.res, tgt.res; kwargs...)
end

function rhom_map_second(g::ModuleCochainMap{K}, src::_ProjectiveRHom{K}, tgt::_ProjectiveRHom{K};
                         kwargs...) where {K}
    g.C === src.C && g.D === tgt.C || throw(ArgumentError("wrong complexes for postcomposition"))
    return _rhom_complex_map(g, src, tgt; kwargs...)
end

# Share the fixed resolution even when the caller supplies no cache.
function rhom_map_first(f::ModuleCochainMap{K}, N::Union{PModule{K},FF.FringeModule{K}};
                        maxlen=3, resN=nothing, check=true, cache=nothing, threads=Threads.nthreads()>1) where {K}
    src = RHomComplex(f.D, N; maxlen, resN, cache, threads)
    tgt = RHomComplex(f.C, src.coefficient; maxlen, resN=src.res, cache, threads)
    return rhom_map_first(f, src, tgt; check, cache, threads)
end

function rhom_map_second(g::ModuleCochainMap{K}, M::Union{PModule{K},FF.FringeModule{K}};
                         maxlen=3, resM=nothing, check=true, cache=nothing, threads=Threads.nthreads()>1) where {K}
    src = RHomComplex(M, g.C; maxlen, resM, cache, threads)
    tgt = RHomComplex(src.coefficient, g.D; maxlen, resM=src.res, cache, threads)
    return rhom_map_second(g, src, tgt; check, cache, threads)
end

function rhom_map_second(g::PMorphism{K}, C::ModuleCochainComplex{K},
                         Hsrc::FF.FringeModule{K}, Htgt::FF.FringeModule{K};
                         maxlen=3, resN=nothing, check=true, cache=nothing, threads=Threads.nthreads()>1) where {K}
    src = RHomComplex(C, Hsrc; maxlen, resN, cache, threads)
    tgt = Hsrc === Htgt ? src : RHomComplex(C, Htgt; maxlen, resN, cache, threads)
    _pmodule_equal(g.dom, src.coefficient) && _pmodule_equal(g.cod, tgt.coefficient) ||
        throw(ArgumentError("the morphism must connect the two fringe modules"))
    return _rhom_module_map(g, src, tgt, src.res, tgt.res; check, cache, threads)
end

struct HyperExtSpace{K} <: _CoefficientObject{K}
    R::RHomComplex{K}
    cohom::Vector{ChainComplexes.CohomologyData{K}}
    degrees::UnitRange{Int}
    resolution_complete::Bool
end

# A finite resolution prefix only certifies diagonals whose adjacent
# differential does not require an omitted resolution term.
function _certified_hyper_degrees(lo::Int, hi::Int, maxlen::Int, complete::Bool)
    return lo:(complete ? hi : lo + maxlen - 1)
end

function _hyperext_space(R::RHomComplex{K}) where {K}
    complete = _resolution_is_complete(R.res)
    degrees = _certified_hyper_degrees(R.tot.tmin, R.tot.tmax, length(R.res.d_mor), complete)
    return HyperExtSpace{K}(R, cohomology_data(R.tot; degrees=degrees), degrees, complete)
end

function _hyper_degree_data(H::HyperExtSpace, t::Int)
    if t in H.degrees
        return H.cohom[t - first(H.degrees) + 1]
    end
    !H.resolution_complete && t > last(H.degrees) &&
        throw(ArgumentError("HyperExt degree $t is not certified by this resolution prefix; certified range is $(H.degrees). Increase maxlen."))
    return nothing
end

"""
    source_module(H::HyperExtSpace)
    target_module(H::HyperExtSpace)

Return the first and second arguments underlying a
[`HyperExtSpace`](@ref).

These are the preferred semantic accessors when relating a computed hyper-Ext
space back to its mathematical inputs.
"""
@inline source_module(H::HyperExtSpace) = source_module(H.R)
@inline target_module(H::HyperExtSpace) = target_module(H.R)
provenance(H::HyperExtSpace) = merge(provenance(H.R),
    (degree=degree_range(H), model=:hyperext, degree_scope=:certified,
     resolution_complete=H.resolution_complete))

"""
    hyperExt(C, N; maxlen=3, resN=nothing, ...)
    hyperExt(M, C; maxlen=3, resM=nothing, ...)

Compute hyper-Ext in the category of representations of the finite poset.
A complex term in degree `p` and a resolution term in degree `q` contribute
to degree `q-p` for `hyperExt(C, N)` and `q+p` for `hyperExt(M, C)`.

With an unfinished resolution, certified degrees start at `-C.tmax` or
`C.tmin`, respectively, and include the first `maxlen` total degrees.
Higher queries raise `ArgumentError`. A complete resolution certifies the
entire total complex. See [`RHomComplex`](@ref) for cochain coordinates.
"""
function hyperExt(C::ModuleCochainComplex, N::Union{PModule,FF.FringeModule}; cache=nothing, kwargs...)
    R = RHomComplex(C, N; cache, kwargs...)
    return _derived_cached(() -> _hyperext_space(R), cache, R)
end

function hyperExt(M::Union{PModule,FF.FringeModule}, C::ModuleCochainComplex; cache=nothing, kwargs...)
    R = RHomComplex(M, C; cache, kwargs...)
    return _derived_cached(() -> _hyperext_space(R), cache, R)
end

function dim(H::HyperExtSpace, t::Int)
    data = _hyper_degree_data(H, t)
    return data === nothing ? 0 : data.dimH
end

"""
    nonzero_degrees(H::HyperExtSpace)
    degree_dimensions(H::HyperExtSpace)
    total_dimension(H::HyperExtSpace)

Cheap scalar accessors for a [`HyperExtSpace`](@ref).

- `nonzero_degrees` returns the cohomological degrees supporting nonzero
  hyper-Ext.
- `degree_dimensions` returns the degree-to-dimension table on the same support.
- `total_dimension` sums those stored certified dimensions, not uncomputed degrees.

These are the preferred notebook/REPL helpers before asking for bases or
representatives in individual degrees.
"""
@inline function nonzero_degrees(H::HyperExtSpace)
    return [t for t in degree_range(H) if dim(H, t) != 0]
end

@inline function degree_dimensions(H::HyperExtSpace)
    return Dict(t => dim(H, t) for t in degree_range(H) if dim(H, t) != 0)
end

@inline total_dimension(H::HyperExtSpace) = sum(values(degree_dimensions(H)))

@inline function describe(H::HyperExtSpace)
    return (
        kind=:hyperext_space,
        provenance=provenance(H),
        resolution_complete=H.resolution_complete,
        field=H.field,
        source_degree_range=H.R isa _ProjectiveRHom ? (0:0) : degree_range(H.R.C),
        target_degree_range=H.R isa _ProjectiveRHom ? degree_range(H.R.C) : (0:0),
        degree_range=degree_range(H),
        nonzero_degrees=Tuple(nonzero_degrees(H)),
        degree_dimensions=degree_dimensions(H),
        total_dimension=total_dimension(H),
    )
end

function Base.show(io::IO, H::HyperExtSpace)
    d = describe(H)
    print(io, "HyperExtSpace(degrees=", repr(d.degree_range),
          ", resolution_complete=", d.resolution_complete,
          ", nonzero_degrees=", repr(d.nonzero_degrees),
          ", total_dimension=", d.total_dimension, ")")
end

function Base.show(io::IO, ::MIME"text/plain", H::HyperExtSpace)
    d = describe(H)
    print(io, "HyperExtSpace",
          "\n  field: ", d.field,
          "\n  source_degree_range: ", repr(d.source_degree_range),
          "\n  degree_range: ", repr(d.degree_range),
          "\n  resolution_complete: ", d.resolution_complete,
          "\n  nonzero_degrees: ", repr(d.nonzero_degrees),
          "\n  degree_dimensions: ", repr(d.degree_dimensions),
          "\n  total_dimension: ", d.total_dimension)
end

"""
    induced_map_on_cohomology(f, HCdom, HCcod, t)

Convenience wrapper to compute the induced map on cohomology in degree t
from a full cochain map `f::CochainMap`, using cached cohomology data.

- `HCdom` and `HCcod` should be the outputs of `cohomology_data(f.C)` and
  `cohomology_data(f.D)` respectively.
- Returns a dense matrix representing H^t(f) with respect to the stored bases.

This method is used by hyperExt_map_* and hyperTor_map_* to provide a
mathematician-friendly API.
"""
function induced_map_on_cohomology(
    f::CochainMap{K},
    HCdom,
    HCcod,
    t::Int
) where {K}
    # If degree is outside either range, return a correctly-sized zero map.
    if t < f.C.tmin || t > f.C.tmax || t < f.D.tmin || t > f.D.tmax
        dim_dom = (t < f.C.tmin || t > f.C.tmax) ? 0 : HCdom[t - f.C.tmin + 1].dimH
        dim_cod = (t < f.D.tmin || t > f.D.tmax) ? 0 : HCcod[t - f.D.tmin + 1].dimH
        return zeros(K, dim_cod, dim_dom)
    end

    Ht_dom = HCdom[t - f.C.tmin + 1]
    Ht_cod = HCcod[t - f.D.tmin + 1]
    Ft = _map_at(f, t)
    return induced_map_on_cohomology(Ht_dom, Ht_cod, Ft)
end


"""
    hyperExt_map_first(f, Hcod, Hdom; t, check=true)

Given a map `f : C -> D` of modules or complexes, return the induced
map on hyperExt in degree `t`:

    Ext^t(D, N) -> Ext^t(C, N)

Here `Hcod = hyperExt(C,N)` and `Hdom = hyperExt(D,N)`.

This is the mathematically expected contravariance in the first argument.
"""
function hyperExt_map_first(
    f::Union{PMorphism{K},ModuleCochainMap{K}},
    Hcod::HyperExtSpace{K},
    Hdom::HyperExtSpace{K};
    t::Int,
    check::Bool = true,
    cache::Union{Nothing,HomSystemCache}=nothing
) where {K}
    Ht_dom, Ht_cod = _hyper_degree_data(Hdom, t), _hyper_degree_data(Hcod, t)
    (Ht_dom === nothing || Ht_cod === nothing) && return zeros(K, dim(Hcod, t), dim(Hdom, t))
    Rmap = rhom_map_first(f, Hdom.R, Hcod.R; check=check, cache=cache)
    return induced_map_on_cohomology(Ht_dom, Ht_cod, _map_at(Rmap, t))
end

"""
    hyperExt_map_second(g, Hsrc, Htgt; t, check=true)

Given a map `g : N -> Np` of modules or complexes, return the induced map on hyperExt
in degree `t`:

    Ext^t(C, N) -> Ext^t(C, Np)

Here `Hsrc = hyperExt(C,N)` and `Htgt = hyperExt(C,Np)`.

This is the mathematically expected covariance in the second argument.
"""
function hyperExt_map_second(
    g::Union{PMorphism{K},ModuleCochainMap{K}},
    Hsrc::HyperExtSpace{K},
    Htgt::HyperExtSpace{K};
    t::Int,
    check::Bool = true,
    cache::Union{Nothing,HomSystemCache}=nothing
) where {K}
    Ht_src, Ht_tgt = _hyper_degree_data(Hsrc, t), _hyper_degree_data(Htgt, t)
    (Ht_src === nothing || Ht_tgt === nothing) && return zeros(K, dim(Htgt, t), dim(Hsrc, t))
    Rmap = rhom_map_second(g, Hsrc.R, Htgt.R; check=check, cache=cache)
    return induced_map_on_cohomology(Ht_src, Ht_tgt, _map_at(Rmap, t))
end



# ------------------------------------------------------------

struct DerivedTensorComplex{K} <: _CoefficientObject{K}
    Rop::PModule{K}
    C::ModuleCochainComplex{K}
    resR
    DC::DoubleComplex{K}
    tot::CochainComplex{K}
end

"""
    source_module(T::DerivedTensorComplex)
    target_module(T::DerivedTensorComplex)
    underlying_complex(T::DerivedTensorComplex)

Semantic accessors for a [`DerivedTensorComplex`](@ref).

- `source_module(T)` returns the right module supplying the projective
  resolution
- `target_module(T)` returns the module cochain complex
- `underlying_complex(T)` returns the total cochain complex for the stored
  projective resolution prefix of the derived tensor product
"""
@inline source_module(T::DerivedTensorComplex) = T.Rop
@inline target_module(T::DerivedTensorComplex) = T.C
@inline underlying_complex(T::DerivedTensorComplex) = T.tot

function provenance(T::DerivedTensorComplex)
    return merge(provenance(T.C),
        (category=:incidence_algebra_tensor, degree=T.tot.tmin:T.tot.tmax,
         model=:projective_derived_tensor, degree_scope=:stored_resolution_prefix,
         orientation=(right=:opposite, left=:forward),
         argument_variance=(:covariant, :covariant)))
end

@inline function describe(T::DerivedTensorComplex)
    return (
        kind=:derived_tensor_complex,
        provenance=provenance(T),
        field=T.field,
        source_total_dim=sum(T.Rop.dims),
        target_degree_range=degree_range(T.C),
        total_degree_range=T.tot.tmin:T.tot.tmax,
        bicomplex_a_range=T.DC.amin:T.DC.amax,
        bicomplex_b_range=T.DC.bmin:T.DC.bmax,
    )
end

function Base.show(io::IO, T::DerivedTensorComplex)
    d = describe(T)
    print(io, "DerivedTensorComplex(total_degrees=", repr(d.total_degree_range),
          ", source_total_dim=", d.source_total_dim, ")")
end

function Base.show(io::IO, ::MIME"text/plain", T::DerivedTensorComplex)
    d = describe(T)
    print(io, "DerivedTensorComplex",
          "\n  field: ", d.field,
          "\n  source_total_dim: ", d.source_total_dim,
          "\n  target_degree_range: ", repr(d.target_degree_range),
          "\n  total_degree_range: ", repr(d.total_degree_range),
          "\n  bicomplex_a_range: ", repr(d.bicomplex_a_range),
          "\n  bicomplex_b_range: ", repr(d.bicomplex_b_range))
end

function DerivedTensorComplex(
    Rop::PModule{K},
    C::ModuleCochainComplex{K};
    maxlen::Int = 3,
    maxdeg::Int = C.tmax,
    threads::Bool = (Threads.nthreads() > 1),
    check::Bool = false,
) where {K}
    maxlen >= 0 || throw(ArgumentError("maxlen must be nonnegative."))
    C.tmin <= maxdeg <= C.tmax || throw(ArgumentError("maxdeg must lie in the source complex degree range."))
    resR = projective_resolution(Rop, ResolutionOptions(maxlen=maxlen, minimal=true, check=check); threads=threads)

    # Bidegrees (-a,p) give total degree p-a. This layout includes the
    # zero maps at the top and right edges of the double complex.
    na, nb = length(resR.gens), maxdeg - C.tmin + 1
    dv = Matrix{SparseMatrixCSC{K,Int}}(undef, na, nb)
    dh = similar(dv)
    terms = @view C.terms[1:nb]
    diffs = @view C.diffs[1:nb-1]
    dims = _tensor_differentials!(dv, dh, resR, terms, diffs; threads)
    DC = _bounded_bicomplex(1-na, C.tmin, dims, dv, dh)
    tot = total_complex(DC)

    return DerivedTensorComplex{K}(Rop, C, resR, DC, tot)
end

function _build_tensor_map_first_plan(Tdom::DerivedTensorComplex{K},
                                      Tcod::DerivedTensorComplex{K}) where {K}
    tmin = min(Tdom.tot.tmin, Tcod.tot.tmin)
    tmax = max(Tdom.tot.tmax, Tcod.tot.tmax)
    degrees = Vector{_TensorMapFirstDegreePlan{K}}(undef, tmax - tmin + 1)
    dims_src = Vector{Int}(undef, length(degrees))
    dims_tgt = Vector{Int}(undef, length(degrees))
    for idx in eachindex(degrees)
        t = tmin + idx - 1
        dims_src[idx] = _cc_dim_at(Tdom.tot, t)
        dims_tgt[idx] = _cc_dim_at(Tcod.tot, t)
        off_dom = _tot_block_offsets(Tdom.DC, t)
        off_cod = _tot_block_offsets(Tcod.DC, t)
        row_off = Int[]; col_off = Int[]; adeg = Int[]
        terms = PModule{K}[]
        dom_gens = Vector{Vector{Int}}()
        cod_gens = Vector{Vector{Int}}()
        dom_offsets = Vector{Vector{Int}}()
        cod_offsets = Vector{Vector{Int}}()
        for (key, src_off) in off_dom
            haskey(off_cod, key) || continue
            tgt_off = off_cod[key]
            A, p = key
            a = -A
            (a < 0 || a > (length(Tdom.resR.Pmods) - 1) || a > (length(Tcod.resR.Pmods) - 1)) && continue
            Mp = _term(Tdom.C, p)
            gens_dom = Tdom.resR.gens[a + 1]
            gens_cod = Tcod.resR.gens[a + 1]
            push!(row_off, tgt_off - 1)
            push!(col_off, src_off - 1)
            push!(adeg, a)
            push!(terms, Mp)
            push!(dom_gens, gens_dom)
            push!(cod_gens, gens_cod)
            push!(dom_offsets, _block_offsets_for_gens(Mp, gens_dom))
            push!(cod_offsets, _block_offsets_for_gens(Mp, gens_cod))
        end
        degrees[idx] = _TensorMapFirstDegreePlan{K}(row_off, col_off, adeg, terms, dom_gens, cod_gens, dom_offsets, cod_offsets)
    end
    return _TensorMapPlan{_TensorMapFirstDegreePlan{K}}(tmin, tmax, dims_src, dims_tgt, degrees)
end

function _tensor_map_first_plan(src::DerivedTensorComplex{K}, tgt::DerivedTensorComplex{K}, cache) where {K}
    return _derived_cached(cache, (_build_tensor_map_first_plan, src, tgt)) do
        _build_tensor_map_first_plan(src, tgt)
    end::_TensorMapPlan{_TensorMapFirstDegreePlan{K}}
end

function _build_tensor_map_second_plan(Tsrc::DerivedTensorComplex{K},
                                       Ttgt::DerivedTensorComplex{K}) where {K}
    tmin = min(Tsrc.tot.tmin, Ttgt.tot.tmin)
    tmax = max(Tsrc.tot.tmax, Ttgt.tot.tmax)
    degrees = Vector{_TensorMapSecondDegreePlan{K}}(undef, tmax - tmin + 1)
    dims_src = Vector{Int}(undef, length(degrees))
    dims_tgt = Vector{Int}(undef, length(degrees))
    for idx in eachindex(degrees)
        t = tmin + idx - 1
        dims_src[idx] = _cc_dim_at(Tsrc.tot, t)
        dims_tgt[idx] = _cc_dim_at(Ttgt.tot, t)
        off_src = _tot_block_offsets(Tsrc.DC, t)
        off_tgt = _tot_block_offsets(Ttgt.DC, t)
        block_pdeg = Int[]
        block_u = Int[]
        block_row0 = Int[]
        block_col0 = Int[]
        col_owner = zeros(Int, dims_src[idx])
        col_local = zeros(Int, dims_src[idx])
        block_id = 0
        for (key, src_off) in off_src
            haskey(off_tgt, key) || continue
            tgt_off = off_tgt[key]
            A, p = key
            a = -A
            (a < 0 || a > (length(Tsrc.resR.Pmods) - 1)) && continue
            Mp = _term(Tsrc.C, p)
            Mp1 = _term(Ttgt.C, p)
            gs = Tsrc.resR.gens[a + 1]
            offs_src = _block_offsets_for_gens(Mp, gs)
            offs_tgt = _block_offsets_for_gens(Mp1, gs)
            @inbounds for (i, u) in enumerate(gs)
                block_id += 1
                src_dim = Mp.dims[u]
                col0 = src_off - 1 + offs_src[i]
                push!(block_pdeg, p)
                push!(block_u, u)
                push!(block_row0, tgt_off - 1 + offs_tgt[i])
                push!(block_col0, col0)
                for loc in 1:src_dim
                    col_owner[col0 + loc] = block_id
                    col_local[col0 + loc] = loc
                end
            end
        end
        degrees[idx] = _TensorMapSecondDegreePlan{K}(block_pdeg, block_u, block_row0, block_col0, col_owner, col_local)
    end
    return _TensorMapPlan{_TensorMapSecondDegreePlan{K}}(tmin, tmax, dims_src, dims_tgt, degrees)
end

function _tensor_map_second_plan(src::DerivedTensorComplex{K}, tgt::DerivedTensorComplex{K}, cache) where {K}
    return _derived_cached(cache, (_build_tensor_map_second_plan, src, tgt)) do
        _build_tensor_map_second_plan(src, tgt)
    end::_TensorMapPlan{_TensorMapSecondDegreePlan{K}}
end

"""
    DerivedTensor(Rop, C; maxlen=3, ...) -> CochainComplex

Return the tensor total complex using projective terms through `maxlen`.

An unfinished resolution or an explicit `maxdeg` truncation of `C` produces an
actual truncated complex whose boundary cohomology need not be hyper-Tor.
Use `hyperTor` for certified groups of the entire source complex.

Use this when the chain-level total complex is the real target. If you also
want the underlying bicomplex bookkeeping and projective-resolution data, use
[`DerivedTensorComplex`](@ref). For cheap inspection before touching cochains,
prefer [`derived_tensor_summary`](@ref) on the container form.
"""
DerivedTensor(Rop::PModule{K}, C::ModuleCochainComplex{K}; kwargs...) where {K} =
    DerivedTensorComplex(Rop, C; kwargs...).tot

struct HyperTorSpace{K} <: _CoefficientObject{K}
    T::DerivedTensorComplex{K}
    cohom::Vector{ChainComplexes.CohomologyData{K}}
    degrees::UnitRange{Int}
    resolution_complete::Bool
end

function _hyper_degree_data(H::HyperTorSpace, n::Int)
    if n in H.degrees
        # Cohomology data are stored in increasing cochain degree t = -n.
        return H.cohom[last(H.degrees) - n + 1]
    end
    !H.resolution_complete && n > last(H.degrees) &&
        throw(ArgumentError("HyperTor degree $n is not certified by this resolution prefix; certified range is $(H.degrees). Increase maxlen."))
    return nothing
end

"""
    source_module(H::HyperTorSpace)
    target_module(H::HyperTorSpace)

Return the right module and module complex underlying a
[`HyperTorSpace`](@ref).

These accessors provide the semantic inputs to the hyper-Tor computation
without forcing users into raw field inspection.
"""
@inline source_module(H::HyperTorSpace) = H.T.Rop
@inline target_module(H::HyperTorSpace) = H.T.C
provenance(H::HyperTorSpace) = merge(provenance(H.T),
    (degree=degree_range(H), degree_convention=:homological,
     model=:hypertor, degree_scope=:certified,
     resolution_complete=H.resolution_complete))

"""
    hyperTor(Rop, C; maxlen=3, ...) -> HyperTorSpace

Compute the graded hyper-Tor object `Tor_*(Rop, C)` attached to a right module
and a module cochain complex.
The tensor pairing is over the finite incidence algebra of `poset(C)`;
the right module is represented on its opposite. Both arguments are
covariant. Changing an ambient encoding requires a separate comparison theorem.

`maxlen` is the resolution budget. An unfinished projective resolution certifies
only `n` in `-C.tmax:maxlen-C.tmax-1`; higher-degree queries throw `ArgumentError`.
A completed resolution certifies the entire total complex. The source complex
must be used in full. Degrees `n` may be negative: a module in cochain degree `p`
contributes ordinary `Tor_s` in hyper-Tor degree `n=s-p`.

The returned [`HyperTorSpace`](@ref) is already the cheap-first exploration
surface. Start with [`hypertor_summary`](@ref), [`nonzero_degrees`](@ref), and
[`degree_dimensions`](@ref) before requesting bases or representatives in
specific Tor degrees.
"""
function hyperTor(Rop::PModule{K}, C::ModuleCochainComplex{K}; kwargs...) where {K}
    T = DerivedTensorComplex(Rop,C; kwargs...)
    T.DC.bmax == C.tmax || throw(ArgumentError("hyperTor requires the entire source complex; use DerivedTensorComplex for an explicit maxdeg truncation."))
    complete = _resolution_is_complete(T.resR)
    degrees = _certified_hyper_degrees(-T.tot.tmax, -T.tot.tmin, -T.DC.amin, complete)
    cochain_degrees = (-last(degrees)):(-first(degrees))
    return HyperTorSpace{K}(T, cohomology_data(T.tot; degrees=cochain_degrees), degrees, complete)
end

function hyperTor(H::FF.FringeModule{K}, C::ModuleCochainComplex{K}; kwargs...) where {K}
    return hyperTor(IR.pmodule_from_fringe(H), C; kwargs...)
end

"""
    dim(H::HyperTorSpace, n::Int) -> Int

Dimension of `hyperTor_n`, computed as `H^{-n}` of the total cochain complex.

Returns zero outside the mathematical support when the resolution is complete,
or below the certified range. Queries above an incomplete range throw.
"""
function dim(H::HyperTorSpace, n::Int)
    data = _hyper_degree_data(H, n)
    return data === nothing ? 0 : data.dimH
end

# ---------------------------------------------------------------------------
# GradedSpaces interface for HyperTorSpace
# ---------------------------------------------------------------------------

"""
    degree_range(H::HyperTorSpace) -> UnitRange{Int}

Tor degrees `n` for which this `HyperTorSpace` stores data.

Internally, the total complex is a cochain complex in degrees `t`, and
`hyperTor_n` corresponds to cohomology degree `t = -n`. This function returns
the certified range of `n` values, which may include negative degrees.
"""
degree_range(H::HyperTorSpace) = H.degrees

"""
    nonzero_degrees(H::HyperTorSpace)
    degree_dimensions(H::HyperTorSpace)
    total_dimension(H::HyperTorSpace)

Cheap scalar accessors for a [`HyperTorSpace`](@ref).

- `nonzero_degrees` returns the homological degrees supporting nonzero Tor.
- `degree_dimensions` returns the Tor-dimension table on that support.
- `total_dimension` sums those stored certified dimensions, not uncomputed degrees.

These helpers are the preferred first stop in notebooks and REPL sessions
before materializing basis or representative data.
"""
@inline function nonzero_degrees(H::HyperTorSpace)
    return [n for n in degree_range(H) if dim(H, n) != 0]
end

@inline function degree_dimensions(H::HyperTorSpace)
    return Dict(n => dim(H, n) for n in degree_range(H) if dim(H, n) != 0)
end

@inline total_dimension(H::HyperTorSpace) = sum(values(degree_dimensions(H)))

@inline function describe(H::HyperTorSpace)
    return (
        kind=:hypertor_space,
        provenance=provenance(H),
        resolution_complete=H.resolution_complete,
        field=H.field,
        source_total_dim=sum(source_module(H).dims),
        target_degree_range=degree_range(target_module(H)),
        degree_range=degree_range(H),
        nonzero_degrees=Tuple(nonzero_degrees(H)),
        degree_dimensions=degree_dimensions(H),
        total_dimension=total_dimension(H),
    )
end

function Base.show(io::IO, H::HyperTorSpace)
    d = describe(H)
    print(io, "HyperTorSpace(degrees=", repr(d.degree_range),
          ", resolution_complete=", d.resolution_complete,
          ", nonzero_degrees=", repr(d.nonzero_degrees),
          ", total_dimension=", d.total_dimension, ")")
end

function Base.show(io::IO, ::MIME"text/plain", H::HyperTorSpace)
    d = describe(H)
    print(io, "HyperTorSpace",
          "\n  field: ", d.field,
          "\n  source_total_dim: ", d.source_total_dim,
          "\n  target_degree_range: ", repr(d.target_degree_range),
          "\n  degree_range: ", repr(d.degree_range),
          "\n  resolution_complete: ", d.resolution_complete,
          "\n  nonzero_degrees: ", repr(d.nonzero_degrees),
          "\n  degree_dimensions: ", repr(d.degree_dimensions),
          "\n  total_dimension: ", d.total_dimension)
end

"""
    module_complex_summary(C)
    module_map_summary(f)
    module_homotopy_summary(h)
    triangle_summary(T)
    rhom_summary(R)
    hyperext_summary(H)
    derived_tensor_summary(T)
    hypertor_summary(H)

Owner-local summary aliases for the main user-visible objects in
`ModuleComplexes`.

Each helper returns the same structured summary as `describe(...)`, but under a
subsystem-specific name that is easier to discover from notebook and REPL
workflows.

Take the interval module `M` on its finite poset. The complex with a zero
map from `M` in degree 0 to `M` in degree 1 has cohomology `M` in both
degrees. Applying derived Hom into `M` reverses the degrees of the two
copies.

```julia
using TamerOp
import TamerOp.Advanced as A
import TamerOp.PLBackend as B

enc = encode([B.BoxUpset([0.0])], [B.BoxDownset([1.0])]; backend=:pl_backend)
M = encoding_module(enc)
C = A.ModuleCochainComplex([M, M], [A.zero_morphism(M, M)]; tmin=0)
@assert A.module_complex_summary(C).degree_range == 0:1
H0 = A.cohomology_module(C, 0)

R = A.RHomComplex(C, M; maxlen=1)
A.rhom_summary(R)
HX = A.hyperExt(C, M; maxlen=1)
@assert A.hyperext_summary(HX).nonzero_degrees == (-1, 0)
```
"""
@inline module_complex_summary(C::ModuleCochainComplex) = describe(C)
@inline module_map_summary(f::ModuleCochainMap) = describe(f)
@inline module_homotopy_summary(H::ModuleCochainHomotopy) = describe(H)
@inline triangle_summary(T::ModuleDistinguishedTriangle) = describe(T)
@inline rhom_summary(R::RHomComplex) = describe(R)
@inline hyperext_summary(H::HyperExtSpace) = describe(H)
@inline derived_tensor_summary(T::DerivedTensorComplex) = describe(T)
@inline hypertor_summary(H::HyperTorSpace) = describe(H)

@inline function _module_complex_structurally_equal(C::ModuleCochainComplex{K},
                                                    D::ModuleCochainComplex{K}) where {K}
    degree_range(C) == degree_range(D) || return false
    length(C.terms) == length(D.terms) || return false
    length(C.diffs) == length(D.diffs) || return false
    for i in eachindex(C.terms)
        _pmodule_equal(C.terms[i], D.terms[i]) || return false
    end
    for i in eachindex(C.diffs)
        fi = C.diffs[i]
        gi = D.diffs[i]
        _pmodule_equal(fi.dom, gi.dom) || return false
        _pmodule_equal(fi.cod, gi.cod) || return false
        fi.comps == gi.comps || return false
    end
    return true
end

@inline function _double_complex_total_dims(DC::DoubleComplex)
    tmin = DC.amin + DC.bmin
    tmax = DC.amax + DC.bmax
    dims = zeros(Int, tmax - tmin + 1)
    @inbounds for a in DC.amin:DC.amax
        ai = a - DC.amin + 1
        for b in DC.bmin:DC.bmax
            bi = b - DC.bmin + 1
            dims[a + b - tmin + 1] += DC.dims[ai, bi]
        end
    end
    return tmin, tmax, dims
end

"""
    check_module_complex(C; throw=false) -> NamedTuple

Validate a hand-built [`ModuleCochainComplex`](@ref).

The report checks poset/field consistency across terms, differential
domain/codomain compatibility, and the identity `d^(t+1) * d^t = 0`. Use
`throw=true` when invalid complexes should raise immediately instead of
returning a report.
"""
function check_module_complex(C::ModuleCochainComplex{K}; throw::Bool=false) where {K}
    issues = String[]
    Q = poset(C)
    for (i, M) in enumerate(C.terms)
        M.Q === Q || push!(issues, "term $(i) lives over a different poset.")
    end
    for (i, d) in enumerate(C.diffs)
        _pmodule_equal(d.dom, C.terms[i]) || push!(issues, "differential at degree $(C.tmin + i - 1) has wrong domain.")
        _pmodule_equal(d.cod, C.terms[i + 1]) || push!(issues, "differential at degree $(C.tmin + i - 1) has wrong codomain.")
    end
    d_squared_zero = true
    for i in 1:max(length(C.diffs) - 1, 0)
        left = C.diffs[i]
        right = C.diffs[i + 1]
        for u in 1:nvertices(Q)
            if !_coefficient_product_zero(right.comps[u], left.comps[u])
                d_squared_zero = false
                push!(issues, "d^(t+1) * d^t is nonzero at degree $(C.tmin + i - 1), vertex $u.")
                break
            end
        end
        d_squared_zero || break
    end
    valid = isempty(issues)
    throw && !valid && _throw_invalid_module_complex(:check_module_complex, issues)
    return _module_complex_report(:module_complex, valid;
                                  degree_range=degree_range(C),
                                  nterms=length(C.terms),
                                  ndifferentials=length(C.diffs),
                                  d_squared_zero=d_squared_zero,
                                  issues=issues)
end

"""
    check_module_complex_map(f; throw=false) -> NamedTuple

Validate a hand-built [`ModuleCochainMap`](@ref).

The report checks domain/codomain compatibility of the degreewise components and
the chain-map identity `d_D * f = f * d_C`.
"""
function check_module_complex_map(f::ModuleCochainMap{K}; throw::Bool=false) where {K}
    issues = String[]
    Q = poset(f.C)
    poset(f.D) === Q || push!(issues, "domain and codomain complexes live over different posets.")
    for t in f.tmin:f.tmax
        ft = _map(f, t)
        _pmodule_equal(ft.dom, _term(f.C, t)) || push!(issues, "component f^$t has wrong domain.")
        _pmodule_equal(ft.cod, _term(f.D, t)) || push!(issues, "component f^$t has wrong codomain.")
    end
    # Invalid endpoints can make boundary zero maps or matrix products
    # undefined. Preserve the structural report instead of evaluating them.
    chain_map = isempty(issues)
    if chain_map
        for t in (f.tmin - 1):f.tmax
            dD = _diff(f.D, t)
            dC = _diff(f.C, t)
            ft = _map(f, t)
            ftp = _map(f, t + 1)
            for u in 1:nvertices(Q)
                if !_coefficient_products_equal(dD.comps[u], ft.comps[u],
                                               ftp.comps[u], dC.comps[u])
                    chain_map = false
                    push!(issues, "chain-map identity fails at degree $t, vertex $u.")
                    break
                end
            end
            chain_map || break
        end
    end
    valid = isempty(issues)
    throw && !valid && _throw_invalid_module_complex(:check_module_complex_map, issues)
    return _module_complex_report(:module_cochain_map, valid;
                                  degree_range=degree_range(f),
                                  ncomponents=length(f.comps),
                                  chain_map=chain_map,
                                  issues=issues)
end

"""
    check_module_homotopy(H; throw=false) -> NamedTuple

Validate a hand-built [`ModuleCochainHomotopy`](@ref).

The report checks source/target map compatibility, component endpoints, and the
cochain-homotopy identity.
"""
function check_module_homotopy(H::ModuleCochainHomotopy{K}; throw::Bool=false) where {K}
    issues = String[]
    (H.f.C === H.g.C && H.f.D === H.g.D) || push!(issues, "source and target maps must share the same domain and codomain complexes.")
    for t in H.tmin:H.tmax
        ht = _hcomp(H, t)
        _pmodule_equal(ht.dom, _term(H.f.C, t)) || push!(issues, "component h^$t has wrong domain.")
        _pmodule_equal(ht.cod, _term(H.f.D, t - 1)) || push!(issues, "component h^$t has wrong codomain.")
    end
    # Endpoint errors already make the products in the homotopy identity
    # ill-shaped; report them instead of leaking a matrix-dimension error.
    homotopy_identity = isempty(issues) && is_cochain_homotopy(H)
    homotopy_identity || push!(issues, "cochain-homotopy identity does not hold.")
    valid = isempty(issues)
    throw && !valid && _throw_invalid_module_complex(:check_module_homotopy, issues)
    return _module_complex_report(:module_cochain_homotopy, valid;
                                  degree_range=degree_range(H),
                                  ncomponents=length(H.comps),
                                  homotopy_identity=homotopy_identity,
                                  issues=issues)
end

# Preflight hand-built triangle maps before the ordinary chain-map validator
# multiplies matrices. Reused for differentials and degreewise map components.
function _triangle_morphism_matches(f::PMorphism, dom::PModule, cod::PModule)
    n = nvertices(dom.Q)
    cod.Q === dom.Q || return false
    dom.field == cod.field || return false
    length(dom.dims) == length(cod.dims) == n || return false
    f.dom.Q === dom.Q && f.cod.Q === cod.Q || return false
    f.dom.field == dom.field && f.cod.field == cod.field || return false
    _pmodule_equal(f.dom, dom) && _pmodule_equal(f.cod, cod) || return false
    length(f.comps) == n || return false
    for u in 1:n
        size(f.comps[u]) == (cod.dims[u], dom.dims[u]) || return false
    end
    return check_morphism(f).valid
end

function _triangle_map_valid(f::ModuleCochainMap)
    # Raw struct construction or subsequent vector mutation can bypass the
    # public constructors. Check counts and shapes before indexed access.
    for C in (source(f), target(f))
        nterms = Int128(C.tmax) - Int128(C.tmin) + 1
        nterms > 0 && length(C.terms) == nterms || return false
        length(C.diffs) == nterms - 1 || return false
        Q = poset(C)
        for M in C.terms
            M.Q === Q || return false
            length(M.dims) == nvertices(Q) && all(>=(0), M.dims) || return false
        end
        for i in eachindex(C.diffs)
            _triangle_morphism_matches(C.diffs[i], C.terms[i], C.terms[i + 1]) || return false
        end
        check_module_complex(C).valid || return false
    end
    poset(source(f)) === poset(target(f)) || return false
    ncomponents = Int128(f.tmax) - Int128(f.tmin) + 1
    ncomponents >= 0 && length(f.comps) == ncomponents || return false
    f.tmin > typemin(Int) && f.tmax < typemax(Int) || return false
    for t in degree_range(f)
        _triangle_morphism_matches(_map(f, t), _term(f.C, t), _term(f.D, t)) || return false
    end
    return check_module_complex_map(f).valid
end

"""
    check_module_triangle(T; throw=false) -> NamedTuple

Validate a hand-built canonical mapping-cone triangle.

Besides checking the cone object and the target `C[1]`, this checks that all
three maps are module cochain maps and that inclusion/projection have the
canonical coefficients `[I; 0]` and `[0 I]`. The checks include degrees omitted
from a stored map window, where components are implicitly zero. A triangle
isomorphic to the canonical one need not pass these stricter packaging checks.

Malformed component counts, matrix shapes, and endpoints return an invalid
report; `throw=true` raises `ArgumentError` for an invalid triangle.
"""
function check_module_triangle(T::ModuleDistinguishedTriangle{K}; throw::Bool=false) where {K}
    issues = String[]
    objs = triangle_objects(T)
    maps = triangle_maps(T)
    source_target_ok = true
    source(maps.morphism) === objs.source || (push!(issues, "triangle morphism has the wrong source complex."); source_target_ok = false)
    target(maps.morphism) === objs.target || (push!(issues, "triangle morphism has the wrong target complex."); source_target_ok = false)
    source(maps.inclusion) === objs.target || (push!(issues, "triangle inclusion has the wrong source complex."); source_target_ok = false)
    target(maps.inclusion) === objs.cone || (push!(issues, "triangle inclusion has the wrong target complex."); source_target_ok = false)
    source(maps.projection) === objs.cone || (push!(issues, "triangle projection has the wrong source complex."); source_target_ok = false)
    morphism_valid = _triangle_map_valid(maps.morphism)
    inclusion_valid = _triangle_map_valid(maps.inclusion)
    projection_valid = _triangle_map_valid(maps.projection)
    chain_maps_valid = morphism_valid && inclusion_valid && projection_valid
    morphism_valid || push!(issues, "triangle morphism is not a valid module cochain map (check storage, endpoints, and chain-map identity).")
    inclusion_valid || push!(issues, "triangle inclusion is not a valid module cochain map (check storage, endpoints, and chain-map identity).")
    projection_valid || push!(issues, "triangle projection is not a valid module cochain map (check storage, endpoints, and chain-map identity).")
    projection_targets_shift = morphism_valid && projection_valid && source(maps.morphism) === objs.source &&
        _module_complex_structurally_equal(target(maps.projection), shift(objs.source, 1))
    projection_targets_shift || push!(issues, "triangle projection must target the shift C[1].")
    cone_matches = morphism_valid && inclusion_valid && target(maps.inclusion) === objs.cone &&
        _module_complex_structurally_equal(objs.cone, mapping_cone(maps.morphism))
    cone_matches || push!(issues, "stored cone does not match mapping_cone(f).")
    inclusion_matches = cone_matches && source_target_ok && inclusion_valid
    projection_matches = cone_matches && source_target_ok && projection_targets_shift
    if inclusion_matches || projection_matches
        # Include both object supports and explicitly stored map windows. A
        # shortened window cannot conceal a required identity component.
        tmin = min(objs.source.tmin - 1, objs.target.tmin,
                   maps.inclusion.tmin, maps.projection.tmin)
        tmax = max(objs.source.tmax - 1, objs.target.tmax,
                   maps.inclusion.tmax, maps.projection.tmax)
        for t in tmin:tmax
            Dt, Ct1 = _term(objs.target, t), _term(objs.source, t + 1)
            it = inclusion_matches ? _map(maps.inclusion, t) : nothing
            pt = projection_matches ? _map(maps.projection, t) : nothing
            for u in 1:nvertices(poset(objs.source))
                a, b = Dt.dims[u], Ct1.dims[u]
                if inclusion_matches
                    A = it.comps[u]
                    inclusion_matches = all(A[r, c] == (r == c ? one(K) : zero(K))
                                            for r in 1:(a + b), c in 1:a)
                end
                if projection_matches
                    A = pt.comps[u]
                    projection_matches = all(A[r, c] == (c == a + r ? one(K) : zero(K))
                                             for r in 1:b, c in 1:(a + b))
                end
            end
            inclusion_matches || projection_matches || break
        end
    end
    inclusion_matches || push!(issues, "triangle inclusion must be the canonical map [I; 0] in every degree.")
    projection_matches || push!(issues, "triangle projection must be the canonical map [0 I] in every degree.")
    valid = isempty(issues)
    throw && !valid && _throw_invalid_module_complex(:check_module_triangle, issues)
    return _module_complex_report(:module_distinguished_triangle, valid;
                                  source_degree_range=degree_range(objs.source),
                                  target_degree_range=degree_range(objs.target),
                                  cone_degree_range=degree_range(objs.cone),
                                  source_target_ok=source_target_ok,
                                  projection_targets_shift=projection_targets_shift,
                                  cone_matches=cone_matches,
                                  chain_maps_valid=chain_maps_valid,
                                  inclusion_matches=inclusion_matches,
                                  projection_matches=projection_matches,
                                  issues=issues)
end

"""
    check_rhom_complex(R; throw=false) -> NamedTuple

Check the bidegrees, the summand coordinates of every block and the
degrees and dimensions of the total complex for either RHom model.
"""
function check_rhom_complex(R::RHomComplex; throw::Bool=false)
    issues = String[]
    a, b = _rhom_axes(R.C, R.res)
    shape = (length(a), length(b))
    (R.DC.amin:R.DC.amax, R.DC.bmin:R.DC.bmax) == (a,b) ||
        push!(issues, "bidegrees do not match the complex and resolution")
    block_dims_match = size(R.offsets) == size(R.DC.dims) == shape
    if block_dims_match
        for (i,x) in enumerate(a), (j,y) in enumerate(b)
            p, q = _rhom_degrees(R, x, y)
            expected = _block_offsets_for_gens(_term(R.C,p), R.res.gens[q+1])
            if R.offsets[i,j] != expected || R.DC.dims[i,j] != last(expected)
                block_dims_match = false
                break
            end
        end
    end
    block_dims_match || push!(issues, "Hom blocks disagree with the active summand coordinates")
    if size(R.DC.dims) == shape && (R.DC.amin:R.DC.amax, R.DC.bmin:R.DC.bmax) == (a,b)
        tmin, tmax, dims = _double_complex_total_dims(R.DC)
        (R.tot.tmin, R.tot.tmax, R.tot.dims) == (tmin, tmax, dims) ||
            push!(issues, "total degrees or dimensions disagree with the bicomplex")
    end
    valid = isempty(issues)
    throw && !valid && _throw_invalid_module_complex(:check_rhom_complex, issues)
    return _module_complex_report(:rhom_complex, valid;
                                  block_shape=size(R.offsets),
                                  total_degree_range=R.tot.tmin:R.tot.tmax,
                                  block_dims_match=block_dims_match,
                                  issues=issues)
end

"""
    check_derived_tensor_complex(T; throw=false) -> NamedTuple

Validate a hand-built [`DerivedTensorComplex`](@ref).

The report checks bicomplex shape compatibility with the projective resolution
and source complex, plus total-complex degree and dimension consistency.
"""
function check_derived_tensor_complex(T::DerivedTensorComplex{K}; throw::Bool=false) where {K}
    issues = String[]
    expected_a = -(length(T.resR.gens) - 1):0
    T.DC.amin:T.DC.amax == expected_a || push!(issues, "bicomplex a-range $(T.DC.amin:T.DC.amax) does not match projective-resolution length $(expected_a).")
    T.DC.bmin == T.C.tmin || push!(issues, "bicomplex bmin $(T.DC.bmin) must equal the source complex tmin $(T.C.tmin).")
    T.DC.bmax <= T.C.tmax || push!(issues, "bicomplex bmax $(T.DC.bmax) exceeds the source complex tmax $(T.C.tmax).")
    size(T.DC.dims, 1) == length(T.resR.gens) || push!(issues, "bicomplex first axis has size $(size(T.DC.dims, 1)), expected $(length(T.resR.gens)).")
    size(T.DC.dims, 2) == (T.DC.bmax - T.DC.bmin + 1) || push!(issues, "bicomplex second axis has inconsistent size $(size(T.DC.dims, 2)).")
    tmin, tmax, dims = _double_complex_total_dims(T.DC)
    T.tot.tmin == tmin || push!(issues, "total complex tmin $(T.tot.tmin) does not match bicomplex total degree minimum $tmin.")
    T.tot.tmax == tmax || push!(issues, "total complex tmax $(T.tot.tmax) does not match bicomplex total degree maximum $tmax.")
    T.tot.dims == dims || push!(issues, "total complex dimensions do not match the bicomplex totals.")
    valid = isempty(issues)
    throw && !valid && _throw_invalid_module_complex(:check_derived_tensor_complex, issues)
    return _module_complex_report(:derived_tensor_complex, valid;
                                  bicomplex_a_range=T.DC.amin:T.DC.amax,
                                  bicomplex_b_range=T.DC.bmin:T.DC.bmax,
                                  total_degree_range=T.tot.tmin:T.tot.tmax,
                                  issues=issues)
end

"""
    cycles(H::HyperTorSpace, n::Int) -> Matrix{K}

Columns form a basis of the cycle space in the relevant total cochain degree
`t = -n`. Returns a 0 times 0 matrix for known zero degrees outside the stored
range; queries above an uncertified boundary throw `ArgumentError`.
"""
function cycles(H::HyperTorSpace{K}, n::Int) where {K}
    data = _hyper_degree_data(H, n)
    return data === nothing ? zeros(K, 0, 0) : data.K
end

"""
    boundaries(H::HyperTorSpace, n::Int) -> Matrix{K}

Columns form a basis of the boundary space in the relevant total cochain degree
`t = -n`. Returns a 0 times 0 matrix for known zero degrees outside the stored
range; queries above an uncertified boundary throw `ArgumentError`.
"""
function boundaries(H::HyperTorSpace{K}, n::Int) where {K}
    data = _hyper_degree_data(H, n)
    return data === nothing ? zeros(K, 0, 0) : data.B
end

"""
    representative(H::HyperTorSpace, n::Int, coords::AbstractVector{K}) -> Vector{K}

Given coordinates of a class in `hyperTor_n` with respect to the fixed basis,
return a cocycle representative in total cochain degree `t = -n`.

Requirements:
- `n` must lie in `degree_range(H)`.
- `length(coords)` must equal `dim(H,n)`.
"""
function representative(H::HyperTorSpace, n::Int, coords::AbstractVector{K}) where {K}
    data = _hyper_degree_data(H, n)
    data === nothing && throw(DomainError(n, "Degree must lie in degree_range(H) = $(degree_range(H))."))
    d = size(data.Hrep, 2)
    if length(coords) != d
        throw(DimensionMismatch("Expected coordinates of length $d, got $(length(coords))."))
    end
    return cohomology_representative(data, coords)
end

"""
    coordinates(H::HyperTorSpace, n::Int, cocycle::AbstractVector{K}) -> Vector{K}

Compute coordinates of a cocycle representative in `hyperTor_n` relative to the
fixed basis, via total cochain degree `t = -n`.
"""
function coordinates(H::HyperTorSpace, n::Int, cocycle::AbstractVector{K}) where {K}
    data = _hyper_degree_data(H, n)
    data === nothing && throw(DomainError(n, "Degree must lie in degree_range(H) = $(degree_range(H))."))
    x = cohomology_coordinates(data, cocycle)
    return vec(x)
end

"""
    basis(H::HyperTorSpace, n::Int) -> Vector{Vector{K}}

Return a list of cocycle representatives forming a basis of `hyperTor_n`.
Returns an empty vector for known zero groups. Queries above an uncertified
boundary throw `ArgumentError`.
"""
function basis(H::HyperTorSpace{K}, n::Int) where {K}
    data = _hyper_degree_data(H, n)
    data === nothing && return Vector{Vector{K}}()
    Hrep = data.Hrep
    d = size(Hrep, 2)
    B = Vector{Vector{K}}(undef, d)
    for i in 1:d
        B[i] = Hrep[:, i]
    end
    return B
end


# ---------------------------------------------------------------------------
# GradedSpaces interface for HyperExtSpace
# ---------------------------------------------------------------------------

"""
    degree_range(H::HyperExtSpace) -> UnitRange{Int}

Inclusive range of certified hyper-Ext degrees. This can be smaller than the
range of the underlying truncated total complex.

This is the canonical iterator for graded-space queries:
`dim(H,t)`, `basis(H,t)`, `representative(H,t,coords)`, `coordinates(H,t,z)`,
`cycles(H,t)`, and `boundaries(H,t)`.
"""
degree_range(H::HyperExtSpace) = H.degrees

"""
    cycles(H::HyperExtSpace, t::Int) -> Matrix{K}

Columns form a basis of the cycle space `ker(d^t)` inside the total cochain group
in degree `t`. Returns a 0 times 0 matrix for known zero degrees outside the
stored range; queries above an uncertified boundary throw `ArgumentError`.
"""
function cycles(H::HyperExtSpace{K}, t::Int) where {K}
    data = _hyper_degree_data(H, t)
    return data === nothing ? zeros(K, 0, 0) : data.K
end

"""
    boundaries(H::HyperExtSpace, t::Int) -> Matrix{K}

Columns form a basis of the boundary space `im(d^(t-1))` inside the total cochain
group in degree `t`. Returns a 0 times 0 matrix for known zero degrees outside the
stored range; queries above an uncertified boundary throw `ArgumentError`.
"""
function boundaries(H::HyperExtSpace{K}, t::Int) where {K}
    data = _hyper_degree_data(H, t)
    return data === nothing ? zeros(K, 0, 0) : data.B
end

"""
    representative(H::HyperExtSpace, t::Int, coords::AbstractVector{K}) -> Vector{K}

Given coordinates of a class in `HyperExt^t` with respect to the fixed basis
chosen by `cohomology_data`, return a cocycle representative in the ambient
total cochain group in degree `t`.

Requirements:
- `t` must lie in `degree_range(H)`.
- `length(coords)` must equal `dim(H,t)`.
"""
function representative(H::HyperExtSpace, t::Int, coords::AbstractVector{K}) where {K}
    data = _hyper_degree_data(H, t)
    data === nothing && throw(DomainError(t, "Degree must lie in degree_range(H) = $(degree_range(H))."))
    d = size(data.Hrep, 2)
    if length(coords) != d
        throw(DimensionMismatch("Expected coordinates of length $d, got $(length(coords))."))
    end
    return cohomology_representative(data, coords)
end

"""
    coordinates(H::HyperExtSpace, t::Int, cocycle::AbstractVector{K}) -> Vector{K}

Compute the coordinate vector of the cohomology class of `cocycle` in `HyperExt^t`,
relative to the fixed basis chosen by `cohomology_data`.

Notes:
- This assumes `cocycle` is in the correct ambient cochain group and is a cocycle.
- If `cocycle` is not a cocycle, the underlying solver may error or return
  coordinates for an implicitly projected class depending on consistency.
"""
function coordinates(H::HyperExtSpace, t::Int, cocycle::AbstractVector{K}) where {K}
    data = _hyper_degree_data(H, t)
    data === nothing && throw(DomainError(t, "Degree must lie in degree_range(H) = $(degree_range(H))."))
    x = cohomology_coordinates(data, cocycle)
    return vec(x)
end

"""
    basis(H::HyperExtSpace, t::Int) -> Vector{Vector{K}}

Return a list of cocycle representatives forming a basis of `HyperExt^t`.
Returns an empty vector for known zero groups. Queries above an uncertified
boundary throw `ArgumentError`.

Each basis element is a cochain vector in the ambient total cochain group.
"""
function basis(H::HyperExtSpace{K}, t::Int) where {K}
    data = _hyper_degree_data(H, t)
    data === nothing && return Vector{Vector{K}}()
    Hrep = data.Hrep
    d = size(Hrep, 2)
    B = Vector{Vector{K}}(undef, d)
    for i in 1:d
        B[i] = Hrep[:, i]
    end
    return B
end

# Mirror the graded-space interface onto the shared ChainComplexes inspection
# surface so callers using the canonical public `basis` / `representative` /
# `coordinates` entrypoints do not need to know that HyperExt/HyperTor live in
# ModuleComplexes.
ChainComplexes.basis(H::HyperExtSpace{K}, t::Int) where {K} = basis(H, t)
ChainComplexes.coordinates(H::HyperExtSpace{K}, t::Int, cocycle::AbstractVector{K}) where {K} =
    coordinates(H, t, cocycle)
ChainComplexes.basis(H::HyperTorSpace{K}, n::Int) where {K} = basis(H, n)
ChainComplexes.coordinates(H::HyperTorSpace{K}, n::Int, cycle::AbstractVector{K}) where {K} =
    coordinates(H, n, cycle)


# ============================================================
# Chain-level maps for derived tensor (covariant in both vars)
# ============================================================

"""
    derived_tensor_map_first(f, Tdom, Tcod; check=true)

Chain-level map on total derived tensor complexes induced by a morphism
in the *first* argument (right module variable):

    f : Rop -> Rop'

This produces a cochain map:

    Tot( Rop  otimes^L C ) -> Tot( Rop' otimes^L C )

Strict functoriality at the chain level uses the deterministic lift
provided by `_lift_pmodule_map_to_projective_resolution_chainmap_coeff`.
"""
function derived_tensor_map_first(
    f::PMorphism{K},
    Tdom::DerivedTensorComplex{K},
    Tcod::DerivedTensorComplex{K};
    check::Bool = true,
    cache=nothing,
    threads::Bool = (Threads.nthreads() > 1),
) where {K}
    f.dom === Tdom.Rop || error("derived_tensor_map_first: f.dom must equal Tdom.Rop")
    f.cod === Tcod.Rop || error("derived_tensor_map_first: f.cod must equal Tcod.Rop")
    Tdom.C === Tcod.C || error("derived_tensor_map_first: complexes must be identical objects for strict functoriality")

    # Lift module map to a chain map between projective resolutions (coeff matrices per degree).
    upto = min(length(Tdom.resR.Pmods), length(Tcod.resR.Pmods)) - 1
    return _derived_cached(cache, (f, Tdom, Tcod, check)) do
        coeffs = _projective_lift(f, Tdom.resR, Tcod.resR; upto, check, cache)
        tmin = min(Tdom.tot.tmin, Tcod.tot.tmin)
        tmax = max(Tdom.tot.tmax, Tcod.tot.tmax)
        plan = _tensor_map_first_plan(Tdom, Tcod, cache)
        maps = _assemble_derived_tensor_map_first_maps(coeffs, plan; cache=cache, threads=threads)
        # The lifted coefficient relation already certifies this is a chain map.
        return CochainMap(Tdom.tot, Tcod.tot, maps; tmin, tmax, check=false)
    end::CochainMap{K}
end

@inline function _derived_tensor_map_first_upto(
    Tdom::DerivedTensorComplex,
    t::Int,
)
    off_dom = _tot_block_offsets(Tdom.DC, t)
    isempty(off_dom) && return -1
    upto = -1
    for (key, _) in off_dom
        A, _ = key
        a = -A
        a > upto && (upto = a)
    end
    return upto
end

function _assemble_tensor_map_first_degree(coeffs, plan::_TensorMapPlan{_TensorMapFirstDegreePlan{K}},
                                           idx, upto, cache) where {K}
    dplan = plan.degrees[idx]
    I, J, V = Int[], Int[], K[]
    for k in eachindex(dplan.adeg)
        a = dplan.adeg[k]
        a > upto && continue
        block = _tensor_on_projectives(dplan.terms[k], dplan.dom_gens[k], dplan.cod_gens[k],
            dplan.dom_offsets[k], dplan.cod_offsets[k], coeffs[a+1]; cache)
        _append_scaled_triplets!(I, J, V, block, dplan.row_off[k], dplan.col_off[k])
    end
    return sparse(I, J, V, plan.dims_tgt[idx], plan.dims_src[idx])
end

function _assemble_derived_tensor_map_first_maps(
    coeffs::Vector{<:AbstractMatrix{K}},
    plan::_TensorMapPlan{_TensorMapFirstDegreePlan{K}};
    cache=nothing,
    threads::Bool=(Threads.nthreads() > 1),
) where {K}
    maps = Vector{SparseMatrixCSC{K,Int}}(undef, length(plan.degrees))
    _foreach_workchunk(length(maps); threads) do indices, _
        for idx in indices
            maps[idx] = _assemble_tensor_map_first_degree(coeffs, plan, idx, length(coeffs)-1, cache)
        end
    end
    return maps
end

function _derived_tensor_map_first_degree(
    f::PMorphism{K},
    Tdom::DerivedTensorComplex{K},
    Tcod::DerivedTensorComplex{K},
    t::Int;
    check::Bool = true,
    cache=nothing,
) where {K}
    f.dom === Tdom.Rop || error("_derived_tensor_map_first_degree: f.dom must equal Tdom.Rop")
    f.cod === Tcod.Rop || error("_derived_tensor_map_first_degree: f.cod must equal Tcod.Rop")
    Tdom.C === Tcod.C || error("_derived_tensor_map_first_degree: complexes must be identical objects for strict functoriality")

    plan = _tensor_map_first_plan(Tdom, Tcod, cache)
    if t < plan.tmin || t > plan.tmax
        return spzeros(K, 0, 0)
    end
    idx = t - plan.tmin + 1
    dim_dom = plan.dims_src[idx]
    dim_cod = plan.dims_tgt[idx]
    if dim_dom == 0 || dim_cod == 0
        return spzeros(K, dim_cod, dim_dom)
    end

    dplan = plan.degrees[idx]
    isempty(dplan.adeg) && return spzeros(K, dim_cod, dim_dom)

    upto = min(
        maximum(dplan.adeg; init=-1),
        length(Tdom.resR.Pmods) - 1,
        length(Tcod.resR.Pmods) - 1,
    )
    coeffs_use = _projective_lift(f, Tdom.resR, Tcod.resR; upto, check, cache)
    return _assemble_tensor_map_first_degree(coeffs_use, plan, idx, upto, cache)
end


"""
    derived_tensor_map_second(g, Tsrc, Ttgt; check=true)

Chain-level map on total derived tensor complexes induced by a cochain map
in the *second* argument (complex variable):

    g : C -> C'

with fixed right module Rop.

Produces:

    Tot(Rop otimes^L C) -> Tot(Rop otimes^L C')

Strict chain-level functoriality requires that Tsrc and Ttgt use the same
projective resolution object (or at least same gens ordering). Here we
require identical gens lists for safety.
"""
function derived_tensor_map_second(
    g::ModuleCochainMap{K},
    Tsrc::DerivedTensorComplex{K},
    Ttgt::DerivedTensorComplex{K};
    check::Bool = true,
    cache=nothing,
    threads::Bool = (Threads.nthreads() > 1),
) where {K}
    g.C === Tsrc.C || error("derived_tensor_map_second: g.C must equal Tsrc.C")
    g.D === Ttgt.C || error("derived_tensor_map_second: g.D must equal Ttgt.C")
    Tsrc.Rop === Ttgt.Rop || error("derived_tensor_map_second: right modules must match")
    Tsrc.resR.gens == Ttgt.resR.gens || error("derived_tensor_map_second: resolutions must have identical gens ordering")
    return _derived_cached(cache, (g, Tsrc, Ttgt, check)) do
        tmin = min(Tsrc.tot.tmin, Ttgt.tot.tmin)
        tmax = max(Tsrc.tot.tmax, Ttgt.tot.tmax)
        maps = Vector{SparseMatrixCSC{K,Int}}(undef, tmax - tmin + 1)
        plan = _tensor_map_second_plan(Tsrc, Ttgt, cache)

        _foreach_workchunk(length(maps); threads) do indices, _
            for idx in indices
                maps[idx] = _assemble_tensor_map_second_degree(g, plan.degrees[idx], plan.dims_tgt[idx], plan.dims_src[idx])
            end
        end
        return CochainMap(Tsrc.tot, Ttgt.tot, maps; tmin, tmax, check)
    end::CochainMap{K}
end


# ============================================================
# Induced maps on hyperTor_n (mathematician-friendly API)
# ============================================================

"""
    hyperTor_map_first(f, Hdom, Hcod; n, check=true)

Given a morphism of right modules f : Rop -> Rop', return the induced map:

    Tor_n(Rop, C) -> Tor_n(Rop', C)

Here `Hdom = hyperTor(Rop, C)` and `Hcod = hyperTor(Rop', C)`.

Convention: Tor_n = H^{-n}(Tot).
"""
function hyperTor_map_first(
    f::PMorphism{K},
    Hdom::HyperTorSpace{K},
    Hcod::HyperTorSpace{K};
    n::Int,
    check::Bool = true,
    cache=nothing,
) where {K}
    Ht_dom, Ht_cod = _hyper_degree_data(Hdom, n), _hyper_degree_data(Hcod, n)
    (Ht_dom === nothing || Ht_cod === nothing) && return zeros(K, dim(Hcod, n), dim(Hdom, n))
    Ft = _derived_tensor_map_first_degree(f, Hdom.T, Hcod.T, -n; check=check, cache=cache)
    return induced_map_on_cohomology(Ht_dom, Ht_cod, Ft)
end


"""
    hyperTor_map_second(g, Hsrc, Htgt; n, check=true)

Given a cochain map g : C -> C', return the induced map:

    Tor_n(Rop, C) -> Tor_n(Rop, C')

Here `Hsrc = hyperTor(Rop, C)` and `Htgt = hyperTor(Rop, C')`.

Convention: Tor_n = H^{-n}(Tot).
"""
function hyperTor_map_second(
    g::ModuleCochainMap{K},
    Hsrc::HyperTorSpace{K},
    Htgt::HyperTorSpace{K};
    n::Int,
    check::Bool = true
) where {K}
    Ht_src, Ht_tgt = _hyper_degree_data(Hsrc, n), _hyper_degree_data(Htgt, n)
    (Ht_src === nothing || Ht_tgt === nothing) && return zeros(K, dim(Htgt, n), dim(Hsrc, n))
    Tmap = derived_tensor_map_second(g, Hsrc.T, Htgt.T; check=check)
    return induced_map_on_cohomology(Ht_src, Ht_tgt, _map_at(Tmap, -n))
end


end # module
