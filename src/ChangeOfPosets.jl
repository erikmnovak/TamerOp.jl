"""
    ChangeOfPosets

Change-of-poset functors for modules on finite posets.

This owner module sits one layer above finite encodings and generic module
algebra. It owns:
- pullback / restriction along monotone maps,
- left and right Kan extension along monotone maps,
- common-refinement Hom spaces used to compare modules on different posets,
- derived pushforwards of modules and morphisms.

It does not own:
- finite encodings themselves (`Encoding`, `ZnEncoding`, `PLPolyhedra`,
  `PLBackend`),
- generic module algebra (`Modules`, `AbelianCategories`),
- generic derived-functor infrastructure (`DerivedFunctors`,
  `ModuleComplexes`).

Canonical user entrypoints:
- [`restriction`](@ref) / [`pullback`](@ref),
- [`pushforward_left`](@ref) / [`left_kan_extension`](@ref),
- [`pushforward_right`](@ref) / [`right_kan_extension`](@ref),
- [`product_poset`](@ref),
- [`encode_pmodules_to_common_poset`](@ref),
- [`joint_encoding`](@ref),
- [`hom_common_refinement`](@ref),
- [`common_refinement_summary`](@ref),
- [`check_monotone_map`](@ref) / [`check_common_refinement_hom`](@ref),
- [`derived_pushforward_left`](@ref),
- [`derived_pushforward_right`](@ref),
- [`kan_unit`](@ref) / [`kan_counit`](@ref).

Notation policy:
- prefer [`restriction`](@ref), [`pushforward_left`](@ref),
  [`pushforward_right`](@ref), [`derived_pushforward_left`](@ref), and
  [`derived_pushforward_right`](@ref) in notebook-facing code,
- treat [`pullback`](@ref), [`left_kan_extension`](@ref), and
  [`right_kan_extension`](@ref) as the categorical aliases for the same
  operations.
"""
module ChangeOfPosets

using LinearAlgebra
using SparseArrays
import Base.Threads
import ..FiniteFringe
using ..FiniteFringe: AbstractPoset, FinitePoset, ProductPoset, cover_edges, leq, leq_matrix,
                      nvertices, poset_equal, downset_indices, upset_indices, _preds, _succs, _succ_slots_of_pred
using ..Encoding: EncodingMap, _check_assignment!, _build_inverse_fiber_plan
import ..EncodingCore: encoding_map, encoding_poset, AbstractPLikeEncodingMap
import ..Results: provenance, _coefficient_field
using ..CoreModules: SessionCache, ProductPosetCacheEntry, _SessionProductKey, _encoding_cache!,
                     EncodingCache, GeometryCachePayload, _foreach_workchunk, _resolution_cache_from_session,
                     _session_product_lookup, _session_product_publish!
using ..Options: ResolutionOptions, DerivedFunctorOptions
import ..FieldLinAlg: _SparseRREF, SparseRow, _SparseRowAccumulator,
                      _reset_sparse_row_accumulator!, _push_sparse_row_entry!,
                      _materialize_sparse_row!, _sparse_rref_push_homogeneous!,
                      _nullspace_from_pivots
using ..Modules: _QueryDiagram, _ImplicitDiagram, _query_poset, _restricted_diagram,
                 PModule, PMorphism, CoverEdgeMapStore, MapLeqQueryBatch, map_leq, map_leq_many,
                 _prepare_map_leq_batch_owned, _get_cover_cache, _outgoing_cover_maps,
                 _DiagramCoordinates, _diagram_coordinates, _block_range, _limit_arrow, _colimit_arrow
import ..AbelianCategories: pullback
import ..DerivedFunctors
using ..DerivedFunctors: projective_resolution, injective_resolution, lift_injective_chainmap,
                         ProjectiveResolution, InjectiveResolution, Hom, HomSpace
using ..DerivedFunctors.Functoriality: lift_chainmap
using ..DerivedFunctors.Resolutions: _projective_component
using ..ModuleComplexes: ModuleCochainComplex, ModuleCochainMap, cohomology_module,
                         induced_map_on_cohomology_modules
import ..ChainComplexes: describe, source, target

include("change_of_posets/translation.jl")
include("change_of_posets/restriction.jl")
include("change_of_posets/refinement.jl")
include("change_of_posets/hom.jl")
include("change_of_posets/kan.jl")
include("change_of_posets/adjunctions.jl")
include("change_of_posets/derived.jl")

end # module ChangeOfPosets
