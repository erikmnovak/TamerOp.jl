"""
    TamerOp

Toolkit for Algebraic Module Encodings over R^n and Other Posets.

TamerOp began as an implementation of Ezra Miller's *Homological algebra of
modules over posets*. Its name also recalls tameness, the finiteness condition
linking finite encodings, indicator presentations, and resolutions in that
theory. Finite encoding remains the organizing object of the library.

A persistence module assigns vector spaces to parameter values and linear maps
to comparable pairs of parameters. TamerOp builds finite descriptions of
supported modules: a finite poset, a module on that poset, and an encoding map
relating the original parameters to the finite model.

Start with data and a filtration, or with a mathematical presentation, and use
[`encode`](@ref) to construct the finite model. Use the resulting object for
algebraic computations, invariants, feature extraction, and figures.
[`describe`](@ref) inspects a result; [`provenance`](@ref) reports its recorded
mathematical conventions. Intermediate ingestion stages and direct
ordinary-persistence computations are also available.

Load the package with `import TamerOp as OP`. The root functions support common
tasks; `TamerOp.Advanced` and the owner modules expose detailed constructions.
Derived computations use their reported finite category; an encoding alone
does not identify them with derived functors over the original parameter poset.

Mathematical foundation: https://arxiv.org/abs/2008.00063
"""
module TamerOp
# =============================================================================
# TamerOp.jl
#
# Umbrella entrypoint for the library.
#
# This file has three jobs:
#   1) Load internal submodules in a stable include order.
#   2) Bind/export the curated public API contracts from APISurface.jl.
#   3) Define the opt-in broad surface for power users (TamerOp.Advanced).
#
# Notes:
# - `CoreModules.jl` is reserved for low-level runtime helpers and caches.
# - Higher-level option/data/result/encoding-map contracts live in sibling
#   modules (`Options`, `DataTypes`, `EncodingCore`, `Results`, `Stats`).
# - Workflow.jl defines orchestration wrappers (encode/coarsen/resolve/ext/tor/...).
# - DataFileIO.jl, DataIngestion.jl, and Featurizers.jl are standalone sibling
#   modules (not nested in Workflow) and are loaded before APISurface binding.
# =============================================================================

# 1) Low-level runtime, shared contracts, and light public data/result wrappers.
include("CoreModules.jl")
include("ExactReals.jl")
include("Stats.jl")
include("Options.jl")
include("DataTypes.jl")
include("SimplicialReduction.jl")
include("EncodingCore.jl")
include("Results.jl")
include("RegionGeometry.jl")

# 2) Linear algebra engines (field-generic)
include("FieldLinAlg.jl")

# 3) Finite poset + indicator sets + fringe presentations
include("FiniteFringe.jl")

# 4) Shared record types and finite encodings built on top of fringe modules
include("IndicatorTypes.jl")
include("Encoding.jl")

# 5) Module and abelian-category layers
include("Modules.jl")
include("AbelianCategories.jl")

# 6) Indicator resolutions (resolution builders)
include("IndicatorResolutions.jl")

# 7) Zn flange data structure
include("FlangeZn.jl")

# 8) ZnEncoding (needs FlangeZn + FiniteFringe)
include("ZnEncoding.jl")

# 9) PL backends for R^n (general polyhedra + axis-aligned boxes)
include("PLPolyhedra.jl")
include("PLBackend.jl")

# 10) Derived-functor and complexes layer
include("ChainComplexes.jl")
include("DerivedFunctors.jl")
include("RankExact.jl")
include("ModuleComplexes.jl")
include("H0Presentations.jl")
include("ChangeOfPosets.jl")
include("Interleavings.jl")
include("Pruning.jl")

# 11) File formats and external adapters
include("Serialization.jl")

# 12) Shared invariant plumbing + invariants and summaries
include("InvariantCore.jl")
include("JordanInvariants.jl")
include("SignedMeasures.jl")
include("SliceInvariants.jl")
include("Fibered2D.jl")
include("MultiparameterImages.jl")
include("Invariants.jl")
include("IntervalDecompositions.jl")
include("IntervalApproximations.jl")
include("IndecomposableDecompositions.jl")
include("Stability.jl")
include("PersistenceContours.jl")

# 13) High-level workflow orchestration wrappers
include("Workflow.jl")
@doc raw"""
    Workflow

Construct a finite encoding, then ask mathematical questions of that object.

The encoded module retains vector spaces and the maps between them; its encoding
map relates the finite labels to the original parameter domain. These functions
connect encoding to resolutions, module comparisons, and chosen summaries.

- start here for `encode`, `resolve`, `invariant`, `hom_dimension`, `hom`,
  `ext`, `tor`, `slice_barcodes`, and `mp_landscape`,
- prefer the unified `?TamerOp.encode` help page for the two `encode`
  families (presentation encoding vs data-ingestion execution),
- use `cache=:auto` for one-shot calls and `cache=sc::SessionCache` for
  explicit cross-call reuse,
- prefer typed wrappers such as `EncodingResult`, `ResolutionResult`, and
  `InvariantResult` before opting into raw tuples or intermediate pipeline
  stages.

Workflow output policy
- `encode`, `resolve`, and `invariant` return typed wrappers by default,
- `hom`, `ext`, `tor`, `rhom`, `hyperext`, and `hypertor` return algebraic
  objects directly,
- convenience wrappers such as `rank_invariant(enc)` return bare values.
""" Workflow

# 14) File-oriented ingestion adapters
include("DataFileIO.jl")

# 15) Data ingestion subsystem
include("DataIngestion.jl")
include("SparseMulticovers.jl")

# 16) Ordinary one-parameter persistence helpers
include("OrdinaryPersistence.jl")
include("ZigzagPersistence.jl")
include("TemporalPersistence.jl")
include("MorphismMatchings.jl")
include("Graphcodes.jl")
include("EndCurves.jl")
include("CohomologyProducts.jl")
include("CohomologicalCoordinates.jl")

# 17) Synthetic data generators
include("SyntheticData.jl")

# 18) Featurization/experiment subsystem
include("Featurizers.jl")

# 19) Visualization engine (also accepts prepared FeatureSets)
include("Visualization.jl")

# -----------------------------------------------------------------------------
# Cross-subsystem semantic accessors
#
# `DataTypes` owns container-style counting/accessor names used across the
# project. Extend those generics onto finite-poset objects here, after both
# subsystems are loaded, so user/test surfaces can ask for `nvertices(...)`
# without needing to know which owner module provides the implementation.
# -----------------------------------------------------------------------------

DataTypes.nvertices(P::FiniteFringe.AbstractPoset) = FiniteFringe.nvertices(P)

# 18) Curated API surface contracts (simple + advanced)
include("APISurface.jl")

# =============================================================================
# Curated Public API Surface
#
# APISurface.jl is the single source of truth for TamerOp' curated public
# symbol contracts. This file binds/exports those symbols.
#
# Everything not listed there remains accessible by qualification,
# e.g. 
#     TamerOp.Invariants.rank_invariant
#     TamerOp.DerivedFunctors.Ext
#
# Guiding principle:
#   - Most users should be productive with the workflow layer (encode/resolve/...).
#   - Power users should have a small set of composable "primitives" they can
#     use to build custom examples, do sanity checks, and pipeline/cache results.
# =============================================================================

# Root public bindings are explicitly contract-driven from APISurface.jl.
_bind_api_bindings!(@__MODULE__, SIMPLE_API_BINDINGS)

# Make the owner narrative available through the curated root type binding.
@doc (@doc Results.ModuleTranslationResult) ModuleTranslationResult

# -----------------------------------------------------------------------------
# Stable public exports
# -----------------------------------------------------------------------------
# Root exports are intentionally strict: the default public surface is exactly
# SIMPLE_API, plus the API contract constants for inspection/documentation.
_assert_api_list_defined!(@__MODULE__, SIMPLE_API; label="SIMPLE_API")
_export_api_list!(@__MODULE__, SIMPLE_API)
export SIMPLE_API, ADVANCED_API

# =============================================================================
# Advanced Namespace
#
# Opt-in broad surface for power users.
#
# The default stable public surface is bound from APISurface contracts and
# exported by top-level `TamerOp`.
#
# This section defines the nested module `TamerOp.Advanced`, intended for
# interactive and research use where convenience matters more than a small,
# curated namespace.
#
# Design goals:
# - `using TamerOp` stays clean and narrative for most users.
# - `using TamerOp.Advanced` is the curated power-user superset.
#
# Implementation strategy:
# - Always export major submodules (qualified access is never hidden).
# - Bind/export the explicit symbol contracts from APISurface.jl:
#     SIMPLE_API
#     ADVANCED_API
#     ADVANCED_ONLY_API_BINDINGS
# - No dynamic auto-lifting based on module export lists.
# =============================================================================

module Advanced

# Root package module (TamerOp)
const _ROOT = parentmodule(@__MODULE__)
import ..SIMPLE_API, ..ADVANCED_API, ..ADVANCED_ONLY_API_BINDINGS
import .._bind_api_list!, .._bind_api_bindings!, .._assert_api_list_defined!

# -----------------------------------------------------------------------------
# Always expose the major submodules (users can always qualify).
# -----------------------------------------------------------------------------

import ..CoreModules
import ..Stats
import ..Options
import ..DataTypes
import ..EncodingCore
import ..Results
import ..RegionGeometry
import ..FiniteFringe
import ..IndicatorTypes
import ..Encoding
import ..Modules
import ..AbelianCategories
import ..IndicatorResolutions
import ..FlangeZn
import ..Serialization
import ..SyntheticData
import ..Visualization
import ..PLPolyhedra
import ..PLBackend
import ..InvariantCore
import ..SignedMeasures
import ..SliceInvariants
import ..Fibered2D
import ..MultiparameterImages
import ..ChainComplexes
import ..ZnEncoding
import ..DerivedFunctors
import ..DerivedFunctors.Resolutions
import ..DerivedFunctors.ExtTorSpaces
import ..DerivedFunctors.Functoriality
import ..DerivedFunctors.Algebras
import ..DerivedFunctors.SpectralSequences
import ..DerivedFunctors.Backends
import ..DerivedFunctors.HomExtEngine
import ..DerivedFunctors.Utils
import ..ModuleComplexes
import ..H0Presentations
import ..ChangeOfPosets
import ..Invariants
import ..IntervalDecompositions
import ..IntervalApproximations
import ..SparseMulticovers
import ..IndecomposableDecompositions
import ..Workflow
import ..DataFileIO
import ..DataIngestion
import ..OrdinaryPersistence
import ..ZigzagPersistence
import ..CohomologicalCoordinates
import ..TemporalPersistence
import ..MorphismMatchings
import ..Graphcodes
import ..EndCurves
import ..RankExact
import ..JordanInvariants
import ..Stability
import ..PersistenceContours
import ..CohomologyProducts
import ..Interleavings
import ..Pruning
import ..Featurizers

export IntervalApproximations, SparseMulticovers, Stability, PersistenceContours, CoreModules, Stats, Options, DataTypes, EncodingCore, Results,
       RegionGeometry, FiniteFringe, IndicatorTypes, Encoding,
       Modules, AbelianCategories, IndicatorResolutions, FlangeZn, Serialization, Visualization,
       PLPolyhedra, PLBackend, ChainComplexes, ZnEncoding, DerivedFunctors,
       Resolutions, ExtTorSpaces, Functoriality, Algebras, SpectralSequences, Backends,
       HomExtEngine, Utils,
       ModuleComplexes, H0Presentations, ChangeOfPosets, Invariants, IntervalDecompositions, IndecomposableDecompositions, Workflow, DataFileIO, DataIngestion,
       OrdinaryPersistence, ZigzagPersistence, TemporalPersistence, CohomologicalCoordinates, MorphismMatchings, Graphcodes, EndCurves, RankExact, JordanInvariants, CohomologyProducts, Interleavings, Pruning, Featurizers

# -----------------------------------------------------------------------------
# Static curated API binding (no dynamic lifting).
# -----------------------------------------------------------------------------

# Advanced re-exports the curated simple surface directly from root.
_bind_api_list!(@__MODULE__, _ROOT, SIMPLE_API)

# Advanced-only symbols come from explicit module bindings.
_bind_api_bindings!(@__MODULE__, ADVANCED_ONLY_API_BINDINGS)
@doc (@doc DataIngestion.ComponentFiltration) ComponentFiltration
@doc (@doc Serialization.FencDocument) FencDocument
@doc (@doc Serialization.LazyJointEncoding) LazyJointEncoding
@doc (@doc Serialization.EncodingFiber) EncodingFiber
@doc (@doc Serialization.EncodingIdentification) EncodingIdentification
@doc (@doc Serialization.UnsupportedFenc) UnsupportedFenc
@doc (@doc Serialization.FringeDocument) FringeDocument
@doc (@doc Serialization.UnsupportedFringe) UnsupportedFringe
@doc (@doc Serialization.SCC2020) SCC2020
_assert_api_list_defined!(@__MODULE__, ADVANCED_API; label="ADVANCED_API")

end # module Advanced

export Advanced

# Curated first-use workloads run only while writing a package image.
include("precompile_workloads.jl")

end # module
