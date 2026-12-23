# File: Serialization.jl

"""
TamerOp.Serialization

Read and write TamerOp artifacts and exchange data with other programs.
Use `read_fenc` and `write_fenc` for finite encodings with their classifiers.
Use `read_fringe` and `write_fringe` for real, lattice and finite grades.
Use `read_scc` and `write_scc` for SCC2020 graded matrices.

Separation of concerns
----------------------
A) Internal formats (owned/stable):
   - `save_*_json` / `load_*_json` for datasets, pipelines and diagrams.
   - Schemas are controlled by TamerOp. Loaders are intentionally strict.
   - Cheap-first UX: `inspect_json`, `*_json_summary`, and `check_*_json`
     should be the normal first stop before a full load.

B) External adapters (CAS ingestion):
   - `parse_*_json` / `*_from_*`
   - Strict parsers for canonical exchange schemas emitted by external tools.
     These adapters are explicit contracts, not compatibility shims.
   - These are not TamerOp-owned storage formats; they should be documented
     and reasoned about separately from the owned `save_*_json` / `load_*_json`
     families.
   - External adapters do not participate in the owned cheap-first JSON UX
     (`inspect_json` / `*_json_summary` / `check_*_json`) unless the artifact
     itself is a TamerOp-owned format.

C) Invariant caches (MPPI):
   - `save_mpp_*_json` / `load_mpp_*_json`
   - Convenience cache formats for expensive derived objects defined in `TamerOp.Invariants`.

D) External text formats
   - `read_fenc` and `write_fenc` exchange finite encodings.
   - `read_fringe` and `write_fringe` exchange fringe presentations.
   - `read_scc` and `write_scc` exchange graded presentations and chain complexes.
"""
module Serialization

using JSON3
using SHA
using SparseArrays
using LinearAlgebra: Diagonal
import ..FieldLinAlg
import ..ChangeOfPosets
import ..DerivedFunctors: basis, coordinates, representative
import Nemo
using ..ExactReals: AlgebraicReal, _binary_rational

import ..CoreModules
import ..DataTypes
import ..FiniteFringe
import ..Modules, ..EncodingCore, ..Results, ..Encoding
import ..FiniteFringe: field, fringe_summary, fringe_coefficients
import ..SimplicialReduction
using ..CoreModules: QQ, AbstractCoeffField, QQField, RealField, PrimeField,
    coeff_type, coerce, FpElem, rational_to_string, string_to_rational
import ..FlangeZn: Face, IndFlat, IndInj, Flange
import ..FiniteFringe: AbstractPoset, FinitePoset, ProductOfChainsPoset, GridPoset, ProductPoset,
                       FringeModule, nvertices, leq_matrix
import ..ZnEncoding: SignaturePoset, PackedSignatureRows
using ..FiniteFringe
using ..Modules: PModule, _clear_cover_cache!
using ..DataTypes: PointCloud, ImageNd, GraphData, EmbeddedPlanarGraph2D, GradedComplex,
                   MultiCriticalGradedComplex, SimplexTreeMulti, point_matrix, coord_matrix,
                   edge_columns
using ..Options: FiltrationSpec, ConstructionBudget, ConstructionOptions, PipelineOptions, EncodingOptions
using ..EncodingCore: GridEncodingMap, CompiledEncoding
using ..EncodingCore: _GradeAxis, _GradeValue, _grade_value, _orient, _axis_precedes,
                      _in_axis, _oriented_bounds, _axis_description
using ..Results: EncodingResult
import ..Results: materialize_module, _result_payload_poset, _module_materialized, encoding_presentation
import ..ChainComplexes: describe
import ..ZnEncoding
import ..PLPolyhedra
import ..PLBackend
import ..IndicatorResolutions: pmodule_from_fringe, fringe_presentation

const PIPELINE_SCHEMA_VERSION = 3
const TAMER_FEATURE_SCHEMA_VERSION = v"0.2.0"

include("serialization/coordinates.jl")
include("serialization/shared.jl")
include("serialization/owned_datasets.jl")
include("serialization/external_interop.jl")
include("serialization/external_scc.jl")
include("serialization/fringe_formulas.jl")
include("serialization/external_fringe.jl")
include("serialization/fringe_lists.jl")
include("serialization/fringe_matrices.jl")
include("serialization/fringe_finite.jl")
include("serialization/fringe_discrete.jl")
include("serialization/fringe_export.jl")
include("serialization/fringe_chains.jl")
include("serialization/fringe_geometry.jl")
include("serialization/fringe_queries.jl")
include("serialization/fenc.jl")
include("serialization/fenc_coordinates.jl")
include("serialization/fenc_orders.jl")
include("serialization/fenc_quotients.jl")
include("serialization/fenc_collapse.jl")
include("serialization/fenc_queries.jl")
include("serialization/fenc_classifiers.jl")
include("serialization/fenc_export.jl")
include("serialization/fenc_transport.jl")
include("serialization/fenc_refinement.jl")
include("serialization/fenc_grid_reductions.jl")
include("serialization/fenc_reductions.jl")
include("serialization/fenc_equivalence.jl")
include("serialization/fenc_implicit.jl")
include("serialization/fenc_identification.jl")
include("serialization/fenc_identification_io.jl")
include("serialization/fenc_generators.jl")
include("serialization/fenc_fiber_models.jl")
include("serialization/fenc_fibers.jl")
include("serialization/external_cas.jl")
include("serialization/owned_mppi.jl")
include("serialization/owned_persistence.jl")
include("serialization/owned_visual_values.jl")
include("serialization/owned_visual_sources.jl")
include("serialization/owned_visual_sessions.jl")

end # module Serialization
