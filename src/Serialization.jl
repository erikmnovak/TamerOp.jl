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
import ..FiniteEncodings
using ..ExactReals: AlgebraicReal, _COORDINATE_POLYNOMIAL_RING, _coordinate_roots, _coordinate_root_data
using ..FringePresentations: UnsupportedFringe, _FiniteGrades, _FiniteRegion,
    _FringeEdges, _FringeExpr, _FringeMatrix, _LatticeRegion, _finite_grades,
    _fringe_acyclic, _fringe_boolean, _fringe_check_matrix, _fringe_coordinates,
    _fringe_discrete_checks, _fringe_edge!, _fringe_entries, _fringe_error,
    _fringe_geometry, _fringe_grid_edges, _fringe_literal, _fringe_native,
    _fringe_nnz, _fringe_node, _fringe_pair, _fringe_selection,
    _fringe_selected_rank, _fringe_unsupported, _order_structure, _sparse_order

# Keep existing qualified public names bound to their mathematical owners.
using ..FiniteEncodings: UnsupportedFenc, fenc_summary,
    cell_transport, active_generators, active_relations, check_encoding_equivalence,
    check_coarsening, encoding_representative, encoding_requirements, reclassify,
    LazyJointEncoding, translated_encodings, EncodingFiber, encoding_fiber, is_realized,
    EncodingIdentification, identification, identification_source, identification_target,
    identification_matrix, transport, compose_identifications, check_identification

# Record readers supply the mathematical parts. Writers ask for a view
# of those parts without depending on the classifier's internal index.
using ..FiniteEncodings: _DEFAULT_MAX_CELLS, _check_cell_budget, _refinement_limit,
    _encoding_call, _encoding_error, _unsupported
using ..FiniteEncodings: _Presentation, _Model, _model, _original_model, _from_scc,
    _Assignment, _Cell, _Contraction, _CutAxis, _RegionCase, _cut_axis, _range_axis,
    _QuotientPresentation, _ConstantDiagram, _fringe_diagram, _matrix_diagram,
    _build_classifier, _assemble_model, _encoding_result
using ..FiniteEncodings: _classifier_view, _foreach_label_run, _native_diagram, _cover_data,
    _independent_classifier, _check_retained_fringe,
    _identification_steps, _restore_identification

import ..DerivedFunctors: basis, coordinates
import Nemo

import ..DataTypes
import ..FiniteFringe
import ..Modules, ..EncodingCore, ..Results
import ..FiniteFringe: field, fringe_summary, fringe_coefficients
import ..SimplicialReduction
using ..CoreModules: _CoefficientObject, _check_field, QQ, AbstractCoeffField, QQField, PrimeField,
    coeff_type, coerce, FpElem, rational_to_string, string_to_rational
import ..FlangeZn: Flange
import ..FiniteFringe: AbstractPoset, FinitePoset, ProductOfChainsPoset, GridPoset, ProductPoset,
                       FringeModule, nvertices, leq_matrix
import ..ZnEncoding: SignaturePoset, PackedSignatureRows
using ..FiniteFringe
using ..Modules: PModule, _clear_cover_cache!
using ..DataTypes: PointCloud, ImageNd, GraphData, EmbeddedPlanarGraph2D, GradedComplex,
                   MultiCriticalGradedComplex, SimplexTreeMulti, point_matrix, coord_matrix,
                   edge_columns
using ..Options: FiltrationSpec, ConstructionBudget, ConstructionOptions, PipelineOptions
using ..EncodingCore: _GradeAxis, _GradeValue, _grade_value, _orient
using ..Results: EncodingResult
import ..Results: materialize_module, encoding_presentation
import ..ChainComplexes: describe
import ..PLPolyhedra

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
include("serialization/fringe_queries.jl")
include("serialization/fenc.jl")
include("serialization/fenc_coordinates.jl")
include("serialization/fenc_orders.jl")
include("serialization/fenc_quotients.jl")
include("serialization/fenc_export.jl")
include("serialization/fenc_identification_io.jl")
include("serialization/external_cas.jl")
include("serialization/owned_mppi.jl")
include("serialization/owned_persistence.jl")
include("serialization/owned_visual_values.jl")
include("serialization/owned_visual_sources.jl")
include("serialization/owned_visual_sessions.jl")

end # module Serialization
