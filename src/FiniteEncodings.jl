"""
    TamerOp.FiniteEncodings

Mathematical operations on finite encodings. A classifier assigns labels
to source grades. A diagram supplies spaces and maps at those labels.
Changes of poset act on both components and retain the identifications
needed to transport coordinates. File readers and writers consume this
interface and own all syntax and preservation of original records.
"""
module FiniteEncodings

using SparseArrays
using z3_jll: libz3
using ..FringePresentations: UnsupportedFringe, _FiniteGrades, _FiniteRegion,
    _FringeExpr, _FringeMatrix, _finite_grades, _fringe_assert, _fringe_acyclic,
    _fringe_bits, _fringe_contains, _fringe_coordinates, _fringe_declarations,
    _fringe_edge!, _fringe_entries, _fringe_eval, _fringe_grade, _fringe_leq,
    _fringe_literal, _fringe_nnz, _fringe_node, _fringe_poset, _fringe_sat,
    _fringe_selected_rank, _fringe_selection, _fringe_solver,
    _foreach_order_edge, _order_structure, _product_order, _sparse_order
using ..ExactReals: AlgebraicReal, _binary_rational, _COORDINATE_POLYNOMIAL_RING,
                    _coordinate_roots, _coordinate_root_data
import Nemo
using LinearAlgebra: I
import ..DataTypes, ..FiniteFringe, ..Modules, ..EncodingCore
import ..Results, ..Encoding, ..ChangeOfPosets, ..FieldLinAlg, ..ZnEncoding
import ..PLBackend, ..PLPolyhedra
using ..CoreModules: _CoefficientObject, _coefficient_property, QQ, AbstractCoeffField, QQField, coeff_type,
                     coerce, FpElem, string_to_rational
using ..FiniteFringe: AbstractPoset, FinitePoset, ProductOfChainsPoset, GridPoset, leq_matrix
import ..FiniteFringe: nvertices, field
using ..Options: EncodingOptions
using ..Modules: PModule
import ..Modules: dim_at
using ..EncodingCore: GridEncodingMap, CompiledEncoding, AbstractPLikeEncodingMap,
                      _GradeAxis, _GradeValue, _grade_value, _orient, _axis_precedes,
                      _in_axis, _oriented_bounds, _axis_description, _ordered_labels,
                      _rank_labels, _grid_classifier
import ..EncodingCore: dimension, representatives, axes_from_encoding, locate,
                       _source_precedes, check_encoding_map, check_query_point
using ..Results: EncodingResult
import ..Results: materialize_module, _result_payload_poset, _module_materialized
import ..ChainComplexes: describe
import ..DerivedFunctors: basis, coordinates, representative

include("finite_encodings/classifiers/assignments.jl")
include("finite_encodings/classifiers/predicates.jl")
include("finite_encodings/model.jl")
include("finite_encodings/classifiers/orders.jl")
include("finite_encodings/classifiers/regions.jl")
include("finite_encodings/classifiers/lookup.jl")
include("finite_encodings/classifiers/validation.jl")
include("finite_encodings/classifiers/construction.jl")

include("finite_encodings/diagrams/matrices.jl")
include("finite_encodings/diagrams/quotients.jl")
include("finite_encodings/diagrams/collapse.jl")
include("finite_encodings/diagrams/intervals.jl")

include("finite_encodings/classifiers/targets.jl")
include("finite_encodings/diagrams/compact.jl")
include("finite_encodings/classifiers/sampling.jl")
include("finite_encodings/classifiers/fringe.jl")
include("finite_encodings/classifiers/native.jl")

include("finite_encodings/diagrams/presentations.jl")
include("finite_encodings/diagrams/queries.jl")
include("finite_encodings/diagrams/grades.jl")
include("finite_encodings/diagrams/transport.jl")
include("finite_encodings/views.jl")

include("finite_encodings/changes/refinement.jl")
include("finite_encodings/changes/grids.jl")
include("finite_encodings/changes/coarsening.jl")
include("finite_encodings/changes/equivalence.jl")
include("finite_encodings/changes/requirements.jl")
include("finite_encodings/changes/identifications.jl")
include("finite_encodings/changes/generators.jl")

include("finite_encodings/classifiers/witnesses.jl")
include("finite_encodings/classifiers/fibers.jl")

end # module FiniteEncodings
