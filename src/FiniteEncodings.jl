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
import Nemo
import ..DataTypes, ..FiniteFringe, ..Modules, ..EncodingCore
import ..Results, ..Encoding, ..ChangeOfPosets, ..FieldLinAlg, ..ZnEncoding
import ..PLBackend, ..PLPolyhedra
using ..CoreModules: QQ, AbstractCoeffField, QQField, RealField, coeff_type,
                     coerce, FpElem, string_to_rational
using ..ExactReals: AlgebraicReal, _binary_rational
using ..FiniteFringe: AbstractPoset, FinitePoset, ProductOfChainsPoset, GridPoset,
                      ProductPoset, leq_matrix
using ..ZnEncoding: SignaturePoset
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

include("finite_encodings/classifiers/grades.jl")
include("finite_encodings/classifiers/predicates.jl")
include("finite_encodings/model.jl")
include("finite_encodings/classifiers/orders.jl")
include("finite_encodings/classifiers/regions.jl")
include("finite_encodings/classifiers/lookup.jl")
include("finite_encodings/classifiers/validation.jl")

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
