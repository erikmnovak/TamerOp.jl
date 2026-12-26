"""
    TamerOp.FringePresentations

Orders, regions and coefficient matrices shared by Fringe presentations
and finite encodings. A resolved region table determines the active rows
and columns at a grade, independently of how the presentation was read.
"""
module FringePresentations

using SparseArrays
using z3_jll: libz3
using ..CoreModules: QQ
using ..FlangeZn: Face, IndFlat, IndInj, Flange
using ..EncodingCore: _grade_value
import ..FiniteFringe, ..FieldLinAlg, ..ZnEncoding
using ..FiniteFringe: FringeModule, AbstractPoset, FinitePoset, GridPoset, ProductPoset,
                      ProductOfChainsPoset, nvertices
using ..ZnEncoding: SignaturePoset

include("fringe_presentations/grades.jl")
include("fringe_presentations/orders.jl")
include("fringe_presentations/predicates.jl")
include("fringe_presentations/matrices.jl")
include("fringe_presentations/regions.jl")
include("fringe_presentations/geometry.jl")
include("fringe_presentations/native.jl")

end # module FringePresentations
