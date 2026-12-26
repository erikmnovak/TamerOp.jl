"""
Exact linear algebra over rational and prime fields. A matrix determines
the coefficient field. The backend selects the algorithm for that field.
"""
module FieldLinAlg

import Nemo
using LinearAlgebra
using SparseArrays
using Random
using TOML
using Dates
using Statistics

using ..CoreModules: _CoefficientObject, PrimeField, FpElem, BackendMatrix, _check_field, QQ,
                     _unwrap_backend_matrix, _backend_kind, _backend_payload,
                     _set_backend_payload!

include("field_linalg/thresholds.jl")
include("field_linalg/autotune.jl")
include("field_linalg/backend_routing.jl")
include("field_linalg/nemo_matrices.jl")
include("field_linalg/nonqq_engines.jl")
include("field_linalg/sparse_rref.jl")
include("field_linalg/qq_engine.jl")
# Execution checks operands and manages reusable factors. The operations
# share elimination data and the same pivot order.
include("field_linalg/execution.jl")
include("field_linalg/elimination.jl")
include("field_linalg/subspaces.jl")
include("field_linalg/solves.jl")
include("field_linalg/restricted.jl")

import ..CoreModules: _register_runtime_cache!
_register_runtime_cache!(:rational_factors, _FULLCOLUMN_FACTOR_CACHE; retention=:weak_matrix)
_register_runtime_cache!(:nemo_rational_factors, _NEMO_FULLCOLUMN_FACTOR_CACHE_QQ; retention=:weak_matrix)
_register_runtime_cache!(:nemo_prime_factors, _NEMO_FULLCOLUMN_FACTOR_CACHE_FP; retention=:weak_matrix)
_register_runtime_cache!(:f2_factors, _F2_FULLCOLUMN_FACTOR_CACHE; retention=:weak_matrix)
_register_runtime_cache!(:f3_factors, _F3_FULLCOLUMN_FACTOR_CACHE; retention=:weak_matrix)

end # module FieldLinAlg
