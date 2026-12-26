"""
Exact linear algebra over rational and prime fields. A matrix determines
the coefficient field. An explicit field is checked before routing or reuse.
"""
module FieldLinAlg

import Nemo
using LinearAlgebra
using SparseArrays
using Random
using TOML
using Dates
using Statistics

using ..CoreModules: AbstractCoeffField, QQField, PrimeField, FpElem,
                     BackendMatrix, coeff_type, field_from_eltype, _check_field, eye, QQ,
                     _unwrap_backend_matrix, _backend_kind, _backend_payload,
                     _set_backend_payload!

include("field_linalg/thresholds.jl")
include("field_linalg/autotune.jl")
include("field_linalg/backend_routing.jl")
include("field_linalg/nonqq_engines.jl")
include("field_linalg/sparse_rref.jl")
include("field_linalg/qq_engine.jl")
# Execution owns backend selection, factor reuse and input checks. The
# mathematical operations share elimination data and the same pivot order.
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
