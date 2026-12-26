# Exact scalars, arithmetic and conversion between field objects and storage types.
# Keep the CoeffFields namespace so existing scalar types retain their identity.
module CoeffFields
using LinearAlgebra
using Random

"Canonical rational coefficients."
const QQ = Rational{BigInt}

"Abstract supertype for coefficient fields."
abstract type AbstractCoeffField end

"Exact rationals (QQ)."
struct QQField <: AbstractCoeffField end

# The seven witnesses are deterministic for n < 2^64, hence cover every
# positive Int modulus. See Forisek--Jancina, Theorem 3:
# https://ceur-ws.org/Vol-1326/020-Forisek.pdf
function _is_prime_modulus(n::Int)
    n >= 2 || return false
    for q in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
        n == q && return true
        rem(n, q) == 0 && return false
    end
    n < 41^2 && return true
    s = trailing_zeros(n - 1)
    d = (n - 1) >> s
    for witness in (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
        a = rem(witness, n)
        a == 0 && continue
        x = powermod(a, d, n)
        (x == 1 || x == n - 1) && continue
        passed = false
        for _ in 1:(s - 1)
            x = Int(rem(widemul(x, x), n))
            if x == n - 1
                passed = true
                break
            end
        end
        passed || return false
    end
    return true
end

"""
    PrimeField(p::Integer)
    Fp(p::Integer)

The prime field of characteristic `p`. The modulus must be prime and fit in
`Int`; arbitrary-sized integer inputs are accepted when their value fits.
Composite and out-of-range moduli throw `ArgumentError`. Use `coeff_type(F)`
for its scalar type and `coerce(F, x)` for integer or rational coefficients.
"""
struct PrimeField <: AbstractCoeffField
    p::Int
    function PrimeField(p::Integer)
        2 <= p <= typemax(Int) ||
            throw(ArgumentError("prime field requires a prime modulus in 2:typemax(Int); got $p"))
        modulus = Int(p)
        _is_prime_modulus(modulus) ||
            throw(ArgumentError("prime field requires a prime modulus; got $p"))
        new(modulus)
    end
end

Base.:(==)(::QQField, ::QQField) = true
Base.:(==)(a::PrimeField, b::PrimeField) = a.p == b.p

F2() = PrimeField(2)
F3() = PrimeField(3)
"""
    Fp(p::Integer)

Construct the prime field of characteristic `p`, for primes in
`2:typemax(Int)`. Composite or out-of-range moduli raise `ArgumentError`.
For example, `F = Fp(5); coerce(F, 1//2)` gives the residue `3`.
Use `coeff_type(F)` when constructing coefficient arrays. See [`PrimeField`](@ref).
"""
Fp(p::Integer) = PrimeField(p)

# Type parameters are constant at specialization time. Validate once there,
# rather than checking primality for every scalar construction or operation.
# Returning the field constant also avoids repeating validation on inference.
@generated function _prime_field(::Val{p}) where {p}
    p isa Int || return :(throw(ArgumentError("FpElem requires an Int modulus; use coeff_type(Fp(p)) for other integer types")))
    if _is_prime_modulus(p)
        return QuoteNode(PrimeField(p))
    end
    message = "FpElem requires a prime modulus in 2:typemax(Int); got $p"
    return :(throw(ArgumentError($message)))
end

"""
    FpElem{p}(x::Integer)

An element of the prime field of characteristic `p`, represented by the unique
integer residue in `0:p-1`. The type parameter `p` must be an `Int` prime.
Prefer `K = coeff_type(Fp(p)); K(x)` when the modulus has another integer type.
Integer inputs may have arbitrary size; conversion from another characteristic
is rejected. Arithmetic is exact throughout the supported modulus range.

These scalars are `Number`s, not ordered `Real` or `Integer` values. Use
`coerce(target_field, x)` for explicit representative-based coefficient changes.

Integer arithmetic and `==` use modular coercion: `FpElem{3}(1) == 4` is true.
Dictionary/set equality (`isequal`) is stricter: keys must have the same
characteristic and residue. Ordinary numeric keys and different characteristics
remain distinct. Coerce insertion and lookup keys explicitly when modular
identification is wanted, for example `dictionary[coerce(Fp(3), 4)]`. Typed
finite-field dictionaries and sets reject uncoerced integer insertions.
"""
struct FpElem{p} <: Number
    val::Int
    @inline function FpElem{p}(x::Integer) where {p}
        _prime_field(Val(p))
        new{p}(Int(mod(x, p)))
    end
end

FpElem{p}(x::FpElem{p}) where {p} = x
FpElem{p}(x::FpElem) where {p} =
    throw(ArgumentError("cannot convert $(typeof(x)) into FpElem{$p}"))

Fp(p::FpElem) = PrimeField(p)
PrimeField(p::FpElem) =
    throw(ArgumentError("prime field modulus must be an integer characteristic, not a finite-field element"))

Base.show(io::IO, x::FpElem{p}) where {p} = print(io, x.val)
Base.zero(::Type{FpElem{p}}) where {p} = FpElem{p}(0)
Base.one(::Type{FpElem{p}}) where {p} = FpElem{p}(1)
Base.iszero(x::FpElem{p}) where {p} = x.val == 0
Base.conj(x::FpElem{p}) where {p} = x
# Modular comparison with integers is not an equivalence across numeric
# domains (in F3, both 1 and 4 compare equal to the same residue). Hash keys
# therefore retain their coefficient field.
Base.hash(x::FpElem{p}, h::UInt) where {p} = hash((FpElem, p, x.val), h)
Base.isequal(a::FpElem{p}, b::FpElem{q}) where {p,q} = p == q && a.val == b.val
Base.isequal(::FpElem, ::Number) = false
Base.isequal(::Number, ::FpElem) = false

Base.convert(::Type{FpElem{p}}, x::Integer) where {p} = FpElem{p}(x)
Base.convert(::Type{FpElem{p}}, x::FpElem{p}) where {p} = x
Base.promote_rule(::Type{FpElem{p}}, ::Type{<:Integer}) where {p} = FpElem{p}
function Base.promote_rule(::Type{FpElem{p}}, ::Type{FpElem{q}}) where {p,q}
    p == q || throw(ArgumentError("cannot promote elements of characteristics $p and $q"))
    return FpElem{p}
end

@inline function Base.:+(a::FpElem{p}, b::FpElem{p}) where {p}
    # The native sum is safe for small moduli. Above that bound, subtract
    # the distance to p before adding, so no intermediate can overflow.
    if p <= (typemax(Int) >> 1) + 1
        return FpElem{p}(a.val + b.val)
    end
    gap = p - b.val
    return FpElem{p}(a.val >= gap ? a.val - gap : a.val + b.val)
end
Base.:-(a::FpElem{p}, b::FpElem{p}) where {p} = FpElem{p}(a.val - b.val)
Base.:-(a::FpElem{p}) where {p} = FpElem{p}(-a.val)
const _FP_NATIVE_PRODUCT_LIMIT = isqrt(typemax(Int))
@inline function Base.:*(a::FpElem{p}, b::FpElem{p}) where {p}
    # This is an exact overflow bound, not a performance heuristic.
    if p - 1 <= _FP_NATIVE_PRODUCT_LIMIT
        return FpElem{p}(a.val * b.val)
    end
    return FpElem{p}(Int(rem(widemul(a.val, b.val), p)))
end
Base.:(==)(a::FpElem{p}, b::FpElem{p}) where {p} = a.val == b.val

function Base.inv(a::FpElem{p}) where {p}
    a.val == 0 && throw(DomainError(a, "division by zero in Fp"))
    return FpElem{p}(invmod(a.val, p))
end

Base.:/(a::FpElem{p}, b::FpElem{p}) where {p} = a * inv(b)

function _fp_power(a::FpElem{p}, exponent::Integer) where {p}
    if iszero(a)
        exponent < 0 && throw(DomainError(a, "division by zero in Fp"))
        return exponent == 0 ? one(a) : a
    end
    # Fermat reduction also handles negative and arbitrarily large exponents
    # without negating typemin(Int) or converting the input to a machine Int.
    e = Int(mod(exponent, p - 1))
    result = one(a)
    factor = a
    while e != 0
        isodd(e) && (result *= factor)
        e >>= 1
        e == 0 && break
        factor *= factor
    end
    return result
end

Base.:^(a::FpElem, exponent::Integer) = _fp_power(a, exponent)
Base.:^(a::FpElem, exponent::FpElem) =
    throw(ArgumentError("a finite-field exponent must be an ordinary integer"))
# Base's generic negative-literal rewrite negates the exponent; bypass it so
# the literal typemin(Int) has the same exact semantics as a runtime exponent.
@inline Base.literal_pow(::typeof(^), a::FpElem, ::Val{n}) where {n} = a^n

"Return the scalar element type used for a given field."
coeff_type(::QQField) = QQ
coeff_type(F::PrimeField) = FpElem{F.p}

"Infer a coefficient field object from an element type."
field_from_eltype(::Type{QQ}) = QQField()
field_from_eltype(::Type{<:Rational}) = QQField()
function field_from_eltype(::Type{FpElem{p}}) where {p}
    return _prime_field(Val(p))
end
field_from_eltype(::Type{K}) where {K} =
    throw(ArgumentError("cannot infer a coefficient field from $K. Use rational or prime field elements."))

# A field selects the storage type at construction. Once coefficients are
# stored, K determines the field, even for empty arrays. Inferring a field
# for conversion (e.g. from Rational{Int}) does not certify canonical storage.
@inline function _check_field(::Type{K}, field::AbstractCoeffField=field_from_eltype(K)) where {K}
    expected = coeff_type(field)
    K === expected || throw(ArgumentError(
        "coefficient field $field requires $expected, got $K"))
    return field
end

# A literal has no preferred prime characteristic. Preserve the characteristic
# of an existing prime field element when constructing a scalar presentation.
_scalar_field(::Type) = QQField()
_scalar_field(::Type{K}) where {K<:FpElem} = field_from_eltype(K)

"Field-aware zero/one."
Base.zero(F::AbstractCoeffField) = zero(coeff_type(F))
Base.one(F::AbstractCoeffField) = one(coeff_type(F))

"Coerce scalars into the given coefficient field."
coerce(::QQField, x::Integer) = QQ(x)
coerce(::QQField, x::Rational) = QQ(x)
coerce(::QQField, x::AbstractFloat) = rationalize(BigInt, x)
coerce(::QQField, x::QQ) = x
coerce(::QQField, x::FpElem{p}) where {p} = QQ(x.val)

function coerce(F::PrimeField, x::Integer)
    K = coeff_type(F)
    return K(x)
end

coerce(F::PrimeField, x::Rational) = _coerce_fp_rational(coeff_type(F), x)

# Specialize the whole conversion on the characteristic, so dynamic field
# objects cross one dispatch boundary rather than boxing each scalar step.
function _coerce_fp_rational(::Type{FpElem{p}}, x::Rational) where {p}
    K = FpElem{p}
    den = K(denominator(x))
    iszero(den) && throw(ArgumentError("denominator not invertible mod $p"))
    return K(numerator(x)) / den
end

function coerce(F::PrimeField, x::FpElem{p}) where {p}
    F.p == p || throw(ArgumentError("cannot coerce FpElem{$p} into Fp($(F.p))"))
    return x
end

coerce(F::PrimeField, x::AbstractFloat) =
    throw(ArgumentError("cannot coerce float into Fp($(F.p)) without an explicit rule"))

"Allocate a dense zero matrix over the field."
zeros(F::AbstractCoeffField, m::Integer, n::Integer) = Base.zeros(coeff_type(F), m, n)

"Allocate a dense matrix of ones over the field."
ones(F::AbstractCoeffField, m::Integer, n::Integer) = Base.ones(coeff_type(F), m, n)

"Allocate a dense identity matrix over the field."
eye(F::AbstractCoeffField, n::Integer) = Matrix{coeff_type(F)}(I, n, n)

"Allocate a dense random matrix over the field."
function rand(F::AbstractCoeffField, m::Integer, n::Integer; density::Real=1.0)
    (0.0 <= density <= 1.0) || throw(ArgumentError("density must be in [0,1]"))
    K = coeff_type(F)
    A = Matrix{K}(undef, m, n)

    if density == 1.0
        @inbounds for j in 1:n, i in 1:m
            A[i, j] = _rand_scalar(F)
        end
        return A
    end

    z = zero(K)
    @inbounds for j in 1:n, i in 1:m
        A[i, j] = (Base.rand() <= density) ? _rand_scalar(F) : z
    end
    return A
end

_rand_scalar(::QQField) = QQ(Base.rand(-5:5))
_rand_scalar(F::PrimeField) = FpElem{F.p}(Base.rand(0:F.p-1))

end # module CoeffFields
