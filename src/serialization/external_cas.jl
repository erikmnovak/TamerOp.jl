# Canonical external-adapter JSON parsers for finite fringes
# and related CAS-driven entrypoints.

# =============================================================================
# B) External adapters (CAS ingestion)
# =============================================================================

function _external_parse_mask_rows(mask_any, name::String, ncols::Int)
    if mask_any isa AbstractDict
        if _is_packed_words_obj(mask_any)
            packed = _MaskPackedWordsJSON(kind=String(mask_any["kind"]),
                                          nrows=Int(mask_any["nrows"]),
                                          ncols=Int(mask_any["ncols"]),
                                          words_per_row=Int(mask_any["words_per_row"]),
                                          words=Vector{UInt64}(mask_any["words"]))
            return _decode_masks(packed, name, ncols)
        end
        error("$(name): unsupported mask object; expected packed_words_v1 or an explicit vector of mask rows.")
    end

    mask_any isa AbstractVector || error("$(name) must be a vector of masks.")
    rows = Vector{BitVector}(undef, length(mask_any))
    @inbounds for i in eachindex(mask_any)
        row_any = mask_any[i]
        row_any isa AbstractVector || error("$(name)[$(i)] must be a vector.")
        if length(row_any) == ncols && all(x -> x isa Bool, row_any)
            rows[i] = BitVector(Bool[x for x in row_any])
        else
            mask = falses(ncols)
            for t in row_any
                idx = Int(t)
                1 <= idx <= ncols || error("$(name)[$(i)] contains out-of-range index $(idx) for ncols=$(ncols).")
                mask[idx] = true
            end
            rows[i] = mask
        end
    end
    return rows
end

function _external_packed_mask_obj(mask_any)
    if mask_any isa AbstractDict && _is_packed_words_obj(mask_any)
        return _MaskPackedWordsJSON(kind=String(mask_any["kind"]),
                                    nrows=Int(mask_any["nrows"]),
                                    ncols=Int(mask_any["ncols"]),
                                    words_per_row=Int(mask_any["words_per_row"]),
                                    words=Vector{UInt64}(mask_any["words"]))
    end
    return nothing
end

function _external_parse_upsets(mask_any,
                                P::AbstractPoset,
                                name::String,
                                validate_masks::Bool,
                                plan::Union{Nothing,_PackedCoverValidationPlan}=nothing)
    packed = _external_packed_mask_obj(mask_any)
    if packed !== nothing
        if validate_masks
            plan === nothing && (plan = _packed_cover_validation_plan(P))
            return _validated_upsets(packed, P, plan, name, nvertices(P))
        end
        return _decode_upsets(packed, P, name, nvertices(P))
    end
    masks = _external_parse_mask_rows(mask_any, name, nvertices(P))
    return _build_upsets(P, masks, validate_masks)
end

function _external_parse_downsets(mask_any,
                                  P::AbstractPoset,
                                  name::String,
                                  validate_masks::Bool,
                                  plan::Union{Nothing,_PackedCoverValidationPlan}=nothing)
    packed = _external_packed_mask_obj(mask_any)
    if packed !== nothing
        if validate_masks
            plan === nothing && (plan = _packed_cover_validation_plan(P))
            return _validated_downsets(packed, P, plan, name, nvertices(P))
        end
        return _decode_downsets(packed, P, name, nvertices(P))
    end
    masks = _external_parse_mask_rows(mask_any, name, nvertices(P))
    return _build_downsets(P, masks, validate_masks)
end

function _external_parse_field(obj, field_override::Union{Nothing,AbstractCoeffField})
    saved_field = if haskey(obj, "coeff_field")
        _field_from_obj(obj["coeff_field"])
    elseif haskey(obj, "field")
        error("finite fringe JSON must use canonical `coeff_field`, not legacy `field`.")
    else
        QQField()
    end
    target_field = field_override === nothing ? saved_field : field_override
    return saved_field, target_field
end

function _external_parse_field(coeff_field_any::Union{Nothing,_CoeffFieldJSON},
                               field_override::Union{Nothing,AbstractCoeffField})
    saved_field = coeff_field_any === nothing ? QQField() : _field_from_typed(coeff_field_any)
    target_field = field_override === nothing ? saved_field : field_override
    return saved_field, target_field
end

function _external_parse_phi(phi_any,
                             saved_field::AbstractCoeffField,
                             target_field::AbstractCoeffField,
                             m_expected::Int,
                             k_expected::Int)
    if phi_any isa AbstractDict && haskey(phi_any, "kind")
        kind = String(phi_any["kind"])
        if kind == "qq_chunks_v1"
            phi_obj = _PhiQQChunksJSON(kind=kind,
                                       m=Int(phi_any["m"]),
                                       k=Int(phi_any["k"]),
                                       base=Int(phi_any["base"]),
                                       num_sign=Vector{Int8}(Int8.(phi_any["num_sign"])),
                                       num_ptr=Vector{Int}(phi_any["num_ptr"]),
                                       num_chunks=Vector{UInt32}(UInt32.(phi_any["num_chunks"])),
                                       den_ptr=Vector{Int}(phi_any["den_ptr"]),
                                       den_chunks=Vector{UInt32}(UInt32.(phi_any["den_chunks"])))
            return _decode_phi(phi_obj, saved_field, target_field, m_expected, k_expected)
        elseif kind == "fp_flat_v1"
            phi_obj = _PhiFpFlatJSON(kind=kind,
                                     m=Int(phi_any["m"]),
                                     k=Int(phi_any["k"]),
                                     p=Int(phi_any["p"]),
                                     data=Vector{Int}(phi_any["data"]))
            return _decode_phi(phi_obj, saved_field, target_field, m_expected, k_expected)
        elseif kind == "real_flat_v1"
            phi_obj = _PhiRealFlatJSON(kind=kind,
                                       m=Int(phi_any["m"]),
                                       k=Int(phi_any["k"]),
                                       T=String(phi_any["T"]),
                                       data=Vector{Float64}(phi_any["data"]))
            return _decode_phi(phi_obj, saved_field, target_field, m_expected, k_expected)
        end
        error("Unsupported external phi kind: $(kind)")
    end

    phi_any isa AbstractVector || error("phi must be a matrix encoded as row vectors.")
    length(phi_any) == m_expected || error("phi row count mismatch (expected $(m_expected), got $(length(phi_any))).")
    K = coeff_type(target_field)
    Phi = Matrix{K}(undef, m_expected, k_expected)
    @inbounds for i in 1:m_expected
        row = phi_any[i]
        row isa AbstractVector || error("phi[$(i)] must be a row vector.")
        length(row) == k_expected || error("phi column count mismatch at row $(i) (expected $(k_expected), got $(length(row))).")
        for j in 1:k_expected
            s = _scalar_from_json(saved_field, row[j])
            Phi[i, j] = coerce(target_field, s)
        end
    end
    return Phi
end

"""
    parse_finite_fringe_json(json_src; field=nothing, validation=:strict) -> FringeModule

Parse canonical finite-fringe JSON with top-level keys
`poset`, `U`, `D`, and `phi`.
"""
function parse_finite_fringe_json(json_src;
                                  field::Union{Nothing,AbstractCoeffField}=nothing,
                                  validation::Symbol=:strict)
    obj = JSON3.read(json_src)
    validate_masks = _resolve_validation_mode(validation)

    haskey(obj, "poset") || error("parse_finite_fringe_json: missing canonical `poset`.")
    P = _parse_poset_from_obj(obj["poset"])
    n = nvertices(P)

    haskey(obj, "U") || error("parse_finite_fringe_json: missing canonical `U`.")
    haskey(obj, "D") || error("parse_finite_fringe_json: missing canonical `D`.")
    haskey(obj, "phi") || error("parse_finite_fringe_json: missing `phi` matrix.")
    U_any = obj["U"]
    D_any = obj["D"]
    maybe_plan = validate_masks && _external_packed_mask_obj(U_any) !== nothing && _external_packed_mask_obj(D_any) !== nothing ?
        _packed_cover_validation_plan(P) : nothing
    U = _external_parse_upsets(U_any, P, "U", validate_masks, maybe_plan)
    D = _external_parse_downsets(D_any, P, "D", validate_masks, maybe_plan)
    saved_field, target_field = _external_parse_field(obj, field)
    Phi = _external_parse_phi(obj["phi"], saved_field, target_field, length(D), length(U))
    K = coeff_type(target_field)
    return FiniteFringe.FringeModule{K}(P, U, D, Phi; field=target_field)
end

"""
    finite_fringe_from_m2(cmd::Cmd; jsonpath=nothing, field=nothing, validation=:strict)
        -> FringeModule

Run a CAS command that prints (or writes) finite-fringe JSON accepted by
`parse_finite_fringe_json`, then parse it.
"""
function finite_fringe_from_m2(cmd::Cmd; jsonpath::Union{Nothing,String}=nothing,
                               field::Union{Nothing,AbstractCoeffField}=nothing,
                               validation::Symbol=:strict)
    if jsonpath === nothing
        io = read(cmd, String)
        return parse_finite_fringe_json(io; field=field, validation=validation)
    end
    run(cmd)
    open(jsonpath, "r") do io
        return parse_finite_fringe_json(io; field=field, validation=validation)
    end
end
