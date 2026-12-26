# Each specification selects a function of one barcode. Resolve any shared
# clipping window before distributing the work across slices.
_feature_map(s::LandscapeSpec, bars) =
    SliceInvariants._slice_feature_map(bars, :landscape; kmax=s.kmax, tgrid=s.tgrid)

_feature_map(s::PersistenceImageSpec, bars) =
    SliceInvariants._slice_feature_map(bars, :image; img_xgrid=s.xgrid, img_ygrid=s.ygrid,
        img_sigma=s.sigma, img_coords=s.coords, img_weighting=s.weighting,
        img_p=s.p, img_normalize=s.normalize)

function _feature_map(s::SlicedBarcodeSpec, bars)
    fields = _stat_fields(s)
    return SliceInvariants._slice_feature_map(bars, s.featurizer;
        summary_fields=_invariant_barcode_summary_fields(fields),
        summary_normalize_entropy=s.summary_normalize_entropy,
        entropy_normalize=s.entropy_normalize, entropy_weighting=s.entropy_weighting,
        entropy_p=s.entropy_p)
end

function _feature_map(s::BarcodeTopKSpec, bars)
    window = _barcode_grid_window(bars, s.window)
    return bar -> _barcode_topk_vector(bar, s, window)
end

function _feature_map(s::BarcodeSummarySpec, bars)
    window = _barcode_grid_window(bars, s.window)
    fields = _invariant_barcode_summary_fields(s.fields)
    return bar -> _barcode_summary_vector(bar, s, window, fields)
end

function _barcode_grid_window(bars, window)
    window === nothing || return window
    lo, hi = Inf, -Inf
    for bar in bars, ((b, d), _) in bar
        for x in (b, d)
            isfinite(x) || continue
            lo = min(lo, x)
            hi = max(hi, x)
        end
    end
    return lo <= hi ? (lo, hi) : nothing
end

function _finite_intervals(bar::PackedBarcode{T}, window, policy) where T
    work = _barcode_grid_window((bar,), window)
    if policy === :clip_to_window && work === nothing
        throw(ArgumentError("barcode featurizer requires a finite working window to clip unbounded intervals"))
    end
    lo, hi = something(work, (0., 0.))
    # Keep exact endpoint comparisons through clipping and sorting. An
    # interval can have positive length even if its endpoints round alike.
    exact = T <: Union{Integer,Rational,AlgebraicReal} ||
        lo isa Union{Rational,AlgebraicReal} || hi isa Union{Rational,AlgebraicReal}
    C = exact ? AlgebraicReal : promote_type(T, typeof(lo), typeof(hi), Float64)
    entries = Tuple{Tuple{C,C},Int}[]
    for ((b, d), mult) in bar
        mult > 0 || continue
        if !isfinite(b) || !isfinite(d)
            policy === :clip_to_window ||
                throw(ArgumentError("barcode featurizer encountered an unbounded interval"))
            isfinite(b) || (b = b > 0 ? hi : lo)
            isfinite(d) || (d = d > 0 ? hi : lo)
        end
        birth, death = C(b), C(d)
        death > birth && push!(entries, ((birth, death), mult))
    end
    return entries
end

function _barcode_topk_vector(bar::PackedBarcode, spec::BarcodeTopKSpec, window=spec.window)
    entries = _finite_intervals(bar, window, spec.infinite_policy)
    sort!(entries; by = entry -> begin
        b, d = first(entry)
        (b - d, b, d)
    end)
    out = zeros(Float64, _slice_width(spec))
    out[1] = sum(last, entries; init=zero(widen(Int)))
    remaining = spec.k
    idx = 2
    for ((birth, death), mult) in entries
        remaining == 0 && break
        copies = min(mult, remaining)
        for _ in 1:copies
            out[idx] = 1.0
            out[idx + 1] = Float64(birth)
            out[idx + 2] = Float64(death - birth)
            idx += 3
        end
        remaining -= copies
    end
    return out
end

function _barcode_summary_vector(bar::PackedBarcode, spec::BarcodeSummarySpec,
        window=spec.window, fields=_invariant_barcode_summary_fields(spec.fields))
    entries = _finite_intervals(bar, window, spec.infinite_policy)
    return SliceInvariants._barcode_summary_vector(entries; fields,
        normalize_entropy=spec.normalize_entropy)
end
