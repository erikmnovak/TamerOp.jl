# One column order for names, metadata and the row returned by transform.
# Within a direction, each offset contributes one contiguous feature vector.
const _SliceSpec = Union{LandscapeSpec, PersistenceImageSpec, SlicedBarcodeSpec,
                         BarcodeTopKSpec, BarcodeSummarySpec}

struct _SliceLayout{S<:_SliceSpec}
    spec::S
    width::Int
    offsets::Int
    directions::Int
end

_stat_fields(s::SlicedBarcodeSpec) =
    s.featurizer === :entropy ? (:entropy,) :
    s.featurizer === :summary ? map(Symbol, s.summary_fields) :
    throw(ArgumentError("SlicedBarcodeSpec supports featurizer=:summary or :entropy"))

_slice_width(s::LandscapeSpec) = _feature_count_product(s.kmax, length(s.tgrid))
_slice_width(s::PersistenceImageSpec) = _feature_count_product(length(s.xgrid), length(s.ygrid))
_slice_width(s::SlicedBarcodeSpec) = length(_stat_fields(s))
_slice_width(s::BarcodeSummarySpec) = length(s.fields)
_slice_width(s::BarcodeTopKSpec) = Base.Checked.checked_add(1, _feature_count_product(3, s.k))

function _slice_layout(spec::_SliceSpec)
    width = _slice_width(spec)
    spec.aggregate === :stack &&
        return _SliceLayout(spec, width, length(spec.offsets), length(spec.directions))
    spec.aggregate in (:sum, :mean) ||
        throw(ArgumentError("slice aggregation must be :stack, :sum or :mean"))
    return _SliceLayout(spec, width, 1, 1)
end

_column_count(l::_SliceLayout) = _feature_count_product(l.width, l.offsets, l.directions)
_columns(l::_SliceLayout) = CartesianIndices((l.width, l.offsets, l.directions))
nfeatures(spec::_SliceSpec) = _column_count(_slice_layout(spec))

function _topk_field(k)
    k == 1 && return :count
    rank, slot = divrem(k - 2, 3)
    return Symbol((:present, :birth, :persistence)[slot + 1], "_", rank + 1)
end

_component_axes(s::LandscapeSpec) = (k=collect(1:s.kmax), t=copy(s.tgrid))
_component_axes(s::PersistenceImageSpec) = (x=copy(s.xgrid), y=copy(s.ygrid))
_component_axes(s::SlicedBarcodeSpec) = (stat=_stat_fields(s),)
_component_axes(s::BarcodeSummarySpec) = (field=collect(s.fields), source=s.source)
_component_axes(s::BarcodeTopKSpec) = (field=_topk_field.(1:_slice_width(s)), source=s.source)

function feature_axes(spec::_SliceSpec)
    layout = _slice_layout(spec)
    axes = _component_axes(spec)
    if spec.aggregate === :stack
        return (direction=collect(1:layout.directions), offset=collect(1:layout.offsets), axes...)
    end
    return (aggregate=spec.aggregate, axes..., directions=_copy_vecvec(spec.directions),
            offsets=_copy_vecvec(spec.offsets))
end

_feature_prefix(::LandscapeSpec) = "landscape"
_feature_prefix(::PersistenceImageSpec) = "persistence_image"
_feature_prefix(::SlicedBarcodeSpec) = "sliced_barcode"

function _column_name(spec, k, j, i)
    prefix = _feature_prefix(spec)
    return spec.aggregate === :stack ? Symbol(prefix, "__d", i, "_o", j, "_f", k) :
        Symbol(prefix, "__f", k)
end

function _column_name(spec::BarcodeTopKSpec, k, j, i)
    field = _topk_field(k)
    return spec.aggregate === :stack ? Symbol("barcode_topk__d", i, "_o", j, "__", field) :
        Symbol("barcode_topk__", field)
end

function _column_name(spec::BarcodeSummarySpec, k, j, i)
    field = spec.fields[k]
    return spec.aggregate === :stack ? Symbol("barcode_summary__", field, "__d", i, "_o", j) :
        Symbol("barcode_summary__", field)
end

function feature_names(spec::_SliceSpec)
    layout = _slice_layout(spec)
    names = Vector{Symbol}(undef, _column_count(layout))
    for (column, index) in enumerate(_columns(layout))
        names[column] = _column_name(spec, Tuple(index)...)
    end
    return names
end

function _stack_feature_row(layout::_SliceLayout, vectors)
    size(vectors) == (layout.directions, layout.offsets) ||
        throw(DimensionMismatch("barcode grid does not match the requested slices"))
    row = Vector{Float64}(undef, _column_count(layout))
    for (column, index) in enumerate(_columns(layout))
        k, j, i = Tuple(index)
        row[column] = vectors[i, j][k]
    end
    return row
end

function _feature_row(layout::_SliceLayout, vectors, weights)
    return SliceInvariants._aggregate_feature_vectors(vectors, weights;
        aggregate=layout.spec.aggregate, width=layout.width, unwrap_scalar=false,
        stack=features -> _stack_feature_row(layout, features))
end
