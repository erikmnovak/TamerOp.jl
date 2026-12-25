# Encoding and translation visualization builders, including migrated flange views.

available_visuals(::Any) = ()

"""
    visual_spec(obj; kind=:auto, cache=:auto, kwargs...)

Build an inspectable visualization specification without activating a renderer.
`available_visuals(obj)` lists supported recipes; `kind=:auto` selects the first.
`check_visual_request` reports effective keywords and qualitative construction
cost without constructing a figure. Unknown recipe keywords are rejected.
`backend` and renderer sizing belong to `visualize`, `render`, or `save_visual`.
Only the default `cache=:auto` is currently supported.

# Spaces and structure maps

    visual_spec(P; kind=:hasse, vertex=nothing, pair=nothing)
    visual_spec(M; kind=:module_inspector, vertex=nothing, pair=nothing,
                matrix_limit=(12,12))
    visual_spec(enc; kind=:module_inspector, point=nothing,
                parameter_pair=nothing, box=nothing, matrix_limit=(12,12))

Inspect the finite poset and the spaces and maps of a `PModule` or `EncodingResult`.
`:hasse` draws actual cover relations with a deterministic schematic layout;
module/result inputs attach stalk dimensions. It does not query structure maps.
`:module_inspector` adds a selected stalk or coefficient matrix, and for planar
encodings a parameter panel sharing the actual finite vertex IDs and colors.

Choose at most one selection: `vertex=q`, `pair=(u,v)` in finite labels, or,
for supported planar encodings, `point=x` / `parameter_pair=(x,y)` in original
parameters. Parameter comparisons use the classifier's axis orientation and
exact supplied coordinates. Incomparable and reversed pairs have no forward
map and are displayed as such. Classifier label 0 means unrepresented, not a
zero-dimensional stalk. A finite-label selection makes no ambient-order claim.

Matrices use source columns and target rows in the stored module's coordinate
bases, not embedded presentation-image bases or source cycle representatives.
Field coefficients remain literal text. Numerical ranks follow the module's
`RealField` tolerances. `matrix_limit` limits displayed rows/columns, not the
retained matrix or the rank computation. Inspection snapshots copy selected maps.

Dimensions-only views keep lazy structure maps uncomputed. A defined pair
selection materializes a lazy encoded module through `encoding_module`, which
may compute its cover maps before the selected structure map and rank. No view
requests the full table of transitive maps. All selections are static API
arguments, not hover or click callbacks. Use `visualize` / `save_visual` to
render the resulting specification with an optional backend.

# Anchored ordinary rank

    visual_spec(M; kind=:rank_section, source=1, vertex=nothing)
    visual_spec(enc; kind=:rank_section, source=(x,y), point=nothing, box=nothing)

Fix exactly one `source` or `target`. The remaining endpoint varies over the
finite poset or the parameter plane. A finite-ID collection on a `PModule`, or
a collection of planar points on an encoding, gives small multiples sharing
one rank scale. An integer anchor on an encoding explicitly selects the finite
model, not an invented parameter representative.

`vertex` or `point` selects the other endpoint and displays its actual matrix,
endpoint dimensions and rank. Unordered parameters are masked before finite
label lookup, including within a single fiber. Zero rank and unrepresented
parameters have separate meanings. Grid axis orientations and exact boundaries
are retained. This is ordinary pair rank, not generalized rank.

Each distinct anchor label computes a rank row or column; no all-pairs table
or collection of row matrices is retained. Queries may materialize a lazy
module. Use `inspection_session(obj; view=:rank_from)` or `view=:rank_to` for
linked browser selection, with bounded row/column reuse.

# Indicator presentations

    visual_spec(H::FringeModule; kind=:presentation_inspector, vertex=nothing,
                pair=nothing, basis=false, upset=nothing, downset=nothing,
                matrix_limit=(12,12))
    visual_spec(enc::EncodingResult; kind=:presentation_inspector, point=nothing,
                parameter_pair=nothing, box=nothing, kwargs...)

Inspect a finite fringe presentation as supports, a coefficient matrix, and its
image. `enc` must retain a presentation on its current poset and field; inspect
this with `encoding_presentation(enc)`. Raw finite fringes need no geometric
embedding: their support panels report membership at actual finite vertex IDs.
Supported planar encodings instead show that membership on classifier fibers.
Their boundary styles describe fibers, not a merged support boundary.

`upset=i` and `downset=j` select the two displayed supports (the first of each
family by default). Select at most one stalk or pair using the same finite-ID
and exact original-parameter contract as `:module_inspector`. Single-stalk views
compute an active block and its rank; `basis=true` explicitly adds an embedded
image basis. A defined pair computes both embedded bases, the ambient downset
projection R, and the induced image-coordinate map C, satisfying B_target*C =
R*B_source. `basis` is accepted only for single-stalk selection. No-selection
views compute no ranks or bases. Only selected fibers are materialized.

The presented image coordinates belong to this retained witness; no equality
with separately stored module coordinates is asserted. Exact coefficients and
full matrices remain in metadata; `matrix_limit` only truncates their display.
`RealField` rank and solve semantics use its recorded tolerances. Selections are
static API arguments. Click/hover linkage is not part of this view.

# Morphisms and exact sequences

    visual_spec(f::PMorphism; kind=:morphism_inspector, vertex=nothing,
                pair=nothing, matrix_limit=(12,12))
    visual_spec(f::PMorphism; kind=:naturality, pair, matrix_limit=(12,12))
    visual_spec(f::PMorphism; kind=:kernel_image_cokernel, vertex,
                matrix_limit=(12,12))
    visual_spec(f::PMorphism; kind=:morphism_support, encoding, box=nothing)
    visual_spec(ses::ShortExactSequence; kind=:exact_sequence, vertex=nothing,
                matrix_limit=(12,12))

A component `f(q)` goes between two modules at the same finite label; it is
not a structure map between two labels. The default view aligns source and
target diagrams and checks cover naturality. Select `vertex=q` for the actual
component or `pair=(p,q)` for its commuting square and both composites.
Incomparable/reversed pairs have no forward square, not a zero square.

The subquotient recipe explicitly constructs three modules with their inclusion
and projection morphisms. No direct-summand claim follows. An exact-sequence
view performs fresh algebra-owner checks, including the image/kernel equation;
cached status or matching dimensions alone is not accepted as a certificate.
For `RealField`, equation panels retain residuals and declared tolerances.

Support plots require an `EncodingResult` whose finite poset is the identical
base of the supplied morphism. Both modules are pulled back along its supported
planar classifier; a finite `box` limits only the picture. Source/target support
overlap alone supplies neither a morphism nor its image. A classifier from an
unrelated encoding with similar labels is rejected.

Selected Hom basis morphisms, supplied cochain maps and homotopies, and supplied
projective-resolution lifts have the additional recipes `:hom_basis`,
`:chain_map`, `:homotopy_comparison`, and `:resolution_lift` respectively.
`HomSpace` accepts `basis_index` (the first element by default, or an informative
empty view for zero Hom) and the same `vertex`/`pair` selections. A cochain map
accepts `degree`, `vertex=1`, and `induced=false`; opt in to compute its induced
cohomology-module map. A cochain homotopy also accepts `induced_maps=(a,b)`;
these supplied maps are checked against recomputed maps in compatible quotient
bases. Its witness is `f-g=d h+h d`, with differentials increasing degree.

For the explicit `kind=:resolution_lift` view of `ProjectiveResolution`, supply
`target_resolution`, `morphism`, and `lift`
(a vector of generator coefficient matrices, starting at homological degree 0).
Choose `degree=0`, `vertex=1`, and optionally `comparison_lift` and `homotopy`.
Both lifts must cover the same supplied degree range and lift the same module
map. The witness matrix `homotopy[k+1]` maps `P_k` to `Q_(k+1)`; its equation is
`F_k-G_k=d_Q h_k+h_(k-1) d_P` with `h_(-1)=0`. Uncomputed tails are not certified.
All these recipes accept `matrix_limit` and retain their chosen bases/degree
conventions. These are static API selections; a WGL export does not add live
selection callbacks. `matrix_limit` caps displayed coefficients, not algebraic
computation. Full selected matrices are copied into specification metadata.

Resolution objects (including `ResolutionResult`) default to `:betti_table` or
`:bass_table`, counting stored principal summands without algebra. With
`verify=true`, check the augmented prefix, minimal covers/hulls and terminal
kernel/cokernel freshly. Unstored degrees remain unknown. `:resolution` accepts
`degree=0`, `summand=nothing`, `vertex=nothing`, `matrix_limit=(12,12)`,
`support_sheets=false`, `grades=nothing` and an optional supplied
`basis_change=(; source=S, target=T)` on a positive-degree differential.
Projective degree k selects d_k; injective degree k selects d^(k-1).
Support sheets separate summands of a term schematically, not the resolved
module. Grade-plane kinds `:betti_degrees`/`:bass_degrees` require one supplied
planar order-embedding coordinate pair per finite vertex and accept `degree`
and `verify`; they make no ambient multigraded free-resolution claim.

`UpsetPresentation` and `DownsetCopresentation` have `:presentation_incidence`:
principal supports, target rows/source columns, marked order-forced zeros,
selected active stalks, and an optional invertible graded basis change satisfying
A*S=T*B. Degree 0/1 selects generators/relations (dually cogenerators/corelations).
Their represented constructions are cokernel/kernel, not the fringe image.
See the [resolution and presentation reference](https://www.tamerop.com/reference/visualization.html#resolutions-and-presentation-incidence)
and the executable [resolution guide](https://www.tamerop.com/guides/resolutions.html).

Signed observables support `kind=:signed_cancellation`: a rank pair query is
`query=(p=(x,y),q=(x,y))`, cumulative atoms use `query=(x,y)` with an explicit
`observable`, and interval summaries use `query=(vertices=[...],)`. Optional
`direct` checks the original observable independently. `term` selects an input
ID and `max_terms` limits drawing only. Rectangle `smoothing=(epsilon_x,epsilon_y)` shifts the
upper endpoint, with inclusive grid versus half-open physical boundaries kept
explicit; `:signed_diagonals` and `:signed_prominence` offer linked alternate
views. A named background must share axes and units. See the
[signed observable reference](https://www.tamerop.com/reference/visualization.html#signed-observables-and-cancellation)
for the endpoint and cost contracts, and `inspection_session` for live selection
and query reuse.
# Refinement and transport

    visual_spec(result; sources=nothing, joint=nothing, comparison=nothing,
                direction=:left_to_right, vertex=nothing, pair=nothing,
                point=nothing, side=:base, label=nothing, view=:overview,
                box=nothing, max_vertices=200, max_pairs=2500, matrix_limit=(12,12))

Inspect `EncodingMap`, `JointEncodingResult`, `CommonRefinementTranslationResult`
or finite `ModuleTranslationResult` objects. Link actual finite posets,
projection labels and supported parameter fibers. `sources=(left,right)` supplies
original modules/encodings when the result does not retain them. Preparation
checks actual cover maps and may materialize those encodings. `joint` certifies
realized pairs only on its supplied finite source; no continuous completeness
claim is inferred. `comparison` supplies a morphism between the two restrictions
on the common base; endpoints, all cover equations and component ranks are checked.
Use `view=:square, pair=(p,q)` for its four matrices and both composite routes.
An invalid naturality equation is retained visibly. Wrong endpoints are rejected.

A side label selects all common preimages. A point requires both retained planar
classifiers. Missing labels and incomparable pairs are not replaced by zero maps.
The graph budget refuses oversized layouts; the pair budget omits only the
Cartesian background. Numerical equations/ranks use the declared field policy.
No Kan extension, missing comparison or derived computation is invoked by a view.
Even a verified natural isomorphism concerns the declared finite category, not
encoding-independent Ext/Tor. `inspection_session(result; ...)` reuses preparation
for transactional linked selection; keep supplied objects read-only while open.

"""
function visual_spec(obj; kind::Symbol=:auto, cache=:auto, kwargs...)
    haskey(kwargs, :backend) && throw(ArgumentError("backend belongs to visualize/render, not visual_spec"))
    cache === :auto || throw(ArgumentError("visual_spec does not support a cache override"))
    report = check_visual_request(obj; kind=kind, kwargs..., throw=true)
    chosen = report.requested_kind
    return _visual_spec(obj, chosen; kwargs...)
end

_visual_spec(obj, kind::Symbol; kwargs...) =
    throw(ArgumentError("No visualization builder is registered for $(nameof(typeof(obj))) with kind=$(kind)."))

function _as_points2(point)
    if point === nothing
        return NTuple{2,Float64}[]
    elseif point isa NTuple{2,<:Real}
        return [(float(point[1]), float(point[2]))]
    elseif point isa AbstractVector{<:Real}
        length(point) == 2 || throw(ArgumentError("expected a 2-vector point"))
        return [(float(point[1]), float(point[2]))]
    else
        throw(ArgumentError("unsupported point representation $(typeof(point))"))
    end
end

function _collect_query_points(; point=nothing, points=nothing)
    out = Tuple{Real,Real}[]
    function append_point(p)
        (p isa Tuple || p isa AbstractVector) && length(p) == 2 && all(x -> x isa Real && isfinite(x), p) ||
            throw(ArgumentError("query points must contain two finite real coordinates"))
        push!(out, (p[1], p[2]))
    end
    point === nothing || append_point(point)
    if points !== nothing
        if points isa AbstractMatrix
            size(points, 1) == 2 || throw(ArgumentError("points matrix must have 2 rows"))
            for j in axes(points, 2)
                append_point((points[1, j], points[2, j]))
            end
        else
            foreach(append_point, points)
        end
    end
    return out
end

function _query_geometry_readout(pi, points, box)
    return [(; point=p, region_id=_visual_locate(pi, p), display_point=_drawing_point(p),
               display_rounded=any(p[i] != _drawing_point(p)[i] for i in 1:2),
               inside_viewport=all(box[1][i] <= p[i] <= box[2][i] for i in 1:2)) for p in points]
end

function _text_layer_from_labels(points::AbstractVector{<:NTuple{2,<:Real}}, labels::AbstractVector{<:AbstractString}; color::Union{Symbol,_VisualRole}=_VisualRole(:foreground), textsize::Float64=10.0)
    return TextLayer(String[String(lbl) for lbl in labels],
                     NTuple{2,Float64}[(float(p[1]), float(p[2])) for p in points],
                     color,
                     textsize)
end

function _offset_label_positions(points::AbstractVector{<:NTuple{2,<:Real}}, axes::NamedTuple;
                                 dx_frac::Float64=0.014, dy_frac::Float64=0.010)
    isempty(points) && return NTuple{2,Float64}[]
    xlimits = get(axes, :xlimits, nothing)
    ylimits = get(axes, :ylimits, nothing)
    xspan = xlimits === nothing ? 1.0 : abs(float(xlimits[2]) - float(xlimits[1]))
    yspan = ylimits === nothing ? 1.0 : abs(float(ylimits[2]) - float(ylimits[1]))
    dx = max(0.03, dx_frac * xspan)
    dy = max(0.03, dy_frac * yspan)
    return NTuple{2,Float64}[(float(p[1]) + dx, float(p[2]) + dy) for p in points]
end

function _rect_text_centers(rects::Vector{NTuple{4,Float64}})
    return NTuple{2,Float64}[_midpoint(rect) for rect in rects]
end

@inline _box_region_color(i::Int) = _VisualRole(:categorical, i)

@inline function _segment_key(seg::NTuple{4,Float64})
    x1, y1, x2, y2 = seg
    return (x1 < x2 || (x1 == x2 && y1 <= y2)) ? seg : (x2, y2, x1, y1)
end

function _region_boundary_segments(rects::Vector{NTuple{4,Float64}})
    counts = Dict{NTuple{4,Float64},Int}()
    for rect in rects
        xlo, ylo, xhi, yhi = rect
        for edge in ((xlo, ylo, xhi, ylo),
                     (xhi, ylo, xhi, yhi),
                     (xhi, yhi, xlo, yhi),
                     (xlo, yhi, xlo, ylo))
            key = _segment_key(edge)
            counts[key] = get(counts, key, 0) + 1
        end
    end
    segments = NTuple{4,Float64}[]
    for (seg, count) in counts
        count == 1 && push!(segments, seg)
    end
    return segments
end

function _flange_default_box(FG::Flange)
    xs = Int[]
    ys = Int[]
    for F in flats(FG)
        push!(xs, F.b[1]); push!(ys, F.b[2])
    end
    for E in injectives(FG)
        push!(xs, E.b[1]); push!(ys, E.b[2])
    end
    isempty(xs) && return ([0.0, 0.0], [5.0, 5.0])
    lo = [float(minimum(xs) - 1), float(minimum(ys) - 1)]
    hi = [float(maximum(xs) + 2), float(maximum(ys) + 2)]
    return (lo, hi)
end

function _clip_rect_2d(ell::NTuple{2,Float64}, u::NTuple{2,Float64}; L1=-Inf, U1=Inf, L2=-Inf, U2=Inf)
    xlo = max(ell[1], L1); xhi = min(u[1], U1)
    ylo = max(ell[2], L2); yhi = min(u[2], U2)
    xlo <= xhi && ylo <= yhi || return nothing
    return (xlo, ylo, xhi, yhi)
end

available_visuals(FG::Flange) = FG.n == 2 ? (:regions, :constant_subdivision) : ()

function _visual_spec(FG::Flange, kind::Symbol; box=nothing, alpha_up::Real=0.25, alpha_dn::Real=0.25, kwargs...)
    FG.n == 2 || throw(ArgumentError("Visualization v1 only supports 2D flanges."))
    _ = kwargs
    b = box === nothing ? _flange_default_box(FG) : box
    ell = (float(b[1][1]), float(b[1][2]))
    u = (float(b[2][1]), float(b[2][2]))
    if kind === :regions
        up_rects = NTuple{4,Float64}[]
        dn_rects = NTuple{4,Float64}[]
        up_labels = String[]
        dn_labels = String[]
        for (j, F) in enumerate(flats(FG))
            L1 = F.tau.coords[1] ? -Inf : float(F.b[1])
            L2 = F.tau.coords[2] ? -Inf : float(F.b[2])
            rect = _clip_rect_2d(ell, u; L1=L1, L2=L2)
            rect === nothing && continue
            push!(up_rects, rect)
            push!(up_labels, "U$(j)")
        end
        for (i, E) in enumerate(injectives(FG))
            U1 = E.tau.coords[1] ? Inf : float(E.b[1])
            U2 = E.tau.coords[2] ? Inf : float(E.b[2])
            rect = _clip_rect_2d(ell, u; U1=U1, U2=U2)
            rect === nothing && continue
            push!(dn_rects, rect)
            push!(dn_labels, "D$(i)")
        end
        layers = AbstractVisualizationLayer[
            RectLayer(up_rects, :dodgerblue, :navy, float(alpha_up), 0.0),
            RectLayer(dn_rects, :crimson, :darkred, float(alpha_dn), 0.0),
            _text_layer_from_labels(_rect_text_centers(up_rects), up_labels; color=:navy, textsize=10.0),
            _text_layer_from_labels(_rect_text_centers(dn_rects), dn_labels; color=:darkred, textsize=10.0),
        ]
        return VisualizationSpec(:regions;
                                 title="Flange regions",
                                 subtitle="flats and injectives clipped to a viewing box",
                                 layers=layers,
                                 axes=_default_axes_2d(xlabel="x1", ylabel="x2", xlimits=(ell[1], u[1]), ylimits=(ell[2], u[2]), aspect=:equal),
                                 metadata=(; object=:flange, nflats=length(up_rects), ninjectives=length(dn_rects), box=b),
                                 legend=_default_legend(visible=true, entries=(; flats=:dodgerblue, injectives=:crimson)),
                                 interaction=_default_interaction(labels=true))
    elseif kind === :constant_subdivision
        xlo = ceil(Int, ell[1]); ylo = ceil(Int, ell[2])
        xhi = floor(Int, u[1]); yhi = floor(Int, u[2])
        nx = max(0, xhi - xlo)
        ny = max(0, yhi - ylo)
        nx > 0 && ny > 0 || throw(ArgumentError("constant_subdivision requires a box with at least one interior unit cell."))
        vals = Matrix{Float64}(undef, ny, nx)
        for iy in 1:ny, ix in 1:nx
            g = [xlo + ix - 1, ylo + iy - 1]
            cols = active_flats(FG, g)
            rows = active_injectives(FG, g)
            vals[iy, ix] = (isempty(cols) || isempty(rows)) ? 0.0 : float(rank_restricted(FG.field, FG.phi, rows, cols))
        end
        return VisualizationSpec(:constant_subdivision;
                                 title="Flange constant subdivision",
                                 subtitle="heatmap of fiber dimensions on unit cells",
                                 layers=AbstractVisualizationLayer[
                                     HeatmapLayer(Float64[xlo + i - 1 for i in 1:nx], Float64[ylo + j - 1 for j in 1:ny], vals, :viridis, 1.0, "dim"),
                                 ],
                                 axes=_default_axes_2d(xlabel="x1", ylabel="x2", xlimits=(xlo, xhi), ylimits=(ylo, yhi), aspect=:equal),
                                 metadata=(; object=:flange, matrix_size=size(FG.phi), box=b))
    end
    throw(ArgumentError("Unsupported flange visualization kind $(kind)."))
end

available_visuals(::GridEncodingMap{2}) = (:regions, :region_labels, :query_overlay)
available_visuals(pi::PLEncodingMapBoxes) = pi.n == 2 ? (:regions, :region_labels, :query_overlay) : ()
available_visuals(pi::PLEncodingMap) = pi.n == 2 ? (:regions, :region_labels, :query_overlay) : ()
available_visuals(pi::ZnEncodingMap) = pi.n == 2 ? (:regions, :region_labels, :query_overlay) : ()

available_visuals(pi::FiniteEncodings._PartitionMap) = FiniteEncodings._cut_plane(pi) === nothing ?
    () : (:regions, :region_labels, :query_overlay)

function _visual_spec(pi::_GeometricEncoding2D,
                      kind::Symbol; point=nothing, points=nothing, box=nothing,
                      prepared_geometry=nothing, query_roles=nothing, kwargs...)
    kind in (:regions, :region_labels, :query_overlay) || throw(ArgumentError("unsupported encoding visualization kind $kind"))
    geometry = prepared_geometry === nothing ? _region_geometry_2d(pi; box) : prepared_geometry
    exact_points = kind === :query_overlay ? _collect_query_points(; point, points) : Tuple{Real,Real}[]
    readout = _query_geometry_readout(pi, exact_points, geometry.box)
    pts = NTuple{2,Float64}[q.display_point for q in readout]
    point_labels = [string("q", i, " -> ", q.region_id, q.inside_viewport ? "" : " (outside view)") for (i,q) in enumerate(readout)]
    layers = _region_geometry_layers(geometry)
    query_label_layer = nothing
    if kind === :region_labels
        # Every visible component gets its actual classifier label, including
        # disconnected pieces. No renumbering after viewport filtering.
        positions = NTuple{2,Float64}[_drawing_point((sum(p[1] for p in c.vertices)/length(c.vertices),
                                                     sum(p[2] for p in c.vertices)/length(c.vertices))) for c in geometry.components]
        labels = [c.region_id == 0 ? "outside (0)" : string(c.region_id) for c in geometry.components]
        push!(layers, _text_layer_from_labels(positions, labels))
    end
    if !isempty(pts)
        label_points = pts
        if query_roles === nothing
            push!(layers, PointLayer(pts, _VisualRole(:selected), 0.95, 14.0))
        elseif query_roles == (:source, :target) && exact_points[1] == exact_points[2]
            # Only identical mathematical queries share a glyph. Distinct exact
            # points that round to the same pixel remain separate queries.
            push!(layers, PointLayer([pts[1]], _VisualRole(:both), 0.95, 14.0))
            point_labels = [replace(point_labels[1], r"^q1" => "q1 = q2") * _visual_role_label(:both)]
            label_points = [pts[1]]
        else
            length(query_roles) == length(pts) || throw(ArgumentError("One role is required per displayed query."))
            for (i, role) in enumerate(query_roles)
                push!(layers, PointLayer([pts[i]], _VisualRole(role), 0.95, 14.0))
                point_labels[i] *= _visual_role_label(role)
            end
        end
        push!(layers, _text_layer_from_labels(label_points, point_labels))
        # Renderers may offset this annotation in pixels without moving either
        # its mathematical anchor or the exact query retained in metadata.
        query_label_layer = length(layers)
    end
    query_collisions = _display_collisions(exact_points)
    warnings = String[]
    isempty(geometry.coordinate_collisions) || push!(warnings, "Distinct exact geometry coordinates coincide in this display; inspect metadata.geometry.coordinate_collisions.")
    isempty(geometry.dimension_collapses) || push!(warnings, "A region loses dimension at drawing precision; inspect metadata.geometry.dimension_collapses for its exact geometry.")
    isempty(query_collisions) || push!(warnings, "Distinct exact queries coincide in this display; inspect metadata.query_readout.")
    any(q.display_rounded for q in readout) && push!(warnings, "Query markers are rounded for drawing; labels use the original coordinates in metadata.query_readout.")
    object, title = pi isa FiniteEncodings._PartitionMap ? (:cut_classifier, "Cut classifier") :
                    pi isa GridEncodingMap ? (:grid_encoding_map, "Grid encoding") :
                    pi isa PLEncodingMapBoxes ? (:pl_boxes, "Box encoding") :
                    pi isa ZnEncodingMap ? (:zn_encoding_map, "Integer encoding") : (:pl_encoding_map, "Polyhedral encoding")
    subtitle = geometry.geometry_kind === :nearest_lattice_tiles ?
        "integer axes use nearest-lattice tiles with ties rounded to even" :
        "solid: included edge; dashed: excluded edge; dotted: viewing-window edge; open circles: excluded vertices"
    isempty(warnings) || (subtitle *= " | Exact-coordinate readout available; display rounding detected.")
    ids = geometry.region_ids
    return VisualizationSpec(kind; title, subtitle, layers, axes=geometry.axes,
        metadata=(; object, nregions=count(!iszero, ids), ncells=length(geometry.components),
                    query_count=length(pts), query_readout=readout, query_label_layer, query_collisions, warnings,
                    geometry, region_ids=ids, box=geometry.box, figure_size=(860, 620), legend_position=:right,
                    outside_region_id=0, outside_meaning=:not_represented),
        legend=_default_legend(visible=true, entries=(; (Symbol(r == 0 ? "outside_0" : "R$r") =>
            (r == 0 ? _VisualRole(:unrepresented) : _box_region_color(r)) for r in ids)...)),
        interaction=_default_interaction(labels=kind === :region_labels || !isempty(point_labels)))
end

function _visual_spec(enc::CompiledEncoding, kind::Symbol; kwargs...)
    return _visual_spec(encoding_map(enc), kind; kwargs...)
end

function available_visuals(enc::CompiledEncoding)
    return available_visuals(encoding_map(enc))
end

function _visual_spec(res::EncodingResult, kind::Symbol; kwargs...)
    kind === :rank_query_overlay && return _rank_overlay(res,encoding_map(res);kwargs...)
    kind === :generalized_rank && return _generalized_rank_spec(res; kwargs...)
    kind === :rank_section && return _rank_section_spec(res; kwargs...)
    kind in (:hasse, :module_inspector) && return _module_visual_spec(res, kind; kwargs...)
    kind === :presentation_inspector && return _presentation_visual_spec(res; kwargs...)
    return _visual_spec(encoding_map(res), kind; kwargs...)
end

function available_visuals(res::EncodingResult)
    kinds = available_visuals(encoding_map(res))
    presentation = Results.encoding_presentation(res) === nothing ? () : (:presentation_inspector,)
    overlay = :query_overlay in kinds ? (:rank_query_overlay,) : ()
    return (kinds..., overlay..., :hasse, :module_inspector, presentation..., :rank_section, :generalized_rank)
end

function _poset_coordinates_2d(P::ProductOfChainsPoset{2})
    pts = Vector{NTuple{2,Float64}}(undef, nvertices(P))
    idx = 1
    for j in 1:P.sizes[2], i in 1:P.sizes[1]
        pts[idx] = (float(i), float(j))
        idx += 1
    end
    return pts
end

function _poset_coordinates_2d(P::GridPoset{2})
    pts = Vector{NTuple{2,Float64}}(undef, nvertices(P))
    idx = 1
    for y in P.coords[2], x in P.coords[1]
        pts[idx] = (float(x), float(y))
        idx += 1
    end
    return pts
end

function _poset_coordinates_2d(P::ProductPoset)
    n1 = nvertices(P.P1)
    pts = Vector{NTuple{2,Float64}}(undef, nvertices(P))
    for idx in 1:nvertices(P)
        i1 = ((idx - 1) % n1) + 1
        i2 = div(idx - 1, n1) + 1
        pts[idx] = (float(i1), float(i2))
    end
    return pts
end

_poset_coordinates_2d(P::AbstractPoset) = nothing

_has_poset_coordinates_2d(::AbstractPoset) = false
_has_poset_coordinates_2d(::Union{ProductOfChainsPoset{2},GridPoset{2},ProductPoset}) = true

_coordinate_map_visuals(pi::EncodingMap) = if !_has_poset_coordinates_2d(target_poset(pi))
    ()
elseif !_has_poset_coordinates_2d(source_poset(pi))
    (:regions, :region_labels)
else
    (:regions, :region_labels, :pushforward_overlay)
end

function _coordinate_map_spec(pi::EncodingMap, kind::Symbol; kwargs...)
    _ = kwargs
    tgt_pts = _poset_coordinates_2d(target_poset(pi))
    tgt_pts === nothing && throw(ArgumentError("Visualization v1 needs a 2D-embeddable target poset for EncodingMap visuals."))
    if kind === :regions || kind === :region_labels
        counts = zeros(Int, length(tgt_pts))
        for p in region_map(pi)
            counts[p] += 1
        end
        point_layer = PointLayer(tgt_pts, :royalblue, 0.9, 12.0)
        layers = AbstractVisualizationLayer[point_layer]
        if kind === :region_labels
            labels = [string(i, ":", counts[i]) for i in eachindex(counts)]
            push!(layers, _text_layer_from_labels(tgt_pts, labels; color=:black, textsize=10.0))
        end
        bbox = _bbox_from_points(tgt_pts)
        return VisualizationSpec(kind;
                                 title="Finite encoding map",
                                 subtitle="target-region occupancy counts",
                                 layers=layers,
                                 axes=_default_axes_2d(xlabel="target x", ylabel="target y",
                                                       xlimits=bbox === nothing ? nothing : bbox[1],
                                                       ylimits=bbox === nothing ? nothing : bbox[2],
                                                       aspect=:equal),
                                 metadata=(; object=:encoding_map, nsource=nvertices(source_poset(pi)), ntarget=nvertices(target_poset(pi))))
    elseif kind === :pushforward_overlay
        src_pts = _poset_coordinates_2d(source_poset(pi))
        src_pts === nothing && throw(ArgumentError("pushforward_overlay requires a 2D-embeddable source poset."))
        segments = NTuple{4,Float64}[]
        for (q, p) in enumerate(region_map(pi))
            s = src_pts[q]
            t = tgt_pts[p]
            push!(segments, (s[1], s[2], t[1], t[2]))
        end
        bbox = _bbox_from_points(vcat(src_pts, tgt_pts))
        return VisualizationSpec(:pushforward_overlay;
                                 title="Finite map overlay",
                                 subtitle="segments join source vertices to their targets",
                                 layers=AbstractVisualizationLayer[
                                     SegmentLayer(segments, :gray50, 0.6, 1.0),
                                     PointLayer(src_pts, :royalblue, 0.95, 10.0),
                                     PointLayer(tgt_pts, :crimson, 0.95, 10.0),
                                 ],
                                 axes=_default_axes_2d(xlabel="x", ylabel="y",
                                                       xlimits=bbox === nothing ? nothing : bbox[1],
                                                       ylimits=bbox === nothing ? nothing : bbox[2],
                                                       aspect=:equal),
                                 metadata=(; object=:encoding_map, nsource=nvertices(source_poset(pi)), ntarget=nvertices(target_poset(pi))),
                                 legend=_default_legend(visible=true, entries=(; source=:royalblue, target=:crimson, map=:gray50)))
    end
    throw(ArgumentError("Unsupported EncodingMap visualization kind $(kind)."))
end
