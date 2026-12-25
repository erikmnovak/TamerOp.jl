# Interpret the sparse graded maps using the same lazy homology computation
# and exact grid classifier as the rest of the ingestion pipeline.

function _scc_degree(S, degree)
    if degree === nothing
        length(S.ranks) == 2 && return 0
        length(S.ranks) == 3 && S.ranks[1] == 0 && return 1
        throw(ArgumentError("encode: specify degree=k for an SCC2020 chain complex. The final block has degree 0."))
    end
    0 <= degree < length(S.ranks) || throw(ArgumentError("encode: SCC2020 degree $degree is out of range"))
    return Int(degree)
end

function _scc_axes(S::Serialization.SCC2020{N}, max_regions) where {N}
    coords = ntuple(N) do i
        axis = sort!(unique!(QQ[g[i] for block in S.grades for g in block]))
        # The zero complex has a constant zero module and no critical grade.
        isempty(axis) ? QQ[0] : axis
    end
    total = prod(length, coords; init=big(1))
    total <= typemax(Int) || throw(ArgumentError("encode: SCC2020 grid has $total labels, exceeding the Int range"))
    max_regions === nothing || total <= max_regions ||
        throw(ArgumentError("encode: SCC2020 grid has $total labels, exceeding max_regions=$max_regions"))
    return coords
end

function _scc_chain(S, coords, degree)
    grades = copy.(S.grades)
    boundaries = S.boundaries
    if Serialization.scc_grades(S; degree=0) === nothing
        degree == 0 && throw(ArgumentError("encode: degree 0 requires the omitted final SCC2020 grades"))
        # For H_1 we only need the kernel of the outgoing columns. Embed
        # their target in a constant space on the grid. Removing unused
        # rows preserves that kernel, even for a very large terminal rank.
        B = first(boundaries)
        rows = sort!(unique(rowvals(B)))
        indices = [searchsortedfirst(rows, r) for r in rowvals(B)]
        boundaries = copy(boundaries)
        boundaries[1] = SparseMatrixCSC(length(rows), size(B, 2), copy(B.colptr), indices, copy(nonzeros(B)))
        grades[1] = fill(first.(coords), length(rows))
    end
    return grades, boundaries
end

"""
    encode(S::SCC2020; degree=nothing, classifier=:grid, contractions=nothing,
           max_cells=250_000, max_regions=nothing, output=:result, cache=:auto)

For a planar presentation, `classifier=:joins`, `:cuts` or `:collapse` covers the whole
plane with a quotient diagram. These choices limit expansion to 10,000 labels
by default. The default `:grid` represents the window starting at the least
coordinate of each axis. In the presentation degree it also retains
the planar quotient for queries in the original generators.

With `classifier=:collapse`, supply `contractions` as triples such as
`(:x, 2:4, 1:3)`. Each triple contracts the steps in its direction inside
the inclusive rectangle of cell indices. The first cell precedes the
first threshold. The reader and constructor use the same checks and
`max_cells` limit for contractions requiring a full grid traversal.

Encode the homology of a graded complex read by `read_scc`. The last block
has degree zero. For ranks `r g 0` the default is degree one and for `r g`
it is degree zero. Both give the cokernel of the relation matrix. Otherwise
supply the degree. Computing degree zero requires the final grades.

The exact grid uses every distinct coordinate in the file. `max_regions`
bounds the product of the axis lengths. `rank_map(enc, x, y)` can query
two points without building the full module. `dimensions(enc)` visits the
grid and `encoding_module(enc)` materializes the structure maps as well.
`output=:raw` computes the finite fringe and returns `(P, H, pi)`.
"""
function encode(S::Serialization.SCC2020; classifier::Symbol=:grid, degree::Union{Nothing,Integer}=nothing,
                contractions=nothing, max_cells=FiniteEncodings._DEFAULT_MAX_CELLS,
                max_regions::Union{Nothing,Integer}=nothing, output::Symbol=:result, cache=:auto)
    normalized = _normalize_encoding_output(output)
    sc = _resolve_workflow_session_cache(cache)
    Serialization.check_scc(S; throw=true)
    k = _scc_degree(S, degree)
    if classifier !== :grid
        k == _scc_degree(S, nothing) ||
            throw(ArgumentError("encode: the quotient must use the presentation degree"))
        doc = FiniteEncodings._encoding_call(() -> FiniteEncodings._from_scc(S, classifier; contractions, max_cells))
        return encode(doc; max_regions=something(max_regions, 10_000), output, cache=sc)
    end
    contractions === nothing || throw(ArgumentError("encode: contractions require classifier=:collapse"))
    coords = _scc_axes(S, max_regions)
    grades, boundaries = _scc_chain(S, coords, k)
    orientation = ntuple(_ -> 1, length(coords))
    P = _poset_from_axes_cached(coords, orientation; cache=_workflow_encoding_cache(sc))
    pi = _compile_encoding_cached(P, GridEncodingMap(P, coords), sc)
    # In the presentation degree the kernel is the full generator space.
    # Use the same quotient bases before and after saving the window.
    M = if length(coords) == 2 && k+2 == length(grades) &&
           (k == 0 || (k == 1 && S.ranks[1] == 0))
        q = FiniteEncodings._QuotientPresentation(_birth_indices(grades[k+1],coords,orientation),
                                        _birth_indices(grades[k+2],coords,orientation),
                                        dropzeros!(copy(boundaries[k+1])))
        FiniteEncodings._window_quotient(pi.pi,S.field,q,max_regions)
    else
        L = _lazy_cochain_complex_from_grades_and_boundaries(grades, boundaries, P, coords; field=S.field)
        _lazy_encoded_module_from_lazy(L, k)
    end
    opts = EncodingOptions(; backend=:data, field=S.field, max_regions)
    enc = EncodingResult(P, M, pi; presentation=S, opts)
    return normalized === :raw ? (P, fringe_presentation(enc), pi) : enc
end
