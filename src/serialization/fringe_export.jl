# Convert native presentations to the same documents the file reader checks.
function _fringe_export_field(F)
    F isa Union{QQField,PrimeField} ||
        _fringe_unsupported("the Fringe coefficient field must be Q or Fp")
    return F
end

# Recognize structure without constructing a second rectangular matrix.
# Sparse input can contain stored zeros. Only actual nonzeros count.
function _fringe_export_matrix(A::AbstractMatrix{K}, storage) where K
    m, n = size(A)
    d = min(m,n)
    if A isa Diagonal
        values = A.diag
        count_nz = count(!iszero, values)
    else
        _fringe_check_matrix(A)
        # An identity already has its canonical form. For a constant
        # matrix one stored coefficient suffices to check equality.
        A isa _FringeMatrix && A.form === :identity && d > 0 && return A, storage
        values = A isa SparseMatrixCSC ? nonzeros(A) : A isa _FringeMatrix ? A.values : A
        count_nz = _fringe_nnz(A)
    end
    if count_nz == 0
        B = _FringeMatrix((m,n), :constant, K[zero(K)])
    elseif count_nz == widen(m)*n && (m != 1 || n != 1 || !isone(A[1,1])) &&
           all(==(A[1,1]), values)
        B = _FringeMatrix((m,n), :constant, K[A[1,1]])
    elseif count_nz <= d && (A isa Diagonal || count(i -> !iszero(A[i,i]), 1:d) == count_nz)
        # A very sparse diagonal costs more to spell out than its triples.
        if storage === :auto && (2*ndigits(d)+3)*widen(count_nz) < d
            storage = :sparse
        end
        B = if m == n == count_nz && all(i -> isone(A[i,i]), 1:d)
            _FringeMatrix((m,n), :identity, K[one(K)])
        else
            _FringeMatrix((m,n), :diagonal, K[A[i,i] for i in 1:d])
        end
    else
        # A triple has two indices in addition to the coefficient.
        form = 3*widen(count_nz) <= widen(m)*n ? :sparse : :dense
        return A, storage === :auto ? form : storage
    end
    return B, storage
end

# Each reference is a region name and optionally the index in its family.
# Form consecutive selections first, then count copies of the same selection.
function _fringe_export_list(refs)
    items = _FringeItem[]
    ends = Int[]
    i = 1
    while i <= length(refs)
        name, index = refs[i]
        j = i
        if index != 0
            while j < length(refs) && refs[j+1] == (name, index+j+1-i)
                j += 1
            end
        end
        span = index == 0 ? nothing : (index:index+j-i)
        # Consume complete copies before extending the next range. For
        # instance 1,2,1,2,3 starts with two copies of 1..2.
        width = j-i+1
        next = j+1
        while next+width-1 <= length(refs) &&
              view(refs,i:j) == view(refs,next:next+width-1)
            next += width
        end
        push!(items, _FringeItem(name, span, div(next-i, width)))
        push!(ends, next-1)
        i = next
    end
    return _FringeList(items, ends)
end

# A translation along a free coordinate does not change its region.
function _fringe_lattice_list!(defs, summands, n, prefix, op)
    names = Dict{String,String}()
    refs = Tuple{String,Int}[]
    for s in summands
        length(s.tau.coords) == s.tau.n == n || _fringe_error("invalid face dimension")
        bounds = (s.tau.coords[i] ? "*" : string(s.b[i]) for i in 1:n)
        formula = string(op, '(', join(bounds, ", "), ')')
        name = get!(names, formula) do
            id = string(prefix, length(names)+1)
            push!(defs, id => formula)
            id
        end
        push!(refs, (name, 0))
    end
    return _fringe_export_list(refs)
end

function write_fringe(dest::Union{IO,AbstractString}, f::Flange; storage::Symbol=:auto)
    F = _fringe_export_field(f.field)
    f.n > 0 || _fringe_unsupported("lattice grades require at least one coordinate")
    params = String["x$i" for i in 1:f.n]
    defs = Pair{String,String}[]
    cols = _fringe_lattice_list!(defs, f.flats, f.n, "F", "flat")
    rows = _fringe_lattice_list!(defs, f.injectives, f.n, "E", "injective")
    A, form = _fringe_export_matrix(f.phi, storage)
    doc = FringeDocument(F, :lattice, params, nothing, :Flange, defs, _FringeFamily[], cols, rows, A)
    return write_fringe(dest, doc; storage=form)
end

# Signed axis sizes in native order (the first axis varies fastest).
function _fringe_relation_records(edges)
    sorted = sort!(collect(edges); by=e -> (e[2]-e[1], e[1]))
    records = String[]
    i = 1
    while i <= length(sorted)
        a, b = sorted[i]
        j = i
        while j < length(sorted) && sorted[j+1] == (a+j+1-i, b+j+1-i)
            j += 1
        end
        if j == i
            push!(records, "$a $b")
        elseif b == a+1
            push!(records, "chain $a..$(b+j-i)")
        else
            push!(records, "pairs $a..$(a+j-i) $b..$(b+j-i)")
        end
        i = j+1
    end
    pushfirst!(records, "relations $(length(records))")
    return records
end

function _fringe_export_order(P)
    n, widths, edges = _order_structure(P)
    if !isnothing(widths) && all(>(0), widths)
        records = length(widths) == 1 ? ["relations chain"] :
                  ["relations grid " * join(reverse(widths), ' ')]
        return _FringeOrder(n, records), edges, length(widths) == 1
    end
    return _FringeOrder(n, _fringe_relation_records(edges)), edges, false
end

# Keep the minimal elements of an upset or the maximal elements of a downset.
# A bad mask must fail here. Taking its closure would change the presentation.
function _fringe_generators(mask, edges, chain, up)
    any(mask) || return Int[]
    if chain
        v = up ? findfirst(mask) : findlast(mask)
        count(mask) == (up ? length(mask)+1-v : v) ||
            _fringe_error(up ? "column is not an upset" : "row is not a downset")
        return [v]
    end
    generators = copy(mask)
    for (a,b) in edges
        source, target = up ? (a,b) : (b,a)
        mask[source] || continue
        mask[target] || _fringe_error(up ? "column is not an upset" : "row is not a downset")
        generators[target] = false
    end
    return findall(generators)
end

function _fringe_finite_list!(defs, families, regions, P, edges, chain, up)
    n = nvertices(P)
    prefix, op = up ? ("U","up") : ("D","down")
    ids = Dict{BitVector,Int}()
    generators = Vector{Int}[]
    full = Bool[]
    refs = Int[]
    for r in regions
        r.P === P && length(r.mask) == n || _fringe_error("region belongs to a different order")
        id = get!(ids, r.mask) do
            push!(generators, _fringe_generators(r.mask, edges, chain, up))
            push!(full, all(r.mask))
            length(generators)
        end
        push!(refs, id)
    end

    # A family defines all n regions even when a selector uses only a few.
    # Bound that expansion by twice the number of distinct principal regions.
    principal = count(g -> length(g) == 1, generators)
    family = principal > 1 && principal >= cld(n, 2)
    if family
        push!(families, _FringeFamily(prefix, "i", "$op(i)"))
    end
    names = Tuple{String,Int}[]
    for (id, gens) in enumerate(generators)
        if family && length(gens) == 1
            push!(names, (prefix, only(gens)))
        else
            name = string(prefix, id)
            formula = isempty(gens) ? "false" : full[id] ? "true" :
                      string(op, '(', join(gens, ", "), ')')
            push!(defs, name => formula)
            push!(names, (name, 0))
        end
    end
    return _fringe_export_list(names[refs])
end

function write_fringe(dest::Union{IO,AbstractString}, H::FringeModule; storage::Symbol=:auto)
    doc, form = _finite_fringe_document(H, storage)
    return write_fringe(dest, doc; storage=form)
end

function _finite_fringe_document(H, storage)
    F = _fringe_export_field(H.field)
    order, edges, chain = _fringe_export_order(H.P)
    defs = Pair{String,String}[]
    families = _FringeFamily[]
    cols = _fringe_finite_list!(defs, families, H.U, H.P, edges, chain, true)
    rows = _fringe_finite_list!(defs, families, H.D, H.P, edges, chain, false)
    A, form = _fringe_export_matrix(H.phi, storage)
    doc = FringeDocument(F, :finite, String[], order, :Finite, defs, families, cols, rows, A)
    return doc, form
end
