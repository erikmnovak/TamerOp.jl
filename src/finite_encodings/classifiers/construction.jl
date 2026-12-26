# The source of a table is either the finite grading order or the grid
# determined by the cuts. Each intermediate target inherits its order from
# the preceding map. Empty fibers still count towards the next table's size.
function _check_assignments!(source, order, assignments, generated)
    Q = source
    for i in eachindex(assignments)
        final = i == lastindex(assignments)
        T = final ? order : _sparse_order(length(assignments[i+1]))
        generate = !final || generated
        _project_assignment!(T, Q, assignments[i], generate)
        generate && _fringe_acyclic(T)
        Q = T
    end
end

# Resolve a classifier from its mathematical parts. Strict evaluation
# also checks monotonicity, coverage and the induced order. A quotient
# supplies the image index later, once its relations are known.
function _build_classifier(domain, parameters, source, target, declared, classifier;
        axes=_CutAxis[], assignments=_Assignment[], cases=_RegionCase[],
        contractions=_Contraction[], generated=false, strict=true)
    finite = domain === :finite
    allowed = if finite
        target === :source && classifier === :identity ||
            target === :declared && classifier === :table
    elseif target === :declared
        classifier === :cuts || classifier === :regions && all(a -> !a.integer, source)
    elseif target === :cells
        classifier === :cuts
    else
        target === :image && classifier in (:joins, :collapse) && length(source) == 2
    end
    allowed || _encoding_error("incompatible source, target and classifier")
    cells = if finite
        source
    elseif classifier !== :regions
        length(axes) == length(source) || _encoding_error("expected one axis per parameter")
        _product_order([a.size for a in axes])
    end
    order = target in (:source, :cells) ? cells : declared
    if target === :declared
        order === nothing && _encoding_error("missing declared target order")
        if classifier === :regions
            if strict
                _project_regions!(order, source, [c.predicate for c in cases],
                                  [c.label for c in cases], generated)
                generated && _fringe_acyclic(order)
            end
        else
            !isempty(assignments) && length(first(assignments)) == cells.n ||
                _encoding_error("expected $(cells.n) entries in labels")
            strict && _check_assignments!(cells, order, assignments, generated)
        end
    end
    names = order === nothing || order.labels === nothing ? String[] :
        _finite_grades(order, 1:order.n)
    return (; domain, parameters, source, target, order, names, classifier, axes,
            assignments, cases, contractions, validated=strict)
end
