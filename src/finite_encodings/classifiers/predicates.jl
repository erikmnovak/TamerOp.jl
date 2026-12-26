# Give an irrational endpoint its own variable. Its minimal polynomial and
# an isolating interval determine the selected root even at a closed face.
_smt_number(n) = n < 0 ? "(- $(-n).0)" : "$n.0"
_smt_bound(io, name, x::QQ) =
    "(/ $(_smt_number(numerator(x))) $(denominator(x)).0)"

function _smt_bound(io, name, x::AlgebraicReal)
    Nemo.is_rational(x.value) && return _smt_bound(io, name, QQ(x))
    p, roots, i = _coordinate_root_data(x)
    print(io, "(declare-const $name Real)(assert (= 0.0 (+")
    for k in 0:Nemo.degree(p)
        c = Nemo.coeff(p, k)
        iszero(c) || print(io, " (* $(_smt_number(c)) (^ $name $k))")
    end
    print(io, ")))")
    lo,hi = _isolate_root(x,roots,i)
    l, h = _smt_bound(io, name, lo), _smt_bound(io, name, hi)
    print(io, "(assert (< $l $name))(assert (< $name $h))")
    return name
end

function _isolate_root(x,roots,i)
    scale = big(2)
    while true
        k = floor(BigInt, x * scale)
        lo, hi = k // scale, (k+1) // scale
        if (i == 1 || AlgebraicReal(roots[i-1]) <= lo) &&
           (i == length(roots) || AlgebraicReal(roots[i+1]) >= hi)
            return lo,hi
        end
        scale *= scale
    end
end

function _interval_constraints(source)
    io = IOBuffer()
    for (i, a) in enumerate(source)
        for (side, bound, op) in (("l", a.lower, a.left_closed ? ">=" : ">"),
                                  ("u", a.upper, a.right_closed ? "<=" : "<"))
            bound === nothing && continue
            value = _smt_bound(io, "$side$i", bound)
            print(io, "(assert ($op x$i $value))(assert ($op y$i $value))")
        end
    end
    return String(take!(io))
end
