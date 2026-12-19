# Lists in a Fringe document. Keep a selection and its multiplicity together
# so a repeated range cycles through its members in file order.
function _fringe_list(line, key)
    words = _fringe_words(line, key)
    isempty(words) && return words
    startswith(first(words), "(") || return words
    s = join(words, ' ')
    m = match(r"\A\(([^()]*)\)\z", s)
    m === nothing && _fringe_error("expected one parenthesized list after '$key'")
    return String.(split(m[1]))
end

struct _FringeItem
    name::String
    selection::Union{Nothing,UnitRange{Int}}
    copies::Int
end
struct _FringeList <: AbstractVector{String}
    items::Vector{_FringeItem}
    ends::Vector{Int}
end
Base.size(xs::_FringeList) = (isempty(xs.ends) ? 0 : last(xs.ends),)
Base.IndexStyle(::Type{_FringeList}) = IndexLinear()
function Base.getindex(xs::_FringeList, i::Int)
    @boundscheck checkbounds(xs, i)
    k = searchsortedfirst(xs.ends, i)
    item = xs.items[k]
    r = item.selection
    r === nothing && return item.name
    offset = i - (k == 1 ? 0 : xs.ends[k-1])
    return string(item.name, '_', r[mod1(offset, length(r))])
end

function _fringe_span(s, n)
    parts = split(s, "..")
    length(parts) == 2 || _fringe_error("expected an inclusive range, found '$s'")
    a, b = _fringe_nat.(parts)
    1 <= a <= b <= n || _fringe_error("invalid range '$s' for $n vertices")
    return a:b
end

function _fringe_assignments(line, key, families, n)
    words = _fringe_list(line, key)
    all(_fringe_name, words) && return words
    items = _FringeItem[]
    ends = Int[]
    total = 0
    for w in words
        m = match(r"\A([A-Za-z_][A-Za-z_0-9]*)(?:\[(\*|[0-9]+(?:\.\.[0-9]+)?)\])?(?:\*([0-9]+))?\z", w)
        m === nothing && _fringe_error("invalid $key assignment '$w'")
        name, sel, count = m.captures
        _fringe_name(name) || _fringe_error("invalid name '$name'")
        copies = count === nothing ? 1 : _fringe_nat(count)
        copies > 0 || _fringe_error("multiplicity must be positive")
        range = nothing
        if sel !== nothing
            haskey(families, name) || _fringe_error("undefined family '$name'")
            if sel == "*"
                range = 1:n
            elseif occursin("..", sel)
                range = _fringe_span(sel, n)
            else
                i = _fringe_nat(sel)
                1 <= i <= n || _fringe_error("index $i outside 1..$n")
                range = i:i
            end
        end
        width = range === nothing ? 1 : length(range)
        total + widen(copies)*width <= typemax(Int) ||
            _fringe_unsupported("$key length exceeds the supported index range")
        total += copies*width
        push!(items, _FringeItem(name, range, copies))
        push!(ends, total)
    end
    return _FringeList(items, ends)
end

function _fringe_write_list(io, key, xs, n)
    print(io, key)
    if xs isa _FringeList
        for item in xs.items
            print(io, ' ', item.name)
            r = item.selection
            if r !== nothing
                sel = r == (1:n) ? "*" : length(r) == 1 ? string(first(r)) :
                    string(first(r), "..", last(r))
                print(io, '[', sel, ']')
            end
            item.copies == 1 || print(io, '*', item.copies)
        end
    else
        for name in xs
            print(io, ' ', name)
        end
    end
    println(io)
end
