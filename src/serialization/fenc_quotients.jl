# Read a sparse quotient presentation on a planar grid.
function _fenc_birth(x,y,sizes)
    a,b = _fringe_nat(x),_fringe_nat(y)
    1<=a<=sizes[1] && 1<=b<=sizes[2] || _encoding_error("birth outside the grid")
    return (a,b)
end
function _fenc_quotient(io,F,sizes)
    births, relations = _Cell[], _Cell[]
    for _ in 1:_fenc_count(io,"generators")
        x,y = _fenc_tokens(_fenc_record(io),2)
        push!(births,_fenc_birth(x,y,sizes))
    end
    K = coeff_type(F)
    ptr, rows, vals = [1], Int[], K[]
    terms = Tuple{Int,K}[]
    for _ in 1:_fenc_count(io,"relations")
        x,y,n = _fenc_tokens(_fenc_record(io),3)
        p = _fenc_birth(x,y,sizes)
        push!(relations,p)
        empty!(terms)
        for _ in 1:_fringe_nat(n)
            index,c = _fenc_tokens(_fenc_record(io),2)
            i = _fringe_nat(index)
            1<=i<=length(births) || _encoding_error("unknown generator $i")
            _cell_leq(births[i],p) || _encoding_error("generator $i is born after its relation")
            v = _fringe_scalar(F,c)
            iszero(v) && _encoding_error("a relation term vanishes in the field")
            push!(terms,(i,v))
        end
        sort!(terms;by=first)
        prior = 0
        for (i,v) in terms
            i==prior && _encoding_error("repeated generator in relation")
            push!(rows,i)
            push!(vals,v)
            prior=i
        end
        push!(ptr,length(rows)+1)
    end
    A = SparseMatrixCSC(length(births),length(relations),ptr,rows,vals)
    return _QuotientPresentation(births,relations,A)
end
