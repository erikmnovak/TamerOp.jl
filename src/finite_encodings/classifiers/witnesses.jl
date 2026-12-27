# Read an exact point from a polynomial fiber. The solver accepts only
# declarations and formulas built from the validated expression trees.
const _Z3Ptr = Ptr{Cvoid}

function _model_numeral(ctx,v)
    s = ccall((:Z3_get_numeral_string,libz3),Cstring,(_Z3Ptr,_Z3Ptr),ctx,v)
    s == C_NULL && _unsupported("no exact numeral in the polynomial model")
    return unsafe_string(s)
end

function _model_coordinate(ctx,model,i)
    key = ccall((:Z3_mk_string_symbol,libz3),_Z3Ptr,(_Z3Ptr,Cstring),ctx,"x$i")
    sort = ccall((:Z3_mk_real_sort,libz3),_Z3Ptr,(_Z3Ptr,),ctx)
    x = ccall((:Z3_mk_const,libz3),_Z3Ptr,(_Z3Ptr,_Z3Ptr,_Z3Ptr),ctx,key,sort)
    out = Ref{_Z3Ptr}(C_NULL)
    ok = ccall((:Z3_model_eval,libz3),Cuchar,(_Z3Ptr,_Z3Ptr,_Z3Ptr,Cuchar,Ref{_Z3Ptr}),
               ctx,model,x,1,out)
    ok != 0 && out[] != C_NULL || _unsupported("no value for coordinate $i")
    v = out[]
    if iszero(ccall((:Z3_is_algebraic_number,libz3),Cuchar,(_Z3Ptr,_Z3Ptr),ctx,v))
        numeral = _model_numeral(ctx,v)
        return occursin('/', numeral) ? string_to_rational(numeral) : QQ(parse(BigInt,numeral))
    end
    # Algebraic model values give a polynomial and a one-based index in
    # its real roots. A decimal approximation could leave a singleton.
    p = ccall((:Z3_algebraic_get_poly,libz3),_Z3Ptr,(_Z3Ptr,_Z3Ptr),ctx,v)
    p == C_NULL && _unsupported("missing polynomial for coordinate $i")
    ccall((:Z3_ast_vector_inc_ref,libz3),Cvoid,(_Z3Ptr,_Z3Ptr),ctx,p)
    try
        n = Int(ccall((:Z3_ast_vector_size,libz3),Cuint,(_Z3Ptr,_Z3Ptr),ctx,p))
        coeffs = map(0:n-1) do j
            a = ccall((:Z3_ast_vector_get,libz3),_Z3Ptr,(_Z3Ptr,_Z3Ptr,Cuint),ctx,p,j)
            parse(BigInt,_model_numeral(ctx,a))
        end
        k = Int(ccall((:Z3_algebraic_get_i,libz3),Cuint,(_Z3Ptr,_Z3Ptr),ctx,v))
        roots = _coordinate_roots(_COORDINATE_POLYNOMIAL_RING(coeffs))
        1 <= k <= length(roots) || _unsupported("invalid real root index in the polynomial model")
        return AlgebraicReal(roots[k])
    finally
        ccall((:Z3_ast_vector_dec_ref,libz3),Cvoid,(_Z3Ptr,_Z3Ptr),ctx,p)
    end
end

function _polynomial_point(source,exprs,condition)
    n = length(source)
    input = _fringe_declarations(n,exprs;set_logic=false) *
            _interval_constraints(source) * "(assert $condition)"
    return _fringe_solver() do ctx
        logic = ccall((:Z3_mk_string_symbol,libz3),_Z3Ptr,(_Z3Ptr,Cstring),ctx,"QF_NRA")
        solver = ccall((:Z3_mk_solver_for_logic,libz3),_Z3Ptr,(_Z3Ptr,_Z3Ptr),ctx,logic)
        solver == C_NULL && _unsupported("no solver for polynomial fibers")
        ccall((:Z3_solver_inc_ref,libz3),Cvoid,(_Z3Ptr,_Z3Ptr),ctx,solver)
        try
            ccall((:Z3_solver_from_string,libz3),Cvoid,(_Z3Ptr,_Z3Ptr,Cstring),ctx,solver,input)
            iszero(ccall((:Z3_get_error_code,libz3),Cint,(_Z3Ptr,),ctx)) ||
                _unsupported("Z3 could not read the fiber conditions")
            result = ccall((:Z3_solver_check,libz3),Cint,(_Z3Ptr,_Z3Ptr),ctx,solver)
            result == -1 && return nothing
            result == 1 || _unsupported("Z3 could not decide the fiber conditions")
            model = ccall((:Z3_solver_get_model,libz3),_Z3Ptr,(_Z3Ptr,_Z3Ptr),ctx,solver)
            model == C_NULL && _unsupported("missing polynomial model")
            ccall((:Z3_model_inc_ref,libz3),Cvoid,(_Z3Ptr,_Z3Ptr),ctx,model)
            try
                return ntuple(i -> _model_coordinate(ctx,model,i),n)
            finally
                ccall((:Z3_model_dec_ref,libz3),Cvoid,(_Z3Ptr,_Z3Ptr),ctx,model)
            end
        finally
            ccall((:Z3_solver_dec_ref,libz3),Cvoid,(_Z3Ptr,_Z3Ptr),ctx,solver)
        end
    end
end
