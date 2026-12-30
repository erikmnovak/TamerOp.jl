# spectral_sequences.jl -- double complexes and spectral sequence computations

"""
SpectralSequences: double-complex and page computations.

This submodule is intended to hold:
- Tor bicomplex constructions
- spectral sequence pages and differentials
- convergence and comparison utilities
"""
module SpectralSequences
    import ..DerivedFunctors: provenance
    using LinearAlgebra
    using SparseArrays

    using ...CoreModules: ResolutionCache, DoubleComplexPayload, _resolution_key3, _resolution_key5
    using ...Options: ResolutionOptions
    using ...Modules: PModule
    using ...FiniteFringe: _check_opposite_poset
    using ...ChainComplexes
    import ...ChainComplexes: spectral_sequence_summary, convergence_page
    using ...IndicatorResolutions: upset_resolution, downset_resolution
    using ...IndicatorTypes: UpsetPresentation, DownsetCopresentation

    import ..HomExtEngine: _hom_bicomplex, _indicator_resolution_is_complete
    import ..Resolutions: ProjectiveResolution, projective_resolution, _complete_projective_resolution, _resolution_is_complete
    import ..ExtTorSpaces: _tensor_grid!
    import ..DerivedFunctors: page_dimensions, double_complex_summary, wrapped_spectral_sequence,
                               check_ext_spectral_sequence, check_tor_spectral_sequence,
                               _derived_validation_report, _throw_invalid_derived_functor

    # A budget specifies the complex, independently of how it will be used.
    # Keep the completion certificate with that complex, even for a raw request.
    function _resolved_bicomplex(prepare, left, right, cache, table, key, certify)
        if cache !== nothing
            entry = lock(cache.lock) do
                get(table, key, nothing)
            end
            if entry !== nothing && entry.left === left && entry.right === right
                certify && !entry.complete && _incomplete_resolution()
                return entry.value
            end
        end
        complete, assemble = prepare(certify || cache !== nothing)
        certify && !complete && _incomplete_resolution()
        DC = assemble()
        if cache !== nothing
            entry = DoubleComplexPayload(left, right, DC, complete)
            lock(cache.lock) do
                table[key] = entry
            end
        end
        return DC
    end

    _incomplete_resolution() = throw(ArgumentError(
        "Resolution budget truncates an unfinished resolution. Increase or omit the lengths, " *
        "or use spectral_sequence on the explicitly truncated double complex."))

    function _resolution_budget(len)
        len === nothing && return -1
        len isa Int && len >= 0 || throw(ArgumentError("Resolution lengths must be nonnegative integers or nothing."))
        Base.Checked.checked_add(len, 1) # the terms include degree zero
        return len
    end

    function _ext_bicomplex(M, N, maxlen, threads, cache; certify)
        key = _resolution_key3(M, N, _resolution_budget(maxlen))
        table = cache === nothing ? nothing : cache.ext_doublecomplex
        return _resolved_bicomplex(M, N, cache, table, key, certify) do check
            up = upset_resolution(M; maxlen, threads)
            down = downset_resolution(N; maxlen, threads)
            complete = check && _indicator_resolution_is_complete(up) && _indicator_resolution_is_complete(down)
            F, dF = up
            E, dE = down
            return complete, () -> ExtDoubleComplex(F, dF, E, dE; threads)
        end
    end

    """
        ExtDoubleComplex(M, N; maxlen=nothing) -> ChainComplexes.DoubleComplex{K}

    Build the bounded double complex C^{a,b} = Hom(F_a, E^b) where:
    - F is an upset resolution of M,
    - E is a downset resolution of N.

    If maxlen is nothing, each resolution is computed until it terminates,
    and the total cohomology computes Ext^*(M,N).

    An explicit maxlen constructs an actual truncated bicomplex. Its boundary
    cohomology can differ from Ext; use `ExtSpectralSequence` when a certified
    Ext abutment is required.

    Cheap-first workflow
    - Start with `double_complex_summary(DC)` or `ChainComplexes.bicomplex_summary(DC)`.
    - Ask for the actual differentials only when you need chain-level bicomplex
      data.
    """
    function ExtDoubleComplex(M::PModule{K}, N::PModule{K};
                              maxlen::Union{Nothing,Int}=nothing,
                              threads::Bool = (Threads.nthreads() > 1),
                              cache::Union{Nothing,ResolutionCache}=nothing) where {K}
        return _ext_bicomplex(M, N, maxlen, threads, cache; certify=false)
    end

    """
        ExtDoubleComplex(F, dF, E, dE; threads, cache=nothing) -> ChainComplexes.DoubleComplex{K}

    Low-level constructor of the Hom bicomplex from supplied indicator terms
    and coefficient differentials. It describes that actual bicomplex. An Ext
    interpretation additionally requires valid resolutions and acyclicity
    hypotheses (in particular, projective first terms and injective second
    terms suffice). Arbitrary upset/downset indicators need not be projective
    or injective. The `PModule` overload builds principal indicator resolutions.

    With a shared cache, changing either differential or the order or supports
    of the summands gives a separate result. Treat cached complexes as read-only.
    """
    function ExtDoubleComplex(F::AbstractVector{<:UpsetPresentation{K}},
                              dF::Vector{SparseMatrixCSC{K,Int}},
                              E::AbstractVector{<:DownsetCopresentation{K}},
                              dE::Vector{SparseMatrixCSC{K,Int}};
                              threads::Bool = (Threads.nthreads() > 1),
                              cache::Union{Nothing,ResolutionCache}=nothing) where {K}
        return _hom_bicomplex(F, dF, E, dE; threads, cache)
    end

    """
        ExtSpectralSequence(M, N; first=:vertical, maxlen=nothing) -> ChainComplexes.SpectralSequence{K}

    Compute the spectral sequence associated to the Ext bicomplex Hom(F_a, E^b).

    - first=:vertical uses vertical cohomology first (E1^{a,b} = H^b of columns).
    - first=:horizontal uses horizontal cohomology first.

    Both resolutions must terminate within maxlen. An insufficient explicit
    budget throws `ArgumentError`; omitting it builds complete resolutions.
    For pages of an explicitly truncated bicomplex, use `ExtDoubleComplex`
    followed by `ChainComplexes.spectral_sequence`.

    The abutment is Ext in `Rep_k(P)` for the finite input poset. The raw
    `SpectralSequence` retains the bicomplex but not `P`, the modules, or an
    ambient encoding. Its provenance therefore reports no retained base poset.

    By default the object includes E1, d1, E2, Einf and dim H^*(Tot).
    Pass `page=r` to compute just the dimensions on that page. Use
    `output=:terms` or `:differentials` for explicit data on that page,
    or `output=:full` for the full sequence. The default page is 2.

    Cheap-first workflow
    - Start with `spectral_sequence_summary(ss)`, `page_dimensions(ss, 2)`, and
      `ChainComplexes.convergence_page(ss)`.
    - Ask for `ChainComplexes.page_terms(ss, r)` only when you need explicit
      `SubquotientData` terms.

    Example
    -------
    A typical exploration pattern is:
    1. build `ss = ExtSpectralSequence(M, N; maxlen=2)`,
    2. inspect `spectral_sequence_summary(ss)`,
    3. inspect `page_dimensions(ss, 2)`,
    4. inspect `ChainComplexes.term_dims(ss, t)` or `ChainComplexes.convergence_page(ss)`,
    5. only then ask for `ChainComplexes.page_terms(ss, 2)` if explicit page
       terms are needed.
    """
    function ExtSpectralSequence(M::PModule{K}, N::PModule{K};
                                first::Symbol=:vertical,
                                page::Union{Nothing,Int,Symbol}=nothing,
                                output::Symbol=page === nothing ? :full : :dims,
                                maxlen::Union{Nothing,Int}=nothing,
                                threads::Bool = (Threads.nthreads() > 1),
                                cache::Union{Nothing,ResolutionCache}=nothing) where {K}
        return ChainComplexes._ss_request(first, page, output) do
            _ext_bicomplex(M, N, maxlen, threads, cache; certify=true)
        end
    end

    # ----------------------------------------------------------------------
    # Tor bicomplex / spectral sequence helpers
    # ----------------------------------------------------------------------

    """
        TorDoubleComplex(Rop, L; maxlen=nothing, maxlenR=nothing, maxlenL=nothing)

    Build the tensor double complex of projective resolutions of:

    - a projective resolution of Rop as a P^op-module (right module),
    - a projective resolution of L as a P-module (left module).

    Conventions and indexing:

    The underlying (homological) bicomplex is
        C_{a,b} = P_a(Rop) otimes Q_b(L),  a,b >= 0,

    with horizontal differential induced by d_P and vertical differential induced by d_Q.

    We return it as a `ChainComplexes.DoubleComplex` in *cochain* bidegrees (A,B) = (-a,-b),
    so that the total cohomology satisfies
        H^t(Tot(C)) = Tor_{-t}(Rop, L).

    Sign convention:

    `ChainComplexes.total_complex` forms the total differential as dv + dh, so we must build dv and dh
    so that dv*dh + dh*dv = 0. We use the standard Koszul sign on the vertical differential:
        dv = (-1)^a * (id otimes d_Q).

    Keyword arguments:
    - maxlen: if set, both resolutions are built/padded to this length (override with maxlenR/maxlenL).
    - maxlenR: length for the Rop resolution.
    - maxlenL: length for the L resolution.

    Omitted lengths compute complete resolutions and stop at their natural length.
    Explicit lengths construct the actual truncated bicomplex, whose boundary
    homology need not equal Tor. `TorSpectralSequence` checks completion before
    advertising a Tor abutment.
    """
    function TorDoubleComplex(Rop::PModule, L::PModule;
        maxlen=nothing,
        maxlenR=nothing,
        maxlenL=nothing,
        threads::Bool = (Threads.nthreads() > 1),
        cache::Union{Nothing,ResolutionCache}=nothing,
    )
        return _tor_bicomplex(Rop, L, maxlen, maxlenR, maxlenL, threads, cache; certify=false)
    end

    function _tor_bicomplex(Rop, L, maxlen, maxlenR, maxlenL, threads, cache; certify)
        _check_opposite_poset(L.Q, Rop.Q)
        Rop.field == L.field || throw(ArgumentError("Tor bicomplexes require the same coefficient field."))
        _resolution_budget(maxlen)
        lenR = maxlenR === nothing ? maxlen : maxlenR
        lenL = maxlenL === nothing ? maxlen : maxlenL
        key = _resolution_key5(Rop, L, _resolution_budget(lenR), _resolution_budget(lenL))
        table = cache === nothing ? nothing : cache.tor_doublecomplex
        return _resolved_bicomplex(Rop, L, cache, table, key, certify) do check
            resR = _tor_resolution(Rop, lenR; threads, cache)
            resL = _tor_resolution(L, lenL; threads, cache)
            complete = check && _resolution_is_complete(resR) && _resolution_is_complete(resL)
            return complete, () -> _tor_double_complex_from_resolutions(resR, resL; threads)
        end
    end

    _tor_resolution(M, len; threads, cache) = len === nothing ?
        _complete_projective_resolution(M; threads, cache) :
        projective_resolution(M, ResolutionOptions(maxlen=len); threads, cache)

    function _tor_double_complex_from_resolutions(resR::ProjectiveResolution{K},
                                                  resL::ProjectiveResolution{K}; threads::Bool) where {K}
        na, nb = length(resR.gens), length(resL.gens)
        dv = Matrix{SparseMatrixCSC{K,Int}}(undef, na, nb-1)
        dh = Matrix{SparseMatrixCSC{K,Int}}(undef, na-1, nb)
        # Regard the left resolution in cochain degrees -lenL through 0.
        terms = @view resL.Pmods[end:-1:1]
        diffs = @view resL.d_mor[end:-1:1]
        offsets = _tensor_grid!(dv, dh, resR, terms, diffs; threads)
        return ChainComplexes.DoubleComplex{K}(1-na, 0, 1-nb, 0, last.(offsets), dv, dh)
    end

    """
        TorSpectralSequence(Rop, L; maxlen=nothing, maxlenR=nothing, maxlenL=nothing, first=:vertical)

    Return a spectral sequence associated to `TorDoubleComplex(Rop,L)`.
    Both resolutions must terminate within the chosen budgets. Insufficient
    explicit lengths throw `ArgumentError`; omitted lengths compute complete
    resolutions. For pages of a truncated complex, call
    `ChainComplexes.spectral_sequence(TorDoubleComplex(...))` directly.

    By default this wraps a full `ChainComplexes.SpectralSequence` in
    homological degrees. Pass `page=r` to compute just its dimensions.
    With `output=:terms` or `:differentials`, the returned dictionary also
    uses homological bidegrees. The default page for these outputs is 2.

    Internals:
    - Underlying SS is computed on cochain bidegrees (A,B) = (-a,-b).
    - Public indexing uses (a,b) >= 0. The summary lists `total_homology_dims`
      in increasing total degree. Use `wrapped_spectral_sequence` for the
      cochain degrees and total cohomology of the underlying complex.

    The wrapper extends the `ChainComplexes` SS API so you can call:
    - `E_r(ss, r)` / `page(ss,r)` and index the returned page as `pg[a,b]`.
    - `term(ss,r,(a,b))`, `differential(ss,r,(a,b))`, `dr_target`, `dr_source`.
    - `edge_inclusion(ss,(a,b))`, `edge_projection(ss,(a,b))`.
    - `convergence_report(ss)`.

    Note: the abutment is total cohomology of the cochain total complex; interpret it as Tor via
        H^t(Tot) = Tor_{-t}.

    Cheap-first workflow
    - Start with `spectral_sequence_summary(ss)` and `page_dimensions(ss, 2)`.
    - Ask for `ChainComplexes.page_terms(ss, r)` only when you need explicit
      `SubquotientData` terms.
    """
    struct TorSpectralSequence{K} <: ChainComplexes._AbstractSpectralSequence{K}
        ss::ChainComplexes.SpectralSequence{K}
    end

    struct TorSpectralPage{K}
        pg::ChainComplexes.SpectralPage{K}
    end

    # Passing a tuple selects a bidegree. Two integers on the underlying
    # page instead select a matrix entry, whose indices start at one.
    _tor_bidegree(ab::Tuple{Int,Int}) = (-ab[1], -ab[2])
    Base.getindex(P::TorSpectralPage, ab::Tuple{Int,Int}) = P.pg[_tor_bidegree(ab)]
    Base.getindex(P::TorSpectralPage, a::Int, b::Int) = P[(a, b)]

    """
        TorSpectralTermsPage

    A thin wrapper around `ChainComplexes.SpectralTermsPage` that reindexes the
    bidegrees so that `P[(a,b)]` corresponds to the underlying cohomological
    bidegree `(-a,-b)`.

    This mirrors `TorSpectralPage` (dimensions) but for actual `SubquotientData`
    terms (object-level access).
    """
    struct TorSpectralTermsPage{K} <: AbstractMatrix{ChainComplexes.SubquotientData{K}}
        pg::ChainComplexes.SpectralTermsPage{K}
    end

    Base.size(P::TorSpectralTermsPage) = size(P.pg)
    Base.getindex(P::TorSpectralTermsPage, i::Int, j::Int) = P.pg[i, j]
    Base.getindex(P::TorSpectralTermsPage, ab::Tuple{Int,Int}) = P.pg[_tor_bidegree(ab)]

    function ChainComplexes.E_r_terms(TSS::TorSpectralSequence{K}, r::Union{Int,Symbol}) where {K}
        return TorSpectralTermsPage{K}(ChainComplexes.E_r_terms(TSS.ss, r))
    end

    # Convenience: allow `page_terms(TSS, r)` in Tor indexing convention.
    ChainComplexes.page_terms(TSS::TorSpectralSequence, r::Union{Int,Symbol}) = ChainComplexes.E_r_terms(TSS, r)

    ChainComplexes._ss_native(TSS::TorSpectralSequence) = TSS.ss
    ChainComplexes._ss_degree(::TorSpectralSequence, n) = -n

    ChainComplexes.page(TSS::TorSpectralSequence, r::Union{Int,Symbol}) =
        TorSpectralPage(ChainComplexes.page(TSS.ss, r))

    function TorSpectralSequence(Rop::PModule, L::PModule;
                                 maxlen=nothing, maxlenR=nothing, maxlenL=nothing, first::Symbol=:vertical,
                                 page::Union{Nothing,Int,Symbol}=nothing,
                                 output::Symbol=page === nothing ? :full : :dims,
                                 threads::Bool = (Threads.nthreads() > 1),
                                 cache::Union{Nothing,ResolutionCache}=nothing)
        result = ChainComplexes._ss_request(first, page, output, -) do
            _tor_bicomplex(Rop, L, maxlen, maxlenR, maxlenL, threads, cache; certify=true)
        end
        return output === :full ? TorSpectralSequence(result) : result
    end

    page_dimensions(ss::ChainComplexes._AbstractSpectralSequence, r::Union{Int,Symbol}; nonzero_only::Bool=true) =
        ChainComplexes.page_dims_dict(ss, r; nonzero_only)

    page_dimensions(ss::ChainComplexes._AbstractSpectralSequence; page::Union{Int,Symbol}=2, nonzero_only::Bool=true) =
        page_dimensions(ss, page; nonzero_only)

    @inline function spectral_sequence_summary(TSS::TorSpectralSequence)
        info = ChainComplexes._ss_summary(TSS)
        return (; kind=:tor_spectral_sequence, info..., provenance=provenance(TSS),
                indexing=:tor_homological, wrapped_kind=:spectral_sequence,
                p_range=info.first === :vertical ? info.bidegree_ranges.a : info.bidegree_ranges.b,
                total_homology_dims=reverse(TSS.ss.Htot_dims))
    end

    """
        wrapped_spectral_sequence(TSS::TorSpectralSequence)

    Return the underlying `ChainComplexes.SpectralSequence` stored in the Tor
    wrapper.

    Use this only when you need the full chain-complex spectral-sequence
    interface. For routine inspection start with `spectral_sequence_summary(TSS)`
    or `page_dimensions(TSS, page)`.
    """
    @inline wrapped_spectral_sequence(TSS::TorSpectralSequence) = TSS.ss

    function Base.show(io::IO, TSS::TorSpectralSequence)
        d = spectral_sequence_summary(TSS)
        print(io, "TorSpectralSequence(convergence_page=",
              d.convergence_page === nothing ? "not computed" : d.convergence_page,
              ", page2_terms=", count(!iszero, TSS.ss.E2_dims), ")")
    end

    function Base.show(io::IO, ::MIME"text/plain", TSS::TorSpectralSequence)
        d = spectral_sequence_summary(TSS)
        print(io, "TorSpectralSequence",
              "\n  field: ", d.field,
              "\n  index_kind: ", d.indexing,
              "\n  convergence_page: ", d.convergence_page === nothing ? "not computed" : d.convergence_page,
              "\n  convergence_bound: ", d.convergence_bound,
              "\n  e2_nonzero_terms: ", count(!iszero, TSS.ss.E2_dims),
              "\n  total_degree_range: ", repr(d.total_degree_range))
    end

    """
        double_complex_summary(DC) -> NamedTuple

    Cheap summary alias for double complexes arising in the derived-functor
    layer. This delegates to `ChainComplexes.bicomplex_summary`.

    Use this before asking for specific bidegree blocks or differentials when
    you only need an overview of the derived double complex.
    """
    @inline function double_complex_summary(DC::ChainComplexes.DoubleComplex)
        base = ChainComplexes.bicomplex_summary(DC)
        return merge(base, (kind=:derived_double_complex, provenance=provenance(DC)))
    end

    function _check_spectral_sequence(ss, kind, validator, strict)
        issues = String[]
        wrapped_kind = nothing
        page2_nonzero = 0
        try
            info = spectral_sequence_summary(ss)
            wrapped_kind = info.kind
            page2 = page_dimensions(ss, 2)
            page2_nonzero = length(page2)
            lo, hi = info.total_degree_range
            totals = hasproperty(info, :total_homology_dims) ? info.total_homology_dims : info.total_cohomology_dims
            length(totals) == hi - lo + 1 || push!(issues, "Inconsistent total degree range.")
            a, b = info.bidegree_ranges
            all(((i, j),) -> a[1] <= i <= a[2] && b[1] <= j <= b[2], keys(page2)) ||
                push!(issues, "Page 2 lies outside the reported bidegrees.")
            ChainComplexes.diagonal_criterion(ss) || push!(issues, "Limit dimensions disagree with total dimensions.")
        catch err
            push!(issues, sprint(showerror, err))
        end
        strict && !isempty(issues) && _throw_invalid_derived_functor(validator, issues)
        return _derived_validation_report(kind, isempty(issues); wrapped_kind, page2_nonzero, issues)
    end

    """Check the Ext summary, page 2 and limit dimensions without computing higher pages."""
    check_ext_spectral_sequence(ss::ChainComplexes.SpectralSequence; throw::Bool=false) =
        _check_spectral_sequence(ss, :ext_spectral_sequence, :check_ext_spectral_sequence, throw)

    """Check the Tor summary, page 2 and limit dimensions without computing higher pages."""
    check_tor_spectral_sequence(ss::TorSpectralSequence; throw::Bool=false) =
        _check_spectral_sequence(ss, :tor_spectral_sequence, :check_tor_spectral_sequence, throw)
end
