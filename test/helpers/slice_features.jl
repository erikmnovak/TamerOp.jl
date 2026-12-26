# The module is supported on [0,1)^2. The first line cuts out [0,1);
# the second misses the support. Hand calculations fix the column order.
let field = CM.QQField()
    P = FF.ProductOfChainsPoset((2, 2))
    grid = EC.GridEncodingMap(P, ([0., 1.], [0., 1.]))
    H = FF.one_by_one_fringe(P, FF.principal_upset(P, 1),
        FF.principal_downset(P, 1), CM.coerce(field, 1); field)
    enc = TO.EncodingResult(P, IR.pmodule_from_fringe(H), grid)
    opts = OPT.InvariantOptions(box=([0., 0.], [4., 4.]))
    lines = (; directions=[[1., 0.]], offsets=[[0., 0.5], [0., 2.]],
             tmin=0., tmax=2., nsteps=5)
    stack = (; lines..., aggregate=:stack)
    fields = (:count, :sum_persistence)
    land = FEA.LandscapeSpec(; stack..., kmax=1, tgrid=[0.25, 0.5])
    img = FEA.PersistenceImageSpec(; stack..., xgrid=[0., 1.], ygrid=[0., 1.], sigma=1.)
    stats = FEA.SlicedBarcodeSpec(; stack..., summary_fields=fields)
    summary = FEA.BarcodeSummarySpec(; stack..., fields, window=(0., 2.))
    top = FEA.BarcodeTopKSpec(; stack..., k=1, window=(0., 2.))
    entropy = FEA.SlicedBarcodeSpec(; stack..., featurizer=:entropy)
    specs = (land, img, stats, summary, top, entropy)
    expected = ([0.25, 0.5, 0., 0.], [exp(-0.5), exp(-1.), 1., exp(-0.5), 0., 0., 0., 0.],
                [1., 1., 0., 0.], [1., 1., 0., 0.], [1., 1., 0., 1., 0., 0., 0., 0.], zeros(2))

    @testset "Each column names the value in it" begin
        for (spec, row) in zip(specs, expected)
            @test isapprox(FEA.transform(spec, enc; opts, threaded=false), row)
            fs = FEA.featurize([enc], spec; opts)
            @test isapprox(vec(fs.X), row)
            @test fs.names == FEA.feature_names(spec)
            @test length(row) == FEA.nfeatures(spec)
        end
        for (spec, prefix, width) in ((land, "landscape", 2), (img, "persistence_image", 4),
                                      (stats, "sliced_barcode", 2))
            @test FEA.feature_names(spec) ==
                [Symbol(prefix, "__d1_o", j, "_f", k) for j in 1:2 for k in 1:width]
        end
        @test FEA.feature_names(summary) == [:barcode_summary__count__d1_o1,
            :barcode_summary__sum_persistence__d1_o1, :barcode_summary__count__d1_o2,
            :barcode_summary__sum_persistence__d1_o2]
        @test FEA.feature_axes(stats).stat == fields
        @test FEA.feature_axes(top).field == [:count, :present_1, :birth_1, :persistence_1]
    end

    @testset "Shared slices and weighted reductions" begin
        combined = FEA.CompositeSpec(specs)
        cache = FEA.build_cache(enc, combined; opts, level=:slice)
        for threaded in (false, true)
            groups = FEA._slice_groups(specs, FEA._SliceSpec, cache, opts, threaded)
            @test only(groups) == collect(eachindex(specs))
            @test isapprox(FEA.transform(combined, cache; threaded), vcat(expected...))
        end
        @test FEA.cache_stats(cache).n_slice_plans == 1
        for (aggregate, want) in ((:mean, [0.0625, 0.125]), (:sum, [0.5, 1.]))
            weighted = FEA.LandscapeSpec(; lines..., aggregate, kmax=1,
                tgrid=[0.25, 0.5], offset_weights=[2., 6.], normalize_weights=false)
            @test isapprox(FEA.transform(weighted, enc; opts), want)
            pair = FEA.CompositeSpec((land, weighted))
            @test isapprox(FEA.transform(pair, cache), vcat(expected[1], want))
        end
        @test FEA.cache_stats(cache).n_slice_plans == 2

        mp = FEA.MPLandscapeSpec(; lines..., kmax=1, tgrid=land.tgrid)
        pair = FEA.CompositeSpec((land, mp))
        want = vcat(expected[1], FEA.transform(mp, enc; opts))
        for (level, count) in ((:none, 0), (:slice, 1))
            c = FEA.build_cache(enc, pair; opts, level)
            @test FEA.transform(pair, c) == want
            @test FEA.cache_stats(c).n_slice_plans == count
        end
    end

    @testset "Direction, offset and feature axes remain distinct" begin
        # Changing the starting point along a ray changes its remaining
        # length in the square. Each direction sees a different first bar.
        rays = (; directions=[[1., 0.], [0., 1.]],
                offsets=[[0.5, 0.], [0., 0.5], [0., 2.]], tmin=0., tmax=2., nsteps=5)
        spec = FEA.SlicedBarcodeSpec(; rays..., aggregate=:stack, summary_fields=fields)
        row = [1., 0.5, 1., 1., 0., 0., 1., 1., 1., 0.5, 0., 0.]
        @test FEA.transform(spec, enc; opts) == row
        @test FEA.feature_names(spec) ==
            [Symbol("sliced_barcode__d", i, "_o", j, "_f", k)
             for i in 1:2 for j in 1:3 for k in 1:2]
        @test FEA.feature_axes(spec) == (direction=[1, 2], offset=[1, 2, 3], stat=fields)
        singles = [FEA.SlicedBarcodeSpec(; directions=[d], offsets=[off], tmin=0.,
            tmax=2., nsteps=5, summary_fields=fields) for d in rays.directions for off in rays.offsets]
        @test reduce(vcat, (FEA.transform(s, enc; opts) for s in singles)) == row

        SI = TamerOp.SliceInvariants
        plan = SI.compile_slices(grid, opts; rays...)
        axes = SI.slice_features(enc.M, plan; featurizer=:summary,
            summary_fields=(:n_intervals, :total_persistence), aggregate=:stack)
        @test size(axes.features) == (2, 3, 2)
        @test axes.features[:, :, 2] == [0.5 1. 0.; 1. 0.5 0.]
        @test vec(permutedims(axes.features, (3, 2, 1))) == row
        weights = [2. 4. 1.; 3. 1. 2.]
        weighted = FEA.SlicedBarcodeSpec(; rays..., aggregate=:mean,
            summary_fields=fields, offset_weights=weights)
        @test isapprox(FEA.transform(weighted, enc; opts), [10., 8.5] ./ 13)
        @test weights == [2. 4. 1.; 3. 1. 2.]
        @test_throws DimensionMismatch SI.compile_slices(grid, opts; rays..., offset_weights=ones(3, 2))
    end

    @testset "The provider is part of the request" begin
        fibered = FEA.BarcodeSummarySpec(; stack..., fields, source=:fibered, window=(0., 2.))
        mixed = FEA.CompositeSpec((land, fibered, summary))
        cache = FEA.build_cache(enc, mixed; opts)
        @test FEA.transform(mixed, cache) == vcat(expected[1], expected[4], expected[4])
        @test FEA.cache_stats(cache).n_slice_plans == 1
        @test FEA.cache_stats(cache).n_fibered == 1
        for level in (:none, :fibered)
            pair = FEA.CompositeSpec((land, img))
            c = FEA.build_cache(enc, pair; opts, level)
            @test isapprox(FEA.transform(pair, c), vcat(expected[1], expected[2]))
            @test FEA.cache_stats(c).n_slice_plans == 0
        end
        reduced = FEA.LandscapeSpec(; lines..., kmax=1, tgrid=[0.25, 0.5],
            aggregate=:sum, offset_weights=[2. 6.], normalize_weights=false)
        c = FEA.build_cache(enc, reduced; opts, level=:fibered)
        @test FEA.transform(reduced, c) == [0.5, 1.]
        loose = FEA.LandscapeSpec(; stack..., kmax=1, tgrid=land.tgrid, strict=false)
        strictness = FEA.CompositeSpec((land, loose))
        c = FEA.build_cache(enc, strictness; opts)
        @test FEA.cache_stats(c).n_slice_plans == 2
        @test length(FEA._slice_groups(strictness.specs, FEA._SliceSpec, c, opts, false)) == 2
        resolved = OPT.InvariantOptions(box=opts.box, strict=true)
        @test FEA.cache_stats(FEA.build_cache(enc, strictness; opts=resolved)).n_slice_plans == 1
    end

    @testset "Invariant arrays keep their slice axes" begin
        SI = TamerOp.SliceInvariants
        plan = SI.compile_slices(grid, opts; lines...)
        explicit = SI.collect_slices(plan)
        for threaded in (false, true)
            kwargs = (; aggregate=:stack, threads=threaded, featurizer=:silhouette,
                      tgrid=[0.25, 0.5])
            direct = SI.slice_features(enc.M, grid; lines..., opts, kwargs...)
            planned = SI.slice_features(enc.M, plan; kwargs...)
            separate = SI.slice_features(enc.M, explicit; kwargs...)
            @test direct.features == planned.features == reshape([0.25, 0., 0.5, 0.], 1, 2, 2)
            @test separate.features == [0.25 0.5; 0. 0.]
            scalar = SI.slice_features(enc.M, plan; featurizer=length,
                aggregate=:stack, threads=threaded)
            @test scalar.features == [1. 0.]
            unwrapped = SI.slice_features(enc.M, explicit; featurizer=length,
                aggregate=:stack, unwrap_scalar=false, threads=threaded)
            @test unwrapped.features == reshape([1., 0.], 2, 1)
        end
        @test_throws DimensionMismatch SI.slice_features(enc.M, plan;
            featurizer=bar -> ones(length(bar)), threads=false)
    end
end
