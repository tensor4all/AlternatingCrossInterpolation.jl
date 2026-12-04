@testset "ElementwiseProblem struct" begin
    R = 6
    localdims = fill([4], R)
    linkdims = [2, 8, 10, 5, 3]
    A = ACI.randomtt(Float64, localdims, linkdims)
    B = ACI.randomtt(Float64, localdims, linkdims)
    problem = ACI.ElementwiseProblem([A, B], B)

    @test problem.inputs[1] == A
    @test problem.inputs[2] == B
    @test problem.pivoterrors == zeros(R)

    @test length(problem) == R
    @test all(ACI.eachsiteindex(problem) .== 1:R)
    @test all(ACI.eachbondindex(problem) .== 1:R-1)
    @test ACI.eachinputindex(problem) == [1, 2]
end

@testset "pitensor" begin
    A = rand(1, 4)
    B = rand(4, 2, 5)
    C = rand(5, 3, 6)
    D = rand(6, 7)

    Pi = ACI.pitensor(A, B, C, D)
    @test size(Pi) == (1, 2, 3, 7)

    AB = A * reshape(B, 4, 10)
    CD = reshape(C, 15, 6) * D
    @test reshape(Pi, 2, 21) ≈ reshape(AB, 2, 5) * reshape(CD, 5, 21)
end

function fulltensor(tt::TCI.AbstractTensorTrain)
    sitetensors = TCI.sitetensors(tt)
    return reduce(sitetensors) do U, V
        ACI.contract(U, [ndims(U)], V, [1])
    end
end

function zero_elementwise_tt(::Type{T}, sitedims) where {T}
    return TCI.TensorTrain([zeros(T, 1, d..., 1) for d in sitedims])
end

@testset "ElementwiseProblem: zero Pi tensors" begin
    R = 4
    sitedims = fill([2], R)
    Z = zero_elementwise_tt(Float64, sitedims)
    guess = ACI.randomtt(Float64, sitedims, 2)

    cases = (
        (false, false, nothing),
        (true, false, nothing),
        (true, true, nothing),
        (true, true, _ -> 1.0),
    )

    for (environment_mode, normalize_environment, weighting) in cases
        @testset "environment_mode=$environment_mode normalize_environment=$normalize_environment weighting=$(!isnothing(weighting))" begin
            # Local sweep: this test expects rank 1, not the global-pivot default.
            Ztt, ranks, errors = ACI.elementwise(
                identity, [Z];
                initial_guess=deepcopy(guess),
                truncationparameters=ACI.TruncationParameters(10, 1e-12, true),
                max_iters=2,
                min_iters=2,
                environment_mode=environment_mode,
                normalize_environment=normalize_environment,
                weighting=weighting,
                useglobalpivots=false,
            )

            @test all(iszero, fulltensor(Ztt))
            @test TCI.rank(Ztt) == 1
            @test all(iszero, errors)
        end
    end
end

@testset "localupdate!: zero Pi skips normalized environment maxsample update" begin
    R = 4
    sitedims = fill([2], R)
    Z = zero_elementwise_tt(Float64, sitedims)
    problem = ACI.ElementwiseProblem([Z], ACI.randomtt(Float64, sitedims, 2))
    errorweighting = ACI.ErrorWeighting(problem, nothing, false)
    trunc = ACI.TruncationParameters(10, 1e-12, true)

    for bondindex in ACI.eachbondindex(problem)
        ACI.localupdate!(
            identity,
            problem,
            bondindex;
            leftorthogonal=true,
            truncationparameters=trunc,
            errorweighting=errorweighting,
            environment_mode=true,
            normalize_environment=true,
        )

        @test problem.maxsamplevalue == 0.0
        @test isfinite(problem.maxsamplevalue)
    end
end

@testset "ElementwiseProblem: environments" begin
    R = 20

    for normalize_environment in (true, false)
        for weighting in (nothing, q -> 1.0)
            @testset "normalize_environment = $normalize_environment, with_weighting = $(!isnothing(weighting))" begin
            f(x) = exp(-x / 100) * cos((x/20)^2)

            qg = QG.DiscretizedGrid{1}(R, (0.,), (300.,), unfoldingscheme=:interleaved)
            Fqtt, _, _ = TCI.crossinterpolate2(
                Float64,
                q -> f(QG.quantics_to_origcoord(qg, q)),
                QG.localdimensions(qg),
                tolerance=1e-12
            )

            Ftt = TCI.tensortrain(Fqtt)
            ncopies = 20
            fp20, = ACI.elementwise(
                (x...) -> prod(x), fill(Ftt, ncopies);
                environment_mode=true,
                weighting=weighting,
                normalize_environment=normalize_environment,
            )

            xindices = Int.(round.(range(1, stop=2^R, length=64)))
            xquantics = [QG.grididx_to_quantics(qg, (i,)) for i in xindices]
            xgrid = [QG.grididx_to_origcoord(qg, (i,))[1] for i in xindices]
            approx = [fp20(q) for q in xquantics]
            exact = [f(x)^ncopies for x in xgrid]
            @test maximum(abs, approx .- exact) / maximum(abs, exact) < 1e-8
            end
        end
    end
end

@testset "ElementwiseProblem: Gaussians" begin
    R = 7

    f(x) = exp(-sum(x .^ 2))
    g(x) = prod(cos.(x)) * exp(-sum((x .- 4) .^ 2))

    qg = QG.DiscretizedGrid{2}(R, (0., 0.), (5., 5.), unfoldingscheme=:fused)
    Fqtt, _, _ = TCI.crossinterpolate2(
        Float64,
        q -> f(QG.quantics_to_origcoord(qg, q)),
        QG.localdimensions(qg),
        tolerance=1e-12
    )
    Gqtt, _, _ = TCI.crossinterpolate2(
        Float64,
        q -> g(QG.quantics_to_origcoord(qg, q)),
        QG.localdimensions(qg),
        tolerance=1e-12
    )

    Ftt = TCI.tensortrain(Fqtt)
    Gtt = TCI.tensortrain(Gqtt)
    FGtt, = ACI.elementwise(.*, [Ftt, Gtt])

    fullF = fulltensor(Ftt)
    fullG = fulltensor(Gtt)
    fullFGexact = fullF .* fullG
    fullFG = fulltensor(FGtt)

    @test maximum(abs, fullFG .- fullFGexact) < 1e-10
end

@testset "ElementwiseProblem: Gaussians with tolerance scaling & mild weighting" begin
    R = 7
    qg = QG.DiscretizedGrid{2}(R, (0., 0.), (5., 5.), unfoldingscheme=:fused)
    ws = (
        nothing,
        q -> begin 
            x = QG.quantics_to_origcoord(qg,q)
            return 1 - 0.1*exp(-sum(x .^ 2)/20)
        end,
        q -> begin 
            x = QG.quantics_to_origcoord(qg,q)
            return 1 + 1/(1 + sum(x .^ 2))
        end,
        )
    w_names = ("none", "minus Gaussian", "plus Lorentzian")
    for scale in (1.e4, 1.e-4)
        for (w,w_name) in zip(ws, w_names)
        @testset "Weighting $(w_name), scale $scale" begin
            # put Gaussians closer to each other this time
            f(x) = scale * exp(-sum(x .^ 2))
            g(x) = scale * prod(cos.(x)) * exp(-sum((x .- 0.2) .^ 2))

            Fqtt, _, _ = TCI.crossinterpolate2(
                Float64,
                q -> f(QG.quantics_to_origcoord(qg, q)),
                QG.localdimensions(qg),
                tolerance=1e-12
            )
            Gqtt, _, _ = TCI.crossinterpolate2(
                Float64,
                q -> g(QG.quantics_to_origcoord(qg, q)),
                QG.localdimensions(qg),
                tolerance=1e-12
            )

            Ftt = TCI.tensortrain(Fqtt)
            Gtt = TCI.tensortrain(Gqtt)
            FGtt, = ACI.elementwise(.*, [Ftt, Gtt]; truncationparameters=ACI.TruncationParameters(typemax(Int), 1e-12, true))

            fullF = fulltensor(Ftt)
            fullG = fulltensor(Gtt)
            fullFGexact = fullF .* fullG
            fullFG = fulltensor(FGtt)

            @test maximum(abs, fullFG .- fullFGexact) / maximum(abs, fullFGexact) < 1e-10
        end
        end
    end
end


@testset "Elementwise multiplication" begin
    f(x) = prod(cos.(22 .* x))# * exp(-sum(x .^ 2))
    g(x) = prod(cos.(23 .* x)) * exp(-sum((x .- 4) .^ 2))
    R = 12

    qg = QG.DiscretizedGrid{1}(R, (0.,), (5.,), unfoldingscheme=:fused)
    Fqtt, _, _ = TCI.crossinterpolate2(
        Float64,
        q -> f(QG.quantics_to_origcoord(qg, q)),
        QG.localdimensions(qg),
        tolerance=1e-12
    )
    Gqtt, _, _ = TCI.crossinterpolate2(
        Float64,
        q -> g(QG.quantics_to_origcoord(qg, q)),
        QG.localdimensions(qg),
        tolerance=1e-12
    )

    # FGqtt = TTContractions.ci.multiply(Fqtt, Gqtt; tolerance=1e-12, maxbonddim=100)
    FGqtt, = ACI.elementwise(
        *, TCI.tensortrain.([Fqtt, Gqtt]);
        truncationparameters=ACI.TruncationParameters(100, 1e-12, true),
        # initial_guess=TCI.tensortrain([rand(20, 2, 20) for _ in 1:R])
    )


    xindices = Int.(round.(range(1, stop=2^R, length=500)))
    xgrid = [QG.grididx_to_origcoord(qg, (i,))[1] for i in xindices]
    xquantics = [QG.grididx_to_quantics(qg, (i,)) for i in xindices]
    Fdata = [Fqtt(q) for q in xquantics]
    Gdata = [Gqtt(q) for q in xquantics]
    FGdata = [FGqtt(q) for q in xquantics]
    Exactdata = [f([x]) * g([x]) for x in xgrid]

    @test maximum(abs, FGdata .- Exactdata) < 1e-10
end

@testset "Elementwise multiplication with initial guess" begin
    f(x) = prod(cos.(22 .* x))# * exp(-sum(x .^ 2))
    g(x) = prod(cos.(23 .* x)) * exp(-sum((x .- 4) .^ 2))
    R = 12

    qg = QG.DiscretizedGrid{1}(R, (0.,), (5.,), unfoldingscheme=:fused)
    Fqtt, _, _ = TCI.crossinterpolate2(
        Float64,
        q -> f(QG.quantics_to_origcoord(qg, q)),
        QG.localdimensions(qg),
        tolerance=1e-12
    )
    Gqtt, _, _ = TCI.crossinterpolate2(
        Float64,
        q -> g(QG.quantics_to_origcoord(qg, q)),
        QG.localdimensions(qg),
        tolerance=1e-12
    )

    initialguess_bad = ACI.randomtt(Float64, TCI.sitedims(Fqtt), fill(20, R + 1), clampbonddimensions=false)
    @test_throws BoundsError ACI.elementwise(
        *, TCI.tensortrain.([Fqtt, Gqtt]);
        truncationparameters=ACI.TruncationParameters(100, 1e-12, true),
        initial_guess=initialguess_bad
        )
        
    initialguess_good = ACI.randomtt(Float64, TCI.sitedims(Fqtt), fill(20, R + 1), clampbonddimensions=true)
    FGqtt, = ACI.elementwise(
        *, TCI.tensortrain.([Fqtt, Gqtt]);
        truncationparameters=ACI.TruncationParameters(100, 1e-12, true),
        initial_guess=initialguess_good
    )

    xindices = Int.(round.(range(1, stop=2^R, length=500)))
    xgrid = [QG.grididx_to_origcoord(qg, (i,))[1] for i in xindices]
    xquantics = [QG.grididx_to_quantics(qg, (i,)) for i in xindices]
    Fdata = [Fqtt(q) for q in xquantics]
    Gdata = [Gqtt(q) for q in xquantics]
    FGdata = [FGqtt(q) for q in xquantics]
    Exactdata = [f([x]) * g([x]) for x in xgrid]

    @test maximum(abs, FGdata .- Exactdata) < 1e-10
end

@testset "Elementwise tolerance scaling" begin
    d = sqrt(10.0) .^ (-3:3)
    M = diagm(0 => d)
    tol = 1e-10
    # full rank inputs
    Mt1 = TCI.crossinterpolate2(Float64, v -> M[v[1],v[2]], collect(size(M)); tolerance=tol)[1]
    Mt2 = deepcopy(Mt1)

    # rank 4<7
    for e in -7:-1
        tol = 5*10.0^e
        # Local sweep: the asserted rank is the truncated local bond dimension.
        MM = ACI.elementwise(
            .* , TCI.tensortrain.([Mt1, Mt2]);
            truncationparameters=ACI.TruncationParameters(100, tol, true),
            useglobalpivots=false,
            )[1]
        @test TCI.rank(MM) == -e
    end
end

@testset "Elementwise with error weighting: correctness of pivot permutation" begin
    d = sqrt(10.0) .^ (-6:0)
    M = diagm(0 => d)
    tol = 1e-10
    # full rank inputs
    Mt1 = TCI.crossinterpolate2(Float64, v -> M[v[1],v[2]], collect(size(M)); tolerance=tol)[1]
    Mt2 = deepcopy(Mt1)

    # rank 4<7
    # Local sweep: the asserted rank is the truncated local bond dimension.
    MM = ACI.elementwise(
        .* , TCI.tensortrain.([Mt1, Mt2]);
        truncationparameters=ACI.TruncationParameters(100, 5.e-4, true),
        useglobalpivots=false,
        )[1]
    @test TCI.rank(MM) == 4


    # full rank
    weight1(v) = 1/(d[v[1]] * d[v[2]])
    # Local sweep: the asserted rank is the truncated local bond dimension.
    MM_weighted = ACI.elementwise(
        .* , TCI.tensortrain.([Mt1, Mt2]);
        truncationparameters=ACI.TruncationParameters(100, 5.e-1, true),
        weighting=weight1,
        useglobalpivots=false,
        )[1]
    @test TCI.rank(MM_weighted) == 7
    # check correctness of tensors
    fullM = fulltensor(Mt1) .* fulltensor(Mt2)
    fullM_weighted = fulltensor(MM_weighted)
    @test maximum(abs, fullM_weighted .- fullM) < 1e-10
    

    # discard largest entry
    weight2(v) = 1/(d[v[1]] * d[v[2]]) * (v[1]==7&&v[2]==7 ? 1.e-6 : 1.0)
    # Local sweep: the asserted rank is the truncated local bond dimension.
    MM_weighted = ACI.elementwise(
        .* , TCI.tensortrain.([Mt1, Mt2]);
        truncationparameters=ACI.TruncationParameters(100, 5.e-4, true),
        weighting=weight2,
        useglobalpivots=false,
        )[1]
    @test TCI.rank(MM_weighted) == 6
    fullM_weighted = fulltensor(MM_weighted)
    @test maximum(abs, fullM_weighted[1,1:end-1,1:end-1,1] .- fullM[1,1:end-1,1:end-1,1]) < 1e-10
    @test fullM_weighted[1,end,end,1] ≈ 0.0
end
@testset "elementwise: convergence criterion and return_info" begin
    R = 8
    sitedims = fill([2], R)
    A = ACI.randomtt(Float64, sitedims, 2)
    B = ACI.randomtt(Float64, sitedims, 3)
    exact = fulltensor(A) .* fulltensor(B)
    tolerance = 1e-10
    kwargs = (; truncationparameters=ACI.TruncationParameters(typemax(Int), tolerance, true), useglobalpivots=false)

    # Without return_info the return value keeps its three elements.
    @test length(ACI.elementwise(*, [A, B]; kwargs...)) == 3

    C, ranks, errors, info = ACI.elementwise(*, [A, B]; return_info=true, kwargs...)
    @test info.converged
    @test info.n_sweeps == length(ranks) == length(errors) == length(info.bonddims)
    @test info.n_sweeps >= info.min_iters + 1 == 3
    @test info.n_sweeps < 20
    @test info.error_ok && info.globalpivots_ok && info.bonddims_ok
    @test info.nglobalpivots == 0
    @test info.tolerance == tolerance
    @test info.abstol ≈ tolerance * info.maxsamplevalue
    @test info.maxsamplevalue > 0
    @test info.pivoterror == errors[end] <= info.abstol
    @test info.bonddimreltol == 0.01
    @test ranks == maximum.(info.bonddims)
    @test ACI.bonddims_converged(info.bonddims, info.min_iters, info.bonddimreltol)
    @test maximum(abs, fulltensor(C) .- exact) <= 1e-8 * maximum(abs, exact)

    # Stopping at the sweep cap is reported as not converged; the bond-dimension
    # window cannot be complete after a single sweep.
    _, _, errors1, info1 = ACI.elementwise(*, [A, B]; return_info=true, max_iters=1, kwargs...)
    @test length(errors1) == info1.n_sweeps == 1
    @test !info1.converged
    @test !info1.bonddims_ok

    @test_throws ArgumentError ACI.elementwise(*, [A, B]; max_iters=0, kwargs...)
    @test_throws ArgumentError ACI.elementwise(*, [A, B]; min_iters=0, kwargs...)
    @test_throws ArgumentError ACI.elementwise(*, [A, B]; bonddimreltol=-0.1, kwargs...)
end
