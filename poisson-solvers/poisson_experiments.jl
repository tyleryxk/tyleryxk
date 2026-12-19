
# ==============================================================
# Accuracy, Conditioning and Computational Efficiency of
# Direct, Iterative and Fourier-Based Solvers for the
# Two-Dimensional Poisson Equation
#
# Revised experimental implementation
#
# PDE:
#     -Δu = f,  (x,y) ∈ (0,1)^2
#      u = 0    on the boundary
#
# Methods:
#     Sparse LU
#     Sparse Cholesky
#     Jacobi
#     Gauss-Seidel
#     Conjugate Gradient
#     Discrete Sine Transform (DST-I)
# ==============================================================

using LinearAlgebra
using SparseArrays
using FFTW
using Statistics
using Random
using Printf

ENV["GKSwstype"] = "100"
using Plots

# ==============================================================
# 0. CONFIGURATION
# ==============================================================

BLAS.set_num_threads(1)
FFTW.set_num_threads(1)

const GRID_SIZES = [7, 15, 31, 63, 127]
const LARGE_GRIDS = [255, 511]

const TOL = 1e-8
const MAXITER = 200_000
const REPEATS = 3

const SEEDS = [
    20261127,
    20261128,
    20261129
]

const OUTPUT_DIR = joinpath(
    @__DIR__,
    "poisson_results"
)

mkpath(OUTPUT_DIR)

const METHODS = [
    "LU",
    "Cholesky",
    "Jacobi",
    "Gauss-Seidel",
    "CG",
    "DST"
]

const ITERATIVE_METHODS = [
    "Jacobi",
    "Gauss-Seidel",
    "CG"
]

const FAST_METHODS = [
    "LU",
    "Cholesky",
    "CG",
    "DST"
]

const COLORS = Dict(
    "LU"           => :blue,
    "Cholesky"     => :orange,
    "Jacobi"       => :red,
    "Gauss-Seidel" => :purple,
    "CG"           => :green,
    "DST"          => :black
)

default(
    linewidth = 2,
    markersize = 4,
    grid = true,
    dpi = 250,
    size = (850, 550)
)

# ==============================================================
# 1. GRID AND POISSON MATRIX
# ==============================================================

function create_grid(n)

    h = 1.0 / (n + 1)

    x = collect(1:n) .* h
    y = collect(1:n) .* h

    return x, y, h

end


function poisson_matrix(n)

    T = spdiagm(
        -1 => -ones(n - 1),
         0 => 2.0 .* ones(n),
         1 => -ones(n - 1)
    )

    I_n = spdiagm(
        0 => ones(n)
    )

    # Kronecker sum:
    #
    # A = I ⊗ T + T ⊗ I

    A = kron(I_n, T) + kron(T, I_n)

    return A

end


# ==============================================================
# 2. MANUFACTURED EXACT SOLUTION
# ==============================================================

# Main manufactured solution:
#
# u(x,y) = sin²(πx) sin²(πy)
#
# This satisfies homogeneous Dirichlet boundary conditions.
#
# d²/dx² sin²(πx) = 2π² cos(2πx)
#
# Therefore:
#
# f(x,y) = -2π² [
#     cos(2πx) sin²(πy)
#   + sin²(πx) cos(2πy)
# ]


function exact_solution(x, y)

    return sinpi(x)^2 *
           sinpi(y)^2

end


function forcing_function(x, y)

    return -2.0 * π^2 * (
        cospi(2.0 * x) * sinpi(y)^2 +
        sinpi(x)^2 * cospi(2.0 * y)
    )

end


function create_problem(n)

    x, y, h = create_grid(n)

    A = poisson_matrix(n)

    U_exact = [
        exact_solution(xi, yj)
        for xi in x, yj in y
    ]

    F = [
        forcing_function(xi, yj)
        for xi in x, yj in y
    ]

    # Unscaled five-point matrix:
    #
    # Au = h²f

    b = h^2 .* vec(F)

    return (
        A = A,
        b = b,
        u_exact = vec(U_exact),
        x = x,
        y = y,
        h = h,
        n = n,
        N = n^2
    )

end


# ==============================================================
# 3. THEORETICAL SPECTRAL PROPERTIES
# ==============================================================

function theoretical_eigenvalues(n)

    h = 1.0 / (n + 1)

    # λ_pq = 4 - 2cos(pπh) - 2cos(qπh)
    #
    # Equivalent stable formulation:
    #
    # λ_pq =
    # 4sin²(pπh/2) + 4sin²(qπh/2)

    return [
        4.0 * sinpi(p * h / 2)^2 +
        4.0 * sinpi(q * h / 2)^2
        for p in 1:n, q in 1:n
    ]

end


function theoretical_condition(n)

    h = 1.0 / (n + 1)

    lambda_min =
        8.0 * sinpi(h / 2)^2

    lambda_max =
        8.0 * cospi(h / 2)^2

    return lambda_max / lambda_min

end


function jacobi_spectral_radius(n)

    h = 1.0 / (n + 1)

    return cospi(h)

end


function gs_spectral_radius(n)

    # For the standard lexicographic ordering
    # of the five-point Poisson matrix.

    return jacobi_spectral_radius(n)^2

end


# ==============================================================
# 4. ERROR METRICS
# ==============================================================

function relative_error(u, reference)

    denominator = norm(reference)

    if denominator == 0.0
        return norm(u - reference)
    end

    return norm(u - reference) / denominator

end


function relative_residual(A, u, b)

    denominator = norm(b)

    if denominator == 0.0
        return norm(b - A * u)
    end

    return norm(b - A * u) / denominator

end


function residual_inplace!(r, A, u, b)

    mul!(r, A, u)

    @. r = b - r

    return r

end


function result_object(
    u,
    iterations,
    converged,
    history
)

    return (
        u = u,
        iterations = iterations,
        converged = converged,
        history = history
    )

end


# ==============================================================
# 5. SPARSE DIRECT SOLVERS
# ==============================================================

function solve_lu(A, b)

    F = lu(A)

    u = F \ b

    return result_object(
        u,
        0,
        true,
        Tuple{Int, Float64}[]
    )

end


function solve_cholesky(A, b)

    F = cholesky(
        Symmetric(A)
    )

    u = F \ b

    return result_object(
        u,
        0,
        true,
        Tuple{Int, Float64}[]
    )

end


# ==============================================================
# 6. JACOBI AND GAUSS-SEIDEL
# ==============================================================

# Both methods use the five-point stencil.
#
# Jacobi:
#   All updated values use the previous iteration.
#
# Gauss-Seidel:
#   Updated values are used immediately.
#
# Stopping criterion:
#
#   ||b - Au||₂ / ||b||₂ <= tolerance


function solve_stationary(
    method,
    A,
    b,
    n;
    tol = TOL,
    maxiter = MAXITER,
    save_history = false
)

    N = n^2

    u = zeros(N)

    u_new = zeros(N)

    r = similar(b)

    bnorm = norm(b)

    history = Tuple{Int, Float64}[]

    is_jacobi = method == "Jacobi"

    if bnorm == 0.0

        return result_object(
            u,
            0,
            true,
            [(0, 0.0)]
        )

    end

    if save_history
        push!(history, (0, 1.0))
    end

    for k in 1:maxiter

        if is_jacobi

            @inbounds for j in 1:n

                for i in 1:n

                    index = i + (j - 1) * n

                    left = i > 1 ?
                        u[index - 1] : 0.0

                    right = i < n ?
                        u[index + 1] : 0.0

                    bottom = j > 1 ?
                        u[index - n] : 0.0

                    top = j < n ?
                        u[index + n] : 0.0

                    u_new[index] = 0.25 * (
                        b[index] +
                        left +
                        right +
                        bottom +
                        top
                    )

                end

            end

            u, u_new = u_new, u

        else

            @inbounds for j in 1:n

                for i in 1:n

                    index = i + (j - 1) * n

                    left = i > 1 ?
                        u[index - 1] : 0.0

                    right = i < n ?
                        u[index + 1] : 0.0

                    bottom = j > 1 ?
                        u[index - n] : 0.0

                    top = j < n ?
                        u[index + n] : 0.0

                    u[index] = 0.25 * (
                        b[index] +
                        left +
                        right +
                        bottom +
                        top
                    )

                end

            end

        end

        residual_inplace!(
            r,
            A,
            u,
            b
        )

        residual = norm(r) / bnorm

        if save_history &&
           (
               k <= 20 ||
               k % 10 == 0 ||
               residual <= tol ||
               k == maxiter
           )

            push!(
                history,
                (k, residual)
            )

        end

        if residual <= tol

            return result_object(
                u,
                k,
                true,
                history
            )

        end

    end

    return result_object(
        u,
        maxiter,
        false,
        history
    )

end


# ==============================================================
# 7. CONJUGATE GRADIENT
# ==============================================================

function solve_cg(
    A,
    b;
    tol = TOL,
    maxiter = MAXITER,
    save_history = false
)

    N = length(b)

    u = zeros(N)

    r = copy(b)

    p = copy(r)

    Ap = zeros(N)

    r_true = zeros(N)

    bnorm = norm(b)

    history = Tuple{Int, Float64}[]

    if bnorm == 0.0

        return result_object(
            u,
            0,
            true,
            [(0, 0.0)]
        )

    end

    if save_history
        push!(history, (0, 1.0))
    end

    rs_old = dot(r, r)

    for k in 1:maxiter

        mul!(Ap, A, p)

        denominator = dot(p, Ap)

        if denominator <= 0.0 ||
           !isfinite(denominator)

            error(
                "Invalid CG search direction."
            )

        end

        alpha = rs_old / denominator

        @. u = u + alpha * p

        @. r = r - alpha * Ap

        rs_new = dot(r, r)

        residual = sqrt(rs_new) / bnorm

        if save_history

            push!(
                history,
                (k, residual)
            )

        end

        if residual <= tol

            # Verify the true residual.

            residual_inplace!(
                r_true,
                A,
                u,
                b
            )

            true_residual =
                norm(r_true) / bnorm

            if true_residual <= tol

                if save_history

                    history[end] = (
                        k,
                        true_residual
                    )

                end

                return result_object(
                    u,
                    k,
                    true,
                    history
                )

            end

            # Restart in case the recursively updated
            # residual has accumulated rounding errors.

            copyto!(r, r_true)
            copyto!(p, r_true)

            rs_old = dot(r, r)

            continue

        end

        beta = rs_new / rs_old

        @. p = r + beta * p

        rs_old = rs_new

    end

    return result_object(
        u,
        maxiter,
        false,
        history
    )

end


# ==============================================================
# 8. TWO-DIMENSIONAL DISCRETE SINE TRANSFORM
# ==============================================================

function dst2(X)

    # DST-I in the first dimension.

    Y = FFTW.r2r(
        X,
        FFTW.RODFT00,
        (1,)
    )

    # DST-I in the second dimension.

    Z = FFTW.r2r(
        Y,
        FFTW.RODFT00,
        (2,)
    )

    return Z

end


function solve_dst(b, n)

    B = reshape(
        copy(b),
        n,
        n
    )

    B_hat = dst2(B)

    Lambda = theoretical_eigenvalues(n)

    # Solve the diagonal system in sine space.

    U_hat = B_hat ./ Lambda

    # DST-I inverse normalisation:
    #
    # 1D: 2(n+1)
    # 2D: 4(n+1)²

    U = dst2(U_hat) ./
        (4.0 * (n + 1)^2)

    return result_object(
        vec(U),
        0,
        true,
        Tuple{Int, Float64}[]
    )

end


# ==============================================================
# 9. UNIFIED SOLVER INTERFACE
# ==============================================================

function solve_method(
    method,
    A,
    b,
    n;
    tol = TOL,
    save_history = false
)

    if method == "LU"

        return solve_lu(A, b)

    elseif method == "Cholesky"

        return solve_cholesky(A, b)

    elseif method == "Jacobi" ||
           method == "Gauss-Seidel"

        return solve_stationary(
            method,
            A,
            b,
            n;
            tol = tol,
            save_history = save_history
        )

    elseif method == "CG"

        return solve_cg(
            A,
            b;
            tol = tol,
            save_history = save_history
        )

    elseif method == "DST"

        return solve_dst(b, n)

    else

        error("Unknown solver: $method")

    end

end


# ==============================================================
# 10. INDEPENDENT DISCRETE REFERENCE SOLUTION
# ==============================================================

function reference_solution(A, b, n)

    # Independent sparse Cholesky reference.

    u_chol = solve_cholesky(
        A,
        b
    ).u

    # Independent spectral solution.

    u_dst = solve_dst(
        b,
        n
    ).u

    agreement = relative_error(
        u_dst,
        u_chol
    )

    residual_chol = relative_residual(
        A,
        u_chol,
        b
    )

    residual_dst = relative_residual(
        A,
        u_dst,
        b
    )

    @assert agreement <= 1e-8
    @assert residual_chol <= 1e-8
    @assert residual_dst <= 1e-8

    return (
        u = u_chol,
        agreement = agreement,
        residual_chol = residual_chol,
        residual_dst = residual_dst
    )

end


# ==============================================================
# 11. BENCHMARKING
# ==============================================================

function benchmark_solver(
    method,
    A,
    b,
    n;
    tol = TOL,
    repeats = REPEATS
)

    times = Float64[]

    allocations = Int[]

    result = nothing

    for repetition in 1:repeats

        GC.gc()

        measurement = @timed solve_method(
            method,
            A,
            b,
            n;
            tol = tol,
            save_history = false
        )

        result = measurement.value

        push!(
            times,
            measurement.time
        )

        push!(
            allocations,
            measurement.bytes
        )

    end

    return (
        result = result,
        median_time = median(times),
        min_time = minimum(times),
        max_time = maximum(times),
        allocated_bytes = median(allocations),
        all_times = times
    )

end


# ==============================================================
# 12. CSV AND FIGURE OUTPUT
# ==============================================================

function save_csv(filename, rows)

    isempty(rows) && return

    path = joinpath(
        OUTPUT_DIR,
        filename
    )

    names = propertynames(
        first(rows)
    )

    open(path, "w") do io

        println(
            io,
            join(string.(names), ",")
        )

        for row in rows

            values = [
                string(
                    getproperty(row, name)
                )
                for name in names
            ]

            println(
                io,
                join(values, ",")
            )

        end

    end

    println("Saved: ", filename)

end


function save_figure(p, filename)

    savefig(
        p,
        joinpath(
            OUTPUT_DIR,
            filename
        )
    )

    println("Saved: ", filename)

end


# ==============================================================
# 13. VALIDATION AND COMPILATION WARM-UP
# ==============================================================

function validate_and_warmup()

    println("\n========================================")
    println("VALIDATION AND WARM-UP")
    println("========================================")

    problem = create_problem(7)

    A = problem.A
    b = problem.b

    @assert issymmetric(A)

    @assert isposdef(
        Symmetric(Matrix(A))
    )

    # Exact number of nonzero entries:
    #
    # 5n² - 4n

    @assert nnz(A) == 5 * 7^2 - 4 * 7

    eigen_numeric = eigvals(
        Symmetric(Matrix(A))
    )

    eigen_exact = sort(
        vec(
            theoretical_eigenvalues(7)
        )
    )

    @assert isapprox(
        eigen_numeric,
        eigen_exact;
        rtol = 1e-10,
        atol = 1e-12
    )

    @assert isapprox(
        cond(Matrix(A)),
        theoretical_condition(7);
        rtol = 1e-10
    )

    # Validate the DST normalisation separately.

    rng = MersenneTwister(SEEDS[1])

    X = randn(rng, 7, 7)

    X_recovered = dst2(
        dst2(X)
    ) ./ (4.0 * 8^2)

    @assert isapprox(
        X,
        X_recovered;
        rtol = 1e-12,
        atol = 1e-12
    )

    reference = reference_solution(
        A,
        b,
        7
    )

    for method in METHODS

        result = solve_method(
            method,
            A,
            b,
            7;
            save_history = true
        )

        residual = relative_residual(
            A,
            result.u,
            b
        )

        err = relative_error(
            result.u,
            reference.u
        )

        @printf(
            "%-14s | residual=%.3e | error=%.3e\n",
            method,
            residual,
            err
        )

        @assert result.converged

        @assert residual <= 1.1 * TOL

        @assert err <= 1e-6

        benchmark_solver(
            method,
            A,
            b,
            7;
            repeats = 1
        )

    end

    println("ALL VALIDATION CHECKS PASSED.")

end


# ==============================================================
# EXPERIMENT 1
# MESH REFINEMENT AND CONDITIONING
# ==============================================================

function experiment_mesh()

    println("\n========================================")
    println("EXPERIMENT 1: MESH REFINEMENT")
    println("========================================")

    rows = NamedTuple[]

    previous_error = NaN

    previous_h = NaN

    for n in [7, 15, 31, 63, 127, 255, 511]

        problem = create_problem(n)

        A = problem.A
        b = problem.b
        h = problem.h

        u_h = solve_dst(
            b,
            n
        ).u

        residual = relative_residual(
            A,
            u_h,
            b
        )

        @assert residual <= 1e-8

        error = relative_error(
            u_h,
            problem.u_exact
        )

        kappa = theoretical_condition(n)

        order = isnan(previous_error) ?
            NaN :
            log(previous_error / error) /
            log(previous_h / h)

        push!(rows, (
            n = n,
            N = n^2,
            h = h,
            spatial_error = error,
            observed_order = order,
            condition_number = kappa,
            asymptotic_condition =
                4.0 / (π^2 * h^2),
            rho_jacobi =
                jacobi_spectral_radius(n),
            rho_gauss_seidel =
                gs_spectral_radius(n),
            nnz_A = nnz(A),
            reference_residual = residual
        ))

        @printf(
            "n=%4d | error=%.5e | order=%.4f | kappa=%.4e\n",
            n,
            error,
            order,
            kappa
        )

        previous_error = error
        previous_h = h

    end

    save_csv(
        "experiment_1_mesh.csv",
        rows
    )

    # Check second-order convergence in the
    # asymptotic regime.

    @assert 1.9 <= rows[end].observed_order <= 2.1

    hs = [r.h for r in rows]

    errors = [
        r.spatial_error for r in rows
    ]

    p1 = plot(
        hs,
        errors;
        marker = :circle,
        xscale = :log10,
        yscale = :log10,
        xlabel = "Grid spacing h",
        ylabel = "Relative spatial error",
        title = "Spatial Convergence",
        label = "Numerical error"
    )

    plot!(
        p1,
        hs,
        errors[end] .* (hs ./ hs[end]).^2;
        linestyle = :dash,
        label = "O(h²)"
    )

    save_figure(
        p1,
        "figure_1_spatial_convergence.png"
    )

    p2 = plot(
        hs,
        [r.condition_number for r in rows];
        marker = :circle,
        xscale = :log10,
        yscale = :log10,
        xlabel = "Grid spacing h",
        ylabel = "Condition number",
        title = "Spectral Conditioning",
        label = "Exact condition number"
    )

    plot!(
        p2,
        hs,
        [r.asymptotic_condition for r in rows];
        linestyle = :dash,
        label = "4/(π²h²)"
    )

    save_figure(
        p2,
        "figure_2_conditioning.png"
    )

    p3 = plot(
        [r.N for r in rows],
        [1.0 - r.rho_jacobi for r in rows];
        marker = :circle,
        xscale = :log10,
        yscale = :log10,
        xlabel = "Number of unknowns N",
        ylabel = "1 - spectral radius",
        label = "Jacobi",
        title = "Spectral Gap"
    )

    plot!(
        p3,
        [r.N for r in rows],
        [1.0 - r.rho_gauss_seidel for r in rows];
        marker = :square,
        label = "Gauss-Seidel"
    )

    save_figure(
        p3,
        "figure_3_spectral_gap.png"
    )

    return rows

end


# ==============================================================
# EXPERIMENT 2
# SOLVER PERFORMANCE AND LARGE-GRID SCALING
# ==============================================================

function experiment_comparison()

    println("\n========================================")
    println("EXPERIMENT 2: SOLVER COMPARISON")
    println("========================================")

    rows = NamedTuple[]

    raw_times = NamedTuple[]

    reference_rows = NamedTuple[]

    all_grids = vcat(
        GRID_SIZES,
        LARGE_GRIDS
    )

    for n in all_grids

        problem = create_problem(n)

        A = problem.A
        b = problem.b

        reference = reference_solution(
            A,
            b,
            n
        )

        u_h = reference.u

        push!(reference_rows, (
            n = n,
            N = n^2,
            dst_cholesky_agreement =
                reference.agreement,
            cholesky_residual =
                reference.residual_chol,
            dst_residual =
                reference.residual_dst
        ))

        save_csv(
            "reference_validation.csv",
            reference_rows
        )

        spatial_error = relative_error(
            u_h,
            problem.u_exact
        )

        methods = n in GRID_SIZES ?
            METHODS :
            FAST_METHODS

        println("\nGrid: ", n, " x ", n)

        for method in methods

            println("Running ", method, "...")

            bench = benchmark_solver(
                method,
                A,
                b,
                n
            )

            result = bench.result

            residual = relative_residual(
                A,
                result.u,
                b
            )

            solver_error = relative_error(
                result.u,
                u_h
            )

            total_error = relative_error(
                result.u,
                problem.u_exact
            )

            converged = result.converged &&
                residual <= 1.1 * TOL

            push!(rows, (
                method = method,
                n = n,
                N = n^2,
                h = problem.h,
                condition_number =
                    theoretical_condition(n),
                tolerance = TOL,
                iterations = result.iterations,
                converged = converged,
                runtime_seconds =
                    bench.median_time,
                min_runtime = bench.min_time,
                max_runtime = bench.max_time,
                allocated_bytes =
                    bench.allocated_bytes,
                relative_residual = residual,
                solver_error = solver_error,
                spatial_error = spatial_error,
                total_error = total_error
            ))

            for (rep, t) in enumerate(
                bench.all_times
            )

                push!(raw_times, (
                    method = method,
                    n = n,
                    N = n^2,
                    repetition = rep,
                    runtime_seconds = t
                ))

            end

            @printf(
                "%-14s | time=%.6fs | iter=%7d | residual=%.3e\n",
                method,
                bench.median_time,
                result.iterations,
                residual
            )

            if !converged

                @warn "Solver did not reach tolerance" method n

            end

            # Save after each method so partial results
            # survive an interrupted execution.

            save_csv(
                "experiment_2_comparison.csv",
                rows
            )

            save_csv(
                "experiment_2_raw_timings.csv",
                raw_times
            )

        end

    end

    specifications = [
        (
            field = :runtime_seconds,
            ylabel = "Runtime (seconds)",
            title = "Computational Efficiency",
            filename = "figure_4_runtime.png"
        ),
        (
            field = :total_error,
            ylabel = "Relative total error",
            title = "Solver Accuracy",
            filename = "figure_5_accuracy.png"
        ),
        (
            field = :allocated_bytes,
            ylabel = "Julia allocation (bytes)",
            title = "Reported Memory Allocations",
            filename = "figure_6_allocations.png"
        )
    ]

    for spec in specifications

        p = plot(
            xscale = :log10,
            yscale = :log10,
            xlabel = "Number of unknowns N",
            ylabel = spec.ylabel,
            title = spec.title,
            legend = :topleft
        )

        for method in METHODS

            selected = [
                r for r in rows
                if r.method == method &&
                   r.converged
            ]

            values = [
                max(
                    Float64(
                        getproperty(r, spec.field)
                    ),
                    eps(Float64)
                )
                for r in selected
            ]

            plot!(
                p,
                [r.N for r in selected],
                values;
                marker = :circle,
                label = method,
                color = COLORS[method]
            )

        end

        save_figure(
            p,
            spec.filename
        )

    end

    p_iter = plot(
        xscale = :log10,
        yscale = :log10,
        xlabel = "Number of unknowns N",
        ylabel = "Iterations",
        title = "Iterative Solver Scaling"
    )

    for method in ITERATIVE_METHODS

        selected = [
            r for r in rows
            if r.method == method &&
               r.converged
        ]

        plot!(
            p_iter,
            [r.N for r in selected],
            [r.iterations for r in selected];
            marker = :circle,
            label = method,
            color = COLORS[method]
        )

    end

    save_figure(
        p_iter,
        "figure_7_iteration_scaling.png"
    )

    return rows

end


# ==============================================================
# EXPERIMENT 3
# CONVERGENCE HISTORY
# ==============================================================

function experiment_history()

    println("\n========================================")
    println("EXPERIMENT 3: CONVERGENCE HISTORY")
    println("========================================")

    rows = NamedTuple[]

    for n in [31, 63]

        problem = create_problem(n)

        p = plot(
            yscale = :log10,
            xlabel = "Iteration",
            ylabel = "Relative residual",
            title = "Residual Convergence: n=$n"
        )

        p_log = plot(
            xscale = :log10,
            yscale = :log10,
            xlabel = "Iteration + 1",
            ylabel = "Relative residual",
            title = "Residual Convergence: Log Scale"
        )

        for method in ITERATIVE_METHODS

            result = solve_method(
                method,
                problem.A,
                problem.b,
                n;
                save_history = true
            )

            iterations = [
                item[1]
                for item in result.history
            ]

            residuals = [
                max(item[2], eps(Float64))
                for item in result.history
            ]

            plot!(
                p,
                iterations,
                residuals;
                label = method,
                color = COLORS[method]
            )

            plot!(
                p_log,
                iterations .+ 1,
                residuals;
                label = method,
                color = COLORS[method]
            )

            for (k, residual) in result.history

                push!(rows, (
                    method = method,
                    n = n,
                    iteration = k,
                    relative_residual = residual
                ))

            end

        end

        hline!(
            p,
            [TOL];
            linestyle = :dash,
            color = :gray,
            label = "Tolerance"
        )

        hline!(
            p_log,
            [TOL];
            linestyle = :dash,
            color = :gray,
            label = "Tolerance"
        )

        save_figure(
            p,
            "figure_8_history_n$(n).png"
        )

        save_figure(
            p_log,
            "figure_9_log_history_n$(n).png"
        )

    end

    save_csv(
        "experiment_3_history.csv",
        rows
    )

    return rows

end


# ==============================================================
# EXPERIMENT 4
# FREQUENCY SENSITIVITY AND RANDOM RIGHT-HAND SIDES
# ==============================================================

function sine_mode(n, p, q)

    x, y, h = create_grid(n)

    V = [
        sinpi(p * xi) *
        sinpi(q * yj)
        for xi in x, yj in y
    ]

    return vec(V)

end


function multiple_modes(n)

    return (
        sine_mode(n, 1, 1) +
        0.35 .* sine_mode(n, 2, 3) +
        0.25 .* sine_mode(n, 3, 2) +
        0.10 .* sine_mode(n, 4, 5) +
        0.08 .* sine_mode(n, 5, 3) +
        0.05 .* sine_mode(n, 6, 4) +
        0.02 .* sine_mode(n, 7, 6)
    )

end


function create_rhs_cases(n)

    middle = (n + 1) ÷ 2

    cases = [
        (
            name = "low_frequency",
            seed = 0,
            b = sine_mode(n, 1, 1)
        ),
        (
            name = "middle_frequency",
            seed = 0,
            b = sine_mode(
                n,
                middle,
                middle
            )
        ),
        (
            name = "high_frequency",
            seed = 0,
            b = sine_mode(n, n, n)
        ),
        (
            name = "multiple_modes",
            seed = 0,
            b = multiple_modes(n)
        )
    ]

    for seed in SEEDS

        rng = MersenneTwister(
            seed + n
        )

        push!(cases, (
            name = "random_rhs",
            seed = seed,
            b = randn(rng, n^2)
        ))

    end

    return cases

end


function predicted_jacobi_iterations(
    n,
    case_name;
    tol = TOL
)

    if case_name == "low_frequency" ||
       case_name == "high_frequency"

        rho = jacobi_spectral_radius(n)

        return ceil(
            Int,
            log(tol) / log(rho)
        )

    elseif case_name == "middle_frequency"

        # This particular mode has zero Jacobi
        # eigenvalue in exact arithmetic.

        return 1

    else

        return NaN

    end

end


function experiment_frequency()

    println("\n========================================")
    println("EXPERIMENT 4: FREQUENCY SENSITIVITY")
    println("========================================")

    rows = NamedTuple[]

    histories = NamedTuple[]

    for n in [15, 31, 63]

        A = poisson_matrix(n)

        for case in create_rhs_cases(n)

            b = case.b ./ norm(case.b)

            reference = reference_solution(
                A,
                b,
                n
            )

            for method in ITERATIVE_METHODS

                result = solve_method(
                    method,
                    A,
                    b,
                    n;
                    save_history = true
                )

                residual = relative_residual(
                    A,
                    result.u,
                    b
                )

                predicted_iterations =
                    method == "Jacobi" ?
                    predicted_jacobi_iterations(
                        n,
                        case.name
                    ) :
                    NaN

                push!(rows, (
                    method = method,
                    case = case.name,
                    seed = case.seed,
                    n = n,
                    N = n^2,
                    iterations = result.iterations,
                    predicted_iterations =
                        predicted_iterations,
                    converged = result.converged &&
                        residual <= 1.1 * TOL,
                    relative_residual = residual,
                    solver_error = relative_error(
                        result.u,
                        reference.u
                    )
                ))

                for (k, r) in result.history

                    push!(histories, (
                        method = method,
                        case = case.name,
                        seed = case.seed,
                        n = n,
                        iteration = k,
                        relative_residual = r
                    ))

                end

                println(
                    "n=", n,
                    " | ", case.name,
                    " | seed=", case.seed,
                    " | ", method,
                    " | iterations=",
                    result.iterations
                )

            end

        end

        save_csv(
            "experiment_4_frequency.csv",
            rows
        )

        save_csv(
            "experiment_4_frequency_history.csv",
            histories
        )

    end

    # Additional random-RHS CG scaling tests
    # on larger meshes.

    for n in [127, 255, 511]

        A = poisson_matrix(n)

        for seed in SEEDS

            rng = MersenneTwister(
                seed + n
            )

            b = randn(rng, n^2)

            b ./= norm(b)

            u_ref = solve_dst(b, n).u

            @assert relative_residual(
                A,
                u_ref,
                b
            ) <= 1e-8

            result = solve_cg(
                A,
                b
            )

            residual = relative_residual(
                A,
                result.u,
                b
            )

            push!(rows, (
                method = "CG",
                case = "random_rhs",
                seed = seed,
                n = n,
                N = n^2,
                iterations = result.iterations,
                predicted_iterations = NaN,
                converged = result.converged &&
                    residual <= 1.1 * TOL,
                relative_residual = residual,
                solver_error = relative_error(
                    result.u,
                    u_ref
                )
            ))

            println(
                "Large-grid random CG: n=",
                n,
                ", seed=",
                seed,
                ", iterations=",
                result.iterations
            )

        end

        save_csv(
            "experiment_4_frequency.csv",
            rows
        )

    end

    # Frequency sensitivity plots.

    for method in ITERATIVE_METHODS

        p = plot(
            yscale = :log10,
            xlabel = "Iteration",
            ylabel = "Relative residual",
            title = "$method: Frequency Sensitivity"
        )

        for case_name in [
            "low_frequency",
            "middle_frequency",
            "high_frequency",
            "multiple_modes",
            "random_rhs"
        ]

            selected = [
                r for r in histories
                if r.method == method &&
                   r.case == case_name &&
                   r.n == 63 &&
                   (
                       r.seed == 0 ||
                       r.seed == SEEDS[1]
                   )
            ]

            plot!(
                p,
                [r.iteration for r in selected],
                [
                    max(
                        r.relative_residual,
                        eps(Float64)
                    )
                    for r in selected
                ];
                marker = case_name == "middle_frequency" ?
                    :circle : :none,
                label = replace(
                    case_name,
                    "_" => " "
                )
            )

        end

        safe_name = replace(
            lowercase(method),
            "-" => "_"
        )

        save_figure(
            p,
            "figure_10_frequency_$(safe_name).png"
        )

    end

    # Summarise independent random seeds.

    summary_rows = NamedTuple[]

    for method in ITERATIVE_METHODS

        sizes = sort(
            unique([
                r.n for r in rows
                if r.method == method &&
                   r.case == "random_rhs"
            ])
        )

        for n in sizes

            selected = [
                r for r in rows
                if r.method == method &&
                   r.n == n &&
                   r.case == "random_rhs" &&
                   r.converged
            ]

            if isempty(selected)
                continue
            end

            iterations = [
                r.iterations for r in selected
            ]

            push!(summary_rows, (
                method = method,
                n = n,
                N = n^2,
                number_of_seeds = length(selected),
                mean_iterations = mean(iterations),
                std_iterations = length(iterations) > 1 ?
                    std(iterations) : 0.0,
                min_iterations = minimum(iterations),
                max_iterations = maximum(iterations)
            ))

        end

    end

    save_csv(
        "experiment_4_random_summary.csv",
        summary_rows
    )

    p = plot(
        xscale = :log10,
        yscale = :log10,
        xlabel = "Number of unknowns N",
        ylabel = "Mean iterations",
        title = "Random RHS: Three Independent Seeds"
    )

    for method in ITERATIVE_METHODS

        selected = [
            r for r in summary_rows
            if r.method == method
        ]

        plot!(
            p,
            [r.N for r in selected],
            [r.mean_iterations for r in selected];
            yerror = [
                r.std_iterations
                for r in selected
            ],
            marker = :circle,
            label = method,
            color = COLORS[method]
        )

    end

    save_figure(
        p,
        "figure_11_random_scaling.png"
    )

    return rows, summary_rows

end


# ==============================================================
# EXPERIMENT 5
# SOLVER TOLERANCE AND ERROR DECOMPOSITION
# ==============================================================

function experiment_tolerance()

    println("\n========================================")
    println("EXPERIMENT 5: ERROR DECOMPOSITION")
    println("========================================")

    rows = NamedTuple[]

    tolerances = [
        1e-2,
        1e-4,
        1e-6,
        1e-8,
        1e-10
    ]

    for n in [31, 63]

        problem = create_problem(n)

        A = problem.A
        b = problem.b

        reference = reference_solution(
            A,
            b,
            n
        )

        u_h = reference.u

        u_exact = problem.u_exact

        denominator = norm(u_exact)

        E_space =
            norm(u_h - u_exact) /
            denominator

        for method in ITERATIVE_METHODS

            for tol in tolerances

                bench = benchmark_solver(
                    method,
                    A,
                    b,
                    n;
                    tol = tol
                )

                result = bench.result

                u = result.u

                # Common normalisation ensures
                # that the triangle inequality holds.

                E_solver =
                    norm(u - u_h) /
                    denominator

                E_total =
                    norm(u - u_exact) /
                    denominator

                E_bound =
                    E_solver + E_space

                residual = relative_residual(
                    A,
                    u,
                    b
                )

                # Relative algebraic error bound:
                #
                # ||u-u_h||/||u_h||
                # <= κ(A) * relative residual

                condition_bound =
                    theoretical_condition(n) *
                    residual

                algebraic_error_relative =
                    relative_error(u, u_h)

                @assert E_total <=
                    E_bound + 1e-12

                @assert algebraic_error_relative <=
                    condition_bound + 1e-10

                # The total squared error also has
                # a cross term, which may be negative.
                #
                # ||e_solver + e_space||²
                # = ||e_solver||² + ||e_space||²
                # + 2 e_solverᵀ e_space

                e_solver = u - u_h

                e_space = u_h - u_exact

                cross_term =
                    2.0 * dot(
                        e_solver,
                        e_space
                    ) / denominator^2

                push!(rows, (
                    method = method,
                    n = n,
                    N = n^2,
                    tolerance = tol,
                    iterations = result.iterations,
                    converged = result.converged &&
                        residual <= 1.1 * tol,
                    runtime_seconds =
                        bench.median_time,
                    relative_residual = residual,
                    solver_error = E_solver,
                    spatial_error = E_space,
                    total_error = E_total,
                    triangle_bound = E_bound,
                    condition_bound =
                        condition_bound,
                    algebraic_error_relative =
                        algebraic_error_relative,
                    error_cross_term = cross_term,
                    solver_to_spatial_ratio =
                        E_solver / E_space
                ))

                @printf(
                    "n=%d | %-14s | tol=%.0e | solver=%.3e | spatial=%.3e | total=%.3e\n",
                    n,
                    method,
                    tol,
                    E_solver,
                    E_space,
                    E_total
                )

            end

        end

        save_csv(
            "experiment_5_tolerance.csv",
            rows
        )

        for method in ITERATIVE_METHODS

            selected = [
                r for r in rows
                if r.method == method &&
                   r.n == n &&
                   r.converged
            ]

            p = plot(
                [r.tolerance for r in selected],
                [
                    max(
                        r.solver_error,
                        eps(Float64)
                    )
                    for r in selected
                ];
                marker = :circle,
                xscale = :log10,
                yscale = :log10,
                xflip = true,
                xlabel = "Residual tolerance",
                ylabel = "Relative error",
                title = "$method: Error Decomposition",
                label = "Algebraic solver error"
            )

            plot!(
                p,
                [r.tolerance for r in selected],
                [r.total_error for r in selected];
                marker = :square,
                label = "Total error"
            )

            hline!(
                p,
                [E_space];
                linestyle = :dash,
                label = "Spatial error"
            )

            safe_name = replace(
                lowercase(method),
                "-" => "_"
            )

            save_figure(
                p,
                "figure_12_error_$(safe_name)_n$(n).png"
            )

        end

        p_cost = plot(
            xscale = :log10,
            yscale = :log10,
            xlabel = "Runtime (seconds)",
            ylabel = "Relative total error",
            title = "Accuracy-Cost Trade-off: n=$n"
        )

        for method in ITERATIVE_METHODS

            selected = [
                r for r in rows
                if r.method == method &&
                   r.n == n &&
                   r.converged
            ]

            plot!(
                p_cost,
                [
                    max(
                        r.runtime_seconds,
                        eps(Float64)
                    )
                    for r in selected
                ],
                [r.total_error for r in selected];
                marker = :circle,
                label = method,
                color = COLORS[method]
            )

        end

        hline!(
            p_cost,
            [E_space];
            linestyle = :dash,
            color = :gray,
            label = "Spatial error"
        )

        save_figure(
            p_cost,
            "figure_13_accuracy_cost_n$(n).png"
        )

    end

    return rows

end


# ==============================================================
# EXPERIMENT 6
# SPARSE FACTORISATION AND FILL-IN
# ==============================================================

function experiment_fill_in()

    println("\n========================================")
    println("EXPERIMENT 6: SPARSE FILL-IN")
    println("========================================")

    rows = NamedTuple[]

    for n in vcat(GRID_SIZES, LARGE_GRIDS)

        A = poisson_matrix(n)

        N = n^2

        original_nnz = nnz(A)

        original_storage =
            Base.summarysize(A)

        # ------------------------------------------------------
        # LU factor storage
        # ------------------------------------------------------

        F_lu = lu(A)

        L_lu = F_lu.L

        U_lu = F_lu.U

        lu_nnz =
            nnz(L_lu) + nnz(U_lu)

        lu_storage =
            Base.summarysize(L_lu) +
            Base.summarysize(U_lu)

        # The diagonal is stored in both factors.
        # Subtracting N gives a structural proxy,
        # not an exact count of newly created entries.

        lu_structural_count =
            lu_nnz - N

        push!(rows, (
            method = "LU",
            n = n,
            N = N,
            matrix_nnz = original_nnz,
            stored_factor_entries = lu_nnz,
            structural_count =
                lu_structural_count,
            factor_storage_ratio =
                lu_nnz / original_nnz,
            structural_growth_ratio =
                lu_structural_count / original_nnz,
            matrix_storage_bytes =
                original_storage,
            factor_storage_bytes =
                lu_storage
        ))

        # ------------------------------------------------------
        # Cholesky factor storage
        # ------------------------------------------------------

        F_chol = cholesky(
            Symmetric(A)
        )

        L_chol = sparse(F_chol.L)

        chol_nnz = nnz(L_chol)

        chol_storage =
            Base.summarysize(L_chol)

        # Equivalent symmetric structural count:
        #
        # 2*nnz(L) - N
        #
        # Only L is actually stored.

        chol_structural_count =
            2 * chol_nnz - N

        push!(rows, (
            method = "Cholesky",
            n = n,
            N = N,
            matrix_nnz = original_nnz,
            stored_factor_entries = chol_nnz,
            structural_count =
                chol_structural_count,
            factor_storage_ratio =
                chol_nnz / original_nnz,
            structural_growth_ratio =
                chol_structural_count /
                original_nnz,
            matrix_storage_bytes =
                original_storage,
            factor_storage_bytes =
                chol_storage
        ))

        println(
            "n=", n,
            " | nnz(A)=", original_nnz,
            " | LU stored=", lu_nnz,
            " | Cholesky stored=", chol_nnz
        )

        save_csv(
            "experiment_6_fill_in.csv",
            rows
        )

    end

    p1 = plot(
        xscale = :log10,
        yscale = :log10,
        xlabel = "Number of unknowns N",
        ylabel = "Stored matrix entries",
        title = "Sparse Factor Storage"
    )

    selected_A = [
        r for r in rows
        if r.method == "LU"
    ]

    plot!(
        p1,
        [r.N for r in selected_A],
        [r.matrix_nnz for r in selected_A];
        linestyle = :dash,
        color = :black,
        marker = :circle,
        label = "Original matrix"
    )

    for method in ["LU", "Cholesky"]

        selected = [
            r for r in rows
            if r.method == method
        ]

        plot!(
            p1,
            [r.N for r in selected],
            [
                r.stored_factor_entries
                for r in selected
            ];
            marker = :circle,
            label = method,
            color = COLORS[method]
        )

    end

    save_figure(
        p1,
        "figure_14_factor_entries.png"
    )

    p2 = plot(
        xscale = :log10,
        xlabel = "Number of unknowns N",
        ylabel = "Structural growth ratio",
        title = "Sparse Fill-in Growth"
    )

    for method in ["LU", "Cholesky"]

        selected = [
            r for r in rows
            if r.method == method
        ]

        plot!(
            p2,
            [r.N for r in selected],
            [
                r.structural_growth_ratio
                for r in selected
            ];
            marker = :circle,
            label = method,
            color = COLORS[method]
        )

    end

    save_figure(
        p2,
        "figure_15_fill_in_ratio.png"
    )

    p3 = plot(
        xscale = :log10,
        yscale = :log10,
        xlabel = "Number of unknowns N",
        ylabel = "Explicit factor storage (MiB)",
        title = "Factor Memory Requirements"
    )

    for method in ["LU", "Cholesky"]

        selected = [
            r for r in rows
            if r.method == method
        ]

        plot!(
            p3,
            [r.N for r in selected],
            [
                r.factor_storage_bytes / 1024^2
                for r in selected
            ];
            marker = :circle,
            label = method,
            color = COLORS[method]
        )

    end

    save_figure(
        p3,
        "figure_16_factor_memory.png"
    )

    return rows

end


# ==============================================================
# EXPERIMENT 7
# EMPIRICAL COMPLEXITY ANALYSIS
# ==============================================================

function loglog_regression(x, y)

    lx = log.(Float64.(x))

    ly = log.(Float64.(y))

    X = hcat(
        ones(length(lx)),
        lx
    )

    coefficients = X \ ly

    fitted = X * coefficients

    ss_res = sum(
        (ly - fitted).^2
    )

    ss_total = sum(
        (ly .- mean(ly)).^2
    )

    R2 = ss_total > 0.0 ?
        1.0 - ss_res / ss_total :
        NaN

    return (
        slope = coefficients[2],
        intercept = coefficients[1],
        R2 = R2
    )

end


function experiment_complexity(
    comparison_rows,
    random_summary
)

    println("\n========================================")
    println("EXPERIMENT 7: EMPIRICAL COMPLEXITY")
    println("========================================")

    rows = NamedTuple[]

    # Fit the common mesh range for all methods.

    for method in METHODS

        selected = [
            r for r in comparison_rows
            if r.method == method &&
               r.converged &&
               15 <= r.n <= 127
        ]

        if length(selected) >= 3

            fit = loglog_regression(
                [r.N for r in selected],
                [
                    max(
                        r.runtime_seconds,
                        eps(Float64)
                    )
                    for r in selected
                ]
            )

            push!(rows, (
                method = method,
                metric = "runtime_common_range",
                exponent = fit.slope,
                intercept = fit.intercept,
                R_squared = fit.R2,
                number_of_points = length(selected)
            ))

        end

    end

    # Fit extended range for faster solvers.

    for method in FAST_METHODS

        selected = [
            r for r in comparison_rows
            if r.method == method &&
               r.converged &&
               r.n >= 63
        ]

        if length(selected) >= 3

            fit = loglog_regression(
                [r.N for r in selected],
                [
                    max(
                        r.runtime_seconds,
                        eps(Float64)
                    )
                    for r in selected
                ]
            )

            push!(rows, (
                method = method,
                metric = "runtime_extended_range",
                exponent = fit.slope,
                intercept = fit.intercept,
                R_squared = fit.R2,
                number_of_points = length(selected)
            ))

        end

    end

    # Iteration scaling for random RHS.

    for method in ITERATIVE_METHODS

        selected = [
            r for r in random_summary
            if r.method == method &&
               r.number_of_seeds == length(SEEDS)
        ]

        if length(selected) >= 3

            fit = loglog_regression(
                [r.N for r in selected],
                [
                    r.mean_iterations
                    for r in selected
                ]
            )

            push!(rows, (
                method = method,
                metric = "random_rhs_iterations",
                exponent = fit.slope,
                intercept = fit.intercept,
                R_squared = fit.R2,
                number_of_points = length(selected)
            ))

        end

    end

    save_csv(
        "experiment_7_complexity.csv",
        rows
    )

    for row in rows

        @printf(
            "%-14s | %-25s | exponent=%.4f | R²=%.4f\n",
            row.method,
            row.metric,
            row.exponent,
            row.R_squared
        )

    end

    return rows

end


# ==============================================================
# 14. VISUALISATION OF THE NUMERICAL SOLUTION
# ==============================================================

function visualise_solution()

    println("\n========================================")
    println("SOLUTION VISUALISATION")
    println("========================================")

    n = 63

    problem = create_problem(n)

    u_h = solve_dst(
        problem.b,
        n
    ).u

    U_exact = reshape(
        problem.u_exact,
        n,
        n
    )

    U_numeric = reshape(
        u_h,
        n,
        n
    )

    U_error = abs.(
        U_numeric - U_exact
    )

    # Add boundary nodes to the visualisation.

    exact_full = zeros(n + 2, n + 2)

    numeric_full = zeros(n + 2, n + 2)

    error_full = zeros(n + 2, n + 2)

    exact_full[2:end-1, 2:end-1] .= U_exact

    numeric_full[2:end-1, 2:end-1] .= U_numeric

    error_full[2:end-1, 2:end-1] .= U_error

    coordinates = range(
        0.0,
        1.0;
        length = n + 2
    )

    common_limits = (
        min(
            minimum(exact_full),
            minimum(numeric_full)
        ),
        max(
            maximum(exact_full),
            maximum(numeric_full)
        )
    )

    p1 = heatmap(
        coordinates,
        coordinates,
        transpose(exact_full);
        xlabel = "x",
        ylabel = "y",
        title = "Exact Continuous Solution",
        aspect_ratio = :equal,
        color = :viridis,
        clims = common_limits
    )

    p2 = heatmap(
        coordinates,
        coordinates,
        transpose(numeric_full);
        xlabel = "x",
        ylabel = "y",
        title = "Finite Difference Solution",
        aspect_ratio = :equal,
        color = :viridis,
        clims = common_limits
    )

    p3 = heatmap(
        coordinates,
        coordinates,
        transpose(error_full);
        xlabel = "x",
        ylabel = "y",
        title = "Absolute Discretisation Error",
        aspect_ratio = :equal,
        color = :inferno
    )

    p4 = surface(
        coordinates,
        coordinates,
        transpose(numeric_full);
        xlabel = "x",
        ylabel = "y",
        zlabel = "u(x,y)",
        title = "Numerical Poisson Solution",
        color = :viridis,
        camera = (45, 35)
    )

    save_figure(
        p1,
        "figure_17_exact_solution.png"
    )

    save_figure(
        p2,
        "figure_18_numerical_solution.png"
    )

    save_figure(
        p3,
        "figure_19_spatial_error.png"
    )

    save_figure(
        p4,
        "figure_20_solution_surface.png"
    )

end


# ==============================================================
# 15. EXPERIMENTAL METADATA
# ==============================================================

function save_metadata()

    path = joinpath(
        OUTPUT_DIR,
        "experiment_metadata.txt"
    )

    open(path, "w") do io

        println(io, "Poisson Solver Study")

        println(io, "Julia version: ", VERSION)

        println(
            io,
            "Operating system: ",
            Sys.KERNEL
        )

        println(io, "CPU: ", Sys.CPU_NAME)

        println(
            io,
            "Logical CPU count: ",
            Sys.CPU_THREADS
        )

        println(
            io,
            "Julia threads: ",
            Threads.nthreads()
        )

        println(
            io,
            "BLAS threads: ",
            BLAS.get_num_threads()
        )

        println(
            io,
            "RAM bytes: ",
            Sys.total_memory()
        )

        println(io, "Common grids: ", GRID_SIZES)

        println(io, "Extended grids: ", LARGE_GRIDS)

        println(io, "Residual tolerance: ", TOL)

        println(io, "Maximum iterations: ", MAXITER)

        println(io, "Timing repetitions: ", REPEATS)

        println(io, "Random seeds: ", SEEDS)

        println(
            io,
            "Exact solution: sin(pi*x)^2*sin(pi*y)^2"
        )

        println(
            io,
            "Boundary condition: homogeneous Dirichlet"
        )

        println(
            io,
            "Discretisation: unscaled five-point matrix"
        )

        println(
            io,
            "All iterative solvers start from zero."
        )

        println(
            io,
            "Stopping criterion: norm(b-A*u)/norm(b)."
        )

        println(
            io,
            "Timings exclude matrix assembly and plotting."
        )

        println(
            io,
            "Direct solver timing includes factorisation and solve."
        )

        println(
            io,
            "DST timing includes spectral setup and transforms."
        )

        println(
            io,
            "CG uses recursive residuals with final true-residual verification."
        )

        println(
            io,
            "Reported allocations are not peak process memory."
        )

        println(
            io,
            "Factor storage excludes hidden library workspace."
        )

        println(
            io,
            "Factor storage uses library default orderings."
        )

        println(
            io,
            "Empirical exponents are finite-range regression estimates."
        )

        println(
            io,
            "The main manufactured solution is not a general random RHS."
        )

        println(
            io,
            "Random RHS tests are therefore included separately."
        )

    end

    println("Saved: experiment_metadata.txt")

end


# ==============================================================
# 16. MAIN PIPELINE
# ==============================================================

function main()

    println("========================================")
    println("TWO-DIMENSIONAL POISSON SOLVER STUDY")
    println("========================================")

    println("Julia version: ", VERSION)

    println("Results directory: ", OUTPUT_DIR)

    save_metadata()

    validate_and_warmup()

    mesh_rows = experiment_mesh()

    comparison_rows =
        experiment_comparison()

    history_rows =
        experiment_history()

    frequency_rows, random_summary =
        experiment_frequency()

    tolerance_rows =
        experiment_tolerance()

    fill_rows =
        experiment_fill_in()

    complexity_rows =
        experiment_complexity(
            comparison_rows,
            random_summary
        )

    visualise_solution()

    println("\n========================================")
    println("ALL EXPERIMENTS COMPLETED")
    println("========================================")

    println(
        "Mesh refinement records: ",
        length(mesh_rows)
    )

    println(
        "Solver comparison records: ",
        length(comparison_rows)
    )

    println(
        "Frequency records: ",
        length(frequency_rows)
    )

    println(
        "Tolerance records: ",
        length(tolerance_rows)
    )

    println(
        "Fill-in records: ",
        length(fill_rows)
    )

    println(
        "Complexity records: ",
        length(complexity_rows)
    )

    println("\nResults saved to:")

    println(OUTPUT_DIR)

end


main()
