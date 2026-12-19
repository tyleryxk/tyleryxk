# Numerical Solvers for the Two-Dimensional Poisson Equation

A Julia study of accuracy, conditioning, convergence and computational efficiency for the five-point finite-difference discretisation of the 2D Poisson equation with homogeneous Dirichlet boundary conditions.

[Full technical report](report.pdf) · [Julia implementation](poisson_experiments.jl) · [Original experimental results](archived_results/)

## Methods and experiments

Six solvers are compared: sparse LU, sparse Cholesky, Jacobi, Gauss–Seidel, conjugate gradient (CG) and a discrete sine transform (DST-I) solver. The stationary methods and CG are implemented explicitly; Julia's sparse linear algebra libraries and FFTW provide the direct and transform-based solvers.

The manufactured solution is $u(x,y)=\sin^2(\pi x)\sin^2(\pi y)$. The experiments examine spatial convergence, spectral conditioning, solver efficiency, residual histories, frequency-dependent convergence, stopping tolerance and sparse factor storage. All six methods are tested up to a $127\times127$ interior grid; LU, Cholesky, CG and DST are also tested up to $511\times511$ (261,121 unknowns).

## Selected results

- Second-order spatial convergence: the observed order on the finest grid was 2.00003.
- The spectral condition number grows as $O(h^{-2})$; conditioning deteriorates as spatial resolution increases.
- All 38 solver comparisons attained a relative residual of at most $10^{-8}$.
- At sufficiently small stopping tolerances, further reducing solver error brings little improvement in total accuracy because spatial discretisation error dominates.

**Largest common grid: 127 × 127**

| Method | Median solve time (ms) | Iterations |
| --- | ---: | ---: |
| Sparse LU | 37.912 | — |
| Sparse Cholesky | 23.013 | — |
| Jacobi | 5769.200 | 58,934 |
| Gauss–Seidel | 5386.698 | 29,468 |
| CG | 20.579 | 222 |
| DST | 1.421 | — |

Timings are medians of three runs on the original machine, with one BLAS and FFTW thread configured. They exclude matrix assembly and plotting but include direct factorisation and DST setup. The DST speed advantage exploits the separability of this particular problem; the measurements are not general performance guarantees.

![Spatial convergence](figures/spatial_convergence.png)

![Solver runtime](figures/runtime.png)

Additional figures: [conditioning](figures/conditioning.png), [residual histories](figures/residual_history.png), [error decomposition](figures/jacobi_error_decomposition.png), [factor storage](figures/factor_storage.png), and [spatial error](figures/spatial_error.png).

## Running the experiments

In the project directory, with Julia installed:

```bash
julia --project=. -e 'using Pkg; Pkg.add(["FFTW", "Plots"])'
julia --threads=1 --project=. poisson_experiments.jl
```

The original script includes a small-grid validation and warm-up before the full experiment pipeline; the larger-grid runs can take time. New outputs are written to `poisson_results/`, separate from the preserved original CSV results and metadata in `archived_results/`. Exact package versions were not captured; the original metadata records Julia 1.13.4 on Windows.

The archived spatial errors and condition numbers have also been independently cross-checked using a Python/SciPy DST reference. The original Julia source and archived numerical outputs are unchanged.
