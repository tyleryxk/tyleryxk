# Stability and Conditional Convergence of Classical RK4

A formalisation in Lean 4 and Mathlib of the stability and global error analysis of the classical fourth-order Runge–Kutta method for ODEs on real normed vector spaces.

## Main results

Let the vector field $f(t,u)$ be uniformly Lipschitz in its state variable with constant $L$, and let $h\geq 0$ be the fixed time step.

- **One-step stability.** The RK4 update $\Phi_h$ satisfies

  $$\|\Phi_h(t,x)-\Phi_h(t,y)\|\leq R(Lh)\|x-y\|,$$

  where $R(z)=1+z+z^2/2+z^3/6+z^4/24$ and $R(z)\leq e^z$ for $z\geq0$.

- **Error propagation.** The global error satisfies $e_{n+1}\leq M e_n+\tau_n$ when the one-step map has Lipschitz bound $M$, with $\tau_n$ denoting the local error.

- **Conditional fourth-order convergence.** Given an exact initial state and local errors $\tau_n\leq Ch^5$, the formalisation establishes

  $$e_N\leq CT e^{LT}h^4,\qquad T=Nh.$$

  For fixed integration time and uniform constants $L$ and $C$, this gives fourth-order global accuracy as the step size decreases.

## Formal development

| Lean declaration | Mathematical result |
| --- | --- |
| `RK4System.norm_stages_weightedSum_sub_le` | Bound on the weighted stage differences |
| `RK4System.norm_step_sub_step_le` | One-step stability |
| `ErrorProblem.globalError_succ_le` | Global error recurrence |
| `error_le_mul_pow` | General bound for a finite affine recurrence |
| `ErrorProblem.globalError_le_fourth_order` | Conditional global error estimate |

The fifth-order local error bound is an explicit hypothesis, not a theorem proved here. The reference trajectory is not separately required to satisfy the ODE. The development concerns Lipschitz stability, rather than the absolute stability region.

[Lean source](RK4.lean)

Imperial College London, Formalising Mathematics coursework, December 2026. The original source is preserved; the coursework write-up acknowledges AI assistance with Lean syntax, debugging and proof strategies. The file imports Mathlib and requires a compatible Lean 4/Mathlib environment; the original toolchain version is not recorded here.
