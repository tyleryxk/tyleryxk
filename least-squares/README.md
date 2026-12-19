# Formalising Least Squares in Lean 4

A mathematical formalisation of optimality and uniqueness in linear least squares, using Lean 4 and Mathlib.

Let `X` be a real matrix, `y` a response vector and `β̂` a solution of the normal equations. The development establishes:

- Orthogonality of the residual to the column space of `X`.
- Decomposition of the residual sum of squares: the loss at any parameter equals the loss at the normal-equation solution plus the squared norm of the difference in fitted values.
- Global optimality of a normal-equation solution and a characterisation of all minimisers.
- Uniqueness under linear independence of the columns, and nonuniqueness when there is a nonzero kernel direction.

The existence of a solution to the normal equations is assumed, not proved.

[Lean source](LeastSquares.lean)

The source imports Mathlib and is preserved from the original project. It can be opened in a compatible Lean 4/Mathlib project; the original toolchain version is not recorded here.
