# Algorithms and correctness

## Model and coordinate maps

CERTA converts a continuous LP to minimization of cᵀx subject to Ax = b and x ≥ 0. The saddle point uses L(x,y) = cᵀx + yᵀ(b − Ax). The dual maximizes bᵀy with Aᵀy ≤ c. Each original variable is represented through an affine map. Lower-bounded variables are shifted. Upper-only variables are reflected. Free variables are split. Fixed variables move to the affine constant, right-hand side, and objective offset. Inequalities gain nonnegative slack or surplus variables. Finite bounds on shifted variables become additional rows. The sign of the objective is reversed for maximization.

Presolve removes equalities 0 = 0 and exact duplicate equalities with identical right-hand sides. Assigning zero dual multipliers to the removed copies preserves the dual value and constraints. For positive diagonal R and D, the scaled system has A′ = RAD, b′ = Rb, c′ = Dc. Recover x = Dx′ and y = Ry′. Five clipped Ruiz-style rounds scale row and column infinity norms. Degenerate rows and columns use unit factors.

## PDHG

The dual step is y⁺ = y + σ(b − A x̄). The primal step is x⁺ = max(0, x − τ(c − Aᵀy⁺)). Extrapolation sets x̄⁺ = 2x⁺ − x. CERTA uses the Schur bound B = √(||A||₁ ||A||∞), which bounds the spectral norm in exact arithmetic. For primal weight w and multiplier γ ≤ 1, τ = 0.9γ/(Bw) and σ = 0.9γw/B. Their product satisfies τσ||A||₂² ≤ 0.81γ² for nonzero A in exact arithmetic. A zero matrix uses B = 1. Each batch can compare its last iterate with its ergodic average. Restart resets extrapolation and averaging. Full refinement changes the positive primal weight while preserving the same product bound.

## CPAR and CAMP

1. Compute standard-form primal and dual feasibility residuals, original row and bound errors, duality gap, and complementarity. Merit is the largest required error divided by its acceptance threshold.
2. Regress log merit against iteration over a sliding window. Derive confidence from explained variation. Use measured batch times to project the continuation cost when the rate and confidence are adequate. Use a finite fallback horizon when the rate estimate is weak.
3. Compare continuing, selective correction, full CPU refinement, precision escalation, and restart. Add uncertainty, switching, and failure penalties. Apply dwell, cooldown, retry, hysteresis, and remaining-time conditions.
4. Record the candidate estimates, controller rule, selected action, and measurable elapsed cost. Update the action estimates using observed times and gains.
5. Independently check candidates once they pass numerical stopping conditions. Preserve the best verified feasible candidate under the budget.

Automatic precision can start in FP32 when the prepared coefficient range is moderate. Original data and diagnostic arithmetic use FP64. A comparison between low- and high-precision primal residuals provides a rounding signal for CPAR, alongside progress and numerical merit. Escalation rebuilds FP64 working data from the original prepared coefficients. Non-finite iterates can trigger recovery from a saved best candidate, reduced steps, FP64, and a CPU fallback. The fixed-step convergence conditions apply to each compatible fixed phase. The complete adaptive policy is an empirical research method.

## GSCR

The canonical constraint-variable graph uses CSR row adjacency and CSC variable adjacency. A heap ranks seed rows by absolute residual divided by one plus the maximum coefficient magnitude. Breadth-first traversal proposes incident variables and expands through their constraint neighbors. Selection caps apply to both variables and affected rows. Before admitting a variable, the selector includes all of its incident rows.

Given selected variables S and affected rows T, the reduced problem uses A[T,S], the selected costs, and right-hand side A[T,S]x[S] − r[T]. This freezes the current coordinates outside S. Reduced PDHG produces both primal and dual candidates. CERTA reintegrates the candidate and accepts it when the full-problem merit decreases by more than 1%. Rejected candidates leave the ongoing iterate untouched. Subsequent attempts can expand the neighborhood. Full refinement remains eligible when progress stalls.

A local correction can alter dual feasibility in columns outside the selected block. Full evaluation accounts for these columns, and independent verification reads the original LP again. Therefore local optimization alone cannot produce a verified result. This argument addresses the verification gate. Convergence of the changing adaptive policy remains a research question.

## Certificates and weak duality

For numerical checks, CERTA uses normalized L₂ primal and positive-part dual residuals, signed objective difference, absolute normalized gap for acceptance, original bound and row checks, and a complementarity diagnostic. Relative and absolute tolerances are applied explicitly. Numerical verification establishes the requested tolerance conditions.

For a small supported instance, the rational verifier interprets the stored binary64 original coefficients exactly and recomputes the affine shift contributions using fractions. If primal and dual vectors are exactly feasible, weak duality supplies an exact objective interval. Equal endpoints establish an exact optimum. The exact verifier also accepts a Farkas witness satisfying Aᵀy ≥ 0 and bᵀy < 0, or an exactly feasible starting point and a direction satisfying Ad = 0, d ≥ 0, and cᵀd < 0. The solver automatically generates witnesses for certain simple contradictions and recession cases.

The JSON certificate includes problem hash, vector data, tolerance configuration, objective and residual claims when applicable, and a SHA-256 checksum. The checksum detects artifact changes. The verification result depends on independently recomputed mathematics.

## Complexity

For m rows, n columns and z nonzeros, sparse storage is O(z + m + n). One PDHG step performs two sparse products and vector updates in O(z + m + n). Over k steps this gives O(k(z + m + n)) excluding preprocessing, monitoring, and action work. Standard-form conversion and scaling increase work according to transformed dimensions. Both graph conversion and floating-point verification use O(z + m + n) work and storage.

For s seed rows, ranking uses O(m log(s + 1)) time. BFS visits adjacency lists for discovered rows and attempted columns. The implementation also performs bounded set unions and sorts newly discovered row identifiers. Slicing the selected CSR columns scans the original stored entries in the current SciPy implementation. For a reduced mₛ by nₛ matrix with zₛ nonzeros, r local PDHG steps use O(r(zₛ + mₛ + nₛ)) work. Reintegration and full acceptance include an O(z + m + n) diagnostic pass. Log-window regression is O(w) per decision for window size w. Backend changes add allocation, precision conversion, and possible transfer costs. CUDA wall time depends on bandwidth, sparsity structure, synchronization, and kernel launches. Exact rational verification requires additional arithmetic depending on integer bit lengths.

## References

- Chambolle and Pock, *A First-Order Primal-Dual Algorithm for Convex Problems with Applications to Imaging*. [Journal article](https://doi.org/10.1007/s10851-010-0251-1)
- Applegate et al., *Practical Large-Scale Linear Programming using Primal-Dual Hybrid Gradient*. [NeurIPS proceedings](https://proceedings.neurips.cc/paper/2021/hash/a8fbbd3b11424ce032ba813493d95ad7-Abstract.html)
- Ruiz, *A Scaling Algorithm to Equilibrate Both Rows and Columns Norms in Matrices*. [Technical report](https://epubs.stfc.ac.uk/manifestation/271/raltr-2001034.pdf)
- *cuPDLPx: A Further Enhanced GPU-Based First-Order Solver for Linear Programming*. [Preprint](https://arxiv.org/abs/2507.14051)

