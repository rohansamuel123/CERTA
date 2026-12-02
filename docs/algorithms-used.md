# Algorithms used by CERTA

This document describes what the current implementation actually does when it
solves and checks a continuous linear program (LP). It distinguishes established
algorithms and libraries from CERTA's project-specific adaptive logic.

## Short answer: did we create our own algorithm?

CERTA does **not** invent the underlying primal-dual optimization method.
Its main optimizer is Primal-Dual Hybrid Gradient (PDHG), an established
first-order method. CERTA implements PDHG itself in Python, C++17, and CUDA
rather than calling HiGHS to do its normal optimization.

The project-specific research work is the adaptive system around PDHG:

- **CPAR** predicts the likely cost of continuing and selects the next action.
- **GSCR** chooses a residual-relevant part of the constraint-variable graph
  for a local PDHG correction.
- **CAMP** uses diagnostics to decide when to escalate precision.

These are implemented methods and named CERTA components, but their names do
not by themselves establish theoretical novelty. The controller uses heuristic
cost and risk estimates; the complete adaptive policy is experimental and does
not have a general convergence or speedup guarantee. A precise research claim
should therefore be about this implementation and its measured behavior, not
that PDHG, mixed precision, graph refinement, or certificates were invented
here.

## End-to-end solving flow

```text
JSON/MPS input
    ↓
Validate and convert original LP to sparse standard form
    ↓
Presolve duplicates and scale rows/columns
    ↓
Try bounded HiGHS phases to find exact-checkable infeasibility
or recession witnesses
    ↓
Run PDHG on Python, native CPU, or CUDA
    ↓
Measure residuals, duality gap, merit, progress, and elapsed time
    ↓
CPAR chooses continue / selective correction / full CPU phase /
precision escalation / restart
    ↓
Check a candidate against the original problem and issue a certificate
```

Witness discovery is optional work at the start of small solves. It uses
SciPy's HiGHS interface to propose witnesses; CERTA's rational checker must
validate them before CERTA reports an infeasibility or unboundedness
certificate. HiGHS is also included as a separately reported benchmark
baseline. It does not replace PDHG as CERTA's ordinary optimizer.

## Input conversion and sparse preprocessing

### Standard-form transformation

The solver converts supported continuous LPs to

```text
minimize    cᵀx
subject to  Ax = b
            x ≥ 0
```

The conversion in [`certa/model.py`](../certa/model.py):

- Adds slack or surplus variables for inequalities.
- Shifts lower-bounded variables, reflects upper-only variables, splits free
  variables into positive and negative parts, and substitutes fixed variables.
- Adds rows for finite upper bounds after a lower-bound shift.
- Negates the objective for maximization and preserves the objective offset.
- Keeps a coordinate map so the solution can be returned in original variables.

Integer programming, quadratic programming, and mixed-integer models are not
supported.

### Presolve and equilibration

[`certa/preprocess.py`](../certa/preprocess.py) removes zero equalities and
exact duplicate equalities with matching right-hand sides. It then performs
five clipped Ruiz-style row/column infinity-norm scaling rounds by default.
Solutions and dual variables are mapped back to the unscaled coordinates.

The solver uses SciPy's sparse CSR/CSC data structures. The native CPU and CUDA
implementations store sparse matrices in CSR form. These are data structures
and preprocessing techniques, not a separate LP optimizer.

## Main optimization: PDHG

[`certa/pdhg.py`](../certa/pdhg.py) implements the reference iteration. Given
current primal `x`, dual `y`, extrapolated primal `x̄`, and steps `τ` and `σ`:

```text
y⁺  = y + σ(b − A x̄)
x⁺  = max(0, x − τ(c − Aᵀ y⁺))
x̄⁺ = 2x⁺ − x
```

The code chooses step sizes using the Schur bound
`sqrt(||A||₁ ||A||∞)`, with a safety factor. It can also maintain ergodic
averages of primal and dual iterates.

The same update is implemented in:

- Python/SciPy sparse operations: reference/fallback implementation.
- [`core/pdhg.cpp`](../core/pdhg.cpp): native C++17 CPU implementation.
- [`core/cuda.cu`](../core/cuda.cu): CUDA implementation using cuSPARSE for
  sparse matrix-vector operations and cuBLAS for diagnostics/reductions.

These are backend implementations of PDHG, not different algorithms.
CUDA keeps working vectors and sparse data on the device across batches, then
reads data back for monitoring and verification. Runtime failures can recover
on CPU from a host-side checkpoint.

## CERTA adaptive components

### CPAR: predictive action selection

The [`Controller`](../certa/controller.py) estimates convergence from a
sliding window of log-merit values. Linear regression estimates progress rate;
explained variation estimates confidence. It combines these with observed
batch/action costs to compare a projected continuation against alternative
actions.

Eligibility also uses dwell time, cooldown, retries, remaining budget,
hysteresis, and estimated uncertainty/failure penalties. This is a
project-specific heuristic policy, not an exact optimizer over all possible
solver schedules.

### GSCR: graph-based selective correction

[`certa/graph.py`](../certa/graph.py) treats constraints and variables as a
bipartite graph:

1. Rank constraint rows by scaled primal residual.
2. Use breadth-first traversal to select related variables and affected rows,
   subject to size limits.
3. Build a reduced LP correction with unselected coordinates held fixed.
4. Run PDHG on that reduced problem and reintegrate the candidate.
5. Accept the correction only when full-problem merit improves by more than
   one percent; otherwise retain the previous iterate.

Full-problem evaluation and the independent verifier matter because changing
part of the primal/dual vectors can worsen conditions outside the selected
neighborhood.

### CAMP: precision escalation

When precision is automatic, [`certa/solver.py`](../certa/solver.py) can start
in FP32 for an adaptive run with a moderate prepared coefficient range.
Diagnostics are evaluated in FP64 on the CPU/original problem. A rounding
signal or lack of progress may cause the controller to rebuild the working
state in FP64.

Recovery can also switch to FP64, reduce the step scale, restart from a saved
candidate, or fall back from CUDA/native execution to CPU/Python.

The optional `block_precision` setting currently makes a GSCR reduced
correction use FP64 while the main iterate is FP32. It is not a general
coordinate-wise mixed-precision engine.

### Candidate monitoring and stopping

[`certa/quality.py`](../certa/quality.py) measures:

- Standard-form primal residual.
- Positive-part dual infeasibility.
- Primal-dual objective gap.
- Original row and bound violations.
- Non-negativity and complementarity diagnostics.

The controller's merit is the largest normalized required error. A candidate
that meets configured tolerances is then sent to the verifier. Time limits,
iteration limits, and cancellation are explicit outcomes; none implies that
the LP is infeasible.

## Witness search and certificate checking

### Infeasibility and unboundedness witnesses

For small enough standard-form problems, [`discover_witness`](../certa/verify.py)
uses SciPy `linprog`/HiGHS to propose:

- A Farkas infeasibility witness `y` with `Aᵀy ≥ 0` and `bᵀy < 0`.
- An unboundedness witness consisting of a feasible point `x` and a direction
  `d` with `Ad = 0`, `d ≥ 0`, and `cᵀd < 0`.

The search is size-limited. HiGHS' status alone is not accepted as CERTA's
certificate: proposed vectors must pass the exact rational witness checker.
Numerical LP solvers can return approximate vectors that fail this exact test;
in that case the result is not certified.

### Numerical verification

The verifier reconstructs standard form from the original input and recomputes
the candidate metrics in FP64. A successful numerical result is reported as
`NUMERICALLY_VERIFIED_WITHIN_TOLERANCE`. This means the supplied residual,
bound, and gap tests pass the configured tolerances; it is not the same claim
as exact rational optimality.

### Exact rational verification

For problems within the exact-check size limit, [`certa/verify.py`](../certa/verify.py)
uses Python `Fraction` arithmetic to interpret the stored binary64 coefficients
and certificate vectors exactly. Exact primal/dual feasibility and equal
objective endpoints can establish `OPTIMAL_CERTIFIED`. Exact witness
conditions can establish `INFEASIBLE_CERTIFIED` or `UNBOUNDED_CERTIFIED`.
Exact checking is explicitly requested; ordinary solver runs generally report
numerical verification instead.

Certificate hashes detect changes to the certificate document. The mathematical
verification is based on recomputed feasibility/objective conditions, not on
the hash.

## Algorithms and libraries not used as CERTA's main solver

| Method or library | How this repository uses it |
| --- | --- |
| SciPy `linprog` with HiGHS | Proposes bounded-size infeasibility/recession witnesses and serves as a benchmark baseline. |
| PDLP / cuPDLPx | Optional external benchmark adapters, enabled only when local executables are configured. They are not required for CERTA solving. |
| Simplex / interior point | Not used by CERTA's PDHG solving loop. |
| Exact rational arithmetic | Used by the small-instance certificate checker, not by the iterative optimizer. |

Benchmark variants include fixed CPU PDHG, CUDA PDHG, fixed CUDA-to-CPU
switching, CPAR ablations, full CERTA, and HiGHS. External PDLP/cuPDLPx runs
require local executables and follow the configured JSON input/output protocol.
Benchmark success is counted only when a result meets the applicable
verification criteria.

## What “optimal solution” means in CERTA

CERTA can produce different levels of outcome:

- **`NUMERICALLY_VERIFIED_WITHIN_TOLERANCE`**: the independent FP64 checks pass
  the requested tolerances.
- **`OPTIMAL_CERTIFIED`**: the exact rational checker proves feasibility and
  matching primal/dual objective bounds.
- **`FEASIBLE_NOT_OPTIMAL`**: a feasible candidate exists, but optimality was
  not established.
- **Limit/failure statuses**: no verified optimum was obtained within the
  available budget or numerical execution failed.
- **`INFEASIBLE_CERTIFIED` / `UNBOUNDED_CERTIFIED`**: exact witnesses establish
  those outcomes, rather than an unsuccessful optimization run.

Thus, CERTA does not promise that every input will yield a certified optimum.
It reports whether it found a candidate satisfying numerical tolerances or
obtained an exact certificate, and preserves failures/limits as distinct
statuses.

## References

- Chambolle and Pock, [A First-Order Primal-Dual Algorithm for Convex Problems
  with Applications to Imaging](https://doi.org/10.1007/s10851-010-0251-1).
- Applegate et al., [Practical Large-Scale Linear Programming using
  Primal-Dual Hybrid Gradient](https://proceedings.neurips.cc/paper/2021/hash/a8fbbd3b11424ce032ba813493d95ad7-Abstract.html).
- Ruiz, [A Scaling Algorithm to Equilibrate Both Rows and Columns Norms in
  Matrices](https://epubs.stfc.ac.uk/manifestation/271/raltr-2001034.pdf).
- [cuPDLPx](https://arxiv.org/abs/2507.14051), referenced as an optional
  external comparison, not a built-in solver dependency.
