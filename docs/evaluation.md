# Experimental evaluation

## Reproduction

From the project root, run the following command to reproduce the included small synthetic suite.

```text
python -m certa.cli benchmark --suite synthetic --repeats 2 --time-limit 0.5 --output results.json --csv results.csv --markdown results.md
```

The suite uses 24 requested constraints, 40 variables, density 0.08, and seed 17 for sparse, localized, and degenerate families. It uses two repetitions, no warm-up, and the default 20,000-iteration cap. The JSON report stores solver configuration, verification tolerances, hardware and dependency versions, individual runs, and aggregates. The problem generator adds a diagonal anchor where possible, so actual density can differ from the requested value. Feasible instances use complementary primal and dual vectors. The ill-conditioned family uses deliberate row scaling and measures coefficient range. This range is a difficulty indicator. The near-boundary family plants tiny positive primal values.

The benchmark uses fixed CPU PDHG, fixed CUDA PDHG, fixed CUDA-to-CPU switching, CPAR with independent graph and precision ablations, full CERTA, recovery and preprocessing ablations, and SciPy's HiGHS interface as an external reference. Success depends on independent verification. The report preserves iteration limits and explicitly unavailable configurations. A paired CPU speedup is defined only when both paired runs pass the same numerical verification on the same LP.

## Observed results

The included report contains 60 records. Of 48 executable runs, 20 passed numerical verification and 28 reached the iteration limit. The remaining 12 records are unavailable CUDA configurations. HiGHS verified all six attempts. Fixed CPU PDHG and full CERTA each verified two of six attempts. Median elapsed times were approximately 0.151 seconds for fixed CPU PDHG and 0.203 seconds for full CERTA across their six attempts. The paired speedup applies to the two jointly verified attempts. This collection is too small to establish a general benefit. [Measured summary](../examples/benchmark-results.md)

The aggregated trace recorded 57 selective refinement attempts, 3 accepted corrections, and 22 explicit precision escalations. The tests independently cover an accepted correction, a rolled-back correction, a precision switch, recovery from an injected non-finite iterate, and native CPU parity.

## Known limitations and scope

- CUDA source and runtime integration are present. The provisioned Windows host compiles for compute capability 12.0 and passes strict hardware parity tests. CPU fallback is retained for unavailable or failed CUDA runtime paths. [CUDA backend](cuda.md)
- Native CPU code uses custom CSR traversal and a C ABI through Python ctypes. The Python engine uses SciPy sparse arrays. HiGHS runs only as the external baseline.
- Numerical verification is the default. Exact rational verification has a size cap. General infeasibility and recession detection, automatic rational reconstruction, and exact interval tracking across iterations remain outside the implemented scope.
- Wall-clock limits and cancellation are cooperative. A preprocessing step, matrix operation, verification pass, or external solver call can outlast the scheduled budget. The memory safeguard uses an estimated working set. Benchmark peak process and peak VRAM telemetry are pending.
- CPAR's cost estimates start from documented heuristics. The CUDA, PDLP, and cuPDLPx empirical comparisons and a Netlib performance profile remain pending. Local Netlib MPS files can be supplied to the existing CLI.
- The FastAPI service is designed for a single process on a trusted local machine. It uses one worker thread and caps queued jobs. Persisted high-volume traces and vectors live in filesystem artifacts with SQLite metadata. Multi-process task coordination and remote tenancy are outside the implementation.
- MPS input supports the listed continuous subset. Compressed MPS, uncommon extensions, LP text, integer models, and multiple named RHS, range, or bound vectors are unsupported.
- Incremental model edits, block-specific precision, and file-based large-vector certificates are future extensions.

