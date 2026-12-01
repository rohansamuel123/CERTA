# CERTA Project Guide

CERTA stands for **Certificate-Guided Adaptive Optimization**. It solves continuous linear programs, records how the solver adapts during a run, and checks the resulting solution with an independent verifier. This guide covers the project idea, installation, hands-on use, benchmark evidence, and a presentation you can deliver with a live demo.

## The project in 30 seconds

> CERTA takes a linear optimization problem, such as finding the cheapest way to ship goods while meeting supply and demand. A custom sparse solver improves a candidate solution over time. It can change precision, refine a small region of the problem, or restart when progress stalls. A separate verifier checks the candidate against the supplied problem. The project asks whether those adaptive choices improve the time or resources needed to obtain a verified result.

The research comparison is **fixed CPU PDHG versus adaptive CERTA under the same problem, budget, and verification criteria**. The dashboard also reports HiGHS as an external reference. The included benchmark shows that adaptive behavior occurs in practice. Its results leave the general performance question open.

## The transport example

Two suppliers each have five units. The two destinations need six and four units. For the routes `[S1→D1, S1→D2, S2→D1, S2→D2]`, the per-unit costs are `[1, 4, 3, 2]`. Find nonnegative shipment amounts that satisfy all four totals at minimum cost.

The optimal allocation is **[5, 0, 1, 4]**, with total cost **16**. There is a simple way to check it by hand. Write the first shipment as `t`. The constraints force the other three shipments to be `5 − t`, `6 − t`, and `t − 1`. Feasibility requires `1 ≤ t ≤ 5`. The total cost is `36 − 4t`, which reaches its minimum at `t = 5`. The solver works in floating point, so the displayed solution may differ by a small amount. [Bundled JSON model](examples/transport.json) · [Bundled MPS model](examples/transport.mps)

## How the solver works

```text
JSON or MPS → canonical sparse LP → preprocessed problem → PDHG iterations
                                                               ↓
                                       residuals, duality gap, and progress
                                                               ↓
                                       continue, refine, change precision,
                                               or restart when indicated
                                                               ↓
                                          independent certificate check
```

CERTA rewrites the input in standard form, **minimize cᵀx subject to Ax = b and x ≥ 0**. It preserves a map back to the original variables and equations. Sparse storage keeps the coefficients that are actually present, which matters when most matrix entries are zero.

| Component                                                    | Role                                                                                                                                                                            |
| ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **PDHG** · Primal-Dual Hybrid Gradient                       | Updates the decision variables and dual multipliers using sparse matrix-vector products. It is implemented in Python and native C++.                                            |
| **CPAR** · Certificate-Guided Predictive Adaptive Refinement | Uses recent progress and measured costs to decide whether to keep iterating or try a different action.                                                                          |
| **GSCR** · Graph-Based Selective Constraint Refinement       | Starts from larger residuals, selects a local group of related variables and constraints, and tries a smaller correction. CERTA evaluates the full problem before accepting it. |
| **CAMP** · Certificate-Driven Adaptive Mixed Precision       | Can start working in FP32 and switch to FP64 when the diagnostics justify it.                                                                                                   |
| **Independent verifier**                                     | Reconstructs the standard problem from the original model and checks the candidate. It can also check exact rational certificates and supported witnesses on small instances.   |

A **primal residual** describes how closely the constraints are satisfied. A **dual residual** measures violations of the dual constraints. The **duality gap** compares the primal and dual objective values. Numerical verification uses configured tolerances. Exact optimality requires a successful exact check, including feasibility and matching objective bounds. An iteration or time limit is a separate outcome and does not by itself establish that the model is infeasible. [Algorithm and verification details](docs/algorithms.md)

## How to run it

Run the commands below from the CERTA repository root. This checkout is at `D:\projects\el\aa_el`.

### Start the dashboard

If the frontend is already built and the Python dependencies are installed, run the last command only. For a fresh setup, use Python 3.10 or newer and Node.js 22.

```powershell
python -m pip install -e ".[test]"
Set-Location frontend
npm.cmd ci
npm.cmd run build
Set-Location ..
python -m uvicorn certa.api:app --host 127.0.0.1 --port 8000
```

Keep that terminal running and open the dashboard. The Python CPU backend works without a native build. The **CPU** option uses the native library when available and otherwise falls back to Python. **Python reference** selects the Python engine directly. The FastAPI server stores experiment metadata in SQLite and result artifacts under `.certa/` by default. [Open the dashboard](http://127.0.0.1:8000/) · [Open the API reference](http://127.0.0.1:8000/docs)

### Run and verify a problem in the dashboard

1. Open **Optimization workspace**, choose **Manual JSON**, and click **Validate problem**. The prefilled model is the transport example. For your own model, use **Upload file** or edit the JSON.
2. Set **Compute backend** to **CPU** and leave the adaptive strategy selected. Click **Start optimization**.
3. In **Live solver monitor**, find the final status, objective, residuals, gap, and actual backend. The transport result should show an objective near **16** and **Verified within tolerance**.
4. Open **Certificate inspector** for the completed run. Show the verification method, problem hash, metrics, and solution vectors. You can download the certificate and recheck it using the same problem.
5. Use **Experiment history** to reopen runs. Use **Benchmark comparison** to compare strategies on the selected model, inspect individual outcomes, and export CSV or JSON.

### Run from the command line

```powershell
python -m certa.cli system-info
python -m certa.cli solve examples/transport.json --backend cpu --certificate transport-cert.json
python -m certa.cli verify examples/transport.json transport-cert.json
python -m unittest discover -s tests -v
```

The CLI also accepts continuous MPS files. A JSON model needs a matrix `A` or sparse `entries` triplets, a right-hand-side vector `b`, and an objective vector `c`. Optional fields specify row senses, variable bounds, objective direction, and offset. The default model minimizes over nonnegative variables with equality constraints. [Input and CLI reference](README.md)

### Try an adaptive run and reproduce the benchmark

For an adaptive demo, open **Numerical failure lab** and generate a localized instance with **20 constraints**, **32 variables**, **density 0.08**, **seed 17**, and **coefficient spread 3**. Run it with the adaptive strategy, **Python reference**, automatic precision, an iteration limit of **4,000**, and a time budget of **5 seconds**. A local run showed FP32-to-FP64 escalation and both accepted and rejected graph corrections. The exact decisions can vary because they depend partly on measured elapsed time. Use **Adaptive decision explorer** for decision history and **Graph refinement explorer** for the selected neighborhood and the before-and-after merit.

To repeat the checked-in synthetic suite and save the individual outcomes:

```powershell
python -m certa.cli benchmark --suite synthetic --repeats 2 --time-limit 0.5 --output results.json --csv results.csv --markdown results.md
```

## Results and current limits

| Included benchmark  | Result                                                                |
| ------------------- | --------------------------------------------------------------------- |
| Total records       | 60                                                                    |
| Executable attempts | 48, of which 20 verified and 28 reached the iteration limit           |
| CUDA configurations | 12 recorded as unavailable                                            |
| Fixed CPU PDHG      | 2 of 6 verified, median runtime about 0.151 s across all six attempts |
| Full CERTA          | 2 of 6 verified, median runtime about 0.203 s across all six attempts |
| HiGHS reference     | 6 of 6 verified, median runtime about 0.003 s                         |

The median runtimes include attempts that hit the iteration limit. The results apply to this small seeded suite and host and leave any general speed advantage unestablished. A performance comparison should show both verified counts and runtime, and reserve speedup calculations for runs that pass the same verification criteria. [Measured summary](examples/benchmark-results.md) · [Benchmark plot](examples/benchmark-results.png) · [Experimental methodology](docs/evaluation.md)

The latest recorded Windows validation passed **17 tests**, with CUDA hardware tests skipped in the normal suite. The CUDA implementation and strict validation tests are in place. The RTX 4050 is visible to the driver, and actual CUDA compilation and CPU–GPU parity are pending because this host lacks the CUDA toolkit and a supported host compiler. Use CPU for the presentation. The solver targets continuous LPs. Integer models are outside its supported scope, and general infeasibility detection and large-scale validation remain open. [Implementation status](IMPLEMENTATION_STATUS.md) · [CUDA build and validation](docs/cuda.md)

## How to present it

Use the transport example as the main demo. It is quick to explain, has a known answer, and lets the audience see how a result becomes verified.

| Time      | What to show                              | What to say                                                                                                                                      |
| --------- | ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| 0:00–0:45 | Transport problem and four routes         | “Our goal is to meet demand at minimum cost. This example has a known optimum of 16.”                                                            |
| 0:45–1:45 | Solver flow and components                | “PDHG proposes a solution. Residuals and progress inform adaptive actions, and an independent checker reviews the result.”                       |
| 1:45–3:45 | Workspace → live monitor → certificate    | “Here are the actual objective and residuals from this run. I can download the certificate and ask the verifier to check it separately.”         |
| 3:45–4:30 | Saved adaptive experiment                 | “This event shows where the solver tried a local correction or increased precision. The history records which action it took and what followed.” |
| 4:30–5:30 | Measured benchmark and next research step | “Fixed CPU PDHG and CERTA each verified two of six attempts. The next comparison needs a larger test set and a validated GPU build.”             |

Before presenting, confirm the dashboard starts, run the transport case once, and reopen the completed run from **Experiment history**. Save a localized run in advance if you plan to show graph corrections or a precision switch. If the dashboard is unavailable during the presentation, run the two CLI solve and verify commands. If time is short, show the transport certificate and the saved benchmark table.

### Likely questions

- **What did you build?** A sparse LP solver, adaptive controller, independent verifier, reproducible evaluation tools, and a dashboard that exposes run decisions and outcomes.
- **Does CERTA use HiGHS to solve?** CERTA runs its own PDHG implementation. The benchmark runner calls HiGHS as a separately reported reference.
- **Can we claim the answer is exactly optimal?** For the transport model, the hand calculation gives an exact optimum. A normal CERTA run reports numerical verification within configured tolerances. An exact certificate has its own verification status.
- **Why might FP32 change to FP64?** Precision can affect progress and residual calculations. CERTA compares working-precision and higher-precision diagnostics before acting.
- **Is it faster?** The measured suite is too small to establish a general speed advantage. It does show which runs verified, where attempts reached their limits, and when adaptive actions occurred.
- **Did it run on the GPU?** The demonstrated and measured runs used CPU execution. The CUDA backend still needs a compiled build and hardware parity check.
