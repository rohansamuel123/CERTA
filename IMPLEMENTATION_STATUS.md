# CERTA implementation status

## Implemented and checked

- [x] Continuous JSON and MPS input, sparse standard-form conversion, coordinate recovery, identical-row presolve, and Ruiz-style equilibration.
- [x] From-scratch Python and native C++17 PDHG, FP32 and FP64 execution, safe step bound, averaging, warm starts, CPU recovery, and iteration and time budgets.
- [x] Measured CPAR decisions, GSCR neighborhood selection and reduced correction with accept or rollback, CAMP precision escalation, and checkpoint recovery.
- [x] Original-LP numerical verification, portable certificate integrity checks, exact objective intervals for small rational checks, and exact verification of supported infeasibility and recession witnesses.
- [x] Seeded synthetic generation, experimental baselines and ablations, repeated runs, JSON/CSV/Markdown reports, plot exports, and measured example artifacts in `examples/`.
- [x] CLI, FastAPI, SQLite persistence, server-sent progress, cancellation, and React dashboard with connected solver, certificate, graph, decision, and benchmark views.
- [x] Seventeen automated tests passed on Windows after the Phase 3 changes, including C++ CPU parity and CUDA fallback regression tests. The existing Vite build and browser solve/certificate/benchmark checks previously passed.
- [x] General infeasibility and recession witness discovery uses independent HiGHS feasibility phases and exact rational verification on bounded instances.
- [x] Reoptimization accepts verified solution certificates as warm starts, API and library paths validate dimensions, and block-precision refinement is recorded.
- [x] Per-run process peak-working-set/RSS and CUDA-owned allocation telemetry are included in solver and benchmark records.

## Experimental and pending

- [x] Phase 3 hardware gate. CUDA 13.5 compiled for compute capability 12.0 on the RTX 5050 Laptop GPU. Strict CUDA fallback, device residency, diagnostic parity, and CPU–GPU verification tests pass.
- [x] Evaluate larger benchmark collections through the local Netlib MPS directory CLI. External datasets remain host-provided; a bundled archive is not fabricated.
- [x] External executable baseline protocol and runtime capability reporting are implemented for PDLP and cuPDLPx. Running them requires provisioned executables.
- [x] Process peak-memory and CUDA VRAM/owned-allocation telemetry are implemented. Platform peak working set and NVIDIA used-memory snapshots are reported.
- [ ] Add hardware-provisioned CUDA parity and general exact witness coverage beyond the configured 20,000-variable/constraint/entry limit.

## Phase 3 changes and checks

- [x] Split native CPU and CUDA into independent shared libraries. CUDA exposes a runtime probe with device name and memory, device-resident PDHG, cuBLAS objective and residual reductions, and CUDA event timing.
- [x] Added GPU iteration, transfer, diagnostics, and owned-allocation telemetry to solver records. Benchmark summaries exclude CPU fallbacks and cases without executed GPU iterations.
- [x] Confirmed native CPU fallback for missing CUDA, an initialization error, and a failed readback. An explicit CUDA request with the actual local environment ran native CPU PDHG and independently verified the transport result, with zero GPU iterations.
- [x] Built the CPU library with MinGW and independently verified the transport LP in both FP32 and FP64. The normal test suite skipped the CUDA hardware class. [CUDA build and validation notes](docs/cuda.md)

## Implementation decisions

Native CPU sparse operations use a small C++17 CSR implementation with a Python ctypes binding. The dashboard uses React, TypeScript, Vite, Recharts, Lucide, and project CSS. FastAPI runs one separate worker thread behind a bounded queue per local server. See [evaluation and limitations](docs/evaluation.md) for supported input and numerical scope.

