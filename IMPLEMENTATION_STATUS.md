# CERTA implementation status

## Implemented and checked

- [x] Continuous JSON and MPS input, sparse standard-form conversion, coordinate recovery, identical-row presolve, and Ruiz-style equilibration.
- [x] From-scratch Python and native C++17 PDHG, FP32 and FP64 execution, safe step bound, averaging, warm starts, CPU recovery, and iteration and time budgets.
- [x] Measured CPAR decisions, GSCR neighborhood selection and reduced correction with accept or rollback, CAMP precision escalation, and checkpoint recovery.
- [x] Original-LP numerical verification, portable certificate integrity checks, exact objective intervals for small rational checks, and exact verification of supported infeasibility and recession witnesses.
- [x] Seeded synthetic generation, experimental baselines and ablations, repeated runs, JSON/CSV/Markdown reports, plot exports, and measured example artifacts in `examples/`.
- [x] CLI, FastAPI, SQLite persistence, server-sent progress, cancellation, and React dashboard with connected solver, certificate, graph, decision, and benchmark views.
- [x] Seventeen automated tests passed on Windows after the Phase 3 changes, including C++ CPU parity and CUDA fallback regression tests. The existing Vite build and browser solve/certificate/benchmark checks previously passed.

## Experimental and pending

- [ ] Phase 3 hardware gate. Compile and run the CUDA backend with a CUDA toolkit and supported host compiler. Windows detected an RTX 4050 Laptop GPU, compute capability 8.9, driver 592.82, and 6,141 MiB VRAM. The strict test failed at device setup because the CUDA artifact was unavailable. Hardware parity and GPU measurements remain pending.
- [ ] Evaluate general benefit on larger benchmark collections, including Netlib and GPU baselines. The included CPU benchmark reached iteration limits and is tracked in full.
- [ ] Extend official baseline integrations to PDLP and cuPDLPx, and add per-run peak memory and VRAM telemetry.
- [ ] Implement general infeasibility and recession witness discovery, incremental LP reoptimization, and block-specific precision.

## Phase 3 changes and checks

- [x] Split native CPU and CUDA into independent shared libraries. CUDA exposes a runtime probe with device name and memory, device-resident PDHG, cuBLAS objective and residual reductions, and CUDA event timing.
- [x] Added GPU iteration, transfer, diagnostics, and owned-allocation telemetry to solver records. Benchmark summaries exclude CPU fallbacks and cases without executed GPU iterations.
- [x] Confirmed native CPU fallback for missing CUDA, an initialization error, and a failed readback. An explicit CUDA request with the actual local environment ran native CPU PDHG and independently verified the transport result, with zero GPU iterations.
- [x] Built the CPU library with MinGW and independently verified the transport LP in both FP32 and FP64. The normal test suite skipped the CUDA hardware class. [CUDA build and validation notes](docs/cuda.md)

## Implementation decisions

Native CPU sparse operations use a small C++17 CSR implementation with a Python ctypes binding. The dashboard uses React, TypeScript, Vite, Recharts, Lucide, and project CSS. FastAPI runs one separate worker thread behind a bounded queue per local server. See [evaluation and limitations](docs/evaluation.md) for supported input and numerical scope.

