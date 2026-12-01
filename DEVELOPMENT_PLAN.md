# CERTA development plan

1. Establish sparse LP transformations, reference PDHG, and an independent verifier with analytic test instances.
2. Add a native sparse stepper, measure parity, and detect CUDA separately from hardware presence.
3. Build and validate CUDA PDHG with device-resident steps, diagnostics, measured transfers, and safe CPU fallback. Runtime code and host-side checks are in place. The hardware gate remains open.
4. Integrate CPAR, graph refinement, mixed precision, rollback, and budget handling.
5. Build deterministic benchmark generation, fixed and adaptive comparisons, and exports.
6. Connect the API, persistent storage, CLI, and dashboard. Verify the complete user workflow.

The solver uses continuous LPs in standard form with float64 original inputs. Numerical tolerance checks and rigorous rational certificates have different statuses. The application separates model conversion, computation, verification, and presentation. Tests cover analytic, transformed, malformed, and adversarial instances, then exercise native and API integration where available.

The initial host is Windows with Python 3.10.11, Node 22.17.1, MinGW g++, and an RTX 4050 Laptop GPU with 6,141 MiB reported by the driver. CMake, a CUDA compiler, and Eigen were not found in the initial check. CUDA validation requires a toolkit and an executable CUDA build.
