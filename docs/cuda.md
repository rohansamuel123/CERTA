# Phase 3 GPU acceleration

The C++ CUDA backend implements the same PDHG update sequence as the CPU engine. It keeps sparse CSR matrices for A and Aᵀ, right-hand side, costs, iterates, running averages, and the cuSPARSE work buffer on the selected device. Each GPU step applies cuSPARSE matrix-vector products and custom dual, primal, projection, and averaging kernels on one stream. Zero-nonzero matrices with positive dimensions use zero products. A reduced problem with an empty dimension routes to CPU.

## Monitoring and verification

The solver checks its cancellation and time budgets between groups of at most eight GPU steps. Those groups synchronize for error detection and GPU event timing. Matrices and iterates stay resident. Once per configured monitoring batch it reads back the current iterate, the averages if accumulated, and four diagnostic scalars. The lower-level step API also supports copying the extrapolated iterate for parity checks.

CUDA computes the primal residual vector Ax − b, the positive part of the dual residual Aᵀy − c, the two L₂ norms, and both objective dot products. The prepared-state diagnostics use the working FP32 or FP64 type. The solver reconstructs original coordinates and applies the existing independent FP64 certificate verification. It uses the device primal residual norm as the low-precision component of the existing CAMP diagnostic when finite. [NVIDIA cuSPARSE reference](https://docs.nvidia.com/cuda/cusparse/) · [NVIDIA cuBLAS reference](https://docs.nvidia.com/cuda/cublas/)

## Telemetry

- `gpu_device` comes from the CUDA runtime and includes the device name, compute capability, and free and total bytes at selection.
- `gpu_iterations` counts successful GPU step calls in iteration units. `gpu_kernel_seconds` measures their CUDA event spans.
- `gpu_diagnostic_seconds` measures device diagnostics. `gpu_upload_seconds`, `gpu_download_seconds`, and `gpu_transfer_seconds` report CUDA event spans for host transfers. Host staging and driver setup are included in end-to-end wall time. A failed call may have performed work outside the completed timing spans.
- `gpu_owned_peak_bytes` counts requested device bytes for CERTA's own arrays and explicit cuSPARSE workspace. CUDA context, allocator overhead, and internal library allocations are outside this measurement.

The CPU and GPU libraries load independently. Missing CUDA libraries, a failed runtime probe, allocation failure, or a runtime failure can fall back to CPU. A runtime failure resumes from a host-side checkpoint. Benchmarks retain failed or unavailable attempts, including the final solver status when available. The GPU summary excludes CPU recovery runs and presolved cases that performed no GPU iterations.

## Current validation

The Windows validation host reports an RTX 4050 Laptop GPU, compute capability 8.9, driver 592.82, and 6,141 MiB of VRAM. The CUDA compiler, toolkit, and a CUDA-compatible Windows host compiler are unavailable. The host-side tests and CPU fallback smoke test passed. The latter requested CUDA, executed native CPU PDHG, and independently verified the transport LP with objective approximately 16. The run recorded zero GPU iterations and absent GPU timings.

## Checked implementation

The CUDA Toolkit 13.5, MSVC Build Tools 2022, CMake, CUDA MSBuild integration, and the
`certa_cuda_native.dll` for compute capability 12.0 are implemented on the provisioning host.
The strict hardware tests pass for device residency, FP32/FP64 parity, diagnostics, CPU fallback,
and independently verified CPU/GPU solutions. Run:

```powershell
$env:CERTA_REQUIRE_CUDA = "1"
$env:CERTA_CUDA_DLL_DIR = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64"
python -m unittest discover -s tests -p test_cuda.py -v
``` The tests compare device iterates, objectives, and residuals against the reference and require a real verified GPU solve.

