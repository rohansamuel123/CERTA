#pragma once

#include "pdhg.h"

struct CertaCudaDevice {
    char name[256];
    std::uint64_t free_bytes;
    std::uint64_t total_bytes;
    int major;
    int minor;
};

struct CertaCudaDiagnostics {
    double primal_objective;
    double dual_objective;
    double primal_residual_norm;
    double dual_residual_norm;
};

CERTA_EXPORT const char* certa_cuda_error();
CERTA_EXPORT int certa_cuda_query(CertaCudaDevice* device);
CERTA_EXPORT void* certa_cuda_create(Csr a, Csr at, int m, int n, const void* b,
    const void* c, const void* x, const void* y, int fp32, std::uint64_t* allocated, float* upload_ms);
CERTA_EXPORT int certa_cuda_step(void* state, int samples, int count, double tau, double sigma,
    int average, float* computation_ms);
CERTA_EXPORT int certa_cuda_snapshot(void* state, void* x, void* y, void* bar, void* ax, void* ay,
    int samples, CertaCudaDiagnostics* diagnostics, float* computation_ms, float* download_ms);
CERTA_EXPORT void certa_cuda_destroy(void* state);

