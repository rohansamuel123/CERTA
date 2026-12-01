#include "cuda_api.h"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusparse.h>

namespace {
void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
void check(cusparseStatus_t code) {
    if (code != CUSPARSE_STATUS_SUCCESS) throw std::runtime_error(cusparseGetErrorString(code));
}
void check(cublasStatus_t code) {
    if (code != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cuBLAS error " + std::to_string(static_cast<int>(code)));
    }
}

struct Stream {
    cudaStream_t value = nullptr;
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { if (value) cudaStreamDestroy(value); }
};
struct FinishOnError {
    cudaStream_t stream;
    bool pending = true;
    ~FinishOnError() { if (pending) cudaStreamSynchronize(stream); }
};
struct Event {
    cudaEvent_t value = nullptr;
    Event() { check(cudaEventCreate(&value)); }
    ~Event() { if (value) cudaEventDestroy(value); }
    void record(cudaStream_t stream) { check(cudaEventRecord(value, stream)); }
    float elapsed(Event& end) {
        float ms;
        check(cudaEventElapsedTime(&ms, value, end.value));
        return ms;
    }
};
struct Buffer {
    void* data = nullptr;
    const size_t bytes;
    explicit Buffer(size_t size) : bytes(size) { if (bytes) check(cudaMalloc(&data, bytes)); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { if (data) cudaFree(data); }
    void upload(const void* source, size_t size, cudaStream_t stream) {
        if (size) check(cudaMemcpyAsync(data, source, size, cudaMemcpyHostToDevice, stream));
    }
    void copy_from(const Buffer& source, cudaStream_t stream) {
        check(cudaMemcpyAsync(data, source.data, bytes, cudaMemcpyDeviceToDevice, stream));
    }
    void download(void* target, cudaStream_t stream) {
        if (bytes) check(cudaMemcpyAsync(target, data, bytes, cudaMemcpyDeviceToHost, stream));
    }
};
struct SparseHandle {
    cusparseHandle_t value = nullptr;
    SparseHandle() { check(cusparseCreate(&value)); }
    ~SparseHandle() { if (value) cusparseDestroy(value); }
};
struct BlasHandle {
    cublasHandle_t value = nullptr;
    BlasHandle() { check(cublasCreate(&value)); }
    ~BlasHandle() { if (value) cublasDestroy(value); }
};
struct Vector {
    cusparseDnVecDescr_t value = nullptr;
    ~Vector() { if (value) cusparseDestroyDnVec(value); }
    void setup(int n, void* data, cudaDataType type) { check(cusparseCreateDnVec(&value, n, data, type)); }
};
struct Matrix {
    cusparseSpMatDescr_t value = nullptr;
    const int nnz;
    Buffer rows, cols, values;
    Matrix(Csr source, int m, int n, cudaDataType type, size_t scalar)
        : nnz(source.rows[m]), rows((size_t(m) + 1) * sizeof(std::int32_t)),
          cols(size_t(nnz) * sizeof(std::int32_t)), values(size_t(nnz) * scalar) {
        if (nnz) {
            check(cusparseCreateCsr(&value, m, n, nnz, rows.data, cols.data, values.data,
                                   CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, type));
        }
    }
    ~Matrix() { if (value) cusparseDestroySpMat(value); }
    void upload(Csr source, cudaStream_t stream) {
        rows.upload(source.rows, rows.bytes, stream);
        cols.upload(source.cols, cols.bytes, stream);
        values.upload(source.data, values.bytes, stream);
    }
    size_t bytes() const { return rows.bytes + cols.bytes + values.bytes; }
};

constexpr int threads = 256;
int blocks(int size) { return 1 + (size - 1) / threads; }

template<class T>
__global__ void dual_step(int n, T* y, const T* rhs, const T* product, T* average, int samples, T step) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] += step * (rhs[i] - product[i]);
        if (samples) average[i] += (y[i] - average[i]) / T(samples);
    }
}
template<class T>
__global__ void primal_step(int n, T* x, T* bar, const T* c, const T* product, T* average, int samples, T step) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        T next = x[i] - step * (c[i] - product[i]);
        if (next < 0) next = 0;
        bar[i] = T(2) * next - x[i];
        x[i] = next;
        if (samples) average[i] += (next - average[i]) / T(samples);
    }
}
template<class T>
__global__ void residual(int n, T* product, const T* target, bool positive_part) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        T error = product[i] - target[i];
        product[i] = positive_part && error < 0 ? T(0) : error;
    }
}

struct StateBase {
    virtual ~StateBase() = default;
    virtual int step(int, int, double, double, bool, float&) = 0;
    virtual void snapshot(void*, void*, void*, void*, void*, int, CertaCudaDiagnostics&, float&, float&) = 0;
};

template<class T>
struct State : StateBase {
    static constexpr cudaDataType type = sizeof(T) == 4 ? CUDA_R_32F : CUDA_R_64F;
    const int m, n;
    const size_t mr, nr;
    Stream stream;
    Event begin, computed, copied;
    SparseHandle sparse;
    BlasHandle blas;
    Matrix a, at;
    Buffer rhs, costs, x, y, bar, avgx, avgy, product_m, product_n, scalars;
    Vector in_m, in_n, current_x, out_m, out_n;
    std::unique_ptr<Buffer> work;
    T alpha = 1, beta = 0;

    State(Csr mat, Csr tr, int rows, int cols, const void* b, const void* c, const void* px,
          const void* py, std::uint64_t& allocated, float& upload_ms)
        : m(rows), n(cols), mr(size_t(m) * sizeof(T)), nr(size_t(n) * sizeof(T)),
          a(mat, m, n, type, sizeof(T)), at(tr, n, m, type, sizeof(T)),
          rhs(mr), costs(nr), x(nr), y(mr), bar(nr), avgx(nr), avgy(mr), product_m(mr), product_n(nr),
          scalars(4 * sizeof(T)) {
        check(cusparseSetStream(sparse.value, stream.value));
        check(cublasSetStream(blas.value, stream.value));
        check(cublasSetPointerMode(blas.value, CUBLAS_POINTER_MODE_DEVICE));
        FinishOnError finish{stream.value};
        begin.record(stream.value);
        a.upload(mat, stream.value);
        at.upload(tr, stream.value);
        rhs.upload(b, mr, stream.value); costs.upload(c, nr, stream.value);
        x.upload(px, nr, stream.value); y.upload(py, mr, stream.value);
        copied.record(stream.value);
        bar.copy_from(x, stream.value); avgx.copy_from(x, stream.value); avgy.copy_from(y, stream.value);
        check(cudaStreamSynchronize(stream.value));
        finish.pending = false;
        upload_ms = begin.elapsed(copied);

        in_m.setup(m, y.data, type); in_n.setup(n, bar.data, type); current_x.setup(n, x.data, type);
        out_m.setup(m, product_m.data, type); out_n.setup(n, product_n.data, type);
        work = std::make_unique<Buffer>(std::max({workspace(a, in_n, out_m), workspace(a, current_x, out_m),
                                                 workspace(at, in_m, out_n)}));
        allocated = a.bytes() + at.bytes() + 4 * mr + 5 * nr + scalars.bytes + work->bytes;
    }

    size_t workspace(Matrix& mat, Vector& input, Vector& output) {
        if (!mat.nnz) return 0;
        size_t bytes = 0;
        check(cusparseSpMV_bufferSize(sparse.value, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat.value,
               input.value, &beta, output.value, type, CUSPARSE_SPMV_ALG_DEFAULT, &bytes));
        return bytes;
    }
    void product(Matrix& mat, Vector& input, Vector& output, Buffer& values) {
        if (!mat.nnz) {
            check(cudaMemsetAsync(values.data, 0, values.bytes, stream.value));
            return;
        }
        check(cusparseSpMV(sparse.value, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat.value,
              input.value, &beta, output.value, type, CUSPARSE_SPMV_ALG_DEFAULT, work->data));
    }
    void dot(int length, Buffer& left, Buffer& right, T* result) {
        if constexpr (sizeof(T) == 4) {
            check(cublasSdot(blas.value, length, static_cast<T*>(left.data), 1,
                            static_cast<T*>(right.data), 1, result));
        } else {
            check(cublasDdot(blas.value, length, static_cast<T*>(left.data), 1,
                            static_cast<T*>(right.data), 1, result));
        }
    }
    void norm(int length, Buffer& vector, T* result) {
        if constexpr (sizeof(T) == 4) {
            check(cublasSnrm2(blas.value, length, static_cast<T*>(vector.data), 1, result));
        } else {
            check(cublasDnrm2(blas.value, length, static_cast<T*>(vector.data), 1, result));
        }
    }

    int step(int samples, int count, double tau, double sigma, bool average, float& ms) override {
        FinishOnError finish{stream.value};
        begin.record(stream.value);
        for (int k = 0; k < count; ++k) {
            if (average) ++samples;
            product(a, in_n, out_m, product_m);
            dual_step<<<blocks(m), threads, 0, stream.value>>>(m, static_cast<T*>(y.data),
                static_cast<T*>(rhs.data), static_cast<T*>(product_m.data), static_cast<T*>(avgy.data),
                average ? samples : 0, T(sigma));
            check(cudaGetLastError());
            product(at, in_m, out_n, product_n);
            primal_step<<<blocks(n), threads, 0, stream.value>>>(n, static_cast<T*>(x.data),
                static_cast<T*>(bar.data), static_cast<T*>(costs.data), static_cast<T*>(product_n.data),
                static_cast<T*>(avgx.data), average ? samples : 0, T(tau));
            check(cudaGetLastError());
        }
        computed.record(stream.value);
        check(cudaEventSynchronize(computed.value));
        finish.pending = false;
        ms = begin.elapsed(computed);
        return samples;
    }

    void snapshot(void* px, void* py, void* extrapolated, void* ax, void* ay, int samples,
                  CertaCudaDiagnostics& diagnostics, float& computation_ms, float& download_ms) override {
        T host[4];
        FinishOnError finish{stream.value};
        begin.record(stream.value);
        product(a, current_x, out_m, product_m);
        product(at, in_m, out_n, product_n);
        residual<<<blocks(m), threads, 0, stream.value>>>(m, static_cast<T*>(product_m.data),
                                                        static_cast<T*>(rhs.data), false);
        check(cudaGetLastError());
        residual<<<blocks(n), threads, 0, stream.value>>>(n, static_cast<T*>(product_n.data),
                                                        static_cast<T*>(costs.data), true);
        check(cudaGetLastError());
        auto* result = static_cast<T*>(scalars.data);
        dot(n, costs, x, result);
        dot(m, rhs, y, result + 1);
        norm(m, product_m, result + 2);
        norm(n, product_n, result + 3);
        computed.record(stream.value);

        scalars.download(host, stream.value);
        x.download(px, stream.value); y.download(py, stream.value);
        if (extrapolated) bar.download(extrapolated, stream.value);
        if (samples) { avgx.download(ax, stream.value); avgy.download(ay, stream.value); }
        copied.record(stream.value);
        check(cudaEventSynchronize(copied.value));
        finish.pending = false;
        computation_ms = begin.elapsed(computed);
        download_ms = computed.elapsed(copied);
        diagnostics = {double(host[0]), double(host[1]), double(host[2]), double(host[3])};
    }
};

thread_local char error_text[512] = "";

template<class Function>
auto invoke(Function action, decltype(action()) error_result) {
    try {
        return action();
    } catch (const std::exception& error) {
        std::snprintf(error_text, sizeof(error_text), "%s", error.what());
        return error_result;
    }
}
}

CERTA_EXPORT const char* certa_cuda_error() { return error_text; }

CERTA_EXPORT int certa_cuda_query(CertaCudaDevice* device) {
    return invoke([&] {
        int index;
        check(cudaGetDevice(&index));
        cudaDeviceProp properties{};
        check(cudaGetDeviceProperties(&properties, index));
        size_t available, total;
        check(cudaMemGetInfo(&available, &total));
        *device = {{}, available, total, properties.major, properties.minor};
        std::snprintf(device->name, sizeof(device->name), "%s", properties.name);
        return 0;
    }, -1);
}

CERTA_EXPORT void* certa_cuda_create(Csr a, Csr at, int m, int n, const void* b,
    const void* c, const void* x, const void* y, int fp32, std::uint64_t* allocated, float* upload_ms) {
    return invoke([&]() -> void* {
        if (m <= 0 || n <= 0) throw std::runtime_error("CUDA sparse backend requires nonempty dimensions");
        if (fp32) return static_cast<StateBase*>(new State<float>(a, at, m, n, b, c, x, y, *allocated, *upload_ms));
        return static_cast<StateBase*>(new State<double>(a, at, m, n, b, c, x, y, *allocated, *upload_ms));
    }, nullptr);
}

CERTA_EXPORT int certa_cuda_step(void* state, int samples, int count, double tau, double sigma,
    int average, float* ms) {
    return invoke([&] {
        return static_cast<StateBase*>(state)->step(samples, count, tau, sigma, average != 0, *ms);
    }, -1);
}

CERTA_EXPORT int certa_cuda_snapshot(void* state, void* x, void* y, void* bar, void* ax, void* ay,
    int samples, CertaCudaDiagnostics* diagnostics, float* computation_ms, float* download_ms) {
    return invoke([&] {
        static_cast<StateBase*>(state)->snapshot(x, y, bar, ax, ay, samples, *diagnostics,
                                                 *computation_ms, *download_ms);
        return 0;
    }, -1);
}

CERTA_EXPORT void certa_cuda_destroy(void* state) { delete static_cast<StateBase*>(state); }

