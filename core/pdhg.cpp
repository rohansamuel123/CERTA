#include "pdhg.h"
#include <algorithm>
#include <cmath>
#include <limits>

template<typename Real>
Real dot_row(Csr matrix, int row, const Real* vector) {
    Real result = 0;
    const auto* values = static_cast<const Real*>(matrix.data);
    for (auto k = matrix.rows[row]; k < matrix.rows[row + 1]; ++k) {
        result += values[k] * vector[matrix.cols[k]];
    }
    return result;
}

template<typename Real>
int advance(Csr a, Csr at, int m, int n, const Real* b, const Real* c, Real* x, Real* y,
            Real* bar, Real* ax, Real* ay, int samples, int count, Real tau, Real sigma, bool average) {
    for (int step = 0; step < count; ++step) {
        for (int i = 0; i < m; ++i) {
            y[i] += sigma * (b[i] - dot_row(a, i, bar));
        }
        if (average) ++samples;
        for (int j = 0; j < n; ++j) {
            Real next = std::max(x[j] - tau * (c[j] - dot_row(at, j, y)), Real(0));
            bar[j] = 2 * next - x[j];
            x[j] = next;
            if (average) ax[j] += (next - ax[j]) / Real(samples);
        }
        if (average) {
            for (int i = 0; i < m; ++i) ay[i] += (y[i] - ay[i]) / Real(samples);
        }
    }
    return samples;
}

template<typename Real>
int dispatch(Csr a, Csr at, int m, int n, const void* b, const void* c, void* x, void* y,
             void* bar, void* ax, void* ay, int samples, int count, double tau, double sigma, bool average) {
    return advance(a, at, m, n, static_cast<const Real*>(b), static_cast<const Real*>(c),
                   static_cast<Real*>(x), static_cast<Real*>(y), static_cast<Real*>(bar),
                   static_cast<Real*>(ax), static_cast<Real*>(ay), samples, count,
                   static_cast<Real>(tau), static_cast<Real>(sigma), average);
}

CERTA_EXPORT int certa_cpu(Csr a, Csr at, int m, int n, const void* b, const void* c,
                           void* x, void* y, void* bar, void* ax, void* ay, int samples, int count,
                           double tau, double sigma, int average, int fp32) {
    if (fp32) return dispatch<float>(a, at, m, n, b, c, x, y, bar, ax, ay, samples, count, tau, sigma, average);
    return dispatch<double>(a, at, m, n, b, c, x, y, bar, ax, ay, samples, count, tau, sigma, average);
}

