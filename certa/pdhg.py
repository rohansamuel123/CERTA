"""From-scratch sparse primal-dual hybrid gradient reference implementation."""

import numpy as np


def operator_bound(matrix):
    """Schur norm bound sqrt(||A||_1 ||A||_infinity)."""
    if not matrix.nnz:
        return 1.0
    row = np.asarray(abs(matrix).sum(axis=1)).max()
    col = np.asarray(abs(matrix).sum(axis=0)).max()
    return max(float(np.sqrt(row) * np.sqrt(col)), np.finfo(float).tiny)


class PDHG:
    def __init__(self, matrix, rhs, cost, *, precision="fp64", x=None, y=None,
                 weight=1.0, step_scale=1.0, native=None):
        self.precision = precision
        dtype = np.float32 if precision == "fp32" else np.float64
        self.A = matrix.astype(dtype)
        self.AT = self.A.T.tocsr()
        self.b, self.c = np.ascontiguousarray(rhs, dtype=dtype), np.ascontiguousarray(cost, dtype=dtype)
        self.x = np.zeros_like(self.c) if x is None else np.array(x, dtype=dtype, copy=True)
        self.y = np.zeros_like(self.b) if y is None else np.array(y, dtype=dtype, copy=True)
        self.bar = self.x.copy()
        self.avg_x, self.avg_y = self.x.copy(), self.y.copy()
        self.samples = 0
        step = 0.9 * step_scale / operator_bound(self.A.astype(np.float64))
        self.tau = dtype(step / weight)
        self.sigma = dtype(step * weight)
        self.native = native.bind(self.A, self.AT, self.b, self.c, self.x, self.y) if hasattr(native, "bind") else native
        self.device_resident = hasattr(self.native, "snapshot")

    def advance(self, count, *, average=True, readback=True):
        if self.device_resident:
            self.samples = self.native.step(self.samples, count, float(self.tau), float(self.sigma), average)
            if readback:
                self.readback()
            return
        if self.native is not None:
            self.samples = self.native.advance(
                self.A, self.AT, self.b, self.c, self.x, self.y, self.bar,
                self.avg_x, self.avg_y, self.samples, count, float(self.tau), float(self.sigma), average
            )
            return
        for _ in range(count):
            self.y += self.sigma * (self.b - self.A @ self.bar)
            x_next = np.maximum(self.x - self.tau * (self.c - self.AT @ self.y), 0)
            self.bar = 2 * x_next - self.x
            self.x = x_next
            if average:
                self.samples += 1
                self.avg_x += (self.x - self.avg_x) / self.samples
                self.avg_y += (self.y - self.avg_y) / self.samples

    def readback(self, *, extrapolated=True):
        if self.device_resident:
            bar = self.bar if extrapolated else None
            return self.native.snapshot(self.x, self.y, bar, self.avg_x, self.avg_y, self.samples)
        return None

