"""Sparse presolve, equilibration and coordinate recovery."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse


def statistics(matrix):
    rows, cols = matrix.shape
    row_counts = np.diff(matrix.indptr)
    col_counts = np.bincount(matrix.indices, minlength=cols)
    magnitudes = np.abs(matrix.data)
    density = matrix.nnz / (rows * cols) if rows * cols else 0
    ratio = float(magnitudes.max()) / float(magnitudes.min()) if matrix.nnz else 1
    return {"rows": rows, "variables": cols, "nonzeros": matrix.nnz, "density": density,
            "sparsity": 1 - density, "empty_rows": int((row_counts == 0).sum()),
            "empty_columns": int((col_counts == 0).sum()),
            "row_nonzeros_max": int(row_counts.max(initial=0)),
            "column_nonzeros_max": int(col_counts.max(initial=0)),
            "coefficient_range": ratio if np.isfinite(ratio) else None}


@dataclass
class Prepared:
    A: sparse.csr_matrix
    b: np.ndarray
    c: np.ndarray
    rows: np.ndarray
    row_scale: np.ndarray
    col_scale: np.ndarray
    removed: list

    def from_standard(self, x, y):
        return x / self.col_scale, y[self.rows] / self.row_scale

    def to_standard(self, x, y, original_rows):
        dual = np.zeros(original_rows)
        dual[self.rows] = self.row_scale * y
        return self.col_scale * x, dual


def prepare(standard, enabled=True, rounds=5):
    A, b, c = standard.A, standard.b, standard.c
    m, n = A.shape
    rows, removed = [], []
    seen = set()
    for i in range(m):
        start, end = A.indptr[i:i + 2]
        if enabled:
            if start == end and b[i] == 0:
                removed.append({"row": i, "reason": "zero equality"})
                continue
            key = (A.indices[start:end].tobytes(), A.data[start:end].tobytes(), b[i])
            if key in seen:
                removed.append({"row": i, "reason": "identical equality"})
                continue
            seen.add(key)
        rows.append(i)
    rows = np.array(rows, dtype=int)
    matrix, rhs, cost = A[rows], b[rows], c.copy()
    row_scale, col_scale = np.ones(len(rows)), np.ones(n)
    for _ in range(rounds if enabled and matrix.nnz else 0):
        magnitude = abs(matrix)
        row_max = magnitude.max(axis=1).toarray().ravel()
        col_max = magnitude.max(axis=0).toarray().ravel()
        r = 1 / np.sqrt(np.where(row_max > 0, np.clip(row_max, 1e-24, 1e24), 1))
        d = 1 / np.sqrt(np.where(col_max > 0, np.clip(col_max, 1e-24, 1e24), 1))
        row_scale *= r
        col_scale *= d
        matrix = (sparse.diags(r) @ matrix @ sparse.diags(d)).tocsr()
        rhs *= r
        cost *= d
    if not all(np.isfinite(v).all() for v in (matrix.data, rhs, cost)):
        return prepare(standard, enabled=False)
    return Prepared(matrix, rhs, cost, rows, row_scale, col_scale, removed)

