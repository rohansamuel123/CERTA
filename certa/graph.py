"""Residual-ranked traversal of the CSR/CSC constraint-variable graph."""

from collections import deque
import heapq
import time

import numpy as np

from .pdhg import PDHG


class Graph:
    def __init__(self, matrix):
        self.csr, self.csc = matrix, matrix.tocsc()
        self.row_scale = (1 + abs(matrix).max(axis=1).toarray().ravel()
                          if min(matrix.shape) else np.ones(matrix.shape[0]))

    def select(self, residual, *, max_vars, max_rows, depth, seeds, allowed=lambda: True):
        m, n = self.csr.shape
        if not m or not n or not max_vars or not max_rows:
            return [], [], []
        ranked = heapq.nlargest(seeds, range(m), key=lambda i: abs(residual[i]) / self.row_scale[i])
        ranked = [i for i in ranked if residual[i] != 0]
        queue = deque((int(i), 0) for i in ranked)
        queued = set(ranked)
        variables, affected = set(), set()
        while queue and allowed():
            row, level = queue.popleft()
            start, stop = self.csr.indptr[row:row + 2]
            for col in self.csr.indices[start:stop]:
                if col in variables:
                    continue
                left, right = self.csc.indptr[col:col + 2]
                if right - left > max_rows:
                    continue
                neighbors = set(self.csc.indices[left:right])
                if len(affected | neighbors) > max_rows:
                    continue
                variables.add(int(col))
                affected.update(neighbors)
                if len(variables) >= max_vars:
                    return ranked, sorted(map(int, affected)), sorted(variables)
                if level < depth:
                    for neighbor in sorted(neighbors - queued):
                        queue.append((int(neighbor), level + 1))
                        queued.add(neighbor)
        return ranked, sorted(map(int, affected)), sorted(variables)

    def refine(self, rhs, cost, x, y, *, attempts, batch, depth, allowed, precision="fp64"):
        residual = self.csr @ x - rhs
        started = time.perf_counter()
        m, n = self.csr.shape
        seeds, rows, cols = self.select(
            residual, max_vars=min(512, max(1, int(n * min(0.65, 0.18 * attempts)))),
            max_rows=min(1024, max(1, int(m * min(1, 0.4 * attempts)))),
            depth=depth, seeds=min(16, attempts * 2), allowed=allowed
        )
        event = {"seeds": seeds, "rows": rows, "variables": cols,
                 "precision": precision,
                 "residual_rank": [{"row": i, "score": float(abs(residual[i]) / self.row_scale[i])}
                                   for i in seeds],
                 "edges": [], "selection_seconds": time.perf_counter() - started,
                 "reduction": 1 - len(cols) / max(n, 1), "iterations": 0}
        if not cols or not allowed():
            return x, y, event
        started = time.perf_counter()
        matrix = self.csr[:, cols][rows].tocsr()
        sub_rhs = matrix @ x[cols] - residual[rows]
        reduced = PDHG(matrix, sub_rhs, cost[cols], precision=precision, x=x[cols], y=y[rows])
        for _ in range(batch):
            if not allowed():
                break
            reduced.advance(1, average=False)
            event["iterations"] += 1
        event["correction_seconds"] = time.perf_counter() - started
        started = time.perf_counter()
        xp, yp = x.copy(), y.copy()
        xp[cols], yp[rows] = reduced.x, reduced.y
        coo = matrix.tocoo()
        event["edges"] = [[rows[i], cols[j]] for i, j in zip(coo.row[:1600], coo.col[:1600])]
        event["subproblem_shape"] = list(matrix.shape)
        event["reintegration_seconds"] = time.perf_counter() - started
        return xp, yp, event

