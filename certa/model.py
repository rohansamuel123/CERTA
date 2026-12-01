"""Original LPs and reproducible sparse standard-form transformations."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse


@dataclass
class Problem:
    A: sparse.csr_matrix
    b: np.ndarray
    c: np.ndarray
    senses: tuple[str, ...]
    bounds: tuple[tuple[float | None, float | None], ...]
    direction: str
    name: str
    offset: float = 0.0

    def payload(self):
        coo = self.A.tocoo()
        return {
            "name": self.name, "shape": list(self.A.shape),
            "entries": list(map(list, zip(coo.row.tolist(), coo.col.tolist(), coo.data.tolist()))),
            "b": self.b.tolist(), "c": self.c.tolist(), "senses": self.senses,
            "bounds": self.bounds, "direction": self.direction, "offset": self.offset,
        }

    def digest(self):
        payload = self.payload()
        del payload["name"]
        return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def parse_problem(data):
    if data.get("integer_variables"):
        raise ValueError("Integer variables are unsupported")
    b = np.asarray(data["b"], dtype=float)
    c = np.asarray(data["c"], dtype=float)
    if b.ndim != 1 or c.ndim != 1 or not c.size or not np.isfinite(b).all() or not np.isfinite(c).all():
        raise ValueError("Expected finite one-dimensional b and c with at least one variable")
    shape = (b.size, c.size)
    if "entries" in data:
        if tuple(data.get("shape", shape)) != shape:
            raise ValueError("Sparse shape disagrees with b and c")
        rows, cols, vals = [], [], []
        for row, col, value in data["entries"]:
            if type(row) is not int or type(col) is not int or not (0 <= row < shape[0] and 0 <= col < shape[1]):
                raise ValueError("Invalid sparse entry coordinates")
            rows.append(row)
            cols.append(col)
            vals.append(float(value))
        matrix = sparse.csr_matrix((vals, (rows, cols)), shape=shape)
    else:
        dense = np.asarray(data["A"], dtype=float)
        if dense.ndim != 2 and (b.size or dense.size):
            raise ValueError("Dense A must be a two-dimensional matrix")
        matrix = sparse.csr_matrix(dense.reshape(shape) if not b.size and not dense.size else dense)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    if matrix.shape != shape or not np.isfinite(matrix.data).all():
        raise ValueError("Invalid matrix dimensions or coefficients")
    senses = tuple(data.get("senses", ["="] * b.size))
    if len(senses) != b.size or any(s not in {"=", "<=", ">="} for s in senses):
        raise ValueError("Invalid row senses")
    bounds = tuple(tuple(None if v is None else float(v) for v in pair)
                   for pair in data.get("bounds", [(0, None)] * c.size))
    if len(bounds) != c.size:
        raise ValueError("Expected one bound pair per variable")
    for lower, upper in bounds:
        if any(v is not None and not np.isfinite(v) for v in (lower, upper)) or (
            lower is not None and upper is not None and lower > upper
        ):
            raise ValueError("Expected ordered finite bounds or null")
    direction = data.get("direction", "min")
    offset = float(data.get("offset", 0))
    if direction not in {"min", "max"} or not np.isfinite(offset):
        raise ValueError("Invalid objective direction or offset")
    return Problem(matrix, b, c, senses, bounds, direction, str(data.get("name", "Untitled LP")), offset)


@dataclass
class Standard:
    A: sparse.csr_matrix
    b: np.ndarray
    c: np.ndarray
    transform: sparse.csr_matrix
    shift: np.ndarray
    constant: float
    sign: int
    history: list

    def original_x(self, x):
        return self.shift + self.transform @ x


def standardize(problem):
    m, n = problem.A.shape
    shift = np.zeros(n)
    original_cols, coefficients, uppers = [], [], []
    history = []
    for j, (lo, hi) in enumerate(problem.bounds):
        if lo is not None and lo == hi:
            shift[j] = lo
            history.append("fixed")
        elif lo is not None:
            shift[j] = lo
            if hi is not None:
                uppers.append((len(original_cols), hi - lo))
            original_cols.append(j)
            coefficients.append(1)
            history.append("lower shift and upper row" if hi is not None else "lower shift")
        elif hi is not None:
            shift[j] = hi
            original_cols.append(j)
            coefficients.append(-1)
            history.append("upper reflection")
        else:
            original_cols.extend([j, j])
            coefficients.extend([1, -1])
            history.append("free variable split")
    width = len(original_cols)
    slack_rows = [i for i, sense in enumerate(problem.senses) if sense != "="]
    total = width + len(slack_rows) + len(uppers)
    transform = sparse.csr_matrix((coefficients, (original_cols, np.arange(width))), shape=(n, total))
    top = (problem.A @ transform).tocoo()
    rows, cols, vals = top.row.tolist(), top.col.tolist(), top.data.tolist()
    for k, row in enumerate(slack_rows):
        rows.append(row)
        cols.append(width + k)
        vals.append(1 if problem.senses[row] == "<=" else -1)
    for k, (col, _) in enumerate(uppers):
        rows.extend([m + k, m + k])
        cols.extend([col, width + len(slack_rows) + k])
        vals.extend([1, 1])
    matrix = sparse.csr_matrix((vals, (rows, cols)), shape=(m + len(uppers), total))
    rhs = np.r_[problem.b - problem.A @ shift, [hi for _, hi in uppers]]
    sign = 1 if problem.direction == "min" else -1
    cost = sign * (transform.T @ problem.c)
    constant = sign * (float(problem.c @ shift) + problem.offset)
    if not all(np.isfinite(v).all() for v in (matrix.data, rhs, cost, constant)):
        raise ValueError("Standard-form transformation overflowed")
    return Standard(matrix, rhs, cost, transform, shift, constant, sign, history)


def read_problem(path):
    path = Path(path)
    content = path.read_text(encoding="utf-8-sig")
    return read_problem_text(content, path.suffix)


def read_problem_text(content, extension):
    if extension.lower() == ".json":
        return parse_problem(json.loads(content))
    if extension.lower() == ".mps":
        from .mps import parse_mps
        return parse_problem(parse_mps(content))
    raise ValueError("Supported formats are JSON and MPS")

