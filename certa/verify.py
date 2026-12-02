"""Portable verifier. Reconstructs standard form from the supplied original LP."""

from dataclasses import asdict
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from . import __version__
from .model import standardize
from .quality import Tolerances, evaluate


def checksum(document):
    body = {key: value for key, value in document.items() if key != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest()


def certificate(problem, x, y, tolerance, precision, *, kind="solution"):
    document = {
        "version": 1, "solver_version": __version__, "problem_hash": problem.digest(),
        "dimensions": list(problem.A.shape), "tolerances": asdict(tolerance),
        "precision": precision, "created_at": datetime.now(timezone.utc).isoformat(),
        "kind": kind, "x": list(x), "y": list(y),
    }
    outcome = inspect(problem, document)
    document["status"] = outcome["status"]
    document["metrics"] = outcome.get("metrics")
    document["sha256"] = checksum(document)
    return document


def rational_standard(problem, standard):
    # Construct exact shifted RHS and costs from original binary64 values.
    shift = list(map(Fraction, standard.shift.tolist()))
    rhs = list(map(Fraction, problem.b.tolist()))
    matrix = problem.A.tocoo()
    for i, j, value in zip(matrix.row, matrix.col, matrix.data):
        rhs[i] -= Fraction(float(value)) * shift[j]
    rhs.extend(Fraction(hi) - Fraction(lo) for lo, hi in problem.bounds
               if lo is not None and hi is not None and lo != hi)
    cost = [Fraction(0)] * standard.A.shape[1]
    transform = standard.transform.tocoo()
    for i, j, value in zip(transform.row, transform.col, transform.data):
        cost[j] = standard.sign * int(value) * Fraction(float(problem.c[i]))
    constant = standard.sign * (Fraction(problem.offset) +
                                sum(Fraction(float(v)) * s for v, s in zip(problem.c, shift)))
    return rhs, cost, constant


def exact_check(problem, standard, x, y, kind):
    rhs, cost, constant = rational_standard(problem, standard)
    ax = [Fraction(0)] * len(rhs)
    aty = [Fraction(0)] * len(cost)
    entries = standard.A.tocoo()
    for i, j, value in zip(entries.row, entries.col, entries.data):
        value = Fraction(float(value))
        if len(x):
            ax[i] += value * x[j]
        if len(y) and kind != "unbounded":
            aty[j] += value * y[i]
    dual = sum(a * b for a, b in zip(rhs, y)) if kind != "unbounded" else 0
    if kind == "infeasible":
        return {"status": "INFEASIBLE_CERTIFIED" if min(aty, default=0) >= 0 and dual < 0 else "UNVERIFIED"}
    feasible = ax == rhs and min(x, default=0) >= 0
    if kind == "unbounded":
        ray = y
        ad = [Fraction(0)] * len(rhs)
        for i, j, value in zip(entries.row, entries.col, entries.data):
            ad[i] += Fraction(float(value)) * ray[j]
        valid = not any(ad) and min(ray, default=0) >= 0 and sum(a * b for a, b in zip(cost, ray)) < 0
        return {"status": "UNBOUNDED_CERTIFIED" if feasible and valid else "UNVERIFIED"}
    primal = sum(a * b for a, b in zip(cost, x))
    output = {"status": "FEASIBLE_NOT_OPTIMAL" if feasible else "UNVERIFIED"}
    if feasible and all(a <= b for a, b in zip(aty, cost)):
        endpoints = sorted(standard.sign * (v + constant) for v in (dual, primal))
        output["objective_bounds"] = {"lower": str(endpoints[0]), "upper": str(endpoints[1])}
        if primal == dual:
            output["status"] = "OPTIMAL_CERTIFIED"
    return output


def discover_witness(problem, kind, tolerance=None, size_limit=20000):
    """Find a supported exact-class witness using an independent LP phase."""
    standard = standardize(problem)
    m, n = standard.A.shape
    if m + n + standard.A.nnz > size_limit:
        raise ValueError("Witness discovery exceeds the configured size limit")

    if kind == "infeasible":
        result = linprog(
            np.zeros(m),
            A_ub=sparse.vstack((-standard.A.T, sparse.csr_matrix(standard.b.reshape(1, -1))),
                               format="csr"),
            b_ub=np.r_[np.zeros(n), -1.0],
            bounds=[(None, None)] * m,
            method="highs",
        )
        if result.success:
            y = np.asarray(result.x, dtype=float)
            doc = certificate(problem, [], y.tolist(), tolerance or Tolerances(), "fp64", kind="infeasible")
            checked = verify(problem, doc, exact=True)
            if checked["status"] == "INFEASIBLE_CERTIFIED":
                return doc
        return None

    if kind == "unbounded":
        feasible = linprog(
            np.zeros(n),
            A_eq=standard.A,
            b_eq=standard.b,
            bounds=[(0, None)] * n,
            method="highs",
        )
        if not feasible.success:
            return None
        result = linprog(
            np.zeros(n),
            A_ub=np.atleast_2d(standard.c),
            b_ub=np.array([-1.0]),
            A_eq=standard.A,
            b_eq=standard.b,
            bounds=[(0, None)] * n,
            method="highs",
        )
        if result.success:
            ray = np.asarray(result.x, dtype=float)
            x = np.asarray(feasible.x, dtype=float)
            doc = certificate(problem, x.tolist(), ray.tolist(),
                              tolerance or Tolerances(), "fp64", kind="unbounded")
            checked = verify(problem, doc, exact=True)
            if checked["status"] == "UNBOUNDED_CERTIFIED":
                return doc
        return None

    raise ValueError("Unknown witness kind")




def inspect(problem, document, *, exact=False, tolerance=None):
    standard = standardize(problem)
    m, n = standard.A.shape
    kind = document["kind"]
    if kind not in {"solution", "infeasible", "unbounded"}:
        raise ValueError("Unknown certificate kind")
    shape = (0 if kind == "infeasible" else n, n if kind == "unbounded" else m)
    vectors = [document[key] for key in ("x", "y")]
    if tuple(map(len, vectors)) != shape:
        raise ValueError("Wrong certificate vector dimensions")
    if kind != "solution" or exact:
        if standard.A.nnz + m + n > 20000:
            raise ValueError("Exact verification exceeds the configured size limit")
        x, y = (list(map(Fraction, vector)) for vector in vectors)
        return {**exact_check(problem, standard, x, y, kind), "method": "exact rational"}
    x, y = (np.asarray([float(Fraction(v)) if isinstance(v, str) else float(v) for v in vector])
            for vector in vectors)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite certificate vector")
    tolerance = tolerance or Tolerances(**document["tolerances"])
    metrics = evaluate(problem, standard, x, y, tolerance)
    finite = all(math.isfinite(value) for value in metrics.values())
    status = "UNVERIFIED"
    if finite and metrics["merit"] <= 1:
        status = "NUMERICALLY_VERIFIED_WITHIN_TOLERANCE"
    elif finite and metrics["primal_merit"] <= 1:
        status = "FEASIBLE_NOT_OPTIMAL"
    return {"status": status, "method": "float64 original LP and reconstructed standard form",
            "metrics": metrics if finite else None}


def verify(problem, document, *, exact=False, tolerance=None):
    if document["version"] != 1 or document["problem_hash"] != problem.digest():
        raise ValueError("Certificate version or problem hash mismatch")
    if document["dimensions"] != list(problem.A.shape) or document["sha256"] != checksum(document):
        raise ValueError("Certificate dimensions or checksum mismatch")
    outcome = inspect(problem, document, exact=exact, tolerance=tolerance)
    if document.get("kind") == "solution" and not exact and tolerance is None:
        stored, checked = document.get("metrics"), outcome.get("metrics")
        agreement = stored is checked if stored is None or checked is None else (
            stored.keys() == checked.keys() and all(math.isclose(stored[k], checked[k], rel_tol=1e-10,
                                                                 abs_tol=2e-13) for k in checked)
        )
        if not agreement or document.get("status") != outcome["status"]:
            raise ValueError("Stored certificate claims disagree with independent verification")
    return outcome

