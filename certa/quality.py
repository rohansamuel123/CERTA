"""Full-problem diagnostics in original, unscaled precision."""

from dataclasses import asdict, dataclass
from math import isfinite

import numpy as np
from scipy.linalg import norm


@dataclass(frozen=True)
class Tolerances:
    primal: float = 1e-6
    dual: float = 1e-6
    gap: float = 1e-6
    nonnegative: float = 1e-8
    absolute: float = 1e-8

    def __post_init__(self):
        if not all(isfinite(x) and x > 0 for x in asdict(self).values()):
            raise ValueError("Tolerances must be finite and positive")


def maximum(vector):
    return float(np.max(vector, initial=0))


def evaluate(problem, standard, x, y, tolerance):
    original = standard.original_x(x)
    primal_error = standard.A @ x - standard.b
    dual_slack = standard.c - standard.A.T @ y
    rp = float(norm(primal_error, check_finite=False))
    rd = float(norm(np.maximum(-dual_slack, 0), check_finite=False))
    bscale = 1 + float(norm(standard.b, check_finite=False))
    cscale = 1 + float(norm(standard.c, check_finite=False))
    p = float(standard.c @ x + standard.constant)
    d = float(standard.b @ y + standard.constant)
    original_error = problem.A @ original - problem.b
    original_error = np.array([abs(e) if s == "=" else max(e, 0) if s == "<=" else max(-e, 0)
                               for e, s in zip(original_error, problem.senses)])
    lower_error = maximum([max(lo - v, 0) for v, (lo, _) in zip(original, problem.bounds) if lo is not None])
    upper_error = maximum([max(v - hi, 0) for v, (_, hi) in zip(original, problem.bounds) if hi is not None])
    original_scale = 1 + float(norm(problem.b, check_finite=False))
    original_residual = float(norm(original_error, check_finite=False))
    gap = p - d
    gap_scale = 1 + abs(p) + abs(d)
    nonnegative = maximum(-x)
    primal_merit = max(rp / (tolerance.absolute + tolerance.primal * bscale),
                       original_residual / (tolerance.absolute + tolerance.primal * original_scale),
                       nonnegative / tolerance.nonnegative,
                       max(lower_error, upper_error) / tolerance.nonnegative)
    merit = max(primal_merit, rd / (tolerance.absolute + tolerance.dual * cscale),
                abs(gap) / (tolerance.absolute + tolerance.gap * gap_scale))
    return {"primal_objective": float(problem.c @ original + problem.offset),
            "dual_objective": standard.sign * d, "absolute_gap": gap, "relative_gap": gap / gap_scale,
            "primal_residual": rp / bscale, "dual_residual": rd / cscale,
            "original_primal_residual": original_residual / original_scale,
            "bound_violation": max(lower_error, upper_error),
            "nonnegativity_violation": nonnegative, "complementarity": maximum(np.abs(x * dual_slack)),
            "primal_merit": primal_merit, "merit": merit}

