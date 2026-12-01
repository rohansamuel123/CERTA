"""Seeded sparse LP families and independently checked benchmark comparisons."""

from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
import csv
import ctypes
from functools import lru_cache
import io
import os
import platform
import subprocess
from statistics import median
import time

import numpy as np
import scipy
from scipy import sparse
from scipy.optimize import linprog

from .model import parse_problem, standardize
from .native import capabilities, cuda_runtime_info
from .quality import Tolerances
from .solver import Config, VERIFIED, solve
from .verify import certificate, verify


FAMILIES = ("sparse", "large", "ill-conditioned", "degenerate", "dependent", "block",
            "localized", "nearly-infeasible", "infeasible", "unbounded")


def generate(rows=24, variables=40, density=0.08, seed=17, family="sparse", spread=6):
    if not (1 <= rows <= 100000 and 1 <= variables <= 100000 and 0 < density <= 1 and
            density * rows * variables <= 700000 and 0 <= spread <= 12 and family in FAMILIES):
        raise ValueError("Invalid dimensions, density, family, or coefficient spread")
    rng = np.random.default_rng(seed)
    matrix = sparse.random(rows, variables, density=density, random_state=rng,
                           data_rvs=lambda n: rng.integers(1, 8, n).astype(float), format="coo")
    i, j, values = matrix.row, matrix.col, matrix.data
    if family == "block":
        keep = (i * 4 // rows) == (j * 4 // variables)
        i, j, values = i[keep], j[keep], values[keep]
    anchor = np.arange(min(rows, variables))
    A = sparse.csr_matrix((np.r_[values, np.ones(anchor.size)],
                           (np.r_[i, anchor], np.r_[j, anchor])), shape=(rows, variables))
    if family == "ill-conditioned":
        A = sparse.diags(np.geomspace(1, 10.0**spread, rows)) @ A
    elif family == "localized":
        scales = np.ones(rows)
        scales[-max(1, rows // 8):] = 10.0**spread
        A = sparse.diags(scales) @ A
    elif family == "dependent" and rows >= 2:
        A = sparse.vstack([A[:-1], A[0] + 1e-7 * A[-1]], format="csr")
    x = rng.integers(0, 4, variables).astype(float)
    y = rng.integers(-2, 3, rows).astype(float)
    slack = np.where(x == 0, rng.integers(1, 5, variables) if family != "degenerate" else 0, 0)
    if family == "nearly-infeasible":
        x *= 1e-7
    b = A @ x
    c = A.T @ y + slack
    known = float(c @ x)
    if family == "infeasible":
        A = sparse.vstack([A, sparse.csr_matrix((1, variables))], format="csr")
        b = np.r_[b, 1]
        known = None
    if family == "unbounded":
        # A feasible zero point and a negative-cost empty column.
        b = np.zeros(rows)
        A = sparse.hstack([A, sparse.csr_matrix((rows, 1))], format="csr")
        c = np.r_[c, -1]
        known = None
    coo = A.tocoo()
    problem = parse_problem({"name": f"{family} / seed {seed}",
                             "entries": list(map(list, zip(coo.row.tolist(), coo.col.tolist(), coo.data.tolist()))),
                             "b": b.tolist(), "c": c.tolist()})
    return problem, {"family": family, "seed": seed, "requested_density": density, "known_objective": known,
                     "construction": "Complementary primal and dual vectors" if known is not None else family}


@lru_cache(maxsize=1)
def hardware():
    memory = None
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("size", ctypes.c_uint32), ("load", ctypes.c_uint32),
                        ("physical", ctypes.c_uint64), ("rest", ctypes.c_uint64 * 6)]
        state = MemoryStatus()
        state.size = ctypes.sizeof(state)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            memory = state.physical
    elif hasattr(os, "sysconf"):
        try:
            memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (OSError, ValueError):
            pass
    gpu = []
    try:
        query = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True,
                               check=True, timeout=2)
        for name, capacity, driver, compute in csv.reader(query.stdout.splitlines(), skipinitialspace=True):
            gpu.append({"name": name, "memory_mib": int(capacity), "driver": driver, "compute_capability": compute})
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return {"physical_memory_bytes": memory, "gpu": gpu}


def machine():
    return {**hardware(),"system": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "backends": capabilities(), "cuda_runtime": cuda_runtime_info()}


def external(problem, tolerance, time_limit):
    start = time.perf_counter()
    form = standardize(problem)
    if not form.c.size:
        return {"status": "UNSUPPORTED_PROBLEM", "runtime": time.perf_counter() - start}
    candidate = linprog(form.c, A_eq=form.A if form.b.size else None, b_eq=form.b if form.b.size else None,
                        bounds=(0, None), method="highs", options={"time_limit": time_limit})
    checked = None
    if candidate.success:
        doc = certificate(problem, candidate.x.tolist(), candidate.eqlin.marginals.tolist(), tolerance, "fp64")
        checked = verify(problem, doc, tolerance=tolerance)
    elapsed = time.perf_counter() - start
    return {"status": checked["status"] if checked else ("TIME_LIMIT_REACHED" if candidate.status == 1 else "UNVERIFIED"),
            "runtime": elapsed, "metrics": checked.get("metrics") if checked else None,
            "time_to_verified": elapsed if checked and checked["status"] in VERIFIED else None,
            "iterations": candidate.nit, "detail": candidate.message}


def run_suite(problems, *, repeats=2, config=None, tolerance=None, emit=None, cancelled=None):
    if not 1 <= repeats <= 20:
        raise ValueError("Repeats must be between 1 and 20")
    config, tolerance = config or Config(), tolerance or Tolerances()
    emit = emit or (lambda _: None)
    cancelled = cancelled or (lambda: False)
    variants = {
        "CPU PDHG": replace(config, backend="cpu", strategy="fixed"),
        "CUDA PDHG": replace(config, backend="cuda", strategy="fixed"),
        "CUDA fixed switch": replace(config, backend="cuda", strategy="fixed-switch"),
        "CPAR": replace(config, strategy="adaptive", graph=False, adaptive_precision=False),
        "CPAR + CAMP": replace(config, strategy="adaptive", graph=False, adaptive_precision=True),
        "CPAR + GSCR": replace(config, strategy="adaptive", graph=True, adaptive_precision=False),
        "CERTA": replace(config, strategy="adaptive"),
        "CERTA without recovery": replace(config, strategy="adaptive", recovery=False),
        "CERTA without preprocessing": replace(config, strategy="adaptive", preprocessing=False),
        "HiGHS": None,
    }
    cuda = capabilities()["cuda"]
    records = []
    for problem, metadata in problems:
        for name, settings in variants.items():
            for repeat in range(repeats):
                if cancelled():
                    break
                if name.startswith("CUDA") and not cuda:
                    outcome = {"status": "UNAVAILABLE", "detail": "CUDA backend unavailable"}
                else:
                    try:
                        outcome = (solve(problem, settings, tolerance, cancelled=cancelled) if settings else
                                   external(problem, tolerance, config.time_limit))
                        if name.startswith("CUDA") and (outcome["gpu_fallback"] or not outcome["gpu_iterations"]):
                            outcome["solver_status"] = outcome["status"]
                            if not outcome["gpu_iterations"]:
                                outcome["status"] = "UNAVAILABLE" if outcome["gpu_fallback"] else "NO_GPU_ITERATIONS"
                            else:
                                outcome["status"] = "BACKEND_FALLBACK"
                    except (ValueError, RuntimeError, MemoryError) as error:
                        outcome = {"status": "NUMERICAL_FAILURE", "detail": str(error)}
                keep = ("status", "runtime", "iterations", "backend", "precision", "time_to_feasible",
                        "time_to_verified", "verification_seconds", "gpu_kernel_seconds", "gpu_transfer_seconds",
                        "gpu_upload_seconds", "gpu_download_seconds", "gpu_diagnostic_seconds", "gpu_iterations",
                        "gpu_owned_peak_bytes", "gpu_fallback", "solver_status", "fallback", "detail")
                record = {**metadata, "problem": problem.name, "hash": problem.digest(), "rows": problem.A.shape[0],
                          "variables": problem.A.shape[1], "density": problem.A.nnz / max(np.prod(problem.A.shape), 1),
                          "variant": name, "repeat": repeat, **{k: outcome.get(k) for k in keep},
                          **(outcome.get("metrics") or {})}
                graph_events = outcome.get("graph", ())
                record["refinements"] = len(graph_events)
                record["accepted_refinements"] = sum(event["accepted"] for event in graph_events)
                record["graph_selection_seconds"] = sum(event["selection_seconds"] for event in graph_events)
                record["refinement_seconds"] = sum(event.get("correction_seconds", 0) for event in graph_events)
                record["precision_escalations"] = sum(d["action"] == "escalate" for d in outcome.get("decisions", ()))
                records.append(record)
                emit(record)
    by_variant = defaultdict(list)
    for record in records:
        by_variant[record["variant"]].append(record)
    summary = []
    for variant, batch in by_variant.items():
        eligible = [row for row in batch if row["status"] not in {"UNAVAILABLE", "BACKEND_FALLBACK", "NO_GPU_ITERATIONS"}]
        measured = [row["runtime"] for row in eligible if row.get("runtime") is not None]
        successes = [row for row in eligible if row["status"] in VERIFIED]
        available = len(eligible)
        summary.append({"variant": variant, "runs": len(batch), "available": available,
                        "verified": len(successes), "success_rate": len(successes) / available if available else None,
                        "median_seconds": median(measured) if measured else None,
                        "mad_seconds": median(abs(v - median(measured)) for v in measured) if measured else None})
    comparable = {(r["hash"], r["repeat"], r["variant"]): r for r in records}
    speedups = []
    for row in by_variant["CERTA"]:
        baseline = comparable.get((row["hash"], row["repeat"], "CPU PDHG"), {})
        if (row["status"] == baseline.get("status") == "NUMERICALLY_VERIFIED_WITHIN_TOLERANCE"
                and row.get("runtime") and baseline.get("runtime")):
            speedups.append(baseline["runtime"] / row["runtime"])
    return {"config": config.__dict__, "tolerances": tolerance.__dict__, "records": records, "summary": summary, "status": "CANCELLED" if cancelled() else "COMPLETED",
            "hardware": machine(), "median_paired_cpu_speedup": median(speedups) if speedups else None,
            "created_at": datetime.now(timezone.utc).isoformat(), "repeats": repeats, "warmup": "none"}


def to_csv(report):
    records = report["records"]
    if not records:
        return ""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(dict.fromkeys(key for row in records for key in row)))
    writer.writeheader()
    writer.writerows(records)
    return buffer.getvalue()


def plot_results(report, path):
    """Export a measured benchmark plot with unavailable configurations called out."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    rows = report["summary"]
    figure = Figure(figsize=(11, max(3.5, 1.8 + 0.38 * len(rows))), layout="constrained")
    FigureCanvasAgg(figure)
    times, rates = figure.subplots(1, 2, sharey=True)
    for index, row in enumerate(rows):
        color = "#6752bb" if row["variant"] == "CERTA" else "#617fab"
        if row["median_seconds"] is not None:
            times.barh(index, row["median_seconds"], xerr=row["mad_seconds"], color=color, capsize=2)
        if row["success_rate"] is not None:
            rates.barh(index, 100 * row["success_rate"], color=color)
            rates.text(2, index, f"{row['verified']}/{row['available']}", va="center",
                       color="white" if row["success_rate"] > 0.2 else "#364056", fontsize=8)
        else:
            rates.text(2, index, "Unavailable", va="center", color="#5b6478", fontsize=8)
    times.set_yticks(range(len(rows)), [row["variant"] for row in rows])
    times.invert_yaxis()
    times.set(xlabel="Wall time (seconds)", title="Median runtime ± MAD")
    rates.set(xlabel="Verified runs (%)", xlim=(0, 105), title="Independent verification")
    for axis in (times, rates):
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="x", alpha=0.2)
        axis.set_axisbelow(True)
    figure.suptitle("CERTA synthetic benchmarks", fontsize=15)
    figure.savefig(path, dpi=170)


def to_markdown(report):
    lines = ["# CERTA benchmark results", "", "| Configuration | Verified / available | Median seconds |",
             "| --- | ---: | ---: |"]
    for row in report["summary"]:
        seconds = row["median_seconds"]
        display = f"{seconds:.6f}" if seconds is not None else "Unavailable"
        lines.append(f"| {row['variant']} | {row['verified']} / {row['available']} | {display} |")
    return "\n".join(lines) + "\n"

