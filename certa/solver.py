"""Budgeted PDHG, CPAR, CAMP and independent certificate integration."""

from dataclasses import asdict, dataclass
from math import isfinite, log
import time
import os
import sys
import ctypes
try:
    import resource
except ImportError:
    resource = None

import numpy as np

from .controller import Controller
from .graph import Graph
from .model import standardize
from .native import CUDAError, select_backend
from .pdhg import PDHG
from .preprocess import prepare, statistics
from .quality import Tolerances, evaluate
from .verify import certificate, discover_witness, verify

VERIFIED = {"NUMERICALLY_VERIFIED_WITHIN_TOLERANCE", "OPTIMAL_CERTIFIED",
            "INFEASIBLE_CERTIFIED", "UNBOUNDED_CERTIFIED"}


def peak_process_bytes():
    if os.name == "nt":
        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("page_fault_count", ctypes.c_ulong),
                ("peak_working_set_size", ctypes.c_size_t),
                ("working_set_size", ctypes.c_size_t),
                ("quota_peak_paged_pool_usage", ctypes.c_size_t),
                ("quota_paged_pool_usage", ctypes.c_size_t),
                ("quota_peak_non_paged_pool_usage", ctypes.c_size_t),
                ("quota_non_paged_pool_usage", ctypes.c_size_t),
                ("pagefile_usage", ctypes.c_size_t),
                ("peak_pagefile_usage", ctypes.c_size_t),
            ]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.argtypes = []
        get_process.restype = ctypes.c_void_p
        process = get_process()
        get_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
        get_info.restype = ctypes.c_int
        if get_info(process, ctypes.byref(counters), counters.cb):
            return int(counters.peak_working_set_size)
        return None
    try:
        if resource is None:
            return None
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak * 1024 if sys.platform != "darwin" else peak)
    except (AttributeError, OSError, ValueError):
        return None


@dataclass(frozen=True)
class Config:
    backend: str = "auto"
    strategy: str = "adaptive"
    precision: str = "auto"
    time_limit: float = 15
    max_iterations: int = 20000
    batch_size: int = 32
    memory_mb: int = 512
    graph: bool = True
    adaptive_precision: bool = True
    recovery: bool = True
    preprocessing: bool = True
    averaging: bool = True
    block_precision: bool = False

    def __post_init__(self):
        if self.backend not in {"auto", "cpu", "python", "cuda"}:
            raise ValueError("Unknown backend")
        if self.strategy not in {"adaptive", "fixed", "fixed-switch"} or self.precision not in {"auto", "fp32", "fp64"}:
            raise ValueError("Unknown strategy or precision")
        integer_limits = (self.batch_size, self.max_iterations, self.memory_mb)
        flags = (self.graph, self.adaptive_precision, self.recovery, self.preprocessing, self.averaging,
                 self.block_precision)
        if any(type(value) is not bool for value in flags):
            raise ValueError("Solver switches must be Boolean")
        if any(type(value) is not int or not 0 < value < 2**31 for value in integer_limits):
            raise ValueError("Batch, iteration, and memory limits must be positive 32-bit integers")
        if type(self.time_limit) not in (float, int) or not isfinite(self.time_limit) or self.time_limit <= 0:
            raise ValueError("Time limit must be positive and finite")


def problem_info(problem):
    info = statistics(problem.A)
    matrix = problem.A.tocoo()
    stride = max(1, (matrix.nnz + 1499) // 1500)
    info["sparsity_sample"] = list(map(list, zip(matrix.row[::stride].tolist(), matrix.col[::stride].tolist())))
    return {"name": problem.name, "hash": problem.digest(), **info}


def solve(problem, config=None, tolerance=None, *, emit=None, cancelled=None, warm_start=None):
    config, tolerance = config or Config(), tolerance or Tolerances()
    emit = emit or (lambda *_: None)
    cancelled = cancelled or (lambda: False)
    started = time.perf_counter()
    deadline = started + config.time_limit
    iterations = 0
    decisions, graphs, trace = [], [], []
    best = feasible = None
    first_feasible = verification_time = 0.0
    status = "ITERATION_LIMIT_REACHED"
    detail = ""
    merit_before = float("inf")
    info = problem_info(problem)
    precision = config.precision
    backend_name, native, fallback = select_backend(config.backend)
    verification = None
    gpu_device = None
    gpu_fallback = config.backend == "cuda" and backend_name != "cuda"
    gpu_iterations = gpu_peak = 0
    gpu_kernel_ms = gpu_upload_ms = gpu_download_ms = gpu_diagnostic_ms = 0.0

    def time_left():
        return max(0, deadline - time.perf_counter())

    def allowed():
        return time_left() > 0 and not cancelled()

    def publish(kind, data):
        emit(kind, data)

    def result(reason, doc=None, standard=None):
        metrics = doc.get("metrics") if doc else None
        output = {"status": reason, "detail": detail, "iterations": iterations,
                  "runtime": time.perf_counter() - started, "time_to_feasible": first_feasible or None,
                  "time_to_verified": time.perf_counter() - started if reason in VERIFIED else None,
                  "verification_seconds": verification_time, "backend": backend_name, "fallback": fallback,
                  "gpu_device": gpu_device, "gpu_iterations": gpu_iterations, "gpu_fallback": gpu_fallback,
                  "gpu_kernel_seconds": gpu_kernel_ms / 1000 if gpu_iterations else None,
                  "gpu_diagnostic_seconds": gpu_diagnostic_ms / 1000 if gpu_device else None,
                  "gpu_upload_seconds": gpu_upload_ms / 1000 if gpu_device else None,
                  "gpu_download_seconds": gpu_download_ms / 1000 if gpu_device else None,
                  "gpu_transfer_seconds": (gpu_upload_ms + gpu_download_ms) / 1000 if gpu_device else None,
                  "gpu_owned_peak_bytes": gpu_peak or None,
                  "peak_process_bytes": peak_process_bytes(),
                  "precision": precision, "config": asdict(config), "problem": info, "metrics": metrics,
                  "decisions": decisions, "graph": graphs, "trace": trace,
                  "certificate": doc, "verification": verification}
        if doc and standard and doc["kind"] != "infeasible":
            sx = np.array(doc["x"], dtype=float)
            output["solution"] = {"x": standard.original_x(sx).tolist(), "standard_x": doc["x"], "standard_y": doc["y"]}
        return output

    estimate = 400 * (problem.A.nnz + sum(problem.A.shape) + 1)
    info["working_memory_estimate_bytes"] = estimate
    if estimate > config.memory_mb * 1024**2:
        detail = "Estimated working set exceeds configured memory budget"
        return result("MEMORY_LIMIT_REACHED")
    if not allowed():
        return result("CANCELLED" if cancelled() else "TIME_LIMIT_REACHED")
    standard = standardize(problem)
    m, n = standard.A.shape
    pre = prepare(standard, config.preprocessing)
    info["preprocessing"] = {"standard": statistics(standard.A), "scaled": statistics(pre.A),
                             "removed_rows": pre.removed[:200], "removed_row_count": len(pre.removed),
                             "variable_transforms": {key: standard.history.count(key) for key in set(standard.history)}}
    col_nnz = np.bincount(standard.A.indices, minlength=n)
    empty = np.flatnonzero((np.diff(standard.A.indptr) == 0) & (standard.b != 0))
    negative_empty = np.flatnonzero((col_nnz == 0) & (standard.c < 0))
    if precision == "auto":
        coefficient_range = info["preprocessing"]["scaled"]["coefficient_range"]
        precision = "fp32" if config.strategy == "adaptive" and config.adaptive_precision and coefficient_range is not None and coefficient_range < 1e7 else "fp64"
    if m + n + standard.A.nnz <= 20000 and len(empty):
        witness = np.zeros(m)
        witness[empty[0]] = -np.sign(standard.b[empty[0]])
        doc = certificate(problem, [], witness.tolist(), tolerance, precision, kind="infeasible")
        verification = verify(problem, doc)
        if verification["status"] in VERIFIED:
            return result(verification["status"], doc, standard)
    if not np.any(standard.b) and len(negative_empty) and m + n + standard.A.nnz <= 20000:
        ray = np.zeros(n)
        ray[negative_empty[0]] = 1
        doc = certificate(problem, np.zeros(n).tolist(), ray.tolist(), tolerance, precision, kind="unbounded")
        verification = verify(problem, doc)
        return result(verification["status"], doc, standard)
    if m + n + standard.A.nnz <= 20000:
        infeasible_doc = discover_witness(problem, "infeasible", tolerance)
        if infeasible_doc is not None:
            verification = verify(problem, infeasible_doc, exact=True)
            if verification["status"] in VERIFIED:
                return result(verification["status"], infeasible_doc, standard)
        unbounded_doc = discover_witness(problem, "unbounded", tolerance)
        if unbounded_doc is not None:
            verification = verify(problem, unbounded_doc, exact=True)
            if verification["status"] in VERIFIED:
                return result(verification["status"], unbounded_doc, standard)
    x, y = np.zeros(n), np.zeros(m)
    if warm_start is not None:
        x, y = map(lambda v: np.asarray(v, dtype=float), warm_start)
        if x.shape != (n,) or y.shape != (m,) or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Invalid standard-form warm start")
        x = np.maximum(x, 0)

    def report(x, y):
        with np.errstate(over="ignore", invalid="ignore"):
            return evaluate(problem, standard, x, y, tolerance)

    def make_state(x, y, *, scale=1.0, weight=1.0, previous=None):
        nonlocal backend_name, native, fallback, gpu_device, gpu_upload_ms, gpu_peak, gpu_fallback
        if previous is not None and previous.device_resident:
            previous.native.close()
        sx, sy = pre.from_standard(x, y)

        def build():
            return PDHG(pre.A, pre.b, pre.c, precision=precision, x=sx, y=sy,
                        step_scale=scale, weight=weight, native=native)

        try:
            new_state = build()
        except (CUDAError, MemoryError) as error:
            if backend_name != "cuda":
                raise
            gpu_fallback = True
            fallback = f"CUDA initialization failed: {error}"
            backend_name, native, _ = select_backend("cpu")
            return build()
        if new_state.device_resident:
            gpu_device = native.device
            gpu_upload_ms += new_state.native.upload_ms
            gpu_peak = max(gpu_peak, new_state.native.allocated_bytes)
        return new_state

    controller = Controller()
    graph = Graph(pre.A) if config.graph and config.strategy == "adaptive" else None
    state = make_state(x, y)
    setting = "continue"
    failures = 0
    pending = None
    while allowed() and iterations < config.max_iterations:
        count = min(config.batch_size, config.max_iterations - iterations)
        batch_started = time.perf_counter()
        completed = 0
        device_diagnostics = None
        try:
            for start in range(0, count, 8):
                if not allowed():
                    break
                chunk = min(8, count - start)
                previous_kernel = state.native.kernel_ms if state.device_resident else 0
                with np.errstate(over="ignore", invalid="ignore"):
                    state.advance(chunk, average=config.averaging, readback=False)
                if state.device_resident:
                    gpu_iterations += chunk
                    gpu_kernel_ms += state.native.kernel_ms - previous_kernel
                completed += chunk
            if completed and state.device_resident:
                previous_diagnostic, previous_download = state.native.diagnostic_ms, state.native.download_ms
                device_diagnostics = state.readback(extrapolated=False)
                gpu_diagnostic_ms += state.native.diagnostic_ms - previous_diagnostic
                gpu_download_ms += state.native.download_ms - previous_download
            if not np.isfinite(state.x).all() or not np.isfinite(state.y).all():
                raise FloatingPointError("Non-finite PDHG iterate")
        except (RuntimeError, FloatingPointError, MemoryError) as error:
            iterations += completed
            failures += 1
            detail = str(error)
            cuda_failure = state.device_resident and isinstance(error, (CUDAError, MemoryError))
            if not cuda_failure and (not config.recovery or failures > 3):
                status = "NUMERICAL_FAILURE"
                break
            if cuda_failure:
                backend_name, native, _ = select_backend("cpu")
                gpu_fallback = True
                fallback = f"CUDA execution failed: {detail}"
            elif native is not None:
                gpu_fallback |= state.device_resident
                backend_name, native, _ = select_backend("python")
                fallback = detail
            if not cuda_failure:
                precision = "fp64"
            x, y = (best[1], best[2]) if best else (x, y)
            state = make_state(x, y, scale=1.0 if cuda_failure else 0.5**failures, previous=state)
            decision = {"iteration": iterations, "action": "recover", "reason": detail, "precision": precision}
            decisions.append(decision)
            publish("decision", decision)
            continue
        iterations += completed
        if not completed:
            break
        batch_seconds = time.perf_counter() - batch_started
        if pending:
            pending["observed_seconds"] += batch_seconds
        x, y = pre.to_standard(state.x, state.y, m)
        metrics = report(x, y)
        if config.averaging and state.samples:
            ax, ay = pre.to_standard(state.avg_x, state.avg_y, m)
            averaged = report(ax, ay)
            if averaged["merit"] < metrics["merit"]:
                x, y, metrics = ax, ay, averaged
        merit = metrics["merit"]
        if not all(isfinite(v) for v in metrics.values()):
            status = "NUMERICAL_FAILURE"
            detail = "Original-coordinate diagnostics exceeded float64 range"
            break
        if best is None or merit < best[0]:
            best = merit, x.copy(), y.copy(), metrics
        item = {**metrics, "iteration": iterations, "elapsed": time.perf_counter() - started,
                "batch_seconds": batch_seconds, "backend": backend_name, "precision": precision,
                "action": setting, "verification_status": "UNVERIFIED"}
        if device_diagnostics and all(isfinite(value) for value in device_diagnostics.values()):
            item["gpu_prepared_diagnostics"] = device_diagnostics
        if len(trace) < 12000:
            trace.append(item)
        publish("metric", item)
        if pending is not None:
            pending["merit_after"] = merit
            pending["improvement"] = pending["merit_before"] - merit
            publish("decision", pending)
            pending = None
        if metrics["primal_merit"] <= 1 and (feasible is None or metrics["primal_objective"] *
                standard.sign < feasible[0] or merit <= 1):
            first = time.perf_counter()
            doc = certificate(problem, x.tolist(), y.tolist(), tolerance, precision)
            verification = verify(problem, doc, tolerance=tolerance)
            verification_time += time.perf_counter() - first
            if verification["status"] in VERIFIED:
                first_feasible = first_feasible or time.perf_counter() - started
                item["verification_status"] = verification["status"]
                decision = {"iteration": iterations, "action": "verify", "reason": "Independent original-LP tolerance checks passed",
                            "precision": precision, "observed_seconds": time.perf_counter() - first}
                decisions.append(decision)
                publish("decision", decision)
                return result(verification["status"], doc, standard)
            if verification["status"] == "FEASIBLE_NOT_OPTIMAL":
                feasible = metrics["primal_objective"] * standard.sign, doc, verification
                first_feasible = first_feasible or time.perf_counter() - started
        if not allowed() or iterations >= config.max_iterations:
            break
        improvement = log(max(merit_before, 1e-12) / max(merit, 1e-12)) if isfinite(merit_before) else None
        controller.observe(iterations, merit, batch_seconds, improvement, setting)
        merit_before = merit
        setting = "continue"
        if config.strategy == "fixed-switch" and backend_name == "cuda" and iterations >= 256:
            backend_name, native, fallback = select_backend("cpu")
            state = make_state(x, y, previous=state)
            decision = {"iteration": iterations, "action": "full", "reason": "Fixed CUDA to CPU transition",
                        "precision": precision}
            decisions.append(decision)
            publish("decision", decision)
        if config.strategy != "adaptive":
            continue
        rounding_signal = False
        if precision == "fp32":
            gpu_low = (device_diagnostics or {}).get("primal_residual_norm")
            low = (gpu_low if gpu_low is not None and isfinite(gpu_low)
                   else float(np.linalg.norm(state.A @ state.x - state.b)))
            high = float(np.linalg.norm(pre.A @ state.x.astype(float) - pre.b))
            rounding_signal = abs(low - high) > max(high * 0.20, 0.1 * tolerance.absolute)
        decision = controller.choose(merit=merit, batch_size=count, remaining=time_left(),
                                     precision=precision, graph=graph is not None,
                                     precision_enabled=config.adaptive_precision, recovery=config.recovery,
                                     rounding_signal=rounding_signal, elapsed_batch=batch_seconds, backend=backend_name)
        setting = decision["action"]
        decision.update({"iteration": iterations, "elapsed": time.perf_counter() - started,
                         "merit_before": merit, "precision": precision, "rounding_signal": rounding_signal})
        action_started = time.perf_counter()
        if setting == "selective":
            sx, sy = pre.from_standard(x, y)
            px, py, event = graph.refine(pre.b, pre.c, sx, sy, attempts=controller.trials[setting],
                                         batch=min(2 * count, config.max_iterations - iterations),
                                         depth=controller.trials[setting], allowed=allowed,
                                         precision=("fp64" if config.block_precision and precision == "fp32"
                                                    else precision))
            iterations += event["iterations"]
            px, py = pre.to_standard(px, py, m)
            after = report(px, py)
            accepted = all(isfinite(v) for v in after.values()) and after["merit"] < 0.99 * merit
            event.update({"iteration": iterations, "merit_before": merit,
                          "merit_after": after["merit"] if isfinite(after["merit"]) else None,
                          "accepted": accepted, "standard_rows": [int(pre.rows[i]) for i in event["rows"]]})
            graphs.append(event)
            publish("graph", event)
            if accepted:
                state = make_state(px, py, previous=state)
                if best is None or after["merit"] < best[0]:
                    best = after["merit"], px, py, after
            controller.record_refinement(merit, after["merit"], time.perf_counter() - action_started, accepted)
            if not accepted:
                setting = "continue"
            decision["accepted"] = accepted
            decision["merit_after"] = event["merit_after"]
            decision["improvement"] = merit - after["merit"] if isfinite(after["merit"]) else None
        elif setting == "escalate":
            precision = "fp64"
            state = make_state(x, y, previous=state)
        elif setting == "full":
            backend_name, native, new_fallback = select_backend("cpu")
            fallback = fallback or new_fallback
            precision = "fp64" if config.adaptive_precision else precision
            weight = float(np.clip(np.sqrt(max(metrics["primal_residual"], 1e-12) /
                                           max(metrics["dual_residual"], 1e-12)), 0.2, 5))
            state = make_state(x, y, weight=weight, previous=state)
        elif setting == "restart":
            x, y = best[1:3]
            state = make_state(x, y, scale=0.8, previous=state)
        decision["observed_seconds"] = time.perf_counter() - action_started
        if decision["action"] not in {"continue", "selective"}:
            pending = decision
        if len(decisions) < 12000:
            decisions.append(decision)
        publish("decision", decision)
    if status != "NUMERICAL_FAILURE":
        status = "CANCELLED" if cancelled() else "TIME_LIMIT_REACHED" if not time_left() else status
    if best and best[0] <= 1:
        first = time.perf_counter()
        doc = certificate(problem, best[1].tolist(), best[2].tolist(), tolerance, precision)
        verification = verify(problem, doc, tolerance=tolerance)
        verification_time += time.perf_counter() - first
        if verification["status"] in VERIFIED:
            return result(verification["status"], doc, standard)
    if feasible:
        detail = (detail + " " if detail else "") + "Best returned candidate is feasible within tolerance."
        verification = feasible[2]
        return result(status, feasible[1], standard)
    if best:
        doc = certificate(problem, best[1].tolist(), best[2].tolist(), tolerance, precision)
        verification = verify(problem, doc, tolerance=tolerance)
        return result(status, doc, standard)
    return result(status)


def reoptimize(previous_problem, previous_certificate, problem, config=None, tolerance=None, **kwargs):
    """Start from a compatible standard-form solution certificate."""
    from .model import standardize
    previous_check = verify(previous_problem, previous_certificate)
    if previous_check["status"] not in VERIFIED:
        raise ValueError("Warm-start certificate is not independently verified")
    previous = standardize(previous_problem)
    current = standardize(problem)
    if previous.A.shape[1] != current.A.shape[1]:
        raise ValueError("Reoptimization requires the same standard-form variable dimension")
    if previous.A.shape[0] != current.A.shape[0]:
        raise ValueError("Reoptimization requires the same standard-form constraint dimension")
    warm_start = (
        np.asarray(previous_certificate["x"], dtype=float),
        np.asarray(previous_certificate["y"], dtype=float),
    )
    return solve(problem, config, tolerance, warm_start=warm_start, **kwargs)

