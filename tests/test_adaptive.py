import unittest
from unittest.mock import patch

import numpy as np

from certa.benchmark import generate
from certa.controller import Controller
from certa.graph import Graph
from certa.model import parse_problem, standardize
from certa.native import capabilities, select_backend
from certa.pdhg import PDHG
from certa.preprocess import prepare
from certa.solver import Config, reoptimize, solve
from certa.verify import verify


class AdaptiveTests(unittest.TestCase):
    def test_scaling_and_duplicate_rows(self):
        lp = parse_problem({"A": [[100, 0.01], [100, 0.01], [0, 0]], "b": [100, 100, 0], "c": [1, 0.1]})
        form = standardize(lp)
        pre = prepare(form)
        self.assertEqual(len(pre.removed), 2)
        sx, sy = pre.from_standard(np.array([1, 0]), np.array([0.01, 0, 0]))
        x, y = pre.to_standard(sx, sy, 3)
        np.testing.assert_allclose(x, [1, 0])
        np.testing.assert_allclose(y, [0.01, 0, 0])
        np.testing.assert_allclose(pre.A @ sx, pre.b)

    def test_affected_rows(self):
        lp = parse_problem({"A": [[1, 0], [1, 1], [0, 1]], "b": [3, 3, 0], "c": [1, 0]})
        graph = Graph(lp.A)
        self.assertEqual(graph.select(np.array([10, 1, 0]), max_vars=1, max_rows=2, depth=1, seeds=1),
                         ([0], [0, 1], [0]))
        _, rows, cols = graph.select(np.array([10, 1, 0]), max_vars=1, max_rows=1, depth=1, seeds=1)
        self.assertEqual((rows, cols), ([], []))

    def test_controller_stall(self):
        state = Controller()
        for iteration in range(6):
            state.observe(iteration * 32, 50, 1)
        decision = state.choose(merit=50, batch_size=32, remaining=10, precision="fp32", graph=False,
                                precision_enabled=True, recovery=True, rounding_signal=True,
                                elapsed_batch=1, backend="cpu")
        self.assertEqual(decision["action"], "escalate")
        decision = state.choose(merit=50, batch_size=32, remaining=10, precision="fp32", graph=False,
                                precision_enabled=True, recovery=True, rounding_signal=True,
                                elapsed_batch=1, backend="cpu")
        self.assertEqual(decision["action"], "continue")

    def test_solver_and_cancellation(self):
        lp = parse_problem({"A": [[1, 1]], "b": [3], "c": [1, 2]})
        result = solve(lp, Config(backend="python"))
        self.assertEqual(result["status"], "NUMERICALLY_VERIFIED_WITHIN_TOLERANCE")
        self.assertAlmostEqual(result["solution"]["x"][0], 3, places=5)
        self.assertEqual(solve(lp, cancelled=lambda: True)["status"], "CANCELLED")
        self.assertEqual(solve(lp, Config(max_iterations=1))["status"], "ITERATION_LIMIT_REACHED")

    def test_refinement_rollback_and_precision_actions(self):
        lp, _ = generate(20, 32, 0.08, 17, "localized", 3)
        result = solve(lp, Config(backend="python", max_iterations=4000, time_limit=5))
        precisions = {item["precision"] for item in result["trace"]}
        self.assertEqual(precisions, {"fp32", "fp64"})
        self.assertTrue(any(event["accepted"] for event in result["graph"]))
        self.assertTrue(any(not event["accepted"] for event in result["graph"]))
        for event in result["graph"]:
            self.assertEqual(event["accepted"], event["merit_after"] < 0.99 * event["merit_before"])

    def test_failed_batch_recovers_from_checkpoint(self):
        lp = parse_problem({"A": [[1, 1]], "b": [3], "c": [1, 2]})
        real_advance = PDHG.advance

        def fail_once(state, *args, **kwargs):
            if not getattr(fail_once, "called", False):
                fail_once.called = True
                state.x[0] = np.nan
            else:
                real_advance(state, *args, **kwargs)

        with patch.object(PDHG, "advance", fail_once):
            result = solve(lp, Config(backend="python"))
        self.assertEqual(result["status"], "NUMERICALLY_VERIFIED_WITHIN_TOLERANCE")
        self.assertEqual(result["decisions"][0]["action"], "recover")
        self.assertEqual(result["precision"], "fp64")

    def test_reoptimization_warm_start_and_telemetry(self):
        previous = parse_problem({"A": [[1, 1]], "b": [3], "c": [1, 2]})
        first = solve(previous, Config(backend="python"))
        changed = parse_problem({"A": [[1, 1]], "b": [4], "c": [1, 2]})
        result = reoptimize(previous, first["certificate"], changed, Config(backend="python"))
        self.assertEqual(result["status"], "NUMERICALLY_VERIFIED_WITHIN_TOLERANCE")
        self.assertGreater(result["peak_process_bytes"], 0)

    def test_block_precision_marker(self):
        lp, _ = generate(20, 32, 0.08, 17, "localized", 3)
        result = solve(lp, Config(backend="python", max_iterations=4000, time_limit=5,
                                 block_precision=True))
        if result["graph"]:
            self.assertIn(result["graph"][0]["precision"], {"fp32", "fp64"})

    def test_native_parity(self):
        lp = parse_problem({"A": [[3, 1], [2, 4]], "b": [3, 4], "c": [1, 2]})
        for request, key in (("cpu", "native_cpu"), ("cuda", "cuda")):
            if not capabilities()[key]:
                continue
            with self.subTest(backend=request):
                _, native, _ = select_backend(request)
                for precision in ("fp32", "fp64"):
                    reference = PDHG(lp.A, lp.b, lp.c, precision=precision)
                    compiled = PDHG(lp.A, lp.b, lp.c, precision=precision, native=native)
                    for _ in range(3):
                        reference.advance(20)
                        compiled.advance(20)
                    for field in ("x", "y", "avg_x", "avg_y"):
                        np.testing.assert_allclose(getattr(reference, field), getattr(compiled, field),
                                                   atol=2e-6 if precision == "fp32" else 1e-12)

