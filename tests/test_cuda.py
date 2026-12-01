"""Host fallback tests and explicit hardware checks for the optional CUDA backend."""

import os
import unittest
from unittest.mock import patch

import numpy as np

from certa.model import parse_problem
from certa.native import CUDAError, cuda_runtime_info, select_backend
from certa.pdhg import PDHG
from certa.solver import Config, solve
from certa.verify import verify


def example():
    return parse_problem({"A": [[1, 0], [0, 2], [1, 1]], "b": [2, 6, 5], "c": [1, 2]})


class CUDAFallbackTests(unittest.TestCase):
    def test_missing_cuda_library_keeps_cpu_available(self):
        with patch("certa.native._probe_cuda", return_value=(None, None, "CUDA unavailable for test")):
            result = solve(example(), Config(backend="cuda", strategy="fixed"))
        self.assertEqual(result["status"], "NUMERICALLY_VERIFIED_WITHIN_TOLERANCE")
        self.assertIn(result["backend"], {"python-cpu", "native-cpu"})
        self.assertEqual(result["fallback"], "CUDA unavailable for test")
        self.assertTrue(result["gpu_fallback"])
        self.assertEqual(result["gpu_iterations"], 0)
        self.assertIsNone(result["gpu_transfer_seconds"])

    def test_cuda_initialization_failure_runs_cpu(self):
        class Unavailable:
            def bind(self, *_):
                raise CUDAError("GPU allocation failed in test")

        def choose(request):
            return ("cuda", Unavailable(), None) if request == "cuda" else select_backend(request)

        with patch("certa.solver.select_backend", side_effect=choose):
            result = solve(example(), Config(backend="cuda", strategy="fixed"))
        self.assertEqual(result["status"], "NUMERICALLY_VERIFIED_WITHIN_TOLERANCE")
        self.assertIn("GPU allocation failed", result["fallback"])
        self.assertEqual(result["gpu_iterations"], 0)
        self.assertIsNone(result["gpu_owned_peak_bytes"])

    def test_cuda_execution_failure_recovers_from_host_checkpoint(self):
        class FaultingState:
            allocated_bytes = 128
            upload_ms = 1.0
            diagnostic_ms = download_ms = kernel_ms = 0.0
            closed = False

            def step(self, samples, count, *_):
                self.kernel_ms += 1
                return samples + count

            def snapshot(self, x, *_):
                x.fill(np.nan)
                raise CUDAError("Readback failed in test")

            def close(self):
                self.closed = True

        device_state = FaultingState()

        class TestBackend:
            device = {"name": "test double"}

            def bind(self, *_):
                return device_state

        def choose(request):
            return ("cuda", TestBackend(), None) if request == "cuda" else select_backend(request)

        problem = example()
        with patch("certa.solver.select_backend", side_effect=choose):
            result = solve(problem, Config(backend="cuda", strategy="fixed", batch_size=19, recovery=False))
        self.assertTrue(device_state.closed)
        self.assertIn(result["backend"], {"python-cpu", "native-cpu"})
        self.assertEqual(result["gpu_iterations"], 19)
        self.assertIn("Readback failed", result["fallback"])
        self.assertEqual(verify(problem, result["certificate"])["status"], "NUMERICALLY_VERIFIED_WITHIN_TOLERANCE")
        np.testing.assert_allclose(result["solution"]["x"], [2, 3], atol=1e-5)


class CUDAHardwareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runtime = cuda_runtime_info()
        if not runtime["available"]:
            reason = f"CUDA hardware checks unavailable: {runtime['reason']}"
            if os.environ.get("CERTA_REQUIRE_CUDA") == "1":
                raise RuntimeError(reason)
            raise unittest.SkipTest(reason)

    def test_device_residency_and_diagnostics_match_reference(self):
        for data in (
            {"A": [[3, 1], [2, 4], [0, 0]], "b": [3, 4, 0], "c": [1, 2]},
            {"A": [[0, 0]], "b": [0], "c": [1, 2]},
        ):
            problem = parse_problem(data)
            for precision, atol in (("fp32", 3e-5), ("fp64", 2e-12)):
                with self.subTest(precision=precision, nonzeros=problem.A.nnz):
                    name, backend, _ = select_backend("cuda")
                    self.assertEqual(name, "cuda")
                    x = np.array([0.3, 0.7])
                    y = np.full(problem.b.shape, 0.1)
                    reference = PDHG(problem.A, problem.b, problem.c, x=x, y=y, precision=precision)
                    compiled = PDHG(problem.A, problem.b, problem.c, x=x, y=y, precision=precision, native=backend)
                    try:
                        initial = compiled.x.copy()
                        for count, average in ((5, True), (11, False), (13, True)):
                            reference.advance(count, average=average)
                            compiled.advance(count, average=average, readback=False)
                        self.assertEqual(compiled.native.download_ms, 0)
                        np.testing.assert_array_equal(compiled.x, initial)
                        measured = compiled.readback()
                        self.assertEqual(compiled.samples, reference.samples)
                        for key in ("x", "y", "bar", "avg_x", "avg_y"):
                            np.testing.assert_allclose(getattr(compiled, key), getattr(reference, key), atol=atol, rtol=atol)
                        expected = {
                            "primal_objective": reference.c @ reference.x,
                            "dual_objective": reference.b @ reference.y,
                            "primal_residual_norm": np.linalg.norm(reference.A @ reference.x - reference.b),
                            "dual_residual_norm": np.linalg.norm(np.maximum(reference.AT @ reference.y - reference.c, 0)),
                        }
                        for key, value in expected.items():
                            np.testing.assert_allclose(measured[key], value, atol=atol, rtol=atol)
                        self.assertGreater(compiled.native.allocated_bytes, 0)
                    finally:
                        compiled.native.close()

    def test_cuda_and_cpu_verify_same_lp_and_report_device_work(self):
        problem = example()
        for precision in ("fp32", "fp64"):
            with self.subTest(precision=precision):
                common = dict(strategy="fixed", precision=precision, batch_size=31)
                cpu = solve(problem, Config(backend="cpu", **common))
                gpu = solve(problem, Config(backend="cuda", **common))
                self.assertEqual(cpu["status"], "NUMERICALLY_VERIFIED_WITHIN_TOLERANCE")
                self.assertEqual(gpu["status"], cpu["status"])
                self.assertEqual(gpu["backend"], "cuda")
                self.assertIsNone(gpu["fallback"])
                self.assertFalse(gpu["gpu_fallback"])
                self.assertEqual(gpu["gpu_iterations"], gpu["iterations"])
                self.assertGreater(gpu["gpu_kernel_seconds"], 0.0)
                self.assertGreater(gpu["gpu_owned_peak_bytes"], 0)
                self.assertIn("gpu_prepared_diagnostics", gpu["trace"][-1])
                self.assertAlmostEqual(gpu["gpu_transfer_seconds"],
                                       gpu["gpu_upload_seconds"] + gpu["gpu_download_seconds"])
                self.assertEqual(verify(problem, gpu["certificate"])["status"], gpu["status"])
                np.testing.assert_allclose(gpu["solution"]["x"], cpu["solution"]["x"], atol=1e-5, rtol=1e-5)

