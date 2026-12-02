import json
from pathlib import Path
import tempfile
import time
import unittest

from fastapi.testclient import TestClient

from certa.api import create_app
from certa.benchmark import executable_baseline, generate, run_suite, to_csv
from certa.solver import Config, solve
from certa.quality import Tolerances
from certa.model import parse_problem


class IntegrationTests(unittest.TestCase):
    def test_api_lifecycle(self):
        with tempfile.TemporaryDirectory() as directory, TestClient(create_app(directory)) as api:
            uploaded = api.post("/api/problems/upload?filename=case.json",
                                content=json.dumps({"A": [[1, 1]], "b": [3], "c": [1, 2]}))
            self.assertEqual(uploaded.status_code, 200, uploaded.text)
            identity = uploaded.json()["id"]
            rejected = api.post("/api/problems/upload?filename=broken.lp", content="unsupported")
            self.assertEqual(rejected.status_code, 422)
            run = api.post("/api/solver/start", json={"problem_id": identity})
            self.assertEqual(run.status_code, 202, run.text)
            run_id = run.json()["id"]
            for _ in range(100):
                status = api.get(f"/api/solver/{run_id}/status").json()["status"]
                if status not in {"QUEUED", "RUNNING"}:
                    break
                time.sleep(0.025)
            self.assertEqual(status, "NUMERICALLY_VERIFIED_WITHIN_TOLERANCE")
            totals = api.get("/api/experiments/summary").json()
            self.assertEqual(totals["verified"], 1)
            self.assertEqual(totals["verification_rate"], 1.0)
            self.assertGreater(len(api.get(f"/api/solver/{run_id}/metrics").json()), 0)
            doc = api.get(f"/api/solver/{run_id}/certificate").json()
            checked = api.post("/api/certificates/verify", json={"problem_id": identity, "certificate": doc})
            self.assertEqual(checked.json()["status"], status, checked.text)
            stream = api.get(f"/api/solver/{run_id}/events").text
            self.assertIn("event: finished", stream)
            self.assertIn("event: metric", stream)
            self.assertTrue(Path(directory, "metadata.sqlite3").exists())
            with TestClient(create_app(directory)) as reopened:
                self.assertEqual(reopened.get(f"/api/experiments/{run_id}").json()["status"], status)
                self.assertEqual(reopened.get(f"/api/experiments/{run_id}/export").status_code, 200)

    def test_benchmark(self):
        problem, metadata = generate(5, 9, 0.16, 13)
        self.assertEqual(problem.digest(), generate(5, 9, 0.16, 13)[0].digest())
        outcome = run_suite([(problem, metadata)], repeats=1, config=Config(max_iterations=128, time_limit=0.1))
        self.assertEqual(len(outcome["records"]), 10)
        self.assertIn("HiGHS", to_csv(outcome))
        json.dumps(outcome, allow_nan=False)

    def test_executable_baseline_protocol(self):
        import sys
        lp = parse_problem({"A": [[1, 1]], "b": [3], "c": [1, 2]})
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory, "baseline.py")
            script.write_text("import json,sys; "
                              "print(json.dumps({'status':'NUMERICALLY_VERIFIED_WITHIN_TOLERANCE',"
                              "'x':[3,0],'y':[1],'iterations':1}))",
                              encoding="utf-8")
            outcome = executable_baseline(lp, Tolerances(), 1, f'"{sys.executable}" "{script}"', "TestBaseline")
        self.assertEqual(outcome["status"], "NUMERICALLY_VERIFIED_WITHIN_TOLERANCE")

    def test_zero_point_unbounded_witness(self):
        problem, _ = generate(3, 4, 0.2, 1, "unbounded")
        outcome = solve(problem)
        self.assertEqual(outcome["status"], "UNBOUNDED_CERTIFIED")

