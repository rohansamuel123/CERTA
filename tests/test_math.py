import unittest

import numpy as np

from certa.model import parse_problem, read_problem_text, standardize
from certa.pdhg import PDHG
from certa.quality import Tolerances, evaluate
from certa.verify import certificate, checksum, discover_witness, verify


class MathTests(unittest.TestCase):
    def test_reference_pdhg(self):
        lp = parse_problem({"A": [[1, 1]], "b": [3], "c": [1, 2]})
        form = standardize(lp)
        state = PDHG(form.A, form.b, form.c)
        state.advance(1)
        np.testing.assert_allclose(state.y, [0.9 * 3 / np.sqrt(2)])
        state.advance(500)
        report = evaluate(lp, form, state.x, state.y, Tolerances())
        self.assertLess(report["merit"], 1)
        self.assertAlmostEqual(report["primal_objective"], 3)
        doc = certificate(lp, state.x.tolist(), state.y.tolist(), Tolerances(), "fp64")
        self.assertEqual(verify(lp, doc)["status"], "NUMERICALLY_VERIFIED_WITHIN_TOLERANCE")
        doc["metrics"]["primal_objective"] = 4
        with self.assertRaises(ValueError):
            verify(lp, doc)
        doc["sha256"] = checksum(doc)
        with self.assertRaises(ValueError):
            verify(lp, doc)

    def test_exact_transformed_maximization(self):
        lp = parse_problem({"A": [[1, 1, 1]], "b": [5], "c": [3, 0, 1],
                            "senses": ["<="], "direction": "max", "bounds": [[1, 2], [2, 2], [0, None]]})
        form = standardize(lp)
        np.testing.assert_allclose(form.original_x([1, 1, 0, 0]), [2, 2, 1])
        doc = certificate(lp, [1, 1, 0, 0], [-1, -2], Tolerances(), "fp64")
        exact = verify(lp, doc, exact=True)
        self.assertEqual(exact["status"], "OPTIMAL_CERTIFIED")
        self.assertEqual(exact["objective_bounds"], {"lower": "7", "upper": "7"})
        changed = parse_problem({"A": [[1]], "b": [3], "c": [1]})
        with self.assertRaises(ValueError):
            verify(changed, doc)
        self.assertAlmostEqual(doc["metrics"]["primal_objective"], 7)

    def test_exact_witnesses(self):
        lp = parse_problem({"A": [[0]], "b": [1], "c": [0]})
        doc = certificate(lp, [], [-1], Tolerances(), "fp64", kind="infeasible")
        self.assertEqual(verify(lp, doc)["status"], "INFEASIBLE_CERTIFIED")
        doc = certificate(lp, [], [1], Tolerances(), "fp64", kind="infeasible")
        self.assertEqual(verify(lp, doc)["status"], "UNVERIFIED")
        lp = parse_problem({"entries": [], "b": [], "c": [-1]})
        doc = certificate(lp, [0], [1], Tolerances(), "fp64", kind="unbounded")
        self.assertEqual(verify(lp, doc)["status"], "UNBOUNDED_CERTIFIED")

    def test_general_witness_discovery(self):
        lp = parse_problem({"A": [[1, 1]], "b": [-1], "c": [0, 0]})
        witness = discover_witness(lp, "infeasible", Tolerances())
        self.assertIsNotNone(witness)
        self.assertEqual(verify(lp, witness, exact=True)["status"], "INFEASIBLE_CERTIFIED")

        lp = parse_problem({"A": [[0]], "b": [0], "c": [-1]})
        witness = discover_witness(lp, "unbounded", Tolerances())
        self.assertIsNotNone(witness)
        self.assertEqual(verify(lp, witness, exact=True)["status"], "UNBOUNDED_CERTIFIED")

    def test_mps(self):
        lp = read_problem_text("""NAME SAMPLE
OBJSENSE
 MAX
ROWS
 N OBJ
 L LIMIT
COLUMNS
 X OBJ 2 LIMIT 1
RHS
 B LIMIT 4
RANGES
 R LIMIT 1
BOUNDS
 FR B X
ENDATA
""", ".mps")
        self.assertEqual(lp.direction, "max")
        self.assertEqual(lp.senses, (">=", "<="))
        self.assertEqual(lp.bounds, ((None, None),))
        np.testing.assert_allclose(lp.b, [3, 4])
        with self.assertRaises(ValueError):
            parse_problem({"A": [[1]], "b": [1], "c": [1], "integer_variables": ["X"]})


if __name__ == "__main__":
    unittest.main()

