import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from lab08_core import ShopParams, check_bellman_backup, check_q_learning, run_q_learning
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import DEFAULTS, GAMMA, Learner, load, save


class ShopTests(unittest.TestCase):
    def cli(self, *args, ok=True):
        run = subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)],
                             capture_output=True, text=True)
        if ok:
            self.assertEqual(run.returncode, 0, run.stderr)
        else:
            self.assertNotEqual(run.returncode, 0)
            self.assertTrue(run.stderr.strip())
            self.assertNotIn("Traceback", run.stderr)
        return run

    def test_supplied_checks(self):
        check_bellman_backup(bellman_backup)
        check_q_learning(epsilon_greedy, q_update)

    def test_reference_table(self):
        settings = {"fee": 200, "seed": 7, **DEFAULTS}
        learner = Learner(settings)
        learner.train(301)
        captured = []
        def update(q, *args):
            q_update(q, *args)
            captured[:] = [q.copy()]
        run_q_learning(ShopParams(order_fixed_cost=200), GAMMA, 301, 7, epsilon_greedy, update)
        self.assertEqual(learner.q.tobytes(), captured[0].tobytes())

    def test_resume_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            for cut in (1, 99, 100, 101, 205):
                for half_life in (17.0, float("inf")):
                    with self.subTest(cut=cut, half_life=half_life):
                        settings = {"fee": 200, "seed": 3, "alpha": 0.7,
                                    "half_life": half_life, "epsilon": 0.31}
                        full = Learner(settings)
                        full.train(307)
                        part = Learner(settings)
                        part.train(cut)
                        save(part, path)
                        restored = load(path)
                        restored.train(307 - cut)
                        self.assertEqual(full.q.tobytes(), restored.q.tobytes())
                        self.assertEqual(full.payload(), restored.payload())

    def test_cli_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            full = Path(directory) / "full.json"
            base = ("train", "--fee", 200, "--seed", 7)
            self.cli(*base, "--days", 99, "--alpha", 0.8, "--half-life", "inf", "--out", path)
            self.cli(*base, "--days", 202, "--resume", path, "--out", path)
            self.cli(*base, "--days", 301, "--alpha", 0.8, "--half-life", "inf", "--out", full)
            self.assertEqual(json.loads(self.cli("evaluate", path).stdout),
                             json.loads(self.cli("evaluate", full).stdout))
            self.assertEqual(load(path).days, 301)

    def test_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            out = Path(directory) / "out.json"
            base = ("train", "--fee", 200, "--seed", 7, "--days", 1)
            self.cli("evaluate", path, ok=False)
            self.cli(*base, "--resume", path, "--out", out, ok=False)
            path.write_text('{"payload":', encoding="utf-8")
            self.cli(*base, "--resume", path, "--out", out, ok=False)
            self.cli(*base, "--alpha", "nan", "--out", out, ok=False)
            self.cli(*base, "--epsilon", 2, "--out", out, ok=False)
            self.cli("train", "--fee", 0, "--seed", 0, "--days", 0, "--out", out, ok=False)
            self.cli(*base, "--out", path)
            self.cli(*base, "--alpha", 0.1, "--resume", path, "--out", out, ok=False)
            document = json.loads(path.read_text())
            document["payload"]["version"] = 99
            path.write_text(json.dumps(document))
            self.cli("evaluate", path, ok=False)
            self.assertFalse(out.exists())

    def test_compare(self):
        output = json.loads(self.cli("compare", "--fee", 200, "--days", 5, "--n-seeds", 2).stdout)
        self.assertEqual([row["route"] for row in output["routes"]],
                         ["order-up-to sweep", "value iteration", "Q-learning"])
        self.assertEqual([row["runs"] for row in output["routes"]], [2, 1, 2])


if __name__ == "__main__":
    unittest.main()
