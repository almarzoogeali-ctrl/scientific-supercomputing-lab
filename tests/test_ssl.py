"""Software tests: jobs, checkpoints, exports, input errors. Numerical checks are in run_validation.py.

Run: .venv\\Scripts\\python.exe -m unittest discover tests
"""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

os.environ["SSL_DATA"] = tempfile.mkdtemp(prefix="ssl_test_")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from ssl_lab import cfd, circulation as circ, core, export, jobs
from ssl_lab.registry import TASKS


def wait(m, job, until=("done", "failed", "cancelled"), limit=120):
    end = time.time() + limit
    while job.status not in until and time.time() < end:
        m.poll()
        time.sleep(0.05)


class Core(unittest.TestCase):
    def test_parallel_equals_serial(self):
        P = np.repeat(circ.vector(circ.NORMAL), 40, 0)
        P[:, circ.KEYS.index("RS")] = np.linspace(0.6, 2, 40)
        a, b = circ.ensemble(P, jobs.Context(1)), circ.ensemble(P, jobs.Context(4))
        self.assertTrue(np.array_equal(a, b))

    def test_lbm_parallel_equals_serial(self):
        mask = cfd.tube_mask(16, 32, 0.4)
        out = []
        for t in (1, 4):
            f, g = np.zeros((19,) + mask.shape, np.float32), np.zeros((19,) + mask.shape, np.float32)
            core.lbm(mask, f, g, 0.6, (1e-5, 0, 0), (0, 0, 0), 100, t)
            out.append(f)
        self.assertTrue(np.array_equal(*out))

    def test_presets_have_steady_saturation(self):
        for n in circ.PRESETS:
            m = circ.simulate(circ.preset(n))[1]
            self.assertTrue(30 < m["Aortic saturation"] <= 98.01, n)


class Checkpoint(unittest.TestCase):
    def test_flow_resume_gives_identical_result(self):
        """Stop a flow run part way, resume from its checkpoint, compare with an uninterrupted run."""
        class Stop(Exception):
            pass

        class Ctx(jobs.Context):
            checkpoint_every = 0
            stop = None

            def save(self, make, force=False):
                super().save(make, True)
                if self.stop and make()["lbm_n"] >= self.stop:
                    raise Stop
        mask = np.zeros((1, 18, 24), np.uint8)
        mask[0, [0, -1]] = 1
        run = lambda c: cfd.march(mask, 0.7, c, force=(1e-5, 0, 0), max_steps=3000, tol=0)[0]
        ref = run(jobs.Context(2))
        folder = Path(tempfile.mkdtemp())
        c = Ctx(2, folder)
        c.stop = 1000
        with self.assertRaises(Stop):
            run(c)
        self.assertTrue(np.array_equal(ref, run(jobs.Context(2, folder))))
        self.assertIn("resumed", (folder / "log.txt").read_text())

    def test_ensemble_ignores_checkpoint_of_other_parameters(self):
        folder = Path(tempfile.mkdtemp())
        c = jobs.Context(2, folder)
        P = np.repeat(circ.vector(circ.NORMAL), 3, 0)
        a = circ.ensemble(P, c)
        c.save(lambda: dict(ens_P=P + 1, ens_out=np.zeros((3, circ.NSUM)), ens_done=3), force=True)
        self.assertTrue(np.array_equal(a, circ.ensemble(P, c)))


class Jobs(unittest.TestCase):
    def test_cancel_failure_and_queue(self):
        m = jobs.JobManager(slots=1)
        long = m.submit("cavity", "long", {**TASKS["cavity"].defaults(), "n": 512, "re": 1000.0})
        bad = m.submit("stats", "bad", dict(file="does_not_exist.csv", col_a="", col_b=""))
        self.assertEqual((long.status, bad.status), ("running", "queued"))
        time.sleep(4)
        m.poll()
        m.cancel(long)
        self.assertEqual(long.status, "cancelled")
        self.assertFalse(long.process.is_alive())
        wait(m, bad)
        self.assertEqual(bad.status, "failed")
        self.assertIn("FileNotFoundError", bad.message)

    def test_oversized_run_is_refused(self):
        with self.assertRaises(MemoryError):
            jobs.Context().require_memory(10**15)


class Exports(unittest.TestCase):
    def test_values_survive_export(self):
        import csv
        from openpyxl import load_workbook
        t = TASKS["beat"]
        res = t.run(t.defaults(), jobs.Context())
        info, d = dict(title=t.title, params=t.defaults()), Path(tempfile.mkdtemp())
        for ext, w in export.WRITERS.items():
            w(res, info, d / f"r{ext}")
        want = res.metrics["Aortic systolic"][0]
        self.assertEqual(json.loads((d / "r.json").read_text(encoding="utf-8"))["metrics"]["Aortic systolic"]["value"], want)
        rows = list(csv.reader((d / "r.csv").read_text(encoding="utf-8-sig").splitlines()))
        self.assertEqual(float(next(r for r in rows if r[1] == "Aortic systolic")[3]), want)
        wb = load_workbook(d / "r.xlsx")
        self.assertAlmostEqual(next(r[1].value for r in wb["Summary"] if r[0].value == "Aortic systolic"), want, 9)
        self.assertEqual(len(wb.sheetnames), 1 + len(res.plots))
        self.assertEqual((d / "r.pdf").read_bytes()[:5], b"%PDF-")

    def test_statistics_file(self):
        p = Path(tempfile.mkdtemp()) / "a.csv"
        p.write_text("name,x,y\nq,1,2.1\nw,2,3.9\ne,3,6.2\nr,4,7.8\nt,5,\n", encoding="utf-8")
        r = TASKS["stats"].run(dict(file=str(p), col_a="x", col_b="y"), jobs.Context())
        self.assertAlmostEqual(r.metrics["Regression slope"][0], 1.94, 9)
        self.assertEqual(r.metrics["y: n"][0], 4)


class InputErrors(unittest.TestCase):
    def test_messages(self):
        s = TASKS["sobol"]
        with self.assertRaisesRegex(ValueError, "Unknown parameter"):
            s.run({**s.defaults(), "keys": "RS,XX"}, jobs.Context())
        with self.assertRaisesRegex(ValueError, "zero"):
            s.run({**s.defaults(), "keys": "RS,VSD"}, jobs.Context())


if __name__ == "__main__":
    unittest.main()
