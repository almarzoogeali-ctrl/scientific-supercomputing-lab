"""Result container, run context, and the process-based job manager.

Each job runs in its own process, so a crash or cancel never affects the interface.
Run folder: <data>/runs/<id>/ with job.json, log.txt, checkpoint.npz, result.pkl
"""
import json
import multiprocessing as mp
import os
import pickle
import time
import traceback
from pathlib import Path

import numpy as np
import psutil

DATA = Path(os.environ.get("SSL_DATA", Path(os.environ["LOCALAPPDATA"]) / "SSL_Lab"))
RUNS = DATA / "runs"


def cpu_threads():
    """All hardware threads: the benchmark shows every solver here is fastest with them."""
    return psutil.cpu_count() or 1


class Result:
    """What every task returns. Displayed, compared and exported generically."""

    def __init__(self):
        self.metrics = {}   # name -> (value, unit)
        self.plots = []     # dict(title, x, y, curves=[(name, x, y)], style)
        self.images = []    # dict(title, data[ny, nx], unit)
        self.volume = None  # dict(title, speed[nz, ny, nx], wall[nz, ny, nx])
        self.notes = []

    def metric(self, name, value, unit=""):
        self.metrics[name] = (float(value), unit)

    def plot(self, title, x, y, curves, style="line"):
        self.plots.append(dict(title=title, x=x, y=y, style=style,
                               curves=[(n, np.asarray(a, float), np.asarray(b, float)) for n, a, b in curves]))

    def image(self, title, data, unit=""):
        self.images.append(dict(title=title, data=np.asarray(data, float), unit=unit))


class Context:
    """Passed to every task. The base class is used for scripts and tests."""
    checkpoint_every = 20.0  # seconds

    def __init__(self, threads=None, folder=None, queue=None):
        self.threads = threads or cpu_threads()
        self.folder, self.queue = folder, queue
        self._saved = time.time()
        self._told = 0.0

    def progress(self, fraction, message=""):
        now = time.time()
        if self.queue and (now - self._told > 0.1 or fraction >= 1):
            self._told = now
            self.queue.put(("progress", float(fraction), message))

    def log(self, text):
        if self.folder:
            with open(self.folder / "log.txt", "a", encoding="utf-8") as fh:
                fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")

    def save(self, make_arrays, force=False):
        """Write a checkpoint if enough time has passed. make_arrays() returns a dict."""
        if self.folder and (force or time.time() - self._saved > self.checkpoint_every):
            tmp = self.folder / "checkpoint.tmp.npz"
            np.savez(tmp, **make_arrays())
            os.replace(tmp, self.folder / "checkpoint.npz")
            self._saved = time.time()
            self.log("checkpoint saved")

    def restore(self):
        path = self.folder / "checkpoint.npz" if self.folder else None
        if path and path.exists():
            self.log("resumed from checkpoint")
            with np.load(path) as z:
                return {k: z[k] for k in z.files}
        return None

    def require_memory(self, nbytes):
        free = psutil.virtual_memory().available
        if nbytes > 0.8 * free:
            raise MemoryError(f"This run needs about {nbytes / 1e9:.1f} GB but only {free / 1e9:.1f} GB "
                              "of memory is free. Use a smaller grid or close other programs.")


def _worker(task_id, params, threads, folder, queue):
    from .registry import TASKS
    folder = Path(folder)
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    ctx = Context(threads, folder, queue)
    ctx.log(f"start {task_id} threads={threads} params={json.dumps(params)}")
    try:
        t = time.perf_counter()
        res = TASKS[task_id].run(params, ctx)
        res.metric("Run time", time.perf_counter() - t, "s")
        with open(folder / "result.pkl", "wb") as fh:
            pickle.dump(res, fh)
        ctx.log("finished")
        queue.put(("done", 1.0, ""))
    except Exception as e:
        ctx.log(traceback.format_exc())
        queue.put(("failed", 0.0, f"{type(e).__name__}: {e}"))


class Job:
    def __init__(self, folder, info):
        self.folder, self.info = folder, info
        self.process = self.queue = None
        self.fraction = 1.0 if info["status"] == "done" else 0.0
        self.message = info.get("message", "")

    @property
    def status(self):
        return self.info["status"]

    def set(self, status, message=""):
        self.info["status"], self.info["message"], self.message = status, message, message
        (self.folder / "job.json").write_text(json.dumps(self.info, indent=1), encoding="utf-8")

    def result(self):
        # Run folders are written only by this program, so unpickling is safe here.
        with open(self.folder / "result.pkl", "rb") as fh:
            return pickle.load(fh)

    @property
    def resumable(self):
        return self.status in ("cancelled", "failed", "interrupted") and (self.folder / "checkpoint.npz").exists()


class JobManager:
    """FIFO queue with at most `slots` running jobs that share the CPU threads."""

    def __init__(self, slots=2):
        self.slots, self.jobs = slots, []
        self.mp = mp.get_context("spawn")
        RUNS.mkdir(parents=True, exist_ok=True)
        for f in sorted(RUNS.iterdir()):
            if (f / "job.json").exists():
                job = Job(f, json.loads((f / "job.json").read_text(encoding="utf-8")))
                if job.status in ("running", "queued"):
                    job.set("interrupted", "The program closed during this run")
                self.jobs.append(job)

    def submit(self, task_id, title, params, threads=0):
        base = time.strftime("%Y%m%d-%H%M%S")
        n = 0
        while (folder := RUNS / f"{base}-{n:02d}").exists():
            n += 1
        folder.mkdir()
        job = Job(folder, dict(id=folder.name, task=task_id, title=title, params=params, threads=threads, status="queued"))
        job.set("queued")
        self.jobs.append(job)
        self.poll()
        return job

    def resume(self, job):
        job.set("queued")
        self.poll()

    def running(self):
        return [j for j in self.jobs if j.status == "running"]

    def poll(self):
        """Drain worker messages and start queued jobs. Returns jobs that changed state."""
        changed = []
        for j in self.running():
            alive = j.process.is_alive()  # read before draining so no last message is lost
            while not j.queue.empty():
                kind, frac, msg = j.queue.get()
                if kind == "progress":
                    j.fraction, j.message = frac, msg
                else:
                    j.fraction = frac
                    j.set(kind, msg)
                    changed.append(j)
            if not alive and j.status == "running":
                j.set("failed", f"The worker stopped unexpectedly (exit code {j.process.exitcode})")
                changed.append(j)
        queued = [j for j in self.jobs if j.status == "queued"]
        for j in queued[: max(0, self.slots - len(self.running()))]:
            # Adaptive: all threads when alone, an equal share when jobs overlap.
            auto = max(1, cpu_threads() // min(self.slots, len(self.running()) + len(queued)))
            j.queue = self.mp.Queue()
            j.process = self.mp.Process(target=_worker, daemon=True, args=(
                j.info["task"], j.info["params"], j.info["threads"] or auto, str(j.folder), j.queue))
            j.process.start()
            j.set("running")
            changed.append(j)
        return changed

    def cancel(self, job):
        if job.process and job.process.is_alive():
            job.process.terminate()
            job.process.join(5)
        job.set("cancelled")

    def shutdown(self):
        for j in self.running():
            self.cancel(j)
