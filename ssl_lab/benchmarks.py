"""Measured performance of the real solvers on this computer."""
import time

import numpy as np
import psutil

from . import analysis, cfd, circulation as circ, core, fem, gpu, hardware
from .jobs import Context, Result


def _lbm3d(d, threads, dtype=np.float32, steps=40):
    mask = cfd.tube_mask(d, 2 * d)
    f, g = np.zeros((19,) + mask.shape, dtype), np.zeros((19,) + mask.shape, dtype)
    core.lbm(mask, f, g, 0.6, (1e-6, 0, 0), (0, 0, 0), 2, threads)
    best = 0
    for _ in range(3):
        t = time.perf_counter()
        core.lbm(mask, f, g, 0.6, (1e-6, 0, 0), (0, 0, 0), steps, threads)
        best = max(best, (mask == 0).sum() * steps / (time.perf_counter() - t) / 1e6)
    return best


def _circ(threads, n=400):
    P = np.repeat(circ.vector(circ.NORMAL), n, 0)
    P[:, circ.KEYS.index("RS")] = np.linspace(0.7, 1.5, n)
    out = np.zeros((n, circ.NSUM))
    A = np.ascontiguousarray(P[:, :circ.NPAR])
    t = time.perf_counter()
    core.circ_ensemble(n, A, 150, 1000, out, threads)
    return n / (time.perf_counter() - t)


def _mc(threads):
    t = time.perf_counter()
    core.mc_ball(6, 0, 40_000_000, 1, threads)
    return 40 / (time.perf_counter() - t)


def _cg(threads):
    _, _, it, _, dt, nnz = fem.poisson3d(80, Context(threads), 1e-8)
    return (2 * nnz + 13 * 80**3) * it / dt / 1e9


CPU = [("Peak FMA (fp64)", "GFLOP/s", lambda t: core.fma_flops(1.0, t) / 1e9),
       ("Memory triad", "GB/s", lambda t: core.triad_bytes(t) / 1e9),
       ("3D lattice Boltzmann (fp32)", "MLUP/s", lambda t: _lbm3d(80, t)),
       ("Conjugate gradient, 512k unknowns", "GFLOP/s", _cg),
       ("0D circulation ensemble", "simulations/s", _circ),
       ("Monte Carlo, 6 dimensions", "million/s", _mc)]


def run_all(ctx):
    cpus = psutil.cpu_count()
    threads = sorted({1, 2, psutil.cpu_count(False), cpus})
    threads = [t for t in threads if t <= cpus]
    rows, total = [], len(CPU) * len(threads) + 2
    for i, (name, unit, fn) in enumerate(CPU):
        vals = []
        for j, t in enumerate(threads):
            ctx.progress((i * len(threads) + j) / total, f"{name}, {t} threads")
            vals.append(fn(t))
        rows.append((name, unit, vals))
    g = []
    if gpu.device() is not None:
        ctx.progress(0.93, "GPU")
        mask = cfd.tube_mask(80, 160)
        s = gpu.LBM3D(mask, np.zeros((19,) + mask.shape, np.float32))
        s.run(0.6, (1e-6, 0, 0), 20)
        best = 0
        for _ in range(3):
            t = time.perf_counter()
            s.run(0.6, (1e-6, 0, 0), 100)
            best = max(best, (mask == 0).sum() * 100 / (time.perf_counter() - t) / 1e6)
        g.append(("3D lattice Boltzmann (fp32)", "MLUP/s", best))
        b = gpu.BallMC()
        b.hits(6, 0, 1)
        t = time.perf_counter()
        for k in range(100):
            b.hits(6, k * b.batch, 1)
        g.append(("Monte Carlo, 6 dimensions", "million/s", 100 * b.batch / (time.perf_counter() - t) / 1e6))
    return threads, rows, g


def report(threads, rows, g):
    out = ["# Benchmark report", "", f"Measured {time.strftime('%Y-%m-%d %H:%M')} with normal background programs running.", "",
           "| Item | Value |", "|---|---|", *[f"| {a} | {b} |" for a, b in hardware.describe()], "", "## CPU", "",
           "| Kernel | Unit | " + " | ".join(f"{t} thread{'s' * (t > 1)}" for t in threads) + " | Best speedup |",
           "|---|---|" + "---|" * (len(threads) + 1)]
    for n, u, v in rows:
        out.append(f"| {n} | {u} | " + " | ".join(f"{x:.3g}" for x in v) + f" | {max(v) / v[0]:.2f}x |")
    if g:
        cpu = {n: max(v) for n, _, v in rows}
        out += ["", "## GPU (fp32)", "", "| Kernel | Unit | GPU | vs best CPU result |", "|---|---|---|---|"]
        out += [f"| {n} | {u} | {x:.4g} | {x / cpu[n]:.1f}x |" for n, u, x in g]
    out += ["", "Triad reports the best of 8 repeats and lattice Boltzmann the best of 3; its rate counts fluid cells only. The other kernels are single runs, so expect "
            "variation of several percent with temperature and background load.",
            "This is a personal computer. These results are not supercomputer-class."]
    return "\n".join(out) + "\n"


def run_benchmark(p, ctx):
    threads, rows, g = run_all(ctx)
    text = report(threads, rows, g)
    if ctx.folder:
        (ctx.folder / "BENCHMARK_REPORT.md").write_text(text, encoding="utf-8")
    res = Result()
    for n, u, v in rows:
        for t, x in zip(threads, v):
            res.metric(f"{n}, {t} threads", x, u)
    for n, u, x in g:
        res.metric(f"{n}, GPU", x, u)
    x = np.array(threads, float)
    res.plot("Speedup over one thread", "Threads", "Speedup", [(n, x, np.array(v) / v[0]) for n, _, v in rows] + [("Ideal", x, x)])
    return res
