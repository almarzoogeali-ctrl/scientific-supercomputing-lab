"""Numerical validation. Each check compares a computed value with an independent reference.

Used by the tests, the interface and the written report, so all three show the same evidence.
"""
import math
import platform
import time

import numpy as np
from scipy.integrate import solve_ivp

from . import analysis, cfd, circulation as circ, core, fem, gpu, network1d
from .jobs import Context, Result

CHECKS = []


def check(module, title, reference):
    def deco(fn):
        CHECKS.append((module, title, reference, fn))
        return fn
    return deco


# Each check returns (measured error or value, limit, unit text). It passes if value <= limit.
@check("0D circulation", "Volumes after one beat vs a separate Python model", "SciPy DOP853, rtol 1e-10")
def c_circ_independent(ctx):
    worst = 0
    for name in ("Normal biventricular", "L-TGA with VSD and pulmonary stenosis"):
        p = circ.preset(name)
        s, _, _ = circ.simulate(p, steps=4000)
        V0 = np.array([s[f"V_{c}"][0] for c in ("RA", "LA", "V1", "V2", "SA", "SV", "PA", "PV")])
        T = 60 / p["HR"]
        tc = 0.3 * math.sqrt(T)

        def bump(t, d):
            return 0.5 - 0.5 * math.cos(math.pi * t / d) if t < d else 0.5 + 0.5 * math.cos(2 * math.pi * (t / d - 1)) if t < 1.5 * d else 0.0

        def flow(dp, r, area):  # root of B q^2 + r q = |dp|
            if area == 0:
                return 0.0
            B = 1 / (area * 50) ** 2
            return math.copysign((-r + math.sqrt(r * r + 4 * B * abs(dp))) / (2 * B), dp)

        def rhs(t, V):
            ra, la, v1, v2, sa, sv, pa, pv = V
            ea = p["EAMIN"] + (p["EAMAX"] - p["EAMIN"]) * bump((t + 0.15 * T) % T, 0.1 * T)
            e = bump(t % T, tc)
            vp = lambda v, k: e * p["E" + k] * (v - p["V0" + k]) + (1 - e) * p["A" + k] * math.expm1(p["B" + k] * (v - p["V0" + k]))
            f1, f2 = vp(v1, "1"), vp(v2, "2")
            p1, p2 = f1 + p["XTALK"] * f2, f2 + p["XTALK"] * f1
            pra, pla = ea * (ra - p["VA0"]), ea * (la - p["VA0"])
            psa, psv, ppa, ppv = sa / p["CSA"], sv / p["CSV"], pa / p["CPA"], pv / p["CPV"]
            ven, tri = (psv - pra) / p["RSV"], max(pra - p1, 0) / p["RAV"]
            mit, lung = max(pla - p2, 0) / p["RAV"], (ppa - ppv) / p["RP"]
            pul, aor = flow(max(p1 - ppa, 0), p["ROUT"], p["PVAREA"]), flow(max(p2 - psa, 0), p["ROUT"], p["AOAREA"])
            back, body = (ppv - pla) / p["RPV"], (psa - psv) / p["RS"]
            asd, vsd = flow(pla - pra, 0.01, p["ASD"]), flow(p2 - p1, 0.01, p["VSD"])
            return [ven + asd - tri, back - asd - mit, tri + vsd - pul, mit - vsd - aor, aor - body, body - ven, pul - lung, lung - back]
        k = 3000
        r = solve_ivp(rhs, (0, s["t"][k]), V0, "DOP853", rtol=1e-10, atol=1e-10, max_step=2e-3)
        V1 = np.array([s[f"V_{c}"][k] for c in ("RA", "LA", "V1", "V2", "SA", "SV", "PA", "PV")])
        worst = max(worst, np.abs(r.y[:, -1] - V1).max())
    return worst, 0.02, "mL"


@check("0D circulation", "Blood volume conservation over all presets", "Exact: zero drift")
def c_circ_volume(ctx):
    return max(circ.simulate(circ.preset(n))[1]["Volume conservation error"] for n in circ.PRESETS), 1e-12, "relative"


@check("0D circulation", "Time-step sensitivity, 1000 vs 8000 steps per beat", "Self-convergence")
def c_circ_dt(ctx):
    P = np.concatenate([circ.vector(circ.preset(n)) for n in circ.PRESETS])
    a, b = circ.ensemble(P, ctx, steps=1000)[:, :11], circ.ensemble(P, ctx, steps=8000)[:, :11]
    return np.nanmax(np.abs(a / b - 1)) * 100, 0.5, "% (worst flow or pressure)"


@check("Oxygen transport", "Qp/Qs from saturations vs Qp/Qs from flows (VSD case)", "Fick principle")
def c_fick(ctx):
    # With a left-to-right shunt only: Qp/Qs = (Sao - Smv) / (Spv - Spa)
    p = circ.preset("Normal biventricular", VSD=0.4)
    _, m, s = circ.simulate(p)
    assert s[13] < 0.02 * s[12], "expected an almost pure left-to-right shunt"
    r = (m["Aortic saturation"] - m["Mixed venous saturation"]) / (100 * p["SPV"] - m["PA saturation"])
    return abs(r / m["Qp/Qs"] - 1) * 100, 2.0, "%"


@check("Oxygen transport", "Transient end state vs direct steady solution (DILV)", "Two independent solution methods")
def c_o2(ctx):
    t, sat, final = circ.oxygen_transient(circ.preset("DILV with L-TGA and pulmonary stenosis"), 300, 3000)
    used = [0, 1, 3, 4, 5, 6, 7]
    return np.abs(sat[used, -1] - final[used]).max(), 0.01, "saturation points"


@check("1D network", "Pulse wave speed in a uniform vessel", "Moens-Korteweg wave speed")
def c_pwv(ctx):
    c, L = 500.0, 60.0
    net = network1d.Network([dict(name="a", L=L, r=1.0, c=c, rcr=(1.06 * c / np.pi, 1.0, 1e9))], dx=0.1, umax=5)
    f = lambda t: 0.5 * np.exp(-((t - 0.02) / 0.004) ** 2)
    t, _, q1, _ = net.run(f, 0.2, 1, probe=0.1, Kr=0.0)
    _, _, q2, _ = net.run(f, 0.2, 1, probe=0.6, Kr=0.0)
    lag = (q2[:, 0] @ t) / q2[:, 0].sum() - (q1[:, 0] @ t) / q1[:, 0].sum()
    return abs(0.5 * L / lag / c - 1) * 100, 1.0, "%"


@check("1D network", "Reflection coefficient at a bifurcation", "(Y0-Y1-Y2)/(Y0+Y1+Y2)")
def c_reflect(ctx):
    ves = [dict(name="p", L=60, r=1.0, c=500, kids=(1, 2)), dict(name="a", L=60, r=.6, c=700, rcr=(1, 1, 1e9)), dict(name="b", L=60, r=.5, c=700, rcr=(1, 1, 1e9))]
    net = network1d.Network(ves, dx=0.1, umax=5)
    f = lambda t: 0.5 * np.exp(-((t - 0.015) / 0.003) ** 2)
    t, p, _, _ = net.run(f, 0.23, 1, probe=[0.6, .5, .5], Kr=0.0)
    p = p[:, 0]
    a = t < 0.015 + 0.6 * 60 / 500 + 0.045
    Y = [np.pi * v["r"] ** 2 / v["c"] for v in ves]
    exact = (Y[0] - Y[1] - Y[2]) / sum(Y)
    return abs(p[~a][np.abs(p[~a]).argmax()] / p[a].max() - exact), 0.01, f"absolute (exact {exact:.3f})"


@check("CFD 2D", "Channel flow profile", "Poiseuille, analytic")
def c_pois(ctx):
    h, nu, U = 32, 0.05, 0.05
    F = 8 * nu * U / h**2
    mask = np.zeros((1, h + 2, 8), np.uint8)
    mask[0, [0, -1]] = 1
    f, *_ = cfd.march(mask, .5 + 3 * nu, ctx, force=(F, 0, 0), tol=1e-10)
    y = (np.arange(h) + 0.5) / h
    return np.abs(cfd.velocity(f, (F, 0, 0))[0, 0, 1:-1, 4] / U - 4 * y * (1 - y)).max(), 1e-4, "of peak speed"


@check("CFD 2D", "Lid-driven cavity, Re 100, 128 x 128", "Ghia et al. 1982")
def c_ghia100(ctx):
    return np.abs(cfd.ghia_profile(cfd.cavity(128, 100, ctx)[0]) - cfd.GHIA_U[100]).max(), 0.01, "of lid speed"


@check("CFD 2D", "Lid-driven cavity, Re 1000, 128 x 128", "Ghia et al. 1982")
def c_ghia1000(ctx):
    return np.abs(cfd.ghia_profile(cfd.cavity(128, 1000, ctx)[0]) - cfd.GHIA_U[1000]).max(), 0.02, "of lid speed"


@check("CFD 3D", "Flow rate in a circular tube, 40 cells across", "Hagen-Poiseuille")
def c_tube(ctx):
    d = 40
    mask, u, nu, F, _ = cfd.tube(d, 4, 0, 50, ctx, tol=1e-6)
    return abs(u[0, :, :, 0].sum() / (np.pi * F * (d / 2) ** 4 / (8 * nu)) - 1) * 100, 3.0, "%"


@check("CFD 3D", "GPU vs CPU velocity after 1000 steps in a stenosed tube", "C++ solver, same precision")
def c_gpu_lbm(ctx):
    if gpu.device() is None:
        return None
    mask = cfd.tube_mask(24, 72, 0.5)
    F, tau = (1e-5, 0, 0), 0.6
    f, g = np.zeros((19,) + mask.shape, np.float32), np.zeros((19,) + mask.shape, np.float32)
    s = gpu.LBM3D(mask, f)
    s.run(tau, F, 1000)
    a = cfd.velocity(s.read(np.zeros_like(f)), F)[:, mask == 0]
    core.lbm(mask, f, g, tau, F, (0, 0, 0), 1000, ctx.threads)
    b = cfd.velocity(f, F)[:, mask == 0]
    return np.abs(a - b).max() / np.abs(b).max(), 1e-4, "relative"


@check("FEM", "Patch test: linear displacement on a distorted mesh", "Exact")
def c_patch(ctx):
    m = fem.Mesh(3, 3, lambda s, t: (s + .1 * s * (1 - s) * t, t + .15 * s * t * (1 - t)))
    D = fem.elasticity_matrix(1000, .3, "stress")
    ex = np.stack([1e-3 * m.xy[:, 0] + 2e-3 * m.xy[:, 1], -1e-3 * m.xy[:, 0] + 5e-4 * m.xy[:, 1]], 1)
    b = np.unique(np.concatenate([m.edge(e) for e in ("s0", "s1", "t0", "t1")]))
    K = fem.assemble(m, D)
    u, _ = fem.solve(K, np.zeros(K.shape[0]), np.concatenate([2 * b, 2 * b + 1]), np.concatenate([ex[b, 0], ex[b, 1]]))
    return np.abs(u.reshape(-1, 2) - ex).max() / np.abs(ex).max(), 1e-10, "relative"


@check("FEM", "Tip-loaded cantilever displacement", "Timoshenko elasticity solution")
def c_beam(ctx):
    m, D, u, _, ex = fem.cantilever(48, 12, 3e7, .3, 1000, 16, 4)
    return np.abs(u.reshape(-1, 2) - ex).max() / np.abs(ex).max() * 100, 0.01, "%"


@check("FEM", "Pressurised vessel hoop stress, nu 0.45", "Lame solution")
def c_lame(ctx):
    m, D, u, _ = fem.vessel(10, 12, 16, 500, .45, 6, 40)
    s = fem.stresses(m, D, u)
    r = np.hypot(*m.xy[:m.mx].T)
    ex = fem.lame(10, 12, 16, 500, .45, r)[2]
    return np.abs(s[:m.mx, 1] - ex).max() / ex.max() * 100, 1.0, "%"


@check("Numerical core", "3D Poisson: shortfall from second-order convergence, 31^3 to 63^3", "Order 2, analytic solution")
def c_poisson(ctx):
    e = [fem.poisson3d(n, ctx, 1e-11)[1] for n in (31, 63)]
    return abs(math.log2(e[0] / e[1]) - 2), 0.1, "in order"


@check("Numerical core", "CG vs SciPy direct solver", "SuperLU")
def c_cg(ctx):
    m, D, u, _, _ = fem.cantilever(48, 12, 3e7, .3, 1000, 24, 6)
    v = fem.cantilever(48, 12, 3e7, .3, 1000, 24, 6, "cg", ctx.threads)[2]
    return np.abs(u - v).max() / np.abs(u).max(), 1e-6, "relative"


@check("Monte Carlo", "Volume of the 6-ball, 67 million samples", "pi^3/6")
def c_mc(ctx):
    N, V, S, _ = analysis.mc_ball(6, 6e7, 1, ctx)
    return abs(V[-1] - math.pi**3 / 6) / S[-1], 3.5, "standard errors"


@check("Monte Carlo", "GPU vs CPU hit counts on the same points", "C++ generator")
def c_mc_gpu(ctx):
    if gpu.device() is None:
        return None
    s = gpu.BallMC()
    return abs(s.hits(5, 0, 7) - core.mc_ball(5, 0, s.batch, 7, ctx.threads)) / s.batch, 1e-6, "of samples"


@check("Monte Carlo", "Error decay rate over 64 seeds", "1/sqrt(N): slope -0.5")
def c_slope(ctx):
    n = 4 ** np.arange(5, 11)
    ex = analysis.ball_volume(3) / 8
    e = [np.sqrt(np.mean([(core.mc_ball(3, 0, int(k), s, ctx.threads) / k - ex) ** 2 for s in range(64)])) for k in n]
    return abs(np.polyfit(np.log(n), np.log(e), 1)[0] + 0.5), 0.05, "in slope"


@check("Sensitivity", "Sobol indices of the Ishigami function", "Analytic: S 0.314, 0.442, 0; ST 0.558, 0.442, 0.244")
def c_ishi(ctx):
    a, b, pi = 7.0, 0.1, math.pi
    V1, V2, V13 = 0.5 * (1 + b * pi**4 / 5) ** 2, a * a / 8, 8 * b * b * pi**8 / 225
    V = V1 + V2 + V13
    s1, st, _, _ = analysis.sobol(analysis.ishigami, 3, 2**14)
    return max(np.abs(s1 - np.array([V1, V2, 0]) / V).max(), np.abs(st - np.array([V1 + V13, V2, V13]) / V).max()), 0.02, "absolute"


@check("Parameter estimation", "Recover RS, RP and pulmonary valve area from synthetic data", "Known true values")
def c_est(ctx):
    base = circ.vector(circ.preset("Pulmonary stenosis (biventricular)"))[0]
    true = base.copy()
    keys = ["RS", "RP", "PVAREA"]
    i = [circ.KEYS.index(k) for k in keys]
    true[i] *= [1.3, 1.6, 0.75]
    m = dict(zip(circ.METRICS, circ.ensemble(true[None], ctx)[0]))
    t = {k: m[k] for k in ("Systemic flow Qs", "Aortic systolic", "Aortic diastolic", "PA mean", "Pulmonary outflow peak gradient", "LA mean")}
    v = analysis.estimate(base, keys, t, 3, ctx, maxiter=15)[0]
    return np.abs(v / true[i] - 1).max() * 100, 1.0, "%"


@check("Statistics", "Anscombe data set I: slope, intercept, r", "Published: 0.5001, 3.0001, 0.8164")
def c_ans(ctx):
    from scipy import stats
    x = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
    y = [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]
    r = stats.linregress(x, y)
    return max(abs(r.slope - .5001), abs(r.intercept - 3.0001), abs(r.rvalue - .8164)), 1e-4, "absolute"


@check("Statistics", "Coverage error of the 95% bootstrap interval, 400 samples of n=50", "95% nominal")
def c_boot(ctx):
    rng = np.random.default_rng(5)
    hit = 0
    for k in range(400):
        lo, hi = analysis.bootstrap_mean_ci(rng.normal(size=50), 1000, seed=k)
        hit += lo < 0 < hi
    return abs(100 * hit / 400 - 95), 4.0, "percentage points"


@check("Machine learning", "Gaussian process on held-out points of a smooth 2D function: 1 - R2", "Exact function")
def c_gp(ctx):
    X = np.random.default_rng(0).random((180, 2))
    f = lambda X: np.sin(4 * X[:, 0]) + X[:, 1] ** 2
    m = analysis.GaussianProcess().fit(X[:80], f(X[:80])).predict(X[80:])[0]
    y = f(X[80:])
    return ((m - y) ** 2).sum() / ((y - y.mean()) ** 2).sum(), 1e-4, ""


def run_all(ctx=None):
    """Returns rows of (module, title, reference, value, limit, unit, status, seconds)."""
    ctx = ctx or Context()
    rows = []
    for i, (mod, title, ref, fn) in enumerate(CHECKS):
        ctx.progress(i / len(CHECKS), title)
        t = time.perf_counter()
        try:
            out = fn(Context(ctx.threads))
            row = (None, None, "") if out is None else out
            status = "not run (no GPU)" if out is None else "pass" if out[0] <= out[1] else "FAIL"
        except Exception as e:
            row, status = (float("nan"), float("nan"), f"{type(e).__name__}: {e}"), "FAIL"
        rows.append((mod, title, ref, *row, status, time.perf_counter() - t))
    return rows


def report(rows):
    ok = sum(r[6] == "pass" for r in rows)
    bad = sum(r[6] == "FAIL" for r in rows)
    out = ["# Numerical validation report", "",
           f"Generated by the program on {time.strftime('%Y-%m-%d %H:%M')}, {platform.processor()}.",
           f"{ok} passed, {bad} failed, {len(rows) - ok - bad} not run.", "",
           "A check passes when the measured value is at or below the limit. Limits were set in `ssl_lab/validation.py`.", "",
           "| Module | Check | Reference | Measured | Limit | Unit | Result |", "|---|---|---|---|---|---|---|"]
    for m, t, r, v, l, u, s, _ in rows:
        num = lambda x: "-" if x is None else f"{x:.3g}"
        out.append(f"| {m} | {t} | {r} | {num(v)} | {num(l)} | {u} | {s} |")
    return "\n".join(out + ["", "These checks show that the equations are solved correctly. They do not show that a model represents a "
                            "particular patient; that needs clinical data."]) + "\n"


def run_validation(p, ctx):
    rows = run_all(ctx)
    text = report(rows)
    if ctx.folder:
        (ctx.folder / "VALIDATION_REPORT.md").write_text(text, encoding="utf-8")
    res = Result()
    res.metric("Checks passed", sum(r[6] == "pass" for r in rows))
    res.metric("Checks failed", sum(r[6] == "FAIL" for r in rows))
    for m, t, r, v, l, u, s, _ in rows:
        if v is not None:
            res.metric(f"[{s}] {m}: {t}", v, f"{u} (limit {l:g})")
        else:
            res.notes.append(f"{m}: {t}: {s}")
    return res
