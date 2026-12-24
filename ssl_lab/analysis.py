"""Statistics, Monte Carlo, sensitivity analysis, parameter estimation and surrogate modelling."""
import csv
import math

import numpy as np
from scipy import stats
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import differential_evolution, least_squares, minimize
from scipy.stats import qmc

from . import circulation as circ
from . import core, gpu
from .jobs import Context, Result


# ------------------------------------------------------------------ statistics
def read_csv(path):
    """Numeric columns of a CSV file with a header row. Non-numeric cells become NaN."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        text = fh.read()
    rows = list(csv.reader(text.splitlines(), delimiter=";" if text.splitlines()[0].count(";") > text.splitlines()[0].count(",") else ","))
    def num(s):
        try:
            return float(s)
        except ValueError:
            return np.nan
    data = np.array([[num(c) for c in r] for r in rows[1:] if len(r) == len(rows[0])])
    cols = {h.strip(): data[:, i] for i, h in enumerate(rows[0]) if np.isfinite(data[:, i]).sum() > 2}
    if not cols:
        raise ValueError("No numeric columns were found. The first row must hold the column names.")
    return cols


def bootstrap_mean_ci(x, n=10000, level=0.95, seed=0):
    rng = np.random.default_rng(seed)
    m = np.concatenate([rng.choice(x, (min(500, n - i), len(x))).mean(1) for i in range(0, n, 500)])
    return np.quantile(m, [(1 - level) / 2, (1 + level) / 2])


def run_statistics(p, ctx):
    cols = read_csv(p["file"])
    res = Result()
    for i, (n, x) in enumerate(cols.items()):
        x = x[np.isfinite(x)]
        lo, hi = bootstrap_mean_ci(x)
        for k, v in (("n", len(x)), ("mean", x.mean()), ("SD", x.std(ddof=1)), ("median", np.median(x)),
                     ("95% CI low (bootstrap)", lo), ("95% CI high (bootstrap)", hi)):
            res.metric(f"{n}: {k}", v)
        if 3 <= len(x) <= 5000 and np.ptp(x) > 0:
            res.metric(f"{n}: Shapiro-Wilk p", stats.shapiro(x).pvalue)
        ctx.progress((i + 1) / len(cols), n)
    a, b = p["col_a"].strip(), p["col_b"].strip()
    if not a and not b and len(cols) >= 2:
        a, b = list(cols)[:2]
    if a and b:
        for c in (a, b):
            if c not in cols:
                raise ValueError(f"Column '{c}' was not found. Numeric columns: {', '.join(cols)}")
        A, B = (cols[c][np.isfinite(cols[c])] for c in (a, b))
        t = stats.ttest_ind(A, B, equal_var=False)
        res.metric("Welch t", t.statistic)
        res.metric("Welch p", t.pvalue)
        res.metric("Mann-Whitney p", stats.mannwhitneyu(A, B).pvalue)
        s = math.sqrt(((len(A) - 1) * A.var(ddof=1) + (len(B) - 1) * B.var(ddof=1)) / (len(A) + len(B) - 2))
        res.metric("Cohen d", (A.mean() - B.mean()) / s)
        ok = np.isfinite(cols[a]) & np.isfinite(cols[b])
        X, Y = cols[a][ok], cols[b][ok]
        if len(X) > 2 and np.ptp(X) > 0:
            r = stats.linregress(X, Y)
            res.metric("Regression slope", r.slope)
            res.metric("Regression intercept", r.intercept)
            res.metric("Regression r", r.rvalue)
            res.metric("Regression p", r.pvalue)
            res.metric("Spearman rho", stats.spearmanr(X, Y).statistic)
            xs = np.array([X.min(), X.max()])
            res.plot(f"{b} against {a}", a, b, [("Data (points)", X, Y), ("Linear fit", xs, r.intercept + r.slope * xs)])
        res.notes.append("The group tests treat the two columns as independent samples; the regression treats rows as pairs. "
                         "Only one of these fits your study design.")
    for n, x in list(cols.items())[:4]:
        h, e = np.histogram(x[np.isfinite(x)], "auto")
        res.plot(f"Distribution of {n}", n, "Count", [(n, e, np.append(h, 0))], "step")
    return res


# ------------------------------------------------------------------ Monte Carlo
def ball_volume(d):
    return math.pi ** (d / 2) / math.gamma(d / 2 + 1)


def mc_ball(d, n, seed, ctx, device="cpu"):
    """Monte Carlo volume of the unit d-ball. Returns (history of n, estimates, standard errors)."""
    sim = gpu.BallMC() if device == "gpu" else None
    batch = sim.batch if sim else 1 << 24
    hits = done = 0
    N, V, S = [], [], []
    saved = ctx.restore()
    if saved is not None and "mc_N" in saved:
        N, V, S = (saved[k].tolist() for k in ("mc_N", "mc_V", "mc_S"))
        hits, done = int(saved["mc_h"]), int(saved["mc_d"])
    while done < n:
        hits += sim.hits(d, done, seed) if sim else core.mc_ball(d, done, batch, seed, ctx.threads)
        done += batch
        q = hits / done
        N.append(done); V.append(q * 2**d); S.append(2**d * math.sqrt(q * (1 - q) / done))
        ctx.progress(done / n, f"{done / 1e6:.0f} million samples")
        ctx.save(lambda: dict(mc_N=N, mc_V=V, mc_S=S, mc_h=hits, mc_d=done))
    return np.array(N, float), np.array(V), np.array(S), hits


def run_ball(p, ctx):
    d = int(p["d"])
    import time
    if p["device"] == "gpu" and gpu.device() is None:
        raise RuntimeError("No OpenCL GPU was found. Choose cpu.")
    t = time.perf_counter()
    N, V, S, _ = mc_ball(d, p["n"] * 1e6, int(p["seed"]), ctx, p["device"])
    dt = time.perf_counter() - t
    ex = ball_volume(d)
    res = Result()
    res.metric("Estimate", V[-1])
    res.metric("Exact volume", ex)
    res.metric("Standard error", S[-1])
    res.metric("Error in standard errors", (V[-1] - ex) / S[-1])
    res.metric("Sampling rate", N[-1] / dt / 1e6, "million/s")
    res.plot("Convergence", "Samples", "Volume", [("Estimate", N, V), ("Exact", N, 0 * N + ex), ("+2 SE", N, ex + 2 * S), ("-2 SE", N, ex - 2 * S)])
    return res


VARIED = ["RS", "RP", "PVAREA", "AOAREA", "E1", "E2", "CSA", "SBV", "HR", "ASD", "VSD", "VO2", "HB"]


def _varied(p):
    keys = [k for k in (s.strip() for s in p["keys"].split(",")) if k]
    bad = [k for k in keys if k not in circ.KEYS]
    if bad or not keys:
        raise ValueError(f"Unknown parameter {bad}. Use codes such as {', '.join(VARIED)}.")
    base = circ.vector(circ._params(p))[0]
    zero = [k for k in keys if base[circ.KEYS.index(k)] == 0]
    if zero:
        raise ValueError(f"{', '.join(zero)} is zero in this model, so a percentage range has no effect. Remove it.")
    return keys, base, [circ.KEYS.index(k) for k in keys]


def run_uncertainty(p, ctx):
    """Propagate lognormal parameter uncertainty through the circulation model."""
    keys, base, idx = _varied(p)
    n, cv = int(p["n"]), p["cv"] / 100
    z = stats.norm.ppf(qmc.LatinHypercube(len(keys), rng=int(p["seed"])).random(n))
    sg = math.sqrt(math.log(1 + cv * cv))
    P = np.repeat(base[None], n, 0)
    P[:, idx] *= np.exp(sg * z - sg * sg / 2)
    M = circ.ensemble(P, ctx)
    res = Result()
    names = list(circ.METRICS)
    ok = np.isfinite(M[:, names.index("Aortic mean")])
    res.metric("Simulations", n)
    res.metric("Failed simulations", int((~ok).sum()))
    for k in ("Systemic flow Qs", "Pulmonary flow Qp", "Qp/Qs", "Aortic mean", "PA mean", "Pulmonary outflow peak gradient",
              "LA mean", "Aortic saturation", "Mixed venous saturation"):
        x = M[:, names.index(k)]
        x = x[np.isfinite(x)]
        if len(x) < 10:
            continue
        q = np.quantile(x, [.025, .5, .975])
        for a, v in zip(("2.5%", "median", "97.5%"), q):
            res.metric(f"{k} {a}", v, circ.METRICS[k])
        if np.ptp(x) > 1e-9 * abs(q[1]):
            h, e = np.histogram(x, 40)
            res.plot(k, f"{k} ({circ.METRICS[k]})" if circ.METRICS[k] else k, "Count", [(k, e, np.append(h, 0))], "step")
    lost = int(np.isnan(M[ok, names.index("Aortic saturation")]).sum())
    if lost:
        res.notes.append(f"{lost} cases had no steady oxygen state and are left out of the saturation results.")
    return res


# ------------------------------------------------------------------ Sobol sensitivity
def sobol(fn, d, n, seed=0):
    """First-order and total Sobol indices with 95% bootstrap intervals. fn maps (m, d) unit points to (m,)."""
    r = stats.sobol_indices(func=lambda x: np.atleast_2d(fn(x.T)), n=n,
                            dists=[stats.uniform()] * d, rng=np.random.default_rng(seed))
    ci = r.bootstrap(confidence_level=0.95, n_resamples=300)
    take = lambda c: np.stack([np.ravel(c.confidence_interval.low), np.ravel(c.confidence_interval.high)])
    return np.ravel(r.first_order), np.ravel(r.total_order), take(ci.first_order), take(ci.total_order)


def ishigami(u, a=7.0, b=0.1):
    x = np.pi * (2 * u - 1)
    return np.sin(x[:, 0]) + a * np.sin(x[:, 1]) ** 2 + b * x[:, 2] ** 4 * np.sin(x[:, 0])


def run_sobol(p, ctx):
    keys, base, idx = _varied(p)
    names = list(circ.METRICS)
    col, span = names.index(p["output"]), p["range"] / 100
    n = 2 ** int(p["log2n"])

    def model(u):
        P = np.repeat(base[None], len(u), 0)
        P[:, idx] *= 1 + span * (2 * u - 1)
        y = circ.ensemble(P, ctx)[:, col]
        if np.isnan(y).any():
            raise ValueError(f"{np.isnan(y).sum()} of {len(y)} simulations have no valid '{p['output']}'. "
                             "Reduce the range or choose another output.")
        if np.ptp(y) < 1e-9 * max(1, abs(y.mean())):
            raise ValueError("This output does not change over the chosen range.")
        return y
    s1, st, c1, ct = sobol(model, len(keys), n)
    res = Result()
    for i, k in enumerate(keys):
        res.metric(f"{k} first-order", s1[i])
        res.metric(f"{k} total", st[i])
        res.metric(f"{k} total 95% low", ct[0, i])
        res.metric(f"{k} total 95% high", ct[1, i])
    x = np.arange(len(keys)) + 1.0
    res.plot(f"Sobol indices of {p['output']}", "Parameter: " + ", ".join(f"{i + 1} {k}" for i, k in enumerate(keys)), "Index",
             [("First-order", x, s1), ("Total", x, st)], "bar")
    res.metric("Model evaluations", n * (len(keys) + 2))
    res.notes.append(f"Parameters vary uniformly by +/-{p['range']:g}% and independently of each other.")
    return res


# ------------------------------------------------------------------ parameter estimation
TARGETS = {"Systemic flow Qs": 0.2, "Qp/Qs": 0.05, "Aortic systolic": 4, "Aortic diastolic": 4, "PA mean": 1.5,
           "Pulmonary outflow peak gradient": 4, "Aortic saturation": 1.5, "LA mean": 1}


def estimate(base, keys, target, span, ctx, seed=0, maxiter=40):
    """Fit log-parameters to target metrics: global search, then local least squares.

    Returns (values, residual vector in sigma units, log-parameter standard errors, evaluations)."""
    idx = [circ.KEYS.index(k) for k in keys]
    names = list(circ.METRICS)
    col = [names.index(k) for k in target]
    y, sg = np.array(list(target.values())), np.array([TARGETS[k] for k in target])
    b = math.log(span)
    count = [0]
    quiet = Context(ctx.threads)

    def resid(X):  # X (m, d) log-multipliers -> (m, targets)
        P = np.repeat(base[None], len(X), 0)
        P[:, idx] *= np.exp(X)
        count[0] += len(X)
        r = (circ.ensemble(P, quiet)[:, col] - y) / sg
        return np.where(np.isfinite(r), r, 1e3)
    def cb(intermediate_result):
        ctx.progress(0.9 * intermediate_result.nit / maxiter, f"global search, misfit {intermediate_result.fun:.2g}")
    de = differential_evolution(lambda x: (resid(np.atleast_2d(x.T)) ** 2).sum(1) if x.ndim > 1 else (resid(x[None])**2).sum(),
                                [(-b, b)] * len(keys), vectorized=True, updating="deferred", polish=False, popsize=10,
                                maxiter=maxiter, tol=1e-4, rng=seed, callback=cb)
    h = 1e-3

    def jac(x):
        X = np.concatenate([x + h * np.eye(len(x)), x - h * np.eye(len(x))])
        r = resid(X)
        return ((r[:len(x)] - r[len(x):]) / (2 * h)).T
    ls = least_squares(lambda x: resid(x[None])[0], np.clip(de.x, -b * .999, b * .999), jac, bounds=(-b, b), xtol=1e-10, ftol=1e-10)
    J = ls.jac
    with np.errstate(all="ignore"):
        se = np.sqrt(np.diag(np.linalg.pinv(J.T @ J)))
        cond = np.linalg.cond(J)
    return base[idx] * np.exp(ls.x), ls.fun, se, count[0], cond


def run_estimation(p, ctx):
    keys, base, idx = _varied(p)
    target = {k: p[f"t:{k}"] for k in TARGETS if p.get(f"use:{k}")}
    if len(target) < len(keys):
        raise ValueError(f"{len(keys)} parameters cannot be identified from {len(target)} measurements. Add targets or free fewer parameters.")
    v, r, se, n, cond = estimate(base, keys, target, p["span"], ctx)
    res = Result()
    for k, a, s in zip(keys, v, se):
        res.metric(f"{k} estimate", a, circ.PARAMS[k][1])
        res.metric(f"{k} relative standard error", 100 * s, "%")
    for (k, y), q in zip(target.items(), r):
        res.metric(f"{k}: target", y, circ.METRICS[k])
        res.metric(f"{k}: fitted", y + q * TARGETS[k], circ.METRICS[k])
    res.metric("Weighted misfit (sum of squares)", float(r @ r))
    res.metric("Jacobian condition number", cond)
    res.metric("Model evaluations", n)
    x = np.arange(len(target)) + 1.0
    res.plot("Residuals", "Target: " + ", ".join(f"{i + 1} {k}" for i, k in enumerate(target)), "Residual (measurement SD)", [("Residual", x, r)], "bar")
    if cond > 1e3 or np.nanmax(se) > 0.5:
        res.notes.append("At least one parameter is poorly identified by these targets. Do not interpret its value.")
    res.notes.append("Standard errors assume these measurement SDs: " + ", ".join(f"{k} {TARGETS[k]}" for k in target) + ".")
    return res


# ------------------------------------------------------------------ machine learning
class GaussianProcess:
    """Anisotropic RBF Gaussian process; hyperparameters by maximum marginal likelihood."""

    def fit(self, X, y):
        self.X, self.m, self.s = X, y.mean(), y.std()
        z = (y - self.m) / self.s
        D = (X[:, None] - X[None]) ** 2

        def nll(t):
            K = np.exp(-0.5 * D @ np.exp(-2 * t[:-1]))
            Kn = K + math.exp(2 * t[-1]) * np.eye(len(X))
            try:
                L = cho_factor(Kn, lower=True)
            except np.linalg.LinAlgError:
                return 1e10, np.zeros_like(t)
            a = cho_solve(L, z)
            W = cho_solve(L, np.eye(len(X))) - np.outer(a, a)
            g = [0.5 * np.sum(W * K * D[..., k]) * math.exp(-2 * t[k]) for k in range(X.shape[1])]
            return 0.5 * z @ a + np.log(np.diag(L[0])).sum(), np.array(g + [np.trace(W) * math.exp(2 * t[-1])])
        r = minimize(nll, np.append(np.zeros(X.shape[1]), -4.0), jac=True, method="L-BFGS-B",
                     bounds=[(-3, 5)] * X.shape[1] + [(-9, 0)], options=dict(maxiter=80))
        self.t = r.x
        K = np.exp(-0.5 * D @ np.exp(-2 * self.t[:-1])) + math.exp(2 * self.t[-1]) * np.eye(len(X))
        self.L = cho_factor(K, lower=True)
        self.a = cho_solve(self.L, z)
        return self

    def predict(self, X):
        K = np.exp(-0.5 * ((X[:, None] - self.X[None]) ** 2) @ np.exp(-2 * self.t[:-1]))
        v = 1 + math.exp(2 * self.t[-1]) - np.einsum("ij,ji->i", K, cho_solve(self.L, K.T))
        return self.m + self.s * (K @ self.a), self.s * np.sqrt(np.maximum(v, 0))


def run_surrogate(p, ctx):
    keys, base, idx = _varied(p)
    names = list(circ.METRICS)
    n, span = int(p["n"]), p["range"] / 100
    m = n + 200
    U = qmc.LatinHypercube(len(keys), rng=1).random(m)
    P = np.repeat(base[None], m, 0)
    P[:, idx] *= 1 + span * (2 * U - 1)
    y = circ.ensemble(P, ctx)[:, names.index(p["output"])]
    ok = np.isfinite(y)
    order = np.random.default_rng(2).permutation(np.flatnonzero(ok))
    tr, te = order[:-200], order[-200:]
    if len(tr) < 20 or np.ptp(y[tr]) == 0:
        raise ValueError("Too few valid simulations, or the output is constant over this range.")
    ctx.progress(0.99, "training the Gaussian process")
    gp = GaussianProcess().fit(U[tr], y[tr])
    f, sd = gp.predict(U[te])
    res = Result()
    res.metric("Training simulations", len(tr))
    res.metric("Held-out test simulations", len(te))
    res.metric("Test R2", 1 - ((f - y[te]) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum())
    res.metric("Test RMSE", np.sqrt(((f - y[te]) ** 2).mean()), circ.METRICS[p["output"]])
    res.metric("Test points inside the 95% band", 100 * (np.abs(f - y[te]) < 1.96 * sd).mean(), "%")
    for k, t in zip(keys, gp.t):
        res.metric(f"{k} length scale (small = influential)", math.exp(t))
    r = [y[te].min(), y[te].max()]
    res.plot("Prediction on unseen simulations", "Simulated", "Predicted", [("Test cases (points)", y[te], f), ("Perfect", r, r)])
    return res
