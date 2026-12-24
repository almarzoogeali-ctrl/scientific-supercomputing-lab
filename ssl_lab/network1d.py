"""1D pulse-wave propagation in branching elastic vessels (nonlinear A-Q equations, CGS units).

Wall law: p = pd + beta (sqrt(A) - sqrt(A0)). Interior: two-step Lax-Wendroff.
Junctions: mass and total-pressure continuity with characteristics. Outlets: RCR windkessels.
"""
import sys

import numpy as np
from numba import njit

from .jobs import Result

RHO, MU, MMHG = 1.06, 0.04, 1333.22
CACHE = not hasattr(sys, "frozen")  # Numba cannot cache inside the packaged program


@njit(cache=CACHE)
def _c(A, beta):
    return np.sqrt(beta * np.sqrt(A) / (2 * RHO))


@njit(cache=CACHE)
def _foot(A, Q, k, step, dx, dt, beta, sign):
    """Characteristic variable arriving at boundary node k from the interior node k+step."""
    a0, a1 = A[k], A[k + step]
    u0, u1 = Q[k] / a0, Q[k + step] / a1
    s = min(1.0, abs(u0 + sign * _c(a0, beta)) * dt / dx)
    a, u = a0 + s * (a1 - a0), u0 + s * (u1 - u0)
    return u + sign * 4 * _c(a, beta)


@njit(cache=CACHE)
def march(start, n, dx, beta, A0, kids, rcr, Kr, pd, inflow, dt, nsteps, period_steps, probe, rec, A, Q, Pc):
    """Advance nsteps. rec[(step), vessel] receives (p, Q) at the probe node of each vessel during the last period."""
    nv = len(n)
    fa, fq = np.empty(n.max()), np.empty(n.max())
    ah, qh = np.empty(n.max()), np.empty(n.max())
    An, Qn = A.copy(), Q.copy()
    for it in range(nsteps):
        for v in range(nv):
            s, m, b = start[v], n[v], beta[v]
            r = dt / dx[v]
            g = b / (3 * RHO)
            for i in range(m):
                a, q = A[s + i], Q[s + i]
                fa[i], fq[i] = q, q * q / a + g * a * np.sqrt(a)
            for i in range(m - 1):
                a0, a1, q0, q1 = A[s + i], A[s + i + 1], Q[s + i], Q[s + i + 1]
                ah[i] = 0.5 * (a0 + a1) - 0.5 * r * (fa[i + 1] - fa[i])
                qh[i] = 0.5 * (q0 + q1) - 0.5 * r * (fq[i + 1] - fq[i]) - 0.25 * dt * Kr * (q0 / a0 + q1 / a1)
            for i in range(m - 1):
                a, q = ah[i], qh[i]
                fa[i], fq[i] = q, q * q / a + g * a * np.sqrt(a)
            for i in range(1, m - 1):
                An[s + i] = A[s + i] - r * (fa[i] - fa[i - 1])
                Qn[s + i] = Q[s + i] - r * (fq[i] - fq[i - 1]) - 0.5 * dt * Kr * (qh[i] / ah[i] + qh[i - 1] / ah[i - 1])
        # inlet: prescribed flow
        k = start[0]
        W = _foot(A, Q, k, 1, dx[0], dt, beta[0], -1.0)
        q, a = inflow[(it + 1) % period_steps], A[k]
        for _ in range(20):
            c = _c(a, beta[0])
            da = (a * (W + 4 * c) - q) / (W + 5 * c)
            a -= da
            if abs(da) < 1e-12 * a:
                break
        An[k], Qn[k] = a, q
        for v in range(nv):
            e = start[v] + n[v] - 1
            Wp = _foot(A, Q, e, -1, dx[v], dt, beta[v], 1.0)
            nk = (kids[v, 0] >= 0) + (kids[v, 1] >= 0)
            if nk == 0:  # RCR outlet
                R1, C, R2 = rcr[v]
                b, a = beta[v], A[e]
                for _ in range(20):
                    c = _c(a, b)
                    p = pd + b * (np.sqrt(a) - np.sqrt(A0[v]))
                    F = a * (Wp - 4 * c) - (p - Pc[v]) / R1
                    dF = Wp - 5 * c - b / (2 * np.sqrt(a) * R1)
                    da = F / dF
                    a -= da
                    if abs(da) < 1e-12 * a:
                        break
                An[e] = a
                Qn[e] = a * (Wp - 4 * _c(a, b))
                Pc[v] += dt / C * (Qn[e] - Pc[v] / R2)
                continue
            x, W = np.empty(nk + 1), np.empty(nk + 1)
            node, ves = np.empty(nk + 1, np.int64), np.empty(nk + 1, np.int64)
            node[0], ves[0], W[0] = e, v, Wp
            for j in range(nk):
                w = kids[v, j]
                node[j + 1], ves[j + 1] = start[w], w
                W[j + 1] = _foot(A, Q, start[w], 1, dx[w], dt, beta[w], -1.0)
            for j in range(nk + 1):
                x[j] = A[node[j]]
            F, J = np.empty(nk + 1), np.zeros((nk + 1, nk + 1))
            for _ in range(20):
                for j in range(nk + 1):
                    sg = -1.0 if j == 0 else 1.0
                    b = beta[ves[j]]
                    c = _c(x[j], b)
                    u = W[j] + sg * 4 * c
                    pt = b * (np.sqrt(x[j]) - np.sqrt(A0[ves[j]])) + 0.5 * RHO * u * u
                    dpt = b / (2 * np.sqrt(x[j])) + RHO * u * sg * c / x[j]
                    if j == 0:
                        F[0] = x[0] * u
                        J[0, 0] = u - c
                        F[1:] = pt
                        J[1:, 0] = dpt
                    else:
                        F[0] -= x[j] * u
                        J[0, j] = -(u + c)
                        F[j] -= pt
                        J[j, j] = -dpt
                d = np.linalg.solve(J, F)
                x -= d
                if np.abs(d / x).max() < 1e-12:
                    break
            for j in range(nk + 1):
                sg = -1.0 if j == 0 else 1.0
                An[node[j]] = x[j]
                Qn[node[j]] = x[j] * (W[j] + sg * 4 * _c(x[j], beta[ves[j]]))
        A[:], Q[:] = An, Qn
        j = it - (nsteps - len(rec))
        if j >= 0:
            for v in range(nv):
                k = probe[v]
                rec[j, v, 0] = pd + beta[v] * (np.sqrt(A[k]) - np.sqrt(A0[v]))
                rec[j, v, 1] = Q[k]


class Network:
    """vessels: list of dict(name, L, r, c, kids, rcr). Lengths cm, c = wave speed at A0 (cm/s)."""

    def __init__(self, vessels, dx=0.25, pd=0.0, cfl=0.8, umax=250.0):
        self.v = vessels
        self.n = np.array([max(5, round(v["L"] / dx) + 1) for v in vessels])
        self.dx = np.array([v["L"] for v in vessels]) / (self.n - 1)
        self.A0 = np.pi * np.array([v["r"] for v in vessels]) ** 2
        c = np.array([v["c"] for v in vessels], float)
        self.beta = 2 * RHO * c**2 / np.sqrt(self.A0)
        self.kids = np.array([(list(v.get("kids", ())) + [-1, -1])[:2] for v in vessels])
        self.rcr = np.array([v.get("rcr", (0, 0, 0)) for v in vessels], float)
        self.start = np.concatenate([[0], np.cumsum(self.n)[:-1]])
        self.pd = pd
        self.dt = cfl * (self.dx / (1.3 * c + umax)).min()

    def run(self, inflow, period, cycles, probe=0.5, Kr=22 * np.pi * MU / RHO, ctx=None):
        """inflow(t) in mL/s, periodic. Returns t, p (dyn/cm2), Q for the last cycle, per vessel."""
        ps = int(np.ceil(period / self.dt))
        dt = period / ps
        t = np.arange(ps) * dt
        A, Q = np.repeat(self.A0, self.n), np.zeros(self.n.sum())
        Pc = np.full(len(self.v), self.pd)
        rec = np.zeros((ps, len(self.v), 2))
        pr = self.start + np.round(np.broadcast_to(probe, len(self.v)) * (self.n - 1)).astype(int)
        q = inflow(t)
        change = np.inf
        for c in range(cycles):
            old = rec.copy()
            march(self.start, self.n, self.dx, self.beta, self.A0, self.kids, self.rcr, Kr, self.pd, q, dt, ps, ps, pr, rec, A, Q, Pc)
            if not np.isfinite(rec).all():
                raise FloatingPointError("The 1D solver became unstable for these parameters.")
            change = np.abs(rec[..., 0] - old[..., 0]).max() / np.abs(rec[..., 0]).max()
            if ctx:
                ctx.progress((c + 1) / cycles, f"cycle {c + 1}, change {change:.1e}")
            if change < 1e-4:
                break
        self.A, self.Q, self.cycles = A, Q, c + 1
        return t + dt, rec[..., 0], rec[..., 1], change


def run_network(p, ctx):
    """Aortic bifurcation, or pulmonary bifurcation with a left branch stenosis."""
    T, co = 60 / p["HR"], p["CO"] * 1000 / 60
    Ts = 0.35 * np.sqrt(T)
    inflow = lambda t: np.where(t < Ts, co * T * np.pi / (2 * Ts) * np.sin(np.pi * np.minimum(t, Ts) / Ts), 0.0)
    Rt, Ct = p["R"] * MMHG, p["C"] / MMHG

    def rcr(frac, r, c):  # branch takes `frac` of the flow; R1 matches the wave impedance
        z = RHO * c / (np.pi * r * r)
        return (z, Ct * frac, max(Rt / frac - z, 0.1 * z))
    if p["net"] == "Aorta and iliac arteries":
        pd, ves = 70, [dict(name="Aorta", L=40, r=1.0, c=520, kids=(1, 2)),
                       dict(name="Left iliac", L=18, r=0.6, c=650, rcr=rcr(.5, .6, 650)),
                       dict(name="Right iliac", L=18, r=0.6, c=650, rcr=rcr(.5, .6, 650))]
    else:
        rs = 0.9 * np.sqrt(1 - p["stenosis"] / 100)
        pd, ves = 10, [dict(name="Main PA", L=5, r=1.3, c=260, kids=(1, 2)),
                       dict(name="Right PA", L=5, r=1.0, c=260, rcr=rcr(.55, 1.0, 260)),
                       dict(name="Left PA proximal", L=1.5, r=0.9, c=260, kids=(3,)),
                       dict(name="Left PA narrowed", L=1.5, r=rs, c=300, kids=(4,)),
                       dict(name="Left PA distal", L=3, r=0.9, c=260, rcr=rcr(.45, .9, 260))]
    net = Network(ves, p["dx"], pd * MMHG)
    t, P, Q, change = net.run(inflow, T, int(p["cycles"]), ctx=ctx)
    P = P / MMHG
    res = Result()
    names = [v["name"] for v in ves]
    res.plot("Pressure at mid-vessel", "Time (s)", "Pressure (mmHg)", [(n, t, P[:, i]) for i, n in enumerate(names)])
    res.plot("Flow at mid-vessel", "Time (s)", "Flow (mL/s)", [(n, t, Q[:, i]) for i, n in enumerate(names)])
    for i, n in enumerate(names):
        res.metric(f"{n} pressure max", P[:, i].max(), "mmHg")
        res.metric(f"{n} pressure min", P[:, i].min(), "mmHg")
        res.metric(f"{n} mean flow", Q[:, i].mean() * 0.06, "L/min")
    out = [i for i, v in enumerate(ves) if "rcr" in v]
    res.metric("Mass balance error", abs(Q[:, out].mean(0).sum() - co) / co * 100, "%")
    res.metric("Cycle-to-cycle change", change)
    res.metric("Cycles run", net.cycles)
    if change > 1e-3:
        res.notes.append("The solution is not yet periodic. Increase the number of cycles.")
    res.notes.append("Generic vessel sizes. Junctions conserve total pressure, so turbulent losses at a stenosis are not included.")
    return res
