"""Lattice Boltzmann flow solvers: 2D (cavity, stenosed channel) and 3D (tube, optional stenosis)."""
import time

import numpy as np

from . import core, gpu
from .jobs import Context, Result
from .gpu import C19

C9 = np.array([[0,0,0],[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[1,1,0],[-1,-1,0],[1,-1,0],[-1,1,0]])

# Lid-driven cavity, u on the vertical centreline: Ghia, Ghia & Shin (1982), J Comput Phys 48:387, Table I.
GHIA_Y = np.array([0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813, 0.4531, 0.5, 0.6172, 0.7344, 0.8516, 0.9531,
                   0.9609, 0.9688, 0.9766])
GHIA_U = {100: np.array([-0.03717, -0.04192, -0.04775, -0.06434, -0.10150, -0.15662, -0.21090, -0.20581, -0.13641,
                         0.00332, 0.23151, 0.68717, 0.73722, 0.78871, 0.84123]),
          1000: np.array([-0.18109, -0.20196, -0.22220, -0.29730, -0.38289, -0.27805, -0.10648, -0.06080, 0.05702,
                          0.18719, 0.33304, 0.46604, 0.51117, 0.57492, 0.65928])}


def velocity(f, force=(0, 0, 0)):
    """Velocity field (3, nz, ny, nx) from distributions stored as (q, nz, ny, nx)."""
    C = C9 if f.shape[0] == 9 else C19
    u = np.zeros((3,) + f.shape[1:], f.dtype)
    for q in range(1, len(C)):
        for k in range(3):
            if C[q][k]:
                u[k] += C[q][k] * f[q]
    for k in range(3):
        u[k] -= 0.5 * force[k]  # f is stored after collision, which has already added a full F
    return u


def march(mask, tau, ctx, force=(0, 0, 0), lid=(0, 0, 0), dtype=np.float64, device="cpu", max_steps=200000,
          tol=1e-6, block=500, scale=None):
    """Run to steady state. Returns (f, steps, change, MLUP/s). scale = expected step count, for progress."""
    Q = 9 if mask.shape[0] == 1 else 19
    cells = mask.size
    ctx.require_memory(cells * Q * np.dtype(dtype).itemsize * (2 if device == "cpu" else 3))
    f = np.zeros((Q,) + mask.shape, dtype)
    n0 = 0
    saved = ctx.restore()
    if saved is not None and "lbm_f" in saved and saved["lbm_f"].shape == f.shape and saved["lbm_f"].dtype == f.dtype:
        f, n0 = np.ascontiguousarray(saved["lbm_f"]), int(saved["lbm_n"])
    if device == "gpu":
        solver = gpu.LBM3D(mask, f)
    else:
        g = np.zeros_like(f)
    fluid = mask == 0
    old, n, busy, change = velocity(f, force)[:, fluid], n0, 0.0, np.inf
    while n < max_steps and change > tol:
        t = time.perf_counter()
        if device == "gpu":
            solver.run(tau, force, block)
        else:
            core.lbm(mask, f, g, tau, force, lid, block, ctx.threads)
        busy += time.perf_counter() - t
        if device == "gpu":
            solver.read(f)
        n += block
        new = velocity(f, force)[:, fluid]
        top = np.abs(new).max()
        if not np.isfinite(top) or top > 0.5:
            raise FloatingPointError("The flow became unstable. Use a finer grid or a lower Reynolds number.")
        change = np.abs(new - old).max() / top
        old = new
        ctx.progress(min(0.99, n / (scale or max_steps)), f"step {n}, relative change {change:.1e}")
        ctx.save(lambda: dict(lbm_f=f, lbm_n=n))
    return f, n, change, int(fluid.sum()) * (n - n0) / max(busy, 1e-9) / 1e6


# ------------------------------------------------------------------ 2D
def cavity(n, re, ctx=None, tol=1e-6, dtype=np.float64):
    """Returns (u, v) scaled by lid speed on an n x n grid, plus run statistics."""
    ctx = ctx or Context()
    U = 0.1
    mask = np.ones((1, n + 2, n + 2), np.uint8)
    mask[0, 1:-1, 1:-1] = 0
    mask[0, -1, :] = 2
    tau = 0.5 + 3 * U * n / re
    f, steps, change, speed = march(mask, tau, ctx, lid=(U, 0, 0), tol=tol, dtype=dtype, scale=30 * n / U)
    u = velocity(f)[:, 0, 1:-1, 1:-1] / U
    return u[0], u[1], steps, change, speed


def ghia_profile(u):
    """u on the vertical centreline at the Ghia y positions."""
    n = u.shape[0]
    y = np.concatenate([[0], (np.arange(n) + 0.5) / n, [1]])
    mid = 0.5 * (u[:, n // 2 - 1] + u[:, n // 2]) if n % 2 == 0 else u[:, n // 2]
    return np.interp(GHIA_Y, y, np.concatenate([[0], mid, [1]]))


def run_cavity(p, ctx):
    n, re = int(p["n"]), float(p["re"])
    u, v, steps, change, speed = cavity(n, re, ctx, dtype=np.float32 if p["precision"] == "fp32" else np.float64,
                                        tol=1e-5 if p["precision"] == "fp32" else 1e-6)
    res = Result()
    y = (np.arange(n) + 0.5) / n
    curves = [("SSL", u[:, n // 2], y)]
    if int(re) in GHIA_U and re == int(re):
        curves.append(("Ghia 1982 (points)", GHIA_U[int(re)], GHIA_Y))
        res.metric("Largest difference from Ghia", np.abs(ghia_profile(u) - GHIA_U[int(re)]).max(), "of lid speed")
    res.plot("u on the vertical centreline", "u / lid speed", "y / H", curves)
    res.image("Speed / lid speed", np.hypot(u, v))
    res.image("Vorticity (H / lid speed)", (np.gradient(v, axis=1) - np.gradient(u, axis=0)) * n)
    _stats(res, steps, change, speed)
    return res


def run_channel(p, ctx):
    """Periodic channel with a smooth symmetric constriction, driven by a body force."""
    h, sev, re = int(p["n"]), p["severity"] / 100, float(p["re"])
    L = 6 * h
    x, y = np.arange(L) + 0.5, np.arange(h + 2) - 0.5
    bump = np.where(np.abs(x - 2 * h) < h, 0.25 * sev * h * (1 + np.cos(np.pi * (x - 2 * h) / h)), 0)
    mask = np.zeros((1, h + 2, L), np.uint8)
    mask[0] = (y[:, None] < bump) | (y[:, None] > h - bump)
    U = 0.02  # target peak speed of the unobstructed channel
    nu = U * (2 / 3) * h / re
    F = 8 * nu * U / h**2
    f, steps, change, speed = march(mask, 0.5 + 3 * nu, ctx, force=(F, 0, 0), tol=1e-6, scale=4 * h * h / nu)
    u = velocity(f, (F, 0, 0))[:, 0]
    u[:, mask[0] > 0] = 0
    q = u[0].sum(0)
    mean = q.mean() / h
    res = Result()
    res.metric("Reynolds number reached (mean speed, height)", mean * h / nu)
    res.metric("Peak speed / mean channel speed", np.hypot(u[0], u[1]).max() / mean)
    res.metric("Flow relative to an open channel", q.mean() / (2 / 3 * U * h) * 100, "%")
    res.metric("Reverse-flow area", 100 * (u[0] < -1e-9).sum() / (mask[0] == 0).sum(), "%")
    res.metric("Flow-rate variation along the channel", np.ptp(q) / q.mean() * 100, "%")
    res.image("Speed / mean speed", np.hypot(u[0], u[1]) / mean)
    res.image("Axial velocity / mean speed", u[0] / mean)
    yy = np.arange(h) + 0.5
    res.plot("Axial velocity profiles", "y / H", "u / mean speed",
             [(n, yy / h, u[0, 1:-1, int(c * h)] / mean) for n, c in (("Throat", 2), ("1 H downstream", 3), ("3 H downstream", 5))])
    _stats(res, steps, change, speed)
    res.notes.append("The channel is periodic: flow leaving on the right re-enters on the left.")
    return res


# ------------------------------------------------------------------ 3D
def tube_mask(d, length, severity=0.0):
    """Circular tube along x with a smooth stenosis. severity = fractional area reduction."""
    x, r = np.arange(length) + 0.5, np.arange(d + 2) + 0.5 - (d + 2) / 2
    R = np.full(length, d / 2.0)
    s = np.abs(x - length / 3) < d / 2
    R[s] *= 1 - (1 - np.sqrt(1 - severity)) * 0.5 * (1 + np.cos(2 * np.pi * (x[s] - length / 3) / d))
    rr = np.sqrt(r[:, None] ** 2 + r[None, :] ** 2)
    return (rr[:, :, None] >= R).astype(np.uint8)


def tube(d, length, severity, re, ctx=None, device="cpu", tol=1e-5, max_steps=200000):
    ctx = ctx or Context()
    mask = tube_mask(d, length, severity)
    U = 0.04
    nu = 0.5 * U * d / re
    F = 16 * nu * U / d**2  # Poiseuille: Umax = F R^2 / (4 nu)
    out = march(mask, 0.5 + 3 * nu, ctx, force=(F, 0, 0), dtype=np.float32, device=device, tol=tol,
                max_steps=max_steps, scale=0.5 * d * d / nu)
    u = velocity(out[0], (F, 0, 0))
    u[:, mask > 0] = 0
    return mask, u, nu, F, out[1:]


def run_tube(p, ctx):
    d, re, sev = int(p["n"]), float(p["re"]), p["severity"] / 100
    L = int(p["length"] * d)
    dev = p["device"]
    if dev == "gpu" and gpu.device() is None:
        raise RuntimeError("No OpenCL GPU was found. Choose cpu.")
    mask, u, nu, F, (steps, change, speed) = tube(d, L, sev, re, ctx, dev)
    q = u[0].sum((0, 1))
    area = (mask[:, :, 0] == 0).sum()
    mean = q.mean() / area
    # Scale to blood in a vessel of the given diameter.
    dx = p["diameter"] / 10 / d                        # cm per cell
    dt = nu * dx * dx / 0.0377                         # s per step; nu_blood = 0.04 P / 1.06 g/cm3
    cms = dx / dt
    speed_f = np.sqrt((u ** 2).sum(0))
    res = Result()
    res.metric("Fluid cells", int((mask == 0).sum()))
    res.metric("Reynolds number reached", mean * d / nu)
    res.metric("Mean velocity", mean * cms, "cm/s")
    res.metric("Peak velocity", speed_f.max() * cms, "cm/s")
    res.metric("Volume flow", mean * cms * np.pi * (p["diameter"] / 20) ** 2 * 0.06, "L/min")
    res.metric("Pressure loss over the segment", 1.06 * F * cms / dt * L * dx / 1333.22, "mmHg")
    if sev == 0:
        res.metric("Flow vs Poiseuille", 100 * mean / (F * (d / 2) ** 2 / (8 * nu)), "%")
    res.plot("Centreline speed", "x / D", "Speed (cm/s)", [("Speed", np.arange(L) / d, speed_f[d // 2 + 1, d // 2 + 1] * cms)])
    r = (np.arange(d + 2) + 0.5 - (d + 2) / 2) / d
    res.plot("Axial velocity profiles", "y / D", "u (cm/s)",
             [(n, r, u[0, d // 2 + 1, :, min(L - 1, int(c))] * cms) for n, c in (("Throat", L / 3), ("1 D downstream", L / 3 + d),
                                                                               ("Outlet", L - 1))])
    res.image("Speed in the mid-plane (cm/s)", speed_f[d // 2 + 1] * cms)
    s = max(1, round((mask.size / 1.5e6) ** (1 / 3)))  # thin out for display only
    res.volume = dict(title="Tube", speed=(speed_f * cms)[::s, ::s, ::s].astype(np.float32), wall=mask[::s, ::s, ::s])
    _stats(res, steps, change, speed)
    res.notes.append(f"Solved on: {dev}, fp32. Steady, laminar, rigid walls, Newtonian blood, periodic ends.")
    return res


def _stats(res, steps, change, speed):
    res.metric("Time steps", steps)
    res.metric("Final relative change", change)
    res.metric("Solver speed", speed, "MLUP/s")
