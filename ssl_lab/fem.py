"""2D linear elasticity with 9-node quadrilaterals, and a 3D Poisson solver for the CG kernel."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from . import core
from .jobs import Context, Result

_g = np.sqrt(0.6)
GAUSS = [(a, b, wa * wb) for a, wa in ((-_g, 5/9), (0, 8/9), (_g, 5/9)) for b, wb in ((-_g, 5/9), (0, 8/9), (_g, 5/9))]


def _shape1(s):
    return np.array([s * (s - 1) / 2, 1 - s * s, s * (s + 1) / 2]), np.array([s - 0.5, -2 * s, s + 0.5])


def _shape(a, b):
    Na, da = _shape1(a)
    Nb, db = _shape1(b)
    return np.outer(Nb, Na).ravel(), np.array([np.outer(Nb, da).ravel(), np.outer(db, Na).ravel()])


class Mesh:
    """Structured nx x ny Q9 mesh of the unit square mapped by fn(s, t) -> (x, y)."""

    def __init__(self, nx, ny, fn):
        self.mx, self.my = 2 * nx + 1, 2 * ny + 1
        t, s = np.meshgrid(np.linspace(0, 1, self.my), np.linspace(0, 1, self.mx), indexing="ij")
        self.xy = np.stack(fn(s.ravel(), t.ravel()), 1)
        e = np.array([[2 * j * self.mx + 2 * i for i in range(nx)] for j in range(ny)]).ravel()
        self.el = e[:, None] + np.array([b * self.mx + a for b in range(3) for a in range(3)])

    def edge(self, which):
        """Node numbers along s=0, s=1, t=0 or t=1."""
        g = np.arange(self.mx * self.my).reshape(self.my, self.mx)
        return {"s0": g[:, 0], "s1": g[:, -1], "t0": g[0], "t1": g[-1]}[which]


def elasticity_matrix(E, nu, plane):
    if plane == "stress":
        return E / (1 - nu**2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    return E / ((1 + nu) * (1 - 2 * nu)) * np.array([[1 - nu, nu, 0], [nu, 1 - nu, 0], [0, 0, (1 - 2 * nu) / 2]])


def _B(X, a, b):
    N, dN = _shape(a, b)
    J = np.einsum("in,enk->eik", dN, X)
    det = np.linalg.det(J)
    d = np.linalg.solve(J, np.broadcast_to(dN, (len(X), 2, 9)))
    B = np.zeros((len(X), 3, 18))
    B[:, 0, 0::2] = B[:, 2, 1::2] = d[:, 0]
    B[:, 1, 1::2] = B[:, 2, 0::2] = d[:, 1]
    return B, det


def assemble(mesh, D):
    X = mesh.xy[mesh.el]
    K = np.zeros((len(X), 18, 18))
    for a, b, w in GAUSS:
        B, det = _B(X, a, b)
        K += (w * det)[:, None, None] * (B.transpose(0, 2, 1) @ D @ B)
    dof = np.stack([2 * mesh.el, 2 * mesh.el + 1], 2).reshape(len(X), 18)
    n = 2 * len(mesh.xy)
    return sp.coo_matrix((K.ravel(), (np.repeat(dof, 18, 1).ravel(), np.tile(dof, 18).ravel())), (n, n)).tocsr()


def edge_load(mesh, nodes, traction):
    """Consistent nodal forces on an edge. traction(xy, normal) -> force per unit length."""
    f = np.zeros(2 * len(mesh.xy))
    seg = np.stack([nodes[:-2:2], nodes[1:-1:2], nodes[2::2]], 1)
    for s, w in ((-_g, 5/9), (0, 8/9), (_g, 5/9)):
        N, dN = _shape1(s)
        x = np.einsum("n,enk->ek", N, mesh.xy[seg])
        t = np.einsum("n,enk->ek", dN, mesh.xy[seg])
        L = np.hypot(*t.T)
        q = traction(x, np.stack([t[:, 1], -t[:, 0]], 1) / L[:, None])
        for k in range(3):
            for c in range(2):
                np.add.at(f, 2 * seg[:, k] + c, w * L * N[k] * q[:, c])
    return f


def solve(K, f, fixed, values, solver="direct", threads=4):
    """Displacements with prescribed values on the `fixed` dofs."""
    u = np.zeros(len(f))
    u[fixed] = values
    free = np.setdiff1d(np.arange(len(f)), fixed)
    A, b = K[free][:, free], (f - K @ u)[free]
    if solver == "direct":
        u[free] = sla.spsolve(A.tocsc(), b)
        return u, 0
    x, it, res = core.cg(A, b, 1e-10, 100000, threads)
    if res > 1e-8:
        raise RuntimeError(f"The iterative solver stopped at residual {res:.1e}. Use the direct solver.")
    u[free] = x
    return u, it


def stresses(mesh, D, u):
    """Nodal stresses (xx, yy, xy), averaged between neighbouring elements."""
    X = mesh.xy[mesh.el]
    ue = np.stack([u[2 * mesh.el], u[2 * mesh.el + 1]], 2).reshape(len(X), 18)
    s, n = np.zeros((len(mesh.xy), 3)), np.zeros(len(mesh.xy))
    # Evaluate at the 2x2 Gauss points (most accurate), then extrapolate bilinearly to the nodes.
    g = 1 / np.sqrt(3)
    S = {(i, j): np.einsum("ij,ejk,ek->ei", D, _B(X, i * g, j * g)[0], ue) for i in (-1, 1) for j in (-1, 1)}
    for k, (b, a) in enumerate((b, a) for b in (-1, 0, 1) for a in (-1, 0, 1)):
        v = sum(0.25 * (1 + i * a / g) * (1 + j * b / g) * S[i, j] for i, j in S)
        np.add.at(s, mesh.el[:, k], v)
        np.add.at(n, mesh.el[:, k], 1)
    return s / n[:, None]


def cantilever(L, H, E, nu, P, nx, ny, solver="direct", threads=4):
    """Tip-loaded cantilever (unit thickness, parabolic shear) with exact Timoshenko end displacements."""
    m = Mesh(nx, ny, lambda s, t: (L * s, H * (t - 0.5)))
    D = elasticity_matrix(E, nu, "stress")
    I = H**3 / 12
    x, y = m.xy.T
    ux = lambda x, y: P * y / (6 * E * I) * ((6 * L - 3 * x) * x + (2 + nu) * (y**2 - H**2 / 4))
    uy = lambda x, y: -P / (6 * E * I) * (3 * nu * y**2 * (L - x) + (4 + 5 * nu) * H**2 * x / 4 + (3 * L - x) * x**2)
    left = m.edge("s0")
    f = edge_load(m, m.edge("s1"), lambda q, n: np.stack([0 * q[:, 1], -P / (2 * I) * (H**2 / 4 - q[:, 1]**2)], 1))
    u, it = solve(assemble(m, D), f, np.concatenate([2 * left, 2 * left + 1]),
                  np.concatenate([ux(x[left], y[left]), uy(x[left], y[left])]), solver, threads)
    return m, D, u, it, np.stack([ux(x, y), uy(x, y)], 1)


def lame(ri, ro, pi, E, nu, r):
    """Thick-walled cylinder, plane strain: radial displacement, radial and hoop stress."""
    A, B = pi * ri**2 / (ro**2 - ri**2), pi * ri**2 * ro**2 / (ro**2 - ri**2)
    return (1 + nu) / E * ((1 - 2 * nu) * A * r + B / r), A - B / r**2, A + B / r**2


def vessel(ri, ro, pi, E, nu, nr, nt, ecc=0.0, solver="direct", threads=4):
    """Pressurised half ring in plane strain. ecc shifts the lumen, giving an uneven wall."""
    def fn(s, t):  # t runs 0..pi around, s runs lumen -> outer wall
        c, d = np.cos(np.pi * t), np.sin(np.pi * t)
        return ecc + ri * c + s * ((ro - ri) * c - ecc), (ri + s * (ro - ri)) * d
    m = Mesh(nr, nt, fn)
    D = elasticity_matrix(E, nu, "strain")
    lum = m.edge("s0")
    # Pressure pushes from the lumen into the wall: away from the lumen centre.
    def tr(x, n):
        out = np.sign(np.einsum("ij,ij->i", n, x - [ecc, 0]))[:, None]
        return pi * n * out
    f = edge_load(m, lum, tr)
    sym = np.concatenate([m.edge("t0"), m.edge("t1")])
    outer = m.edge("s1")
    pin = 2 * outer[len(outer) // 2]  # stops free sliding along x
    fixed = np.concatenate([2 * sym + 1, [pin]])
    u, it = solve(assemble(m, D), f, fixed, np.zeros(len(fixed)), solver, threads)
    return m, D, u, it


def von_mises(s, nu=None):
    sz = 0 if nu is None else nu * (s[:, 0] + s[:, 1])
    return np.sqrt(0.5 * ((s[:, 0] - s[:, 1])**2 + (s[:, 1] - sz)**2 + (sz - s[:, 0])**2) + 3 * s[:, 2]**2)


def run_cantilever(p, ctx):
    nx, ny = int(p["nx"]), int(p["ny"])
    ctx.progress(0.1, "assembling and solving")
    m, D, u, it, ex = cantilever(p["L"], p["H"], p["E"], p["nu"], p["P"], nx, ny, p["solver"], ctx.threads)
    s = stresses(m, D, u)
    U = u.reshape(-1, 2)
    mid = m.my // 2 * m.mx + np.arange(m.mx)
    res = Result()
    res.metric("Degrees of freedom", len(u))
    res.metric("Tip deflection", U[mid[-1], 1], "length units")
    res.metric("Exact tip deflection", ex[mid[-1], 1], "length units")
    res.metric("Largest displacement error", np.abs(U - ex).max() / np.abs(ex).max() * 100, "%")
    if it:
        res.metric("CG iterations", it)
    x = m.xy[mid, 0]
    res.plot("Centreline deflection", "x", "Deflection", [("FEM", x, U[mid, 1]), ("Exact", x, ex[mid, 1])])
    res.image("Von Mises stress", von_mises(s).reshape(m.my, m.mx))
    res.image("Bending stress sigma_xx", s[:, 0].reshape(m.my, m.mx))
    return res


def run_vessel(p, ctx):
    ri = p["diameter"] / 2
    ro = ri + p["wall"]
    ecc = p["ecc"] / 100 * p["wall"]
    kpa = p["pressure"] * 0.133322
    ctx.progress(0.1, "assembling and solving")
    m, D, u, it = vessel(ri, ro, kpa, p["E"], p["nu"], int(p["nr"]), int(p["nt"]), ecc, p["solver"], ctx.threads)
    s = stresses(m, D, u)
    ang = np.arctan2(m.xy[:, 1], m.xy[:, 0])
    hoop = s[:, 0] * np.sin(ang)**2 + s[:, 1] * np.cos(ang)**2 - 2 * s[:, 2] * np.sin(ang) * np.cos(ang)
    res = Result()
    U = u.reshape(-1, 2)
    lum = m.edge("s0")
    res.metric("Degrees of freedom", len(u))
    res.metric("Peak hoop stress", hoop.max(), "kPa")
    res.metric("Peak von Mises stress", von_mises(s, p["nu"]).max(), "kPa")
    dia = np.ptp(m.xy[lum, 0] + U[lum, 0]) - 2 * ri
    res.metric("Lumen diameter increase", dia, "mm")
    if it:
        res.metric("CG iterations", it)
    deg = np.degrees(np.linspace(0, np.pi, m.my))
    H = hoop.reshape(m.my, m.mx)
    res.plot("Hoop stress around the ring", "Angle (degrees)", "Hoop stress (kPa)", [("Inner surface", deg, H[:, 0]), ("Outer surface", deg, H[:, -1])])
    r = np.hypot(*m.xy[:m.mx].T)
    cur = [("FEM", r, H[0])]
    if ecc == 0:
        exact = lame(ri, ro, kpa, p["E"], p["nu"], r)
        cur.append(("Lame exact", r, exact[2]))
        res.metric("Largest hoop stress error", np.abs(H[0] - exact[2]).max() / exact[2].max() * 100, "%")
    res.plot("Hoop stress through the wall (angle 0)", "Radius (mm)", "Hoop stress (kPa)", cur)
    # Resample to a regular picture
    from scipy.interpolate import griddata
    gx, gy = np.meshgrid(np.linspace(-ro, ro, 400), np.linspace(0, ro, 200))
    Z = griddata(m.xy, von_mises(s, p["nu"]), (gx, gy))
    Z[(np.hypot(gx - ecc, gy) < ri) | (np.hypot(gx, gy) > ro)] = np.nan
    res.image("Von Mises stress in the half ring (kPa)", Z)
    res.notes.append("Linear elastic wall and small strains. Real arteries are nonlinear and pre-stressed.")
    return res


def poisson3d(n, ctx=None, tol=1e-8):
    """-Laplace(u) = f on the unit cube, exact u = x(1-x)e^x y(1-y) z(1-z). n interior points per side."""
    ctx = ctx or Context()
    ctx.require_memory(n**3 * 7 * 12 * 3)
    h = 1 / (n + 1)
    T = sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]) / h**2
    I = sp.identity(n)
    A = (sp.kron(sp.kron(T, I), I) + sp.kron(sp.kron(I, T), I) + sp.kron(I, sp.kron(I, T))).tocsr()
    x = h * np.arange(1, n + 1)
    q, g = x * (1 - x), x * (1 - x) * np.exp(x)
    k = lambda a, b, c: np.einsum("i,j,k->ijk", a, b, c).ravel()
    exact = k(q, q, g)
    b = k(q, q, (3 * x + x * x) * np.exp(x)) + 2 * k(1 + 0 * x, q, g) + 2 * k(q, 1 + 0 * x, g)
    import time
    t = time.perf_counter()
    x, it, r = core.cg(A, b, tol, 20000, ctx.threads)
    dt = time.perf_counter() - t
    return x.reshape(n, n, n), np.abs(x - exact).max(), it, r, dt, A.nnz


def run_poisson(p, ctx):
    n = int(p["n"])
    ctx.progress(0.05, "building the matrix and solving")
    x, err, it, r, dt, nnz = poisson3d(n, ctx, p["tol"])
    res = Result()
    res.metric("Unknowns", n**3)
    res.metric("CG iterations", it)
    res.metric("Relative residual", r)
    res.metric("Largest error vs exact solution", err)
    res.metric("Solve time", dt, "s")
    res.metric("Solver rate", (2 * nnz + 13 * n**3) * it / dt / 1e9, "GFLOP/s")
    res.image("Solution in the mid-plane", x[n // 2])
    s = max(1, n // 64)
    res.volume = dict(title="Solution", speed=np.abs(x[::s, ::s, ::s]).astype(np.float32), wall=None)
    return res
