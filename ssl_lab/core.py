"""ctypes bindings for sslcore.dll."""
import ctypes as C
from pathlib import Path

import numpy as np

_dll = C.CDLL(str(Path(__file__).with_name("sslcore.dll")))
F64 = np.ctypeslib.ndpointer(np.float64, flags="C")
F32 = np.ctypeslib.ndpointer(np.float32, flags="C")
I32 = np.ctypeslib.ndpointer(np.int32, flags="C")
U8 = np.ctypeslib.ndpointer(np.uint8, flags="C")
i, d = C.c_int, C.c_double


def _sig(name, res, *args):
    fn = getattr(_dll, name)
    fn.restype, fn.argtypes = res, args
    return fn


circ_run = _sig("circ_run", i, F64, i, i, C.c_void_p, F64)
circ_ensemble = _sig("circ_ensemble", i, i, F64, i, i, F64, i)
_cg = _sig("cg_csr", i, i, I32, I32, F64, F64, F64, d, i, i, C.POINTER(d))
mc_ball = _sig("mc_ball", C.c_int64, i, C.c_int64, C.c_int64, C.c_uint32, i)
fma_flops = _sig("fma_flops", d, d, i)
triad_bytes = _sig("triad_bytes", d, i)
_lbm = {(dim, t): _sig(f"lbm_{n}_{s}", None, i, i, i, U8, P, P, d, F64, F64, i, i)
        for dim, n in ((2, "d2q9"), (3, "d3q19"))
        for t, s, P in ((np.float64, "f64", F64), (np.float32, "f32", F32))}


def cg(A, b, tol=1e-10, maxit=20000, threads=4):
    """Solve A x = b for a symmetric positive definite CSR matrix."""
    x, res = np.zeros(len(b)), d()
    it = _cg(len(b), A.indptr.astype(np.int32), A.indices.astype(np.int32), A.data.astype(np.float64),
             np.ascontiguousarray(b, np.float64), x, tol, maxit, threads, C.byref(res))
    return x, it, res.value


def lbm(mask, f, g, tau, force, lid, steps, threads):
    """Advance f in place by an even number of steps. mask is (nz, ny, nx)."""
    assert steps % 2 == 0
    nz, ny, nx = mask.shape
    dim = 2 if f.shape[0] == 9 else 3
    _lbm[dim, f.dtype.type](nx, ny, nz, mask, f, g, tau, np.array(force, float), np.array(lid, float), steps, threads)
