"""0D closed-loop circulation with oxygen transport. Research model, not for clinical use.

Presets describe hypothetical physiology. Their values are generic textbook-scale numbers
chosen to give plausible pressures and flows; they are not fitted to any patient.
"""
import numpy as np
from scipy.integrate import solve_ivp

from . import core
from .jobs import Context, Result

# key: (label, unit, default, min, max). Order must match enum Par in core/sslcore.cpp.
PARAMS = {
    "HR": ("Heart rate", "1/min", 75, 30, 200),
    "SBV": ("Stressed blood volume", "mL", 880, 100, 3000),
    "E1": ("Subpulmonary ventricle Emax", "mmHg/mL", 0.6, 0.05, 10),
    "V01": ("Subpulmonary ventricle V0", "mL", 10, 0, 100),
    "A1": ("Subpulmonary ventricle passive A", "mmHg", 0.35, 0.01, 5),
    "B1": ("Subpulmonary ventricle passive B", "1/mL", 0.023, 0.001, 0.2),
    "E2": ("Subaortic ventricle Emax", "mmHg/mL", 2.5, 0.05, 10),
    "V02": ("Subaortic ventricle V0", "mL", 5, 0, 100),
    "A2": ("Subaortic ventricle passive A", "mmHg", 0.35, 0.01, 5),
    "B2": ("Subaortic ventricle passive B", "1/mL", 0.028, 0.001, 0.2),
    "EAMAX": ("Atrial Emax", "mmHg/mL", 0.25, 0.02, 2),
    "EAMIN": ("Atrial Emin", "mmHg/mL", 0.12, 0.01, 1),
    "VA0": ("Atrial V0", "mL", 5, 0, 50),
    "RS": ("Systemic resistance", "mmHg s/mL", 1.0, 0.1, 10),
    "CSA": ("Systemic arterial compliance", "mL/mmHg", 1.4, 0.05, 10),
    "CSV": ("Systemic venous compliance", "mL/mmHg", 80, 5, 300),
    "RSV": ("Systemic venous resistance", "mmHg s/mL", 0.03, 0.005, 1),
    "RP": ("Pulmonary resistance", "mmHg s/mL", 0.08, 0.01, 5),
    "CPA": ("Pulmonary arterial compliance", "mL/mmHg", 4.0, 0.1, 20),
    "CPV": ("Pulmonary venous compliance", "mL/mmHg", 12, 1, 60),
    "RPV": ("Pulmonary venous resistance", "mmHg s/mL", 0.015, 0.005, 1),
    "RAV": ("AV valve resistance", "mmHg s/mL", 0.006, 0.003, 0.5),
    "ROUT": ("Outflow linear resistance", "mmHg s/mL", 0.01, 0.005, 0.5),
    "PVAREA": ("Pulmonary valve effective area", "cm2", 4.0, 0.05, 6),
    "AOAREA": ("Aortic outflow effective area (BVF in DILV)", "cm2", 4.0, 0.1, 6),
    "ASD": ("Atrial communication area", "cm2", 0.0, 0, 6),
    "VSD": ("VSD area", "cm2", 0.0, 0, 4),
    "XTALK": ("Septal pressure cross-talk", "", 0.05, 0, 0.4),
    "SINGLE": ("Single ventricle (0 or 1)", "", 0, 0, 1),
    # Oxygen parameters are used in Python only.
    "VO2": ("Oxygen consumption", "mL/min", 250, 10, 1000),
    "HB": ("Hemoglobin", "g/dL", 14, 4, 25),
    "SPV": ("Pulmonary venous saturation", "", 0.98, 0.5, 1),
}
KEYS = list(PARAMS)
NPAR = KEYS.index("SINGLE") + 1
NORMAL = {k: float(v[2]) for k, v in PARAMS.items()}
_LTGA = dict(E1=1.2, V01=5, A1=0.35, B1=0.028, E2=1.9, V02=10, A2=0.35, B2=0.023)
_DILV = dict(SINGLE=1, E2=2.0, V02=10, A2=0.35, B2=0.017, ASD=3.0, SBV=950, XTALK=0, HB=16)
PRESETS = {
    "Normal biventricular": {},
    "Pulmonary stenosis (biventricular)": dict(PVAREA=0.6, E1=1.3),
    "L-TGA (congenitally corrected)": _LTGA,
    "L-TGA with VSD and pulmonary stenosis": {**_LTGA, "VSD": 0.8, "PVAREA": 0.5, "E1": 2.0},
    "DILV with L-TGA, no pulmonary stenosis": {**_DILV, "PVAREA": 3.0, "AOAREA": 2.5},
    "DILV with L-TGA and pulmonary stenosis": {**_DILV, "PVAREA": 0.45, "AOAREA": 2.5},
}
SERIES = (["t"] + [f"P_{c}" for c in ("RA", "LA", "V1", "V2", "SA", "SV", "PA", "PV")]
          + [f"V_{c}" for c in ("RA", "LA", "V1", "V2", "SA", "SV", "PA", "PV")]
          + ["Q_sv_ra", "Q_av1", "Q_pulm", "Q_lung", "Q_pv_la", "Q_av2", "Q_aorta", "Q_body", "Q_asd", "Q_vsd"])
NSUM = 34
METRICS = {
    "Systemic flow Qs": "L/min", "Pulmonary flow Qp": "L/min", "Qp/Qs": "",
    "Aortic systolic": "mmHg", "Aortic diastolic": "mmHg", "Aortic mean": "mmHg",
    "PA systolic": "mmHg", "PA diastolic": "mmHg", "PA mean": "mmHg",
    "Subpulmonary ventricle peak": "mmHg", "Subaortic ventricle peak": "mmHg",
    "Subpulmonary ventricle EDV": "mL", "Subpulmonary ventricle EF": "%",
    "Subaortic ventricle EDV": "mL", "Subaortic ventricle EF": "%",
    "RA mean": "mmHg", "LA mean": "mmHg",
    "Pulmonary outflow peak gradient": "mmHg", "Pulmonary outflow mean gradient": "mmHg",
    "Aortic saturation": "%", "PA saturation": "%", "Mixed venous saturation": "%",
    "Volume conservation error": "", "Periodicity error": "mL", "Beats to steady state": "",
}
O2_VOLUMES = np.array([60, 60, 120, 120, 700, 3000, 150, 400.0])  # mL, mixing volumes for transients


def preset(name, **overrides):
    return {**NORMAL, **PRESETS[name], **overrides}


def vector(p):
    return np.array([[p[k] for k in KEYS]], float)


def _o2_system(P, S):
    """Oxygen balance M c = b per case (cycle-mean flows, well-mixed compartments), and flow matrix."""
    n = len(P)
    q = S[:, :10]
    single = P[:, KEYS.index("SINGLE")] > 0.5
    F = np.zeros((n, 8, 8))  # F[:, to, from]
    F[:, 0, 5] = q[:, 0]
    F[np.arange(n), np.where(single, 3, 2), 0] = q[:, 1]
    F[np.arange(n), 6, np.where(single, 3, 2)] = q[:, 2]
    F[:, 1, 7] = q[:, 4]
    F[:, 3, 1] = q[:, 5]
    F[:, 4, 3] = q[:, 6]
    F[:, 5, 4] = q[:, 7]
    F[:, 0, 1], F[:, 1, 0] = S[:, 10], S[:, 11]
    F[:, 2, 3], F[:, 3, 2] = S[:, 12], S[:, 13]
    lung = q[:, 3]
    out = F.sum(1)
    out[:, 6] += lung
    M = -F.copy()
    M[:, range(8), range(8)] += out
    M[single, 2, 2] = 1.0  # unused compartment
    cap = 0.0136 * P[:, KEYS.index("HB")]  # mL O2 per mL blood at full saturation; dissolved O2 ignored
    b = np.zeros((n, 8))
    b[:, 7] = lung * cap * P[:, KEYS.index("SPV")]
    b[:, 5] = -P[:, KEYS.index("VO2")] / 60
    return M, b, cap


def summarize(P, S):
    ok = np.isfinite(S[:, 0])
    sat = np.full((len(P), 8), np.nan)
    if ok.any():
        M, b, cap = _o2_system(P[ok], S[ok])
        s = np.linalg.solve(M, b[..., None])[..., 0] / cap[:, None]
        s[s.min(1) < 0] = np.nan  # consumption exceeds delivery: no steady state exists
        sat[ok] = 100 * s
    single = P[:, KEYS.index("SINGLE")] > 0.5
    with np.errstate(invalid="ignore", divide="ignore"):
        ef1, ef2 = 100 * (1 - S[:, 23] / S[:, 22]), 100 * (1 - S[:, 25] / S[:, 24])
    cols = [S[:, 6] * .06, S[:, 2] * .06, S[:, 2] / S[:, 6], S[:, 14], S[:, 15], S[:, 16], S[:, 17], S[:, 18],
            S[:, 19], S[:, 20], S[:, 21], np.where(single, np.nan, S[:, 22]), np.where(single, np.nan, ef1),
            S[:, 24], ef2, S[:, 26], S[:, 27], S[:, 28], S[:, 29], sat[:, 4], sat[:, 6], sat[:, 5],
            S[:, 30], S[:, 31], S[:, 32]]
    return np.stack(cols, 1)


def ensemble(P, ctx=None, beats=150, steps=1000, chunk=200):
    """Metrics for every row of P (columns = KEYS). Parallel, checkpointed."""
    ctx = ctx or Context()
    P = np.ascontiguousarray(P, float)
    out, start = np.zeros((len(P), NSUM)), 0
    saved = ctx.restore()
    if saved is not None and "ens_P" in saved and np.array_equal(saved["ens_P"], P):
        out, start = saved["ens_out"], int(saved["ens_done"])
    core_P = np.ascontiguousarray(P[:, :NPAR])
    for a in range(start, len(P), chunk):
        b = min(a + chunk, len(P))
        part = np.zeros((b - a, NSUM))
        core.circ_ensemble(b - a, core_P[a:b], beats, steps, part, ctx.threads)
        out[a:b] = part
        ctx.progress(b / len(P), f"{b} of {len(P)} simulations")
        ctx.save(lambda: dict(ens_P=P, ens_out=out, ens_done=b))
    return summarize(P, out)


def simulate(p, beats=300, steps=2000):
    """One periodic beat. Returns (dict of series, dict of metrics, raw summary)."""
    P = vector(p)
    series, s = np.zeros((steps, len(SERIES))), np.zeros(NSUM)
    if core.circ_run(P[0, :NPAR].copy(), beats, steps, series.ctypes.data, s):
        raise FloatingPointError("The circulation model diverged for these parameters.")
    m = summarize(P, s[None])[0]
    return dict(zip(SERIES, series.T)), dict(zip(METRICS, m)), s


def oxygen_transient(p, vo2_new, t_end=600.0, t_step=60.0):
    """Saturations after a step in oxygen consumption, at fixed cycle-mean flows."""
    _, _, s = simulate(p)
    P = vector(p)
    M, b, cap = _o2_system(P, s[None])
    c0 = np.linalg.solve(M[0], b[0])
    b1 = b[0].copy()
    b1[5] = -vo2_new / 60
    vol = O2_VOLUMES
    sol = solve_ivp(lambda t, c: ((b1 if t >= t_step else b[0]) - M[0] @ c) / vol, (0, t_end), c0, method="LSODA",
                    max_step=2.0, rtol=1e-8, atol=1e-10)
    return sol.t, 100 * sol.y / cap[0], 100 * np.linalg.solve(M[0], b1) / cap[0]


# ------------------------------------------------------------------ tasks
def _params(p):
    return {k: float(p[k]) for k in KEYS}


def _put_metrics(res, m):
    for k, u in METRICS.items():
        if np.isfinite(m[k]):
            res.metric(k, m[k], u)
    if not np.isfinite(m["Aortic saturation"]):
        res.notes.append("Oxygen consumption exceeds delivery, so no steady saturation exists.")


def run_beat(p, ctx):
    q = _params(p)
    s, m, _ = simulate(q)
    res = Result()
    _put_metrics(res, m)
    t = s["t"]
    v1 = "Single ventricle" if q["SINGLE"] > 0.5 else "Subaortic ventricle"
    curves = [(v1, t, s["P_V2"]), ("Aorta", t, s["P_SA"]), ("LA", t, s["P_LA"])]
    res.plot("Systemic side pressures", "Time (s)", "Pressure (mmHg)", curves)
    res.plot("Pulmonary side pressures", "Time (s)", "Pressure (mmHg)",
             [("Pumping ventricle", t, s["P_V1"]), ("Pulmonary artery", t, s["P_PA"]), ("RA", t, s["P_RA"])])
    loops = [(v1, s["V_V2"], s["P_V2"])]
    if q["SINGLE"] < 0.5:
        loops.append(("Subpulmonary ventricle", s["V_V1"], s["P_V1"]))
    res.plot("Pressure-volume loops", "Volume (mL)", "Pressure (mmHg)", loops)
    res.plot("Outflow", "Time (s)", "Flow (mL/s)", [("Aortic", t, s["Q_aorta"]), ("Pulmonary", t, s["Q_pulm"])])
    if q["ASD"] or q["VSD"]:
        res.plot("Shunt flow (positive = left to right)", "Time (s)", "Flow (mL/s)",
                 [("Atrial", t, s["Q_asd"]), ("Ventricular", t, s["Q_vsd"])])
    res.notes.append("Hypothetical research model with complete mixing in each chamber. Not for clinical decisions.")
    return res


def run_sweep(p, ctx):
    q, key = _params(p), p["sweep_key"]
    x = np.linspace(p["sweep_from"], p["sweep_to"], int(p["sweep_n"]))
    P = np.repeat(vector(q), len(x), 0)
    P[:, KEYS.index(key)] = x
    M = dict(zip(METRICS, ensemble(P, ctx).T))
    res = Result()
    xl = f"{PARAMS[key][0]} ({PARAMS[key][1]})" if PARAMS[key][1] else PARAMS[key][0]
    res.plot("Flows", xl, "Flow (L/min)", [("Qs", x, M["Systemic flow Qs"]), ("Qp", x, M["Pulmonary flow Qp"])])
    res.plot("Flow ratio", xl, "Qp/Qs", [("Qp/Qs", x, M["Qp/Qs"])])
    res.plot("Pressures", xl, "Pressure (mmHg)", [(k, x, M[k]) for k in (
        "Aortic mean", "PA mean", "Pulmonary outflow peak gradient", "LA mean")])
    res.plot("Saturations", xl, "Saturation (%)", [(k, x, M[k]) for k in (
        "Aortic saturation", "PA saturation", "Mixed venous saturation")])
    res.metric("Simulations", len(x))
    res.metric("Failed simulations", int(np.isnan(M["Aortic mean"]).sum()))
    return res


def run_oxygen(p, ctx):
    q = _params(p)
    t, sat, final = oxygen_transient(q, p["vo2_new"])
    res = Result()
    names = {4: "Aorta", 6: "Pulmonary artery", 5: "Systemic veins"}
    res.plot("Response to a step in oxygen consumption at 60 s", "Time (s)", "Saturation (%)",
             [(n, t, sat[i]) for i, n in names.items()])
    for i, n in names.items():
        res.metric(f"{n} before", sat[i, 0], "%")
        res.metric(f"{n} at end", sat[i, -1], "%")
        res.metric(f"{n} new steady state", final[i], "%")
    if final.min() < 0:
        res.notes.append("Consumption exceeds delivery: the new steady state is not physical.")
    res.notes.append("Flows are held at their resting values; heart rate and resistance do not adapt.")
    return res
