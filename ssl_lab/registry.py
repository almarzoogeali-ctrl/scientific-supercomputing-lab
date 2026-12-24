"""Every runnable task with its parameters. The interface and the command line are built from this list."""
from dataclasses import dataclass, field

from . import analysis, benchmarks, cfd, circulation as circ, fem, gpu, network1d, validation


@dataclass
class Param:
    key: str
    label: str
    default: object
    lo: float = 0
    hi: float = 1e9
    unit: str = ""
    choices: list = None       # list of text options
    kind: str = "number"       # number, int, choice, text, file, bool
    group: str = ""


@dataclass
class Task:
    id: str
    group: str
    title: str
    about: str
    run: object
    params: list = field(default_factory=list)
    presets: dict = None       # name -> {key: value}

    def defaults(self):
        return {p.key: p.default for p in self.params}


def N(k, l, d, lo, hi, u="", g=""):
    return Param(k, l, d, lo, hi, u, group=g)


def I(k, l, d, lo, hi, u="", g=""):
    return Param(k, l, d, lo, hi, u, kind="int", group=g)


def Ch(k, l, c, g=""):
    return Param(k, l, c[0], choices=c, kind="choice", group=g)


CIRC = [N(k, v[0], float(v[2]), v[3], v[4], v[1], "Circulation model") for k, v in circ.PARAMS.items()]
PRE = {n: {**circ.NORMAL, **o} for n, o in circ.PRESETS.items()}
KEYS_HELP = "Parameter codes, comma separated"
VARY = [Param("keys", KEYS_HELP, "RS,RP,PVAREA,E1,E2,SBV", kind="text", group="Study")]
OUT = Ch("output", "Output", ["Systemic flow Qs", *[k for k in circ.METRICS if k != "Systemic flow Qs"][:21]], "Study")
_t = dict(zip(circ.METRICS, circ.simulate(circ.preset("Pulmonary stenosis (biventricular)"))[1].values()))
TARGET = []
for _k in analysis.TARGETS:
    TARGET += [Param(f"use:{_k}", f"Use {_k}", _k != "Aortic saturation", kind="bool", group="Measured targets"),
               N(f"t:{_k}", _k, round(_t[_k], 2), 0, 500, circ.METRICS[_k], "Measured targets")]
DEVICES = ["gpu", "cpu"] if gpu.device() else ["cpu", "gpu"]
SOLVER = Ch("solver", "Linear solver", ["direct", "cg"])
H, C, F, E, S, M, X = ("Cardiovascular research", "Fluid dynamics", "Finite elements", "Numerical computing",
                       "Statistics and Monte Carlo", "Sensitivity, estimation, learning", "Performance and validation")

_ALL = [
    Task("beat", H, "0D circulation: one heartbeat", "Closed-loop heart and circulation at steady state, with pressures, flows, "
         "pressure-volume loops and saturations.", circ.run_beat, CIRC, PRE),
    Task("sweep", H, "0D circulation: parameter sweep", "Repeats the circulation model over a range of one parameter, for example "
         "pulmonary valve area.", circ.run_sweep,
         [Ch("sweep_key", "Parameter code", ["PVAREA", *[k for k in circ.KEYS if k not in ("PVAREA", "SINGLE")]], "Study"),
          N("sweep_from", "From", 0.2, 0, 3000, g="Study"), N("sweep_to", "To", 3.0, 0, 3000, g="Study"),
          I("sweep_n", "Points", 60, 2, 5000, g="Study"), *CIRC], PRE),
    Task("oxygen", H, "Oxygen transport: exercise step", "Saturations over ten minutes after a step in oxygen consumption at fixed flows.",
         circ.run_oxygen, [N("vo2_new", "New oxygen consumption", 350, 10, 3000, "mL/min", "Study"), *CIRC], PRE),
    Task("network", H, "1D vascular network", "Pressure and flow waves in branching elastic arteries.", network1d.run_network,
         [Ch("net", "Network", ["Pulmonary arteries", "Aorta and iliac arteries"]), N("stenosis", "Left PA area reduction", 60, 0, 90, "%"),
          N("CO", "Flow", 5, 0.5, 15, "L/min"), N("HR", "Heart rate", 75, 40, 180, "1/min"),
          N("R", "Total downstream resistance", 0.1, 0.02, 5, "mmHg s/mL"), N("C", "Total peripheral compliance", 3.0, 0.1, 20, "mL/mmHg"),
          I("cycles", "Largest number of cycles", 20, 2, 200), N("dx", "Grid spacing", 0.25, 0.05, 1, "cm")],
         {"Pulmonary bifurcation": {"net": "Pulmonary arteries", "R": 0.1, "C": 3.0},
          "Aortic bifurcation": {"net": "Aorta and iliac arteries", "R": 1.0, "C": 1.0}}),
    Task("tube3d", H, "3D flow through a stenosis", "Steady 3D flow in a round vessel with a smooth narrowing, scaled to blood.",
         cfd.run_tube, [I("n", "Cells across the vessel", 40, 12, 200), N("length", "Length in diameters", 5, 2, 12),
                        N("severity", "Area reduction", 50, 0, 85, "%"), N("re", "Design Reynolds number", 100, 1, 400),
                        N("diameter", "Vessel diameter", 12, 2, 40, "mm"), Ch("device", "Device", DEVICES)]),
    Task("cavity", C, "2D lid-driven cavity", "Standard benchmark flow. Reynolds 100 and 1000 are compared with published data.",
         cfd.run_cavity, [I("n", "Grid per side", 128, 32, 1024), N("re", "Reynolds number", 100, 1, 5000),
                          Ch("precision", "Precision", ["fp64", "fp32"])]),
    Task("channel", C, "2D stenosed channel", "Pressure-driven flow past a smooth constriction.", cfd.run_channel,
         [I("n", "Cells across the channel", 60, 20, 400), N("severity", "Height reduction", 50, 0, 80, "%"),
          N("re", "Design Reynolds number", 100, 1, 500)]),
    Task("vessel", F, "Vessel wall stress", "Pressurised elastic vessel wall, with optional uneven thickness.", fem.run_vessel,
         [N("diameter", "Lumen diameter", 20, 1, 60, "mm"), N("wall", "Wall thickness", 2, 0.1, 10, "mm"),
          N("pressure", "Pressure", 120, 0, 300, "mmHg"), N("E", "Young's modulus", 500, 10, 1e6, "kPa"), N("nu", "Poisson ratio", 0.45, 0, 0.495),
          N("ecc", "Lumen offset", 30, 0, 70, "% of wall"), I("nr", "Elements through the wall", 8, 2, 60), I("nt", "Elements around", 60, 8, 800), SOLVER]),
    Task("cantilever", F, "Cantilever beam", "Tip-loaded beam compared with the exact solution.", fem.run_cantilever,
         [N("L", "Length", 48, 1, 1000), N("H", "Height", 12, 0.1, 100), N("E", "Young's modulus", 3e7, 1, 1e12), N("nu", "Poisson ratio", 0.3, 0, 0.49),
          N("P", "End load", 1000, 0, 1e9), I("nx", "Elements along", 32, 2, 600), I("ny", "Elements through height", 8, 1, 200), SOLVER]),
    Task("poisson", E, "3D Poisson equation", "Large sparse system solved with the parallel C++ conjugate gradient.", fem.run_poisson,
         [I("n", "Interior points per side", 80, 8, 200), N("tol", "Relative tolerance", 1e-8, 1e-13, 1e-2)]),
    Task("stats", S, "Statistics on a CSV file", "Descriptive statistics, confidence intervals, two-column tests and regression.", analysis.run_statistics,
         [Param("file", "CSV file", "", kind="file"), Param("col_a", "Column A (blank = first)", "", kind="text"),
          Param("col_b", "Column B (blank = second)", "", kind="text")]),
    Task("ball", S, "Monte Carlo integration", "Volume of a unit ball in up to 12 dimensions, with its known error.", analysis.run_ball,
         [I("d", "Dimensions", 6, 2, 12), N("n", "Samples", 2000, 1, 1e6, "million"), I("seed", "Seed", 1, 0, 2**31 - 1), Ch("device", "Device", DEVICES)]),
    Task("uncertainty", S, "Circulation uncertainty (Monte Carlo)", "How uncertain parameters spread into pressures, flows and saturations.",
         analysis.run_uncertainty, [*VARY, I("n", "Simulations", 2000, 20, 200000, g="Study"), N("cv", "Parameter uncertainty (CV)", 15, 0.1, 80, "%", "Study"),
                                    I("seed", "Seed", 1, 0, 2**31 - 1, g="Study"), *CIRC], PRE),
    Task("sobol", M, "Sobol sensitivity", "Which parameters drive an output of the circulation model.", analysis.run_sobol,
         [*VARY, OUT, N("range", "Range around the base value", 20, 0.5, 80, "%", "Study"), I("log2n", "Base samples, as a power of 2", 9, 5, 15, g="Study"), *CIRC], PRE),
    Task("estimate", M, "Parameter estimation", "Finds parameter values that reproduce measured pressures and flows.", analysis.run_estimation,
         [Param("keys", KEYS_HELP, "RS,RP,PVAREA", kind="text", group="Study"), N("span", "Search range: divide and multiply by", 3, 1.1, 20, g="Study"), *TARGET, *CIRC], PRE),
    Task("surrogate", M, "Gaussian process surrogate", "Trains a fast statistical copy of the circulation model and tests it on unseen cases.",
         analysis.run_surrogate, [*VARY, OUT, N("range", "Range around the base value", 30, 0.5, 80, "%", "Study"),
                                  I("n", "Training simulations", 300, 30, 1500, g="Study"), *CIRC], PRE),
    Task("benchmark", X, "Benchmark this computer", "Measures the real solvers at different thread counts and on the GPU.", benchmarks.run_benchmark),
    Task("validation", X, "Numerical validation", "Compares every solver with exact, published or independent results.", validation.run_validation),
]
TASKS = {t.id: t for t in _ALL}
