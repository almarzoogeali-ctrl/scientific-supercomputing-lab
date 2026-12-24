# SSL architecture

Status: implemented in version 1.0.0, except where marked "not built".
Basis: `reports/HARDWARE_REPORT.md`.

## Layers

    PySide6 desktop app (charts: pyqtgraph, 3D: pyqtgraph.opengl)
        |  Qt signals: progress, results
    Job manager: one worker process per job, cancel, checkpoint, log
        |
    Python modules: circulation, network1d, cfd, fem, stats, montecarlo, sensitivity, optimize
        |                    |                     |
    sslcore.dll          NumPy / SciPy / Numba    OpenCL kernels (fp32)
    C++17, AVX2, OpenMP

## Decisions

| Requested | Decision | Reason |
|---|---|---|
| C++ core | `sslcore.dll`, C ABI, called through `ctypes` | No binding library needed |
| CUDA | Dropped | No NVIDIA GPU |
| PyTorch on GPU | Dropped; GPU work uses OpenCL | Iris Xe 11th gen is absent from the validated-hardware lists we found; OpenCL is verified working here |
| PyTorch on CPU | Not built | No module needs neural networks; the learning module is a Gaussian process in NumPy |
| OpenMP | All CPU threads by default, shared equally between runs that overlap | Measured: see `reports/BENCHMARK_REPORT.md` |
| MPI | Not built | Single machine; future extension |
| VRAM monitor | Show shared GPU memory in use | There is no dedicated VRAM |
| Precision control | fp64 on CPU, fp32 on CPU or GPU | GPU has no fp64 |

## Validation target per module

| Module | Check |
|---|---|
| 0D circulation | Independent Python model solved with SciPy; volume conservation; time-step sensitivity |
| 1D network | Pulse wave speed vs Moens-Korteweg; reflection coefficient at a junction |
| CFD | Poiseuille (analytic); lid-driven cavity vs Ghia et al. 1982 |
| FEM | Patch test; cantilever vs Timoshenko solution; pressurised cylinder vs Lame solution |
| Oxygen transport | Fick mass balance closes |
| Monte Carlo | Known integrals; 1/sqrt(N) error slope |
| Sensitivity | Sobol indices of the Ishigami function (analytic) |
| Parameter estimation | Recover known parameters from synthetic data |
| GPU kernels | Agreement with the CPU fp32 result within stated tolerance |

DILV, L-TGA and pulmonary stenosis are configurations of the 0D model (single-ventricle mixing,
swapped ventricle roles, valve resistance). They are hypothetical research models, not clinical tools.

