# Developer guide

## Set up and run from source

    py -3.13 -m venv .venv
    .venv\Scripts\pip install --only-binary=:all: -r requirements.lock.txt
    core\build.cmd
    .venv\Scripts\python -m ssl_lab

`core\build.cmd` needs Visual Studio 2022 or its Build Tools with the C++ workload.

## Layout

| Path | Role |
|---|---|
| `core/sslcore.cpp` | Circulation ODE, conjugate gradient, lattice Boltzmann, Monte Carlo. Plain C ABI |
| `ssl_lab/core.py` | ctypes bindings |
| `ssl_lab/gpu.py` | OpenCL kernels, fp32 |
| `ssl_lab/circulation.py` | 0D circulation, presets, oxygen balance |
| `ssl_lab/network1d.py` | 1D pulse waves (Numba) |
| `ssl_lab/cfd.py`, `fem.py` | Flow and elasticity |
| `ssl_lab/analysis.py` | Statistics, Monte Carlo, Sobol, estimation, Gaussian process |
| `ssl_lab/validation.py`, `benchmarks.py` | Evidence for accuracy and speed |
| `ssl_lab/jobs.py` | Result container, checkpoints, process-based job manager |
| `ssl_lab/registry.py` | List of tasks and parameters. The interface is generated from it |
| `ssl_lab/app.py`, `export.py`, `hardware.py` | Interface, exports, live hardware readings |

## Add a task

1. Write `run_x(p, ctx)` that returns a `Result`. Call `ctx.progress` during long work, `ctx.save` and `ctx.restore` for checkpoints.
2. Add a `Task(...)` line to `registry.py`.
3. Add a check against an independent reference in `validation.py`.
4. Add the task to `small` in `ssl_lab/__main__.py` so the packaged self-test covers it.

`circulation.PARAMS` and `enum Par` in `sslcore.cpp` must stay in the same order.

## Tests

    .venv\Scripts\python -m unittest discover tests
    .venv\Scripts\python tests\run_validation.py
    .venv\Scripts\python -m ssl_lab selftest result.txt

## Package

`packaging\build_exe.cmd` builds `dist\SSL\`. `packaging\installer.iss` needs Inno Setup 6. The GitHub workflow builds the installer,
installs it on a clean server and runs the self-test on the installed copy.

## Threads

`ctx.threads` defaults to all hardware threads, because every solver in the benchmark report is fastest with them. Runs that overlap
share the threads equally. In C++, keep hot loops out of OpenMP regions that share variables: MSVC does not vectorize them there.
