# Scientific Supercomputing Laboratory (SSL)

A Windows desktop program for scientific simulation, with a cardiovascular research module that includes hypothetical DILV,
L-TGA and pulmonary stenosis models. It is a research tool. It is not for clinical decisions.

- C++17 core with AVX2 and OpenMP, OpenCL kernels for the GPU, Python (NumPy, SciPy, Numba) above it, PySide6 interface.
- Needs 64-bit Windows and a CPU with AVX2. A GPU is optional.

| Document | Content |
|---|---|
| [docs/USER_MANUAL.md](docs/USER_MANUAL.md) | How to use the program (Arabic) |
| [docs/DEVELOPER.md](docs/DEVELOPER.md) | Build, test, extend |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Design and the reasons behind it |
| [docs/DEVLOG.md](docs/DEVLOG.md) | Development log, including failures |
| [reports/VALIDATION_REPORT.md](reports/VALIDATION_REPORT.md) | Accuracy against exact and published results |
| [reports/BENCHMARK_REPORT.md](reports/BENCHMARK_REPORT.md) | Measured speed |
| [reports/HARDWARE_REPORT.md](reports/HARDWARE_REPORT.md) | The computer it was designed for |
