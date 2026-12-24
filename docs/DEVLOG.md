# Development log

## 2026-12-24 - Phase 1

- Inspected hardware and tools (read-only).
- Wrote `bench/hwbench.cpp`. First build failed: `min` macro from windows.h; fixed with `/DNOMINMAX`.
- Ran the CPU, memory and OpenCL benchmark. Built-in result checks passed.
- Finding: 8 threads is slower than 4 on the 3D stencil. Default set to 4.
- Finding: the GPU has no fp64. CUDA and GPU PyTorch dropped.
- Dependency dry run on Python 3.13: all candidate packages resolve as prebuilt wheels (187 MB download). Nothing installed.

## 2026-12-24 - Phases 2 to 8

Built the C++ core, GPU kernels, scientific modules, job manager, interface, exports, tests and packaging.

Problems found by testing, and what was done:

- Channel flow missed the exact profile by 3.9e-4. The velocity readout added F/2 to distributions that already held a full F.
  Fixed; the error is now 3e-10.
- The reflection test failed because its time window closed before the reflected wave arrived. The test was corrected, not the limit.
- The first interface self-test reported success although the 3D view had failed. The 3D error was fixed and the self-test now
  fails on a missing 3D view and on any exception inside the interface.
- Undefined values (NaN) broke the results page. They now show as "n/a".
- The Poisson test problem was made of eigenvectors, so conjugate gradient stopped after about 2 iterations and its benchmark
  measured setup time. Replaced with a problem that needs about 250 iterations.
- The CPU flow solver was several times slower than memory allows. MSVC had not vectorized any loop inside the OpenMP region.
  Moving the loops to a separate function raised 3D speed from 48 to about 140 million cells per second (solid cells included) with unchanged results.
- Flow solver speed counted solid cells too. It now counts fluid cells only, which lowers the reported numbers.
- The self-test of the installed program failed although the source version passed: SciPy's Sobol data file was missing from the
  package. Added it. `vcomp140.dll` was missing too and would have failed on a computer without the Visual C++ runtime.
- On the build server, which has no graphics card, the installed self-test hung, most likely on an error dialog. The self-test now
  writes errors to its file, and the OpenGL check asks the driver directly.
- Earlier plan: 4 threads for grid solvers. The finished solvers are faster with 8, so the default changed.

Not done: MPI, CUDA, GPU PyTorch, fluid-structure interaction, turbulence, digital signing of the installer.
