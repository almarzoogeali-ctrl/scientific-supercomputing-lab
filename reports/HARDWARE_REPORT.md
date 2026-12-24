# Hardware compatibility and performance report

Machine: dell7320. Measured 2026-12-24, on AC power, Windows "Balanced" plan, with normal
background applications running. Raw output: `reports/hwbench_raw.txt`.
Reproduce: `bench\build.cmd`, then `bench\hwbench.exe 60`.

## Detected

| Item | Value |
|---|---|
| OS | Windows 11 Pro 64-bit, build 26300 |
| CPU | Intel Core i7-1180G7, 4 cores / 8 threads, 12 MB L3 |
| Instruction sets | SSE4.2, AVX, AVX2, AVX-512F |
| RAM | 16 GB LPDDR4X-4267; 7.4 GB free at inspection |
| GPU | Intel Iris Xe (integrated), 96 EU, driver 32.0.101.7088 |
| GPU memory | No dedicated VRAM. Shares system RAM: 7.1 GB visible, 3.5 GB max per buffer |
| GPU precision | fp32 and fp16. **No fp64** |
| GPU runtimes present | OpenCL 3.0, Level Zero, Vulkan, DirectML, D3D12 |
| CUDA | Not possible (no NVIDIA GPU) |
| Disk | 256 GB NVMe SSD, 90 GB free |
| C++ | MSVC 14.44 (VS Build Tools 2022) and its bundled CMake; Windows SDK 26100 |
| Python | 3.13.17 (default), 3.11 |
| Scientific libraries | None installed in either Python |
| MPI, installer tools | Not installed |

## Measured

| Test | 1 thread | 2 | 4 | 8 |
|---|---|---|---|---|
| AVX2 FMA peak, fp64 GFLOP/s | 65.9 | 115.0 | 192.1 | 225.7 |
| AVX-512 FMA peak, fp64 GFLOP/s | 68.5 | 118.0 | 199.8 | 215.7 |
| Memory triad, GB/s | 25.7 | 42.7 | 43.9 | 44.6 |
| 3D Jacobi 256^3, fp64 MLUP/s | 859 | 1237 | 2329 | 2065 |

Parallel Jacobi output was bit-identical to serial at every thread count.

| GPU test | Result |
|---|---|
| fp32 multiply-add peak | 1529 GFLOP/s |
| fp32 memory triad | 59.3 GB/s |

Sustained load (4 threads, AVX2, 60 s): mean 169 GFLOP/s, range 160-184.
That is 12% below the 1.5 s burst value of 192.

Limits of these numbers: triad and Jacobi report the best of 8 and 10 repeats; the FMA values are
single 1.5 s windows and vary with temperature. FMA peak is a ceiling, not solver speed.
Runs longer than 60 s were not tested.

## What this means

1. **Memory bandwidth is the bottleneck.** Triad is saturated at 2 threads, and 8 threads slowed this simple
   Jacobi kernel by 11%. The finished solvers do more arithmetic per byte and run fastest with 8 threads
   (see `BENCHMARK_REPORT.md`), so 8 is the default.
2. **AVX-512 gives no useful gain here** (within about 5% of AVX2). The core will target AVX2.
3. **The GPU is useful for fp32 work only.** Its triad is 1.3x the CPU's, since both share the
   same RAM. Larger gains are possible only in compute-bound work such as Monte Carlo.
4. **RAM limits 3D problem size.** Budget about 4 GB per simulation.

This is a thin laptop. It is not supercomputer-class.

## Realistic workload (estimates, not measurements)

| Workload | Expectation |
|---|---|
| 0D circulation, parameter estimation, Sobol / Monte Carlo | Well suited |
| 1D vascular networks | Well suited |
| 2D CFD and 2D FEM | Well suited |
| 3D lattice Boltzmann CFD, fp32 | Memory for about 28 M cells in 4 GB. Bandwidth ceiling about 390 MLUP/s on GPU; real speed will be lower |
| 3D FEM | Moderate meshes, iterative solvers only |
| Patient-scale 3D fluid-structure interaction, turbulent DNS | Not feasible |
| Training large neural networks | Not feasible |
