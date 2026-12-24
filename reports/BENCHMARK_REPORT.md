# Benchmark report

Measured 2026-12-24 03:22 with normal background programs running.

| Item | Value |
|---|---|
| Windows | Windows-11-10.0.26300-SP0 |
| CPU | 11th Gen Intel(R) Core(TM) i7-1180G7 @ 1.30GHz |
| Cores / threads | 4 / 8 |
| Instruction sets | SSE4.2, AVX, AVX2, AVX-512F |
| RAM | 15.7 GB (7.6 GB available) |
| System disk | 237 GB (89 GB free) |
| OpenCL GPU | Intel(R) Iris(R) Xe Graphics |
| GPU compute units / clock | 96 / 1100 MHz |
| Memory visible to the GPU | 6.9 GB (largest buffer 3.5 GB) |
| GPU double precision | no |

## CPU

| Kernel | Unit | 1 thread | 2 threads | 4 threads | 8 threads | Best speedup |
|---|---|---|---|---|---|---|
| Peak FMA (fp64) | GFLOP/s | 50.2 | 88.7 | 132 | 219 | 4.35x |
| Memory triad | GB/s | 17.2 | 33.9 | 32 | 47.3 | 2.74x |
| 3D lattice Boltzmann (fp32) | MLUP/s | 41.5 | 76.4 | 89.2 | 134 | 3.23x |
| Conjugate gradient, 512k unknowns | GFLOP/s | 2.7 | 4.12 | 5.86 | 8.1 | 3.00x |
| 0D circulation ensemble | simulations/s | 168 | 279 | 503 | 872 | 5.19x |
| Monte Carlo, 6 dimensions | million/s | 23.4 | 40.4 | 67.6 | 118 | 5.04x |

## GPU (fp32)

| Kernel | Unit | GPU | vs best CPU result |
|---|---|---|---|
| 3D lattice Boltzmann (fp32) | MLUP/s | 463 | 3.5x |
| Monte Carlo, 6 dimensions | million/s | 2355 | 19.9x |

Triad reports the best of 8 repeats and lattice Boltzmann the best of 3. The other kernels are single runs, so expect variation of several percent with temperature and background load.
This is a personal computer. These results are not supercomputer-class.
