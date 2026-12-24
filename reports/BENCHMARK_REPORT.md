# Benchmark report

Measured 2026-12-24 03:38 with normal background programs running.

| Item | Value |
|---|---|
| Windows | Windows-11-10.0.26300-SP0 |
| CPU | 11th Gen Intel(R) Core(TM) i7-1180G7 @ 1.30GHz |
| Cores / threads | 4 / 8 |
| Instruction sets | SSE4.2, AVX, AVX2, AVX-512F |
| RAM | 15.7 GB (7.8 GB available) |
| System disk | 237 GB (89 GB free) |
| OpenCL GPU | Intel(R) Iris(R) Xe Graphics |
| GPU compute units / clock | 96 / 1100 MHz |
| Memory visible to the GPU | 6.9 GB (largest buffer 3.5 GB) |
| GPU double precision | no |

## CPU

| Kernel | Unit | 1 thread | 2 threads | 4 threads | 8 threads | Best speedup |
|---|---|---|---|---|---|---|
| Peak FMA (fp64) | GFLOP/s | 52.3 | 68.8 | 124 | 214 | 4.09x |
| Memory triad | GB/s | 17.1 | 30.9 | 35.1 | 47.1 | 2.75x |
| 3D lattice Boltzmann (fp32) | MLUP/s | 30.8 | 42.2 | 60.1 | 99.1 | 3.22x |
| Conjugate gradient, 512k unknowns | GFLOP/s | 2.47 | 3.31 | 5.53 | 7.66 | 3.10x |
| 0D circulation ensemble | simulations/s | 166 | 328 | 481 | 872 | 5.24x |
| Monte Carlo, 6 dimensions | million/s | 24.9 | 32.3 | 66.8 | 119 | 4.75x |

## GPU (fp32)

| Kernel | Unit | GPU | vs best CPU result |
|---|---|---|---|
| 3D lattice Boltzmann (fp32) | MLUP/s | 340.7 | 3.4x |
| Monte Carlo, 6 dimensions | million/s | 2354 | 19.9x |

Triad reports the best of 8 repeats and lattice Boltzmann the best of 3; its rate counts fluid cells only. The other kernels are single runs, so expect variation of several percent with temperature and background load.
This is a personal computer. These results are not supercomputer-class.
