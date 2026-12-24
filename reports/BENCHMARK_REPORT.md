# Benchmark report

Measured 2026-12-24 03:46 with normal background programs running.

| Item | Value |
|---|---|
| Windows | Windows-11-10.0.26300-SP0 |
| CPU | 11th Gen Intel(R) Core(TM) i7-1180G7 @ 1.30GHz |
| Cores / threads | 4 / 8 |
| Instruction sets | SSE4.2, AVX, AVX2, AVX-512F |
| RAM | 15.7 GB (7.9 GB available) |
| System disk | 237 GB (89 GB free) |
| OpenCL GPU | Intel(R) Iris(R) Xe Graphics |
| GPU compute units / clock | 96 / 1100 MHz |
| Memory visible to the GPU | 6.9 GB (largest buffer 3.5 GB) |
| GPU double precision | no |

## CPU

| Kernel | Unit | 1 thread | 2 threads | 4 threads | 8 threads | Best speedup |
|---|---|---|---|---|---|---|
| Peak FMA (fp64) | GFLOP/s | 51.2 | 89.6 | 143 | 218 | 4.26x |
| Memory triad | GB/s | 20.3 | 33.7 | 45 | 46.9 | 2.32x |
| 3D lattice Boltzmann (fp32) | MLUP/s | 30.3 | 53.6 | 60.8 | 98.8 | 3.26x |
| Conjugate gradient, 512k unknowns | GFLOP/s | 1.61 | 3.64 | 5.38 | 7.7 | 4.77x |
| 0D circulation ensemble | simulations/s | 153 | 279 | 467 | 857 | 5.59x |
| Monte Carlo, 6 dimensions | million/s | 25.4 | 33.1 | 63.3 | 121 | 4.78x |

## GPU (fp32)

| Kernel | Unit | GPU | vs best CPU result |
|---|---|---|---|
| 3D lattice Boltzmann (fp32) | MLUP/s | 336.6 | 3.4x |
| Monte Carlo, 6 dimensions | million/s | 2394 | 19.8x |

Triad reports the best of 8 repeats and lattice Boltzmann the best of 3; its rate counts fluid cells only. The other kernels are single runs, so expect variation of several percent with temperature and background load.
This is a personal computer. These results are not supercomputer-class.
