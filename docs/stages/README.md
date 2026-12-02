# Stage documents

Detailed notes for each stage, with every measured number, its conditions and caveats. For the in-class
version (commands to type, what to look at, checkpoints, discussion questions), see the session files
[ARTIFACT1.md](../../ARTIFACT1.md), [ARTIFACT2.md](../../ARTIFACT2.md) and [ARTIFACT3.md](../../ARTIFACT3.md).
For setup, see [SETUP.md](../SETUP.md).

| stage | backend / entry point | document | in-class tasks | figure |
|---|---|---|---|---|
| 0 Python loops | `--backend naive` (`src/hfperf/backends/naive/`) | no separate document; baseline data in [results/naive/naive_baseline.csv](../../results/naive/naive_baseline.csv) | [Session 1, Tasks 1–4](../../ARTIFACT1.md#task-1-start-the-slow-calculation) | [fig_stages](../figures/fig_stages.png) |
| 1 memory + algorithmic tricks | `--backend numpy`, `benchmarks/matmul/` | [stage1_memory.md](stage1_memory.md) | [Session 1, Tasks 5–7](../../ARTIFACT1.md#task-5-the-matrix-multiply-ladder-in-python), [Session 1, Tasks 8–9](../../ARTIFACT1.md#task-8-the-eri-ladder-in-numpy) | [fig_matmul_roofline](../figures/fig_matmul_roofline.png) |
| 2a C++ / pybind11 | `--backend cpp` | [stage2_cpp.md](stage2_cpp.md) | [Session 2, Tasks 1–4](../../ARTIFACT2.md#task-1-build-the-c-extension) | [fig_stages](../figures/fig_stages.png) |
| 2b Rust / PyO3 | `--backend rust` | [stage2_rust.md](stage2_rust.md) | [Session 2, Tasks 5–7](../../ARTIFACT2.md#task-5-build-the-rust-extension) | [fig_stages](../figures/fig_stages.png) |
| 3 profiling | `python -m hfperf.profiling`, `tools/bench_sweep.py` | [stage3_profiling.md](stage3_profiling.md) | [Session 2, Tasks 8–11](../../ARTIFACT2.md#task-8-kernel-timers-cpu-time-and-memory) | [fig_stages](../figures/fig_stages.png) (panel b) |
| 4a threads (OpenMP, Rayon) | `--backend cpp-omp`, `--backend rust-rayon`, `hfperf.parallel.scaling` | [stage4_threads.md](stage4_threads.md) | [Session 3, Tasks 1–7](../../ARTIFACT3.md#task-1-build-the-openmp-extension) | [fig_parallel](../figures/fig_parallel.png) |
| 4b MPI | `mpirun ... python -m hfperf.parallel.mpi_fock` | [stage4_mpi.md](stage4_mpi.md) | [Session 3, Task 8](../../ARTIFACT3.md#task-8-mpi-processes-that-share-nothing) | [fig_parallel](../figures/fig_parallel.png) |
| 5 GPU | `--backend gpu`, `ext/cuda/` | [stage5_gpu.md](stage5_gpu.md) | [Session 3, Tasks 9–11](../../ARTIFACT3.md#task-9-precision-fp64-fp32-and-mixed) | [fig_gpu](../figures/fig_gpu.png) |

## Figures

| figure | shows |
|---|---|
| [fig_stages.png](../figures/fig_stages.png) | (a) total SCF time vs basis size for every stage; (b) C₂H₄ time split per kernel (Amdahl) |
| [fig_matmul_roofline.png](../figures/fig_matmul_roofline.png) | matrix-multiply ladder (Python, C loop orders, BLAS) and the one-core roofline |
| [fig_parallel.png](../figures/fig_parallel.png) | (a) thread scaling of the benzene ERI (OpenMP static/dynamic, Rayon); (b) Python threads and processes; (c) MPI time split: compute / waiting / communication |
| [fig_gpu.png](../figures/fig_gpu.png) | (a) ERI time: 1 and 32 CPU cores vs A100 / L40S in FP64 and FP32; (b) energy error of FP64, FP32 and mixed precision |

## Data and instructor scripts

* Raw and tidy data: `results/memory/`, `results/cpp/`, `results/rust/`, `results/parallel/`, `results/gpu/`,
  `results/sweep/` (the unified Pete sweep, [sweep_pete_6226R.csv](../../results/sweep/sweep_pete_6226R.csv)).
* Pete (CPU) job scripts: [demo/pete/README.md](../../demo/pete/README.md). Sooner (GPU) job scripts:
  [demo/sooner/README.md](../../demo/sooner/README.md).
