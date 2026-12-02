# Stage 3 — Where does the time (and memory) go?

Every earlier stage made something faster. This stage makes the *measurement* automatic, so that each
optimization decision is made from data, not from intuition. All tools below work on a laptop
(macOS / Linux / WSL); hardware counters (`perf`) are Linux-only.

## 1. Built-in kernel timers (zero setup)

Every kernel call in `scf.py` is wrapped in `hfperf.timing.timer(...)`, which records **wall time**,
**CPU time** (summed over all threads of the process) and, optionally, the **Python-heap peak**.

```bash
python -m hfperf.profiling h2o --backend numpy                 # wall + CPU per kernel, peak RSS
python -m hfperf.profiling h2o --backend numpy --mode memory   # + tracemalloc peak per kernel
python -m hfperf.profiling h2  --backend naive --mode cprofile # + 25 most expensive Python functions
python -m hfperf.profiling benzene --backend cpp-omp --out rec.json   # full JSON record
```

How to read the table:

| column | meaning | what to look for |
|---|---|---|
| `wall s`, `share` | elapsed time per kernel, fraction of the total | the kernel to optimize next is the one with the largest share (Amdahl) |
| `cpu/wall` | effective parallelism | ≈1 single-threaded; ≈T when T cores are busy; >1 for a "single-core" NumPy run means BLAS is threading behind your back — pin it with `OPENBLAS_NUM_THREADS=1` |
| `peak MB` (memory mode) | largest Python-heap growth inside the kernel | the N⁴ ERI tensor: 19 bf → 1 MB, 102 bf → 0.87 GB, 166 bf → 6.1 GB |
| `peak RSS` (header) | whole-process peak resident memory, including C++/Rust allocations | tracemalloc cannot see memory allocated by compiled extensions; RSS can |

`--mode memory` slows Python code 2–4× (every allocation is traced): never take timings from it.

## 2. Sweeps: many runs, one tidy table

```bash
python tools/bench_sweep.py tools/sweeps/local_demo.json --out results/my_laptop
```

Each run is a fresh process with thread counts pinned (`OMP_NUM_THREADS`, `RAYON_NUM_THREADS`, BLAS),
and `results/my_laptop/sweep.csv` has one row per (run × kernel): wall, CPU, peak memory, energy error
versus PySCF, CPU model and node. Spec files for the reference runs are in `tools/sweeps/`.

## 3. Line-level and native profilers

| tool | install | command | answers |
|---|---|---|---|
| `cProfile` (stdlib) | — | `--mode cprofile` above | which *Python functions* take the time (call counts expose recursion: the naive `hermite_E`) |
| `line_profiler` | `pip install line_profiler` | add `@profile` to a function, then `kernprof -lv -m hfperf h2` | which *lines* inside a hot function |
| `scalene` | `pip install scalene` | `scalene --cli -m hfperf h2o --backend numpy` | per line: Python vs native time **and** memory — separates interpreter overhead from NumPy/BLAS time |
| `py-spy` | `pip install py-spy` | `py-spy record -o flame.svg -- python -m hfperf h2o` (`--native` on Linux to see C++/Rust frames) | flame graph of a running program, no code changes; works on the compiled backends too |
| `perf stat` (Linux) | distro package | `tools/perf_stat.sh benzene cpp out.csv` | cycles, instructions (IPC), cache and LLC misses — the hardware view of "memory-bound" |

## 4. Reference measurements (Pete, Xeon Gold 6226R, one core per stage)

| stage (backend) | cores | H2O total s | C2H4 total s | benzene total s | C2H4 time split ERI / JK / S,T,V / diag / matmul (%) | benzene peak RSS (MB) |
|---|---|---|---|---|---|---|
| 0 Python loops (`naive`) | 1 | 154 | 3258* | not run | 99 / 0 / 0 / 0 / 0 | – |
| 1 NumPy + tricks (`numpy`) | 1 | 0.36 | 3.3 | 111 | 96 / 1 / 3 / 0 / 0 | 885 |
| 2 C++, same algorithm as stage 0 (`cpp --opt eri_algorithm=naive`) | 1 | 4.17 | 70.3 | not run | 93 / 0 / 1 / 4 / 1 | – |
| 2 C++ ERI + J/K only (`cpp`) | 1 | 0.659 | 5.65 | 151 | 13 / 0 / 19 / 50 / 17 | 853 |
| 2 Rust ERI + J/K only (`rust --opt linalg=naive --opt onee=naive`) | 1 | 0.99 | 6.88 | 207 | 25 / 0 / 15 / 44 / 15 | 851 |
| 2 Rust + LAPACK (`rust`) | 1 | 0.116 | 1.74 | 92.5 | 97 / 1 / 1 / 0 / 0 | 851 |
| 4 C++ OpenMP (`cpp-omp`) | 32 | 0.075 | 0.226 | 2.83 | 31 / 2 / 62 / 2 / 0 | 996 |
| 4 Rust Rayon (`rust-rayon`) | 32 | 0.0287 | 0.15 | 3.95 | 70 / 3 / 18 / 3 / 1 | 959 |

\* stage-0 C2H4 comes from an earlier single run on the same CPU model (results/naive/naive_baseline.csv); the sweep skipped it (54 min).
All 318 sweep runs reproduce the PySCF energies within 4.9e-12 Eh. Single runs; up to 8 runs shared a node (one per core), so
expect ~10-15 % noise. Raw data: [results/sweep/sweep_pete_6226R.csv](../../results/sweep/sweep_pete_6226R.csv).

What the table teaches:
1. **Amdahl.** Compiling only the ERI (stage 2, C++) moves the bottleneck: for C2H4 the hand-written Jacobi diagonalization becomes 50 % of the time, matrix multiply 17 %, and the ERI only 13 %. Swapping in LAPACK (`rust` row) removes it again.
2. **Memory, not FLOPs, limits big runs.** The full ERI tensor of benzene needs ~0.85 GB of RSS and naphthalene ~6 GB, whatever the language.
3. **Threads expose the next serial part.** At 32 cores the one-electron integrals (still single-threaded Python/NumPy) take ~60 % of the C2H4 time.

### Hardware counters (`perf stat`, user space, one run each)

| run | IPC | L1d miss % | LLC miss % | LLC misses (M) |
|---|---|---|---|---|
| benzene_numpy | 1.56 | 4.96 | 79.7 | 190.9 |
| benzene_rust | 3.08 | 0.19 | 9.6 | 1.8 |
| c2h4_cpp | 2.67 | 0.28 | 13.2 | 0.2 |
| c2h4_cpp_naive | 2.24 | 0.05 | 13.1 | 0.2 |
| benzene_cppomp_t1 | 2.36 | 0.81 | 2.2 | 0.7 |
| benzene_cppomp_t32 | 2.16 | 0.82 | 3.2 | 1.2 |

The NumPy ERI streams large temporary arrays through memory (IPC 1.6, 191 M last-level-cache misses for benzene);
the compiled Rust loop keeps its working set in L1 (IPC 3.1, 1.8 M LLC misses) for the same integrals.
`cpp_naive` vs `cpp` on C2H4 executes ~12x more cycles at similar IPC: the speed-up of shell-pair reuse is fewer instructions, not better hardware use.

