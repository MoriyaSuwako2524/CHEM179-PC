# Stage 4a — Shared-memory threads: OpenMP (C++), Rayon (Rust), and Python processes as the counterexample

**What changes:** nothing in the physics. The stage-2 kernels (sym8 + Schwarz screening + primitive-pair reuse) are
run by several threads at once. The unit of work is one **unique pair row** `ij`, i.e. all quartets `(ij|kl)` with
`kl ≤ ij`. This stage makes three things measurable:

1. **Load balance.** Row `ij` holds `ij + 1` quartets, so rows get longer as `ij` grows. Giving each thread one
   contiguous block of rows (`schedule(static)`) leaves the last thread with about twice the average work. Handing
   rows out on demand (`schedule(dynamic)`, Rayon work stealing) avoids this.
2. **Write conflicts.** The ERI-tensor kernel has none: each unique quartet writes its own 8 tensor elements.
   A **direct** Fock build (no stored tensor) is different. Thousands of quartets add into the same `J[i,j]` and
   `K[i,k]`. There are two ways to handle this. Either every thread accumulates into private copies of J and K that
   are summed once at the end (a **reduction**), or every single addition is made **atomic**.
3. **Amdahl's law.** Whatever stays serial (allocating and zeroing the tensor, pair setup, the N×N linear algebra,
   Python glue) caps the speedup: `T(p) = T₁ (s + (1−s)/p)`, so `S(p) → 1/s`.

| file | role |
|---|---|
| `ext/cpp/hfcpp.cpp` (section `par`) | `eri_sym8_par` (OpenMP over rows, `schedule(runtime)`, per-thread busy times), `jk_par`, class `DirectJK` (private vs atomic J/K, optional row subset + value cache) |
| `ext/cpp/build.py --openmp` | builds `_hfcpp_omp` with `-fopenmp` (Linux) or Apple clang + brew libomp (macOS; written, **not tested**) |
| `ext/rust/src/par.rs` | Rayon versions: `eri_sym8_par` (work stealing or fixed blocks), `jk_par`, `DirectCore` (fold/reduce vs atomics) |
| `src/hfperf/backends/cpp/backend.py` | `CppOmpBackend` (`--backend cpp-omp`; one-electron integrals and linear algebra from stage 1 unless `rest=naive`) |
| `src/hfperf/backends/rust/backend.py` | `RustRayonBackend` (`--backend rust-rayon`) |
| `src/hfperf/parallel/scaling.py` | strong-scaling driver: speedup, efficiency, Amdahl fit, per-thread busy times |
| `src/hfperf/parallel/mp_eri.py` | the Python `multiprocessing` / thread-pool counterexample |
| `tests/test_parallel.py` | every variant vs reference tensor / J,K / energy (< 1e-8 Eh) |
| `results/parallel/` | raw JSON (`raw/`), CSV tables, `collect.py` |
| `demo/pete/*.sbatch` | the instructor runs (1–32 threads on one node) |

## The code changes in brief

**C++ / OpenMP.** The ERI loop gets one pragma. Scratch space becomes thread-private simply because it is declared
inside the parallel region:

```cpp
#pragma omp parallel num_threads(nt) reduction(+ : computed, screened)
{
    Scratch s;                                   // one per thread
#pragma omp for schedule(runtime) nowait         // static | dynamic | guided, chosen at run time
    for (int64_t ij = 0; ij < npair; ++ij)
        for (int64_t kl = 0; kl <= ij; ++kl) { ... G[8 symmetric positions] = quartet(pairs[ij], pairs[kl], s); }
    busy[omp_get_thread_num()] = wtime() - t_start;    // when did THIS thread run out of work?
}
```

**Direct J/K.** `DirectJK::build` resolves the write conflict in one of two ways, selected by `mode="private"` or
`mode="atomic"`:

```cpp
// private: each thread owns Jp, Kp (N x N); they are added up once at the end
Jp[i*n+j] += D[k*n+l] * w;  ...
#pragma omp critical
for (a = 0; a < nn; ++a) { Jt[a] += Jp[a]; Kt[a] += Kp[a]; }

// atomic: one shared J, K; every update is a hardware atomic read-modify-write
#pragma omp atomic
Jt[i*n+j] += D[k*n+l] * w;
```

With symmetric D, `w = (ij|kl)·deg`, where `deg = (i==j?1:2)(k==l?1:2)(ij==kl?1:2)`. The final results are
`J = (Jt+Jtᵀ)/4` and `K = (Kt+Ktᵀ)/8`.

**Rust / Rayon.** Safe Rust does not let two threads write into one `Vec` through shared references, and a unique
quartet writes 8 scattered tensor elements. The parallel ERI is therefore split into two phases, each of which the
compiler can verify is race-free:

1. Every row `ij` fills **its own** `&mut` slice of a packed triangle. The buffer is cut into rows with `split_at_mut`.
2. Every slab `G[i,j,:,:]` then gathers its values from the triangle.

Work stealing comes for free:

```rust
rows.into_par_iter().enumerate()
    .map_init(|| Work::new(lw), |w, (ij, row)| row_kernel(ij, row, &pairs, &data, &qs, screen, w))
    .reduce(|| (0, 0), add2);
```

The direct J/K uses `fold` (thread-private accumulators) followed by `reduce`. The alternative is `AtomicU64` with a
compare-and-swap loop, because Rust has no atomic `f64`.

## Commands (laptop: macOS or Linux; Windows via WSL)

```bash
# build (once)
python ext/cpp/build.py --openmp                          # Linux / WSL: g++ -fopenmp
brew install libomp && python ext/cpp/build.py --openmp   # macOS, Apple clang (untested by the authors)
cd ext/rust && maturin develop --release && cd ../..      # Rayon needs nothing extra on any OS
python -m pytest -q tests/test_parallel.py

# how many cores do I have?
python -c "import os; print(os.cpu_count())"              # logical CPUs
sysctl -n hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu   # macOS (Apple Silicon): P-cores, E-cores
lscpu | grep -E 'Model name|Core|Thread|Socket|NUMA'       # Linux

# strong scaling of the ERI tensor (C2H4: seconds; benzene: ~40 s at 1 thread on a 2.1 GHz Xeon core)
python -m hfperf.parallel.scaling eri c2h4    --backend cpp-omp    --threads 1 2 4 8
python -m hfperf.parallel.scaling eri benzene --backend cpp-omp    --threads 1 2 4 8
python -m hfperf.parallel.scaling eri benzene --backend cpp-omp    --threads 1 2 4 8 --opt schedule=static --opt chunk=0
python -m hfperf.parallel.scaling eri benzene --backend rust-rayon --threads 1 2 4 8
python -m hfperf.parallel.scaling eri benzene --backend rust-rayon --threads 1 2 4 8 --opt mode=block

# direct Fock build: thread-private accumulation vs atomics (store=true adds the cached, semi-direct build)
python -m hfperf.parallel.scaling fock benzene --backend cpp-omp --threads 1 2 4 8 --opt accumulate=private --opt store=true
python -m hfperf.parallel.scaling fock benzene --backend cpp-omp --threads 1 2 4 8 --opt accumulate=atomic  --opt store=true

# whole SCF through the normal CLI (OMP_NUM_THREADS / RAYON_NUM_THREADS are honoured when threads=0)
OMP_NUM_THREADS=4 python -m hfperf benzene --backend cpp-omp
python -m hfperf benzene --backend rust-rayon --opt threads=4
python -m hfperf benzene --backend cpp-omp --opt threads=4 --opt fock=direct
python -m hfperf.parallel.scaling scf benzene --backend cpp-omp --threads 1 4 --opt rest=naive   # Amdahl demo

# the Python counterexample
python -m hfperf.parallel.mp_eri c2h4 --kind serial
python -m hfperf.parallel.mp_eri c2h4 --kind thread  --workers 1 2 4
python -m hfperf.parallel.mp_eri c2h4 --kind process --workers 1 2 4 8      # macOS default start method = spawn
python -m hfperf.parallel.mp_eri c2h4 --kind process --workers 1 2 4 8 --start-method fork   # Linux default
```

Add `--json out.json` to any `scaling` or `mp_eri` command to keep the numbers, including the per-thread busy times.

### P-cores and E-cores (Apple Silicon; Intel 12th generation and later)

Laptop cores are not all equal. An M-series MacBook Air has 4 performance (P) and 4 efficiency (E) cores. An E-core
runs this kernel at very roughly half to two thirds of a P-core's speed (this was not measured here). Intel hybrid
laptops (e.g. 6P + 8E) are similar, and their P-cores also have 2 hyperthreads each. What to expect:

* Speedup is close to linear up to the number of P-cores and then flattens: each additional E-core adds only part
  of a P-core.
* With `schedule(static)` (equal blocks of rows) the threads that land on E-cores finish last and everyone waits for
  them, so imbalance from slow *hardware* adds to the imbalance from unequal rows. `dynamic` scheduling and Rayon
  work stealing adapt automatically: the fast cores simply take more rows.
* On a hybrid CPU, efficiency `S(p)/p` is therefore not a clean measure. Compare against `p_eff ≈ n_P + ½·n_E`
  instead.
* Hyperthreads (two logical CPUs per core) share one core's arithmetic units. For this arithmetic-bound kernel,
  expect only a few tens of percent from the second thread of a core, not 2×.
* macOS has no API for pinning threads to cores, and `OMP_PROC_BIND` has no effect there. Keep the laptop on the
  charger: on battery the OS prefers E-cores and lowers clock speeds.
* One core working alone turbo-boosts higher than when all cores are busy (the same is true on Pete, see below). T(1)
  is therefore a slightly favourable baseline, and every parallel efficiency is a little pessimistic.

## Measured results

All numbers come from Pete (OSU), partition `skylake`: one node with **2 × Intel Xeon Gold 6130F (16 cores each,
2.1 GHz base, no hyperthreading, 2 NUMA domains)**, a whole node per job, g++ 11.2 `-O3 -march=native -fopenmp`, and
Rust 1.x with Rayon 1.10 (release, LTO). Each value is a single run (the small molecules: best of 3). Raw data are in
`results/parallel/raw/*.json`, tables in `results/parallel/*.csv`, and `results/parallel/collect.py` regenerates
them. Speedup S = T(1)/T(p), efficiency E = S/p, imbalance = max/mean of the per-thread busy times.

### 1. ERI tensor, benzene (N = 102), wall time in seconds

| variant | T=1 | T=2 | T=4 | T=8 | T=16 | T=32 | S(32) | E(32) | imbalance(32) |
|---|---|---|---|---|---|---|---|---|---|
| C++ OpenMP `dynamic,1` | 40.6 | 21 | 10.7 | 5.61 | 3.12 | 1.92 | 21.1 | 0.66 | 1.00 |
| C++ OpenMP `guided` | 41 | 20.2 | 10.5 | 5.63 | 3.11 | 1.99 | 20.6 | 0.64 | 1.03 |
| C++ OpenMP `static,1` (round robin) | 40.9 | 21.4 | 11.1 | 5.88 | 3.35 | 2.09 | 19.6 | 0.61 | 1.10 |
| C++ OpenMP `static` (blocks) | 40.7 | 27.6 | 15.5 | 8.57 | 5.32 | 3.52 | 11.6 | 0.36 | 2.05 |
| Rust Rayon work stealing | 97.2 | 47 | 23.5 | 12.3 | 6.54 | 3.9 | 24.9 | 0.78 | 1.01 |
| Rust Rayon fixed blocks | 88.2 | 61.9 | 33.8 | 19.4 | 11.3 | 8.39 | 10.5 | 0.33 | 2.33 |

* **Scheduling is the whole story for load balance.** Contiguous blocks (`static`, Rayon `block`) reach only 10.5–11.6× on
  32 threads. The measured imbalance of 2.05 (C++) and 2.33 (Rust) is close to the value 2 expected for a triangular
  loop: the thread holding the last rows does almost twice the average work. Round robin (`static,1`), `guided`,
  `dynamic` and work stealing are all within 10 % of perfect balance.
* **Even balanced runs reach only 61–78 % efficiency at 32 threads** (C++ `dynamic` 0.66, `guided` 0.64,
  `static,1` 0.61; Rust stealing 0.78). The C++ quartet loop by itself (`loop_s` in
  `threads_eri.csv`) takes 1.70 s on 32 threads, an efficiency of 0.74. The other 0.22 s is serial: allocating and
  zeroing the 0.87 GB tensor and the Python-side setup. The remaining loss inside the loop is consistent with
  **turbo**. A Gold 6130 runs one busy core at up to 3.7 GHz but all 32 cores (AVX-512 code) at a much lower clock.
  This is an interpretation; clock frequencies were not recorded.
* The ERI is **bitwise identical** for every thread count and schedule (checked with a hash of the whole tensor),
  because no floating-point sum is ever split between threads.
* Rust is ~2.3× slower per core than C++ here, because the parallel Rust kernel is the bounds-checked one (see
  stage 2b). Its scaling is slightly *better* (E = 0.78), partly because its larger serial work hides the fixed
  overheads. Rust T=1 varied by 10 % between two runs (97.2 s and 88.2 s), which is about the run-to-run noise of a
  single-core run.

### 2. ERI tensor, naphthalene (N = 166, 6.1 GB tensor), wall time in seconds

| variant | T=1 | T=2 | T=4 | T=8 | T=16 | T=32 | S(32) | E(32) |
|---|---|---|---|---|---|---|---|---|
| C++ OpenMP `dynamic` | 198 | 109 | 55.4 | 29.5 | 16.3 | 10 | 19.7 | 0.62 |
| Rust Rayon work stealing | 529 | 267 | 148 | 68.2 | 34.6 | 21.3 | 24.9 | 0.78 |

### 3. Thread placement (C++ `dynamic`, benzene ERI, seconds)

| threads | default (unbound) | `OMP_PROC_BIND=close OMP_PLACES=cores` | `OMP_PROC_BIND=spread OMP_PLACES=cores` |
|---|---|---|---|
| 8 | 5.61 | 6.12 | 5.81 |
| 16 | 3.12 | 3.40 | 3.12 |
| 32 | 1.92 | 1.91 | 1.92 |

Pinning changes little for this compute-bound kernel. `spread` (alternating between the two sockets) is 5–8 % faster
than `close` at 8–16 threads, because it uses both sockets' L3 caches and memory controllers. At 32 threads every core
is busy and all three variants are identical.

### 4. J/K from the stored tensor, benzene (memory-bandwidth bound), milliseconds per call

| kernel | T=1 | T=2 | T=4 | T=8 | T=16 | T=32 | S(32) |
|---|---|---|---|---|---|---|---|
| C++ OpenMP (rows i, static) | 136.5 | 81.0 | 46.8 | 27.1 | 16.0 | 22.7 | 6.0 |
| Rust Rayon (rows i, stealing) | 189.6 | 100.9 | 51.1 | 30.6 | 18.5 | 13.6 | 13.9 |


This loop does one multiply-add per 8-byte load, so it is limited by memory bandwidth, not by cores. The C++ version
peaks at 16 threads (8.6×) and becomes *slower* at 32. The Rust version keeps improving to 13.9×. The most likely
reason is **NUMA first touch**: the C++ wrapper zero-fills the tensor on one thread, so all its pages sit in socket 0's
memory and threads on socket 1 must read across the inter-socket link. Rust allocates the tensor zeroed by the OS
(calloc) and its pages are first touched by the parallel gather, so they are spread over both sockets. This
explanation is consistent with the data but was not verified with `numastat`.

### 5. Integral-direct J/K: private accumulation vs atomics (benzene, one Fock build, seconds)

| build | T=1 | T=2 | T=4 | T=8 | T=16 | T=32 | S(32) | max abs ΔK vs tensor |
|---|---|---|---|---|---|---|---|---|
| C++ thread-private + reduction | 35.6 | 18.5 | 9.45 | 5.04 | 2.76 | 1.6 | 22.2 | 6e-14 |
| C++ `omp atomic` | 35.8 | 19.3 | 10.2 | 5.55 | 3.1 | 1.85 | 19.3 | 6e-14 |
| Rust `fold` + `reduce` | 87.3 | 45.5 | 23.1 | 12 | 6.52 | 3.86 | 22.6 | 2e-14 |
| Rust `AtomicU64` CAS | 90.5 | 47.4 | 23.9 | 12.6 | 6.72 | 4 | 22.6 | 6e-14 |


When each quartet is *computed* inside the build, there are ~13.6 million quartets and each scatters only 6 updates.
The arithmetic dominates, so atomics cost little: 1.85 s vs 1.60 s at 32 threads in C++, and no measurable difference
in Rust, where the compare-and-swap loop rarely retries. Naphthalene (C++ private): 196.7 s →
7.97 s on 32 threads (S = 24.7).

**Semi-direct build (integrals cached after the first build), milliseconds:**

| accumulation | T=1 | T=2 | T=4 | T=8 | T=16 | T=32 |
|---|---|---|---|---|---|---|
| thread-private + reduction | 41.5 | 24.6 | 12.1 | 7.2 | 5.8 | 5.8 |
| `omp atomic` | 285.9 | 1039.6 | 1055.4 | 894.4 | 691.5 | 548.9 |


Once the integrals are cached, a build is nothing but the scatter-adds, and the two strategies diverge completely:

* Even on **one** thread, atomics are 7× slower than plain adds (286 ms vs 42 ms): a `lock`-prefixed instruction
  cannot be pipelined or kept in registers.
* With 2 threads the atomic build becomes 3.6× **slower** than with 1 thread. Different cores keep fighting over the
  same cache lines of J and K, so the lines bounce between cores and sockets ("cache-line ping-pong").
* Private accumulation scales to 5.8 ms (7×). It stops improving at 16 threads, where the time to sum the private
  N×N matrices becomes comparable to the work itself.

### 6. Whole SCF, benzene (12 iterations; one-electron integrals and linear algebra from NumPy/LAPACK)

| backend | T | SCF wall (s) | ERI (s) | J/K total (s) | rest (s) | speedup | abs. error vs reference (Eh) |
|---|---|---|---|---|---|---|---|
| C++ OpenMP | 1 | 43.31 | 40.52 | 1.692 | 1.10 | 1.00 | 2.7e-12 |
| C++ OpenMP | 2 | 22.19 | 20.65 | 0.934 | 0.60 | 1.95 | 2.7e-12 |
| C++ OpenMP | 4 | 11.67 | 10.52 | 0.544 | 0.61 | 3.71 | 2.7e-12 |
| C++ OpenMP | 8 | 6.47 | 5.56 | 0.293 | 0.62 | 6.69 | 2.7e-12 |
| C++ OpenMP | 16 | 3.96 | 3.12 | 0.179 | 0.66 | 10.95 | 2.7e-12 |
| C++ OpenMP | 32 | 2.87 | 1.94 | 0.159 | 0.78 | 15.07 | 2.7e-12 |
| Rust Rayon | 1 | 98.60 | 96.16 | 1.999 | 0.44 | 1.00 | 2.8e-12 |
| Rust Rayon | 2 | 47.79 | 46.16 | 1.142 | 0.49 | 2.06 | 2.8e-12 |
| Rust Rayon | 4 | 24.52 | 23.57 | 0.669 | 0.28 | 4.02 | 2.8e-12 |
| Rust Rayon | 8 | 13.04 | 12.18 | 0.376 | 0.49 | 7.56 | 2.8e-12 |
| Rust Rayon | 16 | 7.26 | 6.52 | 0.254 | 0.49 | 13.57 | 2.8e-12 |
| Rust Rayon | 32 | 4.54 | 3.93 | 0.153 | 0.46 | 21.70 | 2.8e-12 |


The whole SCF scales worse than its ERI. At 32 threads the "rest" (one-electron integrals, diagonalizations, DIIS,
Python glue; ~0.6–0.8 s, serial) is as large as half of the ERI time. The Amdahl fit for the total gives
s = 0.036 (C++), i.e. at most
~28× however many cores are
added. Naphthalene at 32 threads: tensor SCF 13.2 s (C++) /
22.5 s (Rust). Direct SCF takes 127.8 s:
it recomputes the integrals in each of 16 builds, but needs no 6.1 GB tensor.

**Amdahl in its plainest form:** the same threaded ERI and J/K, but the rest of the SCF in stage-0 Python
(`--opt rest=naive`):

| rest = stage-0 Python | T=1 | 145.1 s (ERI 37.1, J/K 1.52, rest 106.4) |
|---|---|---|
| | T=32 | 108.8 s (ERI 2.02, J/K 0.22, rest 106.6) → speedup 1.33 |

The ERI part became 18× faster, but 106 s of serial Python remained, so the total improved by only 1.33×.

### 7. Molecule size at fixed thread counts (C++ `dynamic`)

| molecule | N | ERI T=1 (ms) | ERI T=32 (ms) | ERI S(32) | SCF T=1 (s) | SCF T=4 (s) | SCF T=32 (s) | SCF S(32) |
|---|---|---|---|---|---|---|---|---|
| h2o | 19 | 72.1 | 5.8 | 12.4 | 0.161 | 0.084 | 0.066 | 2.5 |
| nh3 | 21 | 106.8 | 8.7 | 12.2 | 0.245 | 0.114 | 0.087 | 2.8 |
| ch4 | 23 | 152.8 | 11.3 | 13.6 | 0.305 | 0.147 | 0.105 | 2.9 |
| c2h4 | 38 | 710.1 | 46.2 | 15.4 | 1.250 | 0.446 | 0.193 | 6.5 |
| benzene | 102 | 40601.7 | 1920.6 | 21.1 | 43.312 | 11.673 | 2.875 | 15.1 |
| naphthalene | 166 | 197,654 | 10,019 | 19.7 | – | – | 13.2 | – |


Small molecules have too little work per thread. An H₂O ERI takes 72 ms in total, so 32 threads each get ~2 ms of
work and thread start-up plus imbalance (1.36 at 32 threads) dominate. Their whole SCF barely speeds up at all,
because there the serial rest is larger than the ERI.

### 8. Amdahl fits (all strong-scaling series of benzene / naphthalene)

| series | molecule | S(32) measured | serial fraction s (fit) | 1/s | Karp–Flatt e(32) | fit rms rel. residual |
|---|---|---|---|---|---|---|
| eri cpp_dynamic | benzene | 21.1 | 0.0160 | 62 | 0.0166 | 0.009 |
| eri cpp_guided | benzene | 20.6 | 0.0181 | 55 | 0.0178 | 0.015 |
| eri cpp_static | benzene | 11.6 | 0.0491 | 20 | 0.0570 | 0.101 |
| eri cpp_static1 | benzene | 19.6 | 0.0197 | 51 | 0.0204 | 0.008 |
| eri rust_block | benzene | 10.5 | 0.0544 | 18 | 0.0659 | 0.104 |
| eri rust_steal | benzene | 24.9 | 0.0100 | 100 | 0.0091 | 0.023 |
| eri cpp_dynamic | naphthalene | 19.7 | 0.0178 | 56 | 0.0201 | 0.026 |
| eri rust_steal | naphthalene | 24.9 | 0.0073 | 138 | 0.0092 | 0.049 |
| fock cpp_atomic | benzene | 19.3 | 0.0197 | 51 | 0.0211 | 0.029 |
| fock cpp_private | benzene | 22.2 | 0.0138 | 72 | 0.0143 | 0.012 |
| fock rust_atomic | benzene | 22.6 | 0.0124 | 81 | 0.0134 | 0.012 |
| fock rust_fold | benzene | 22.6 | 0.0126 | 79 | 0.0134 | 0.010 |
| fock cpp_private | naphthalene | 24.7 | 0.0102 | 98 | 0.0095 | 0.012 |
| fockstore cpp_atomic | benzene | 20.2 | 0.0190 | 53 | 0.0188 | 0.016 |
| fockstore cpp_private | benzene | 22.9 | 0.0133 | 75 | 0.0128 | 0.013 |
| jk cpp | benzene | 6.0 | 0.0842 | 12 | 0.1394 | 0.163 |
| jk rust | benzene | 13.9 | 0.0410 | 24 | 0.0420 | 0.023 |
| scf cpp | benzene | 15.1 | 0.0356 | 28 | 0.0363 | 0.022 |
| scf:ERI cpp | benzene | 20.9 | 0.0170 | 59 | 0.0172 | 0.010 |
| scf:JK cpp | benzene | 10.7 | 0.0546 | 18 | 0.0645 | 0.062 |
| scf rust | benzene | 21.7 | 0.0164 | 61 | 0.0153 | 0.020 |
| scf:ERI rust | benzene | 24.5 | 0.0108 | 92 | 0.0099 | 0.024 |
| scf:JK rust | benzene | 13.1 | 0.0460 | 22 | 0.0468 | 0.071 |


How to read the table: `s` is the serial fraction that best explains the whole curve, and Karp–Flatt `e(32)` is the
serial fraction implied by the 32-thread point alone. For the balanced ERI runs both are 1–2 %, which would allow
50–100× in the limit of infinitely many cores. For the block-scheduled runs `s ≈ 5 %` and the fit is poor (10 % rms
residual). Load imbalance is not a fixed serial part; it behaves like one that grows with p. J/K from the tensor
(memory bound) has the largest apparent serial fraction (4–8 %).

### 9. The counterexample: parallel Python (stage-1 NumPy ERI, R5)

| molecule | kind | start | workers | total (s) | pool start (s) | map (s) | serial scatter (s) | sum of task times (s) | results pickled (MB) |
|---|---|---|---|---|---|---|---|---|---|
| benzene | process | fork | 8 | 21.50 | 0.06 | 15.51 | 5.41 | 120.84 | 114.9 |
| benzene | process | fork | 32 | 12.15 | 0.15 | 6.30 | 5.42 | 191.62 | 114.9 |
| c2h4 | process | fork | 1 | 4.21 | 0.03 | 3.74 | 0.32 | 3.64 | 2.5 |
| c2h4 | process | fork | 2 | 2.25 | 0.02 | 1.82 | 0.33 | 3.53 | 2.5 |
| c2h4 | process | fork | 4 | 1.52 | 0.04 | 1.07 | 0.33 | 4.14 | 2.5 |
| c2h4 | process | fork | 8 | 0.97 | 0.04 | 0.55 | 0.32 | 4.18 | 2.5 |
| c2h4 | process | fork | 16 | 0.67 | 0.06 | 0.33 | 0.20 | 4.86 | 2.5 |
| c2h4 | process | fork | 32 | 0.62 | 0.07 | 0.22 | 0.28 | 5.47 | 2.5 |
| c2h4 | serial |  | 1 | 3.74 | 0.00 | 3.45 | 0.17 | 3.45 | 2.5 |
| c2h4 | process | spawn | 1 | 5.74 | 1.33 | 3.98 | 0.33 | 3.76 | 2.5 |
| c2h4 | process | spawn | 4 | 6.54 | 4.94 | 1.20 | 0.32 | 4.30 | 2.5 |
| c2h4 | process | spawn | 16 | 20.78 | 19.99 | 0.45 | 0.27 | 5.33 | 2.5 |
| c2h4 | process | spawn | 32 | 40.84 | 40.13 | 0.35 | 0.27 | 6.31 | 2.5 |
| c2h4 | thread |  | 1 | 3.47 | 0.00 | 2.99 | 0.34 | 2.98 | 2.5 |
| c2h4 | thread |  | 2 | 4.66 | 0.00 | 4.25 | 0.32 | 8.49 | 2.5 |
| c2h4 | thread |  | 4 | 11.12 | 0.00 | 10.72 | 0.32 | 42.82 | 2.5 |
| c2h4 | thread |  | 8 | 12.37 | 0.00 | 11.97 | 0.32 | 95.51 | 2.5 |
| h2o | process | spawn | 1 | 1.69 | 1.20 | 0.42 | 0.03 | 0.33 | 0.2 |
| h2o | process | spawn | 4 | 2.99 | 2.17 | 0.77 | 0.03 | 0.41 | 0.2 |
| h2o | process | spawn | 16 | 10.07 | 9.22 | 0.79 | 0.04 | 0.61 | 0.2 |
| h2o | process | spawn | 32 | 19.69 | 18.90 | 0.72 | 0.04 | 0.66 | 0.2 |


* **Threads in pure Python do not help; they hurt.** On C₂H₄, 2 threads take 4.7 s, 4 threads 11.1 s and 8 threads
  12.4 s, versus 3.5 s serial. Only one thread runs Python bytecode at a time (the GIL). The quartet kernel is many
  small NumPy calls glued together with Python, so the threads mostly wait for each other. The "sum of task times"
  (96 s with 8 threads) shows each task's wall time stretched by waiting for the GIL.
* **Processes do run in parallel**, at a price. With `fork` (Linux default), C₂H₄ goes from 3.7 s to 0.62 s on 32
  processes (6×). The parent still unpickles and scatters every result block serially (0.2–0.3 s), and that becomes
  the bottleneck. For benzene, 32 processes take 12.2 s versus ~120 s of task time (≈10×). Here 5.4 s is the serial
  scatter of 115 MB of pickled blocks: Amdahl again, caused by IPC.
* With **`spawn`** (the default on macOS and Windows), every worker starts a new interpreter and re-imports NumPy and
  SciPy. Starting 32 workers took **40 s**, against 3.7 s for the whole serial calculation. For H₂O, any number of
  spawned workers is slower than no workers at all.
* Compare with the compiled threads: C++/OpenMP computes the same benzene tensor in 1.9 s on 32 threads, and the
  threads share memory, so nothing is pickled.

## Accuracy

Every threaded variant reproduces the reference RHF energies to better than 1e-8 Eh. The largest deviation is
5.2e-12 Eh (naphthalene) and benzene is 2.7–2.8e-12 Eh for every thread count (`abs_err_vs_ref` in
`threads_scf.csv`). The direct J/K matrices agree with the tensor J/K to ≤ 1e-13 (max |ΔK| column in table 5).
`pytest tests/test_parallel.py` on Pete: all tests pass. The full suite gave 168 passed, with only the GPU tests
skipped (no CUDA/torch on Pete).

## Notes and caveats

* **Partition.** The timings were taken on the `skylake` partition (Xeon Gold 6130F, 2.1 GHz), not on `cascadelake`
  (Gold 6226R, 2.9 GHz) as originally planned, because no whole cascadelake node was free. They are internally
  consistent, but single-core times are ~1.3× longer than the 6226R numbers of stages 1 and 2. The toolchain is also
  different: g++ 11.2 here (it is the compiler of the Open MPI module), versus g++ 13.2 in stage 2.
* **Single runs.** Expect ±5–10 % run-to-run variation, more for the sub-10 ms numbers.
* **Interpretations.** Turbo frequency was not recorded, so "turbo" is an inference, not a measurement. The same holds
  for the NUMA first-touch explanation of the J/K curve.
* **macOS.** The macOS OpenMP build path (Apple clang + libomp) and every laptop command were written for students
  but **not run** by the authors; only Linux/g++ was tested.
* **Rust kernel.** The Rust kernels use the bounds-checked indexing build (`checked=true`, as `RustBackend` does by
  default). The unchecked kernel would be faster per core and was not parallelized.
