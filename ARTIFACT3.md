# Session 3 — More hardware: threads, nodes, GPUs (stages 4 and 5)

So far everything ran on **one core**. Today you use all the cores of your laptop for the integrals, see why
Python threads do not help, split one Fock build across several processes with MPI, and finally look at what a
GPU changes, including a problem that is pure chemistry: numerical precision.

Same format as before: **steps**, **look at the code**, **checkpoint**, **questions**. All commands are typed in the
container terminal, in the repository root. **Pete** numbers in this session come from Gold 6130F nodes
(2 × 16 cores, 2.1 GHz) unless the Gold 6226R is named. **Sooner** numbers are from an NVIDIA A100. Your laptop has
fewer cores: compare *speed-ups*, not seconds.

| task | what you do | time |
|---|---|---|
| [0](#task-0-how-many-cores-do-you-have) | count your cores | 3 min |
| [1](#task-1-build-the-openmp-extension) | build the OpenMP extension | 3 min |
| [2](#task-2-strong-scaling-of-the-integrals) | strong scaling of the integrals | 10 min |
| [3](#task-3-static-vs-dynamic-who-gets-the-work) | static vs dynamic: who gets the work? | 5 min |
| [4](#task-4-the-same-in-rust-work-stealing) | the same in Rust: work stealing | 5 min |
| [5](#task-5-the-whole-scf-on-all-cores-and-amdahl-again) | the whole SCF on all cores, and Amdahl again | 5 min |
| [6](#task-6-two-threads-one-number-write-conflicts) | two threads, one number: write conflicts | 5 min |
| [7](#task-7-why-not-just-use-python-threads) | why not just use Python threads? | 5 min |
| [8](#task-8-mpi-processes-that-share-nothing) | MPI: processes that share nothing | 15 min |
| [9](#task-9-precision-fp64-fp32-and-mixed) | precision: FP64, FP32 and mixed | 10 min |
| [10](#task-10-the-gpu-backend) | the GPU backend | 5 min |
| [11](#task-11-optional-native-install-only-a-real-gpu) | (optional, native install) a real GPU | — |

---

## Task 0: How many cores do you have?

**Steps.**

```bash
git status                                   # no leftover edits under src/ or ext/
nproc                                        # CPUs this container may use
python -c "import os; print(os.cpu_count())"
make doctor                                  # stage 2 C++ and Rust: ok (from Session 2)
```

**Checkpoint.** `nproc` shows the number Docker gives the container (README Step A2). On macOS and Windows it is at most
the number of **logical** CPUs of your laptop. If it shows 2, raise Docker's CPU limit now, or your scaling curves
stop at 2.

Laptops often have two kinds of cores. On a Mac, outside the container, `sysctl -n hw.perflevel0.physicalcpu`
gives the performance (P) cores and `sysctl -n hw.perflevel1.physicalcpu` the efficiency (E) cores. Inside the
container you cannot tell them apart, but they are still there underneath. Write down how many of each you have.

If you had to rebuild the extensions (for example after a container rebuild), run `make build-cpp` and
`make build-rust` first.

---

## Task 1: Build the OpenMP extension

OpenMP is a set of compiler directives: you mark a loop with `#pragma omp parallel for` and the compiler and its
runtime library split the iterations among threads that share the same memory.

**Steps.**

```bash
python ext/cpp/build.py --openmp        # = make build-omp; builds _hfcpp_omp with -fopenmp
python -m pytest -q tests/test_parallel.py
```

**Look at the code** (`ext/cpp/hfcpp.cpp`, function `eri_sym8_par`).

* `#pragma omp parallel` starts a team of threads. Everything declared inside the region (the `Scratch` buffer of
  intermediate tables) is private to each thread.
* `#pragma omp for schedule(runtime)` hands out the **pair rows** `ij` of the unique quartets (ij|kl), kl ≤ ij.
  The schedule (how rows are dealt out) is chosen at run time, so you can change it from Python.
* Each thread writes only the integrals of its own rows, so no two threads ever write the same number.

**Checkpoint.** The build ends without errors; `make doctor` says `stage 4 OpenMP: ok`. The tests pass, including two
that start MPI with 2 ranks.

---

## Task 2: Strong scaling of the integrals

*Strong scaling*: a fixed problem, more and more threads. Ideally T threads are T times faster.

**Steps.** Use thread counts up to your `nproc`:

```bash
python -m hfperf.parallel.scaling eri c2h4 --backend cpp-omp --threads 1 2 4 8
```

If C₂H₄ is too fast to measure (well under a second at 1 thread), use benzene (Pete: ~40 s at 1 thread; it needs
~1 GB of memory):

```bash
python -m hfperf.parallel.scaling eri benzene --backend cpp-omp --threads 1 2 4 8
```

**Checkpoint, and how to read it.** One line per thread count, then a table and a fit:

* `p` threads, `T` time, `S = T(1)/T(p)` the **speed-up**, `E = S/p` the **efficiency** (1.00 = perfect).
* `Amdahl fit: serial fraction f -> max speedup 1/f`. If a fraction f of the work cannot be parallelized,
  S(p) = 1 / (f + (1 − f)/p), and no number of threads gets past 1/f.

Write your `S` values down. They should grow almost linearly while there are P-cores left, then flatten.

Pete, benzene ERI, dynamic schedule: 40.6 s → 1.92 s on 32 threads, **21×**; serial fraction **1.6 %**.

**Questions.**

1. A serial fraction of 1.6 % caps the speed-up at ~60×. What in this code runs serially? (Setting up the
   shell pairs, starting the threads, the slowest thread finishing last.)
2. If your curve flattens beyond some thread count, compare that number with your count of P-cores.

---

## Task 3: Static vs dynamic: who gets the work?

**Steps.**

```bash
python -m hfperf.parallel.scaling eri c2h4 --backend cpp-omp --threads 1 2 4 8 --opt schedule=static --opt chunk=0
```

(`schedule=static` with `chunk=0` gives every thread **one contiguous block** of rows.) Compare the speed-ups with Task 2.

**Checkpoint.** Static blocks scale clearly worse. Pete, benzene: **11.6×** on 32 threads with static blocks
vs 21× with dynamic.

**Why.** Row `ij` holds the quartets (ij|kl) with kl ≤ ij, so row `ij` has `ij + 1` quartets: the later rows have
far more work. The thread that gets the last block works longest, and the others wait. With `dynamic`, every thread
asks for the next row when it is done, so all finish at about the same time.

**Question.** Your laptop has P- and E-cores. Which schedule suffers more from that, and why?

---

## Task 4: The same in Rust: work stealing

**Steps.**

```bash
python -m hfperf.parallel.scaling eri c2h4 --backend rust-rayon --threads 1 2 4 8                  # work stealing
python -m hfperf.parallel.scaling eri c2h4 --backend rust-rayon --threads 1 2 4 8 --opt mode=block   # fixed blocks
```

**Look at the code** (`ext/rust/src/par.rs`, `eri_sym8_par`).

* `into_par_iter()` turns a loop into parallel tasks. Rayon's **work stealing**: an idle thread takes half of the
  remaining work of a busy one. You write no schedule at all.
* `split_at_mut` (in `split_rows`) cuts the output array into disjoint pieces, one per task. The compiler can then
  *prove* that two threads never write the same memory. In C++ that was your responsibility.

**Checkpoint.** Work stealing scales like OpenMP `dynamic` (or better); `block` scales like `static`. Pete, benzene,
32 threads: Rayon work stealing **24.9×**, fixed blocks 10.5×.

---

## Task 5: The whole SCF on all cores, and Amdahl again

Parallel integrals are only part of the SCF. Now the whole calculation.

**Steps.**

```bash
OMP_NUM_THREADS=1 python -m hfperf c2h4 --backend cpp-omp -q
OMP_NUM_THREADS=4 python -m hfperf c2h4 --backend cpp-omp -q
python -m hfperf.parallel.scaling scf c2h4 --backend cpp-omp --threads 1 2 4 --opt rest=naive
```

The last line keeps the stage-0 Python loops for everything except the integrals and J/K (`rest=naive`).

**Checkpoint.** With 4 threads the `ERI` row shrinks, and the `S,T,V` row (one-electron integrals, still
single-threaded) becomes a much larger share. With `rest=naive`, the whole-SCF speed-up stays close to 1: the serial
part is now most of the work. (From the Pete kernel times for C₂H₄ — ERI + J/K 0.77 s, everything else 4.9 s — the
best possible on 4 threads is about 1.1×.)

Pete (Gold 6226R, 32 threads, whole SCF): H₂O 0.075 s, benzene 2.83 s. For C₂H₄, ~60 % of the time is then in the
single-threaded one-electron integrals.

**Question.** Session 2 found Amdahl's law for *one core* (the slowest kernel). Here it is for *many cores* (the
serial fraction). Is it the same law?

---

## Task 6: Two threads, one number: write conflicts

An integral-*direct* Fock build does not store the N⁴ tensor. Each thread computes its quartets and adds their
contributions straight into J and K. Two threads can then want to add to the **same** element at the same time.
There are two classic fixes: each thread keeps a **private** copy of J and K and the copies are added at the end
(*reduction*), or every addition is made **atomic** (the hardware makes it indivisible).

**Steps.**

```bash
python -m hfperf.parallel.scaling fock c2h4 --backend cpp-omp --threads 1 2 4 --opt accumulate=private --opt store=true
python -m hfperf.parallel.scaling fock c2h4 --backend cpp-omp --threads 1 2 4 --opt accumulate=atomic  --opt store=true
```

**Look at the code.** `ext/cpp/hfcpp.cpp`, struct `DirectJK`: the two accumulation paths. In Rust:
`ext/rust/src/par.rs`, `DirectCore::build` with `fold`/`reduce` vs `atomic_add`.

**Checkpoint.** `atomic` is slower than `private` **even with one thread**: every atomic addition costs more than a
plain one, whether or not anybody competes. Pete, benzene: atomics are ~7× slower even at 1 thread.

**Question.** Private copies cost memory: one N×N J and K per thread. When would that become a problem?

---

## Task 7: Why not just use Python threads?

**Steps.** These run the stage-1 NumPy integrals, split over shell quartets, with Python's own tools:

```bash
python -m hfperf.parallel.mp_eri c2h4 --kind serial
python -m hfperf.parallel.mp_eri c2h4 --kind thread  --workers 1 2 4
python -m hfperf.parallel.mp_eri c2h4 --kind process --workers 1 2 4
python -m hfperf.parallel.mp_eri c2h4 --kind process --workers 1 2 4 --start-method spawn
```

**Look at the code.** `src/hfperf/parallel/mp_eri.py`, `eri_parallel()`: a `ThreadPool` and a process `Pool` doing the
same work. Each output line gives `total` and `start` (the time to start the pool).

**Checkpoint.** **Threads get slower** with more workers. Pete, C₂H₄: 3.47 s with 1 thread, 4.66 s with 2, 11.1 s
with 4. Processes do speed up (fork, 32 workers: 3.74 s → 0.62 s), but every worker is a separate Python with its own
copy of the data, and `spawn` (the default on macOS and Windows) starts each one from scratch: 40 s just to start 32
workers.

**Why.** Python's *global interpreter lock* (GIL) lets only one thread run Python code at a time. The threads take turns
and fight over the lock. The C++ threads of OpenMP, and the threads inside BLAS, never touch the interpreter, so they
are not affected.

---

## Task 8: MPI: processes that share nothing

Threads share one memory, so they are limited to one computer. **MPI** (Message Passing Interface) starts several
processes, called *ranks*, which may run on different computers and exchange data only by explicit messages.
`mpi_fock.py` runs an integral-direct SCF: each rank computes its part of J and K, then all ranks add them up
(`Allreduce`), rank 0 updates the density, and sends it to everyone (`Bcast`).

**Steps.**

```bash
mpirun -n 2 python -m hfperf.parallel.mpi_fock c2h4
mpirun -n 4 python -m hfperf.parallel.mpi_fock c2h4 --dist block
mpirun -n 4 python -m hfperf.parallel.mpi_fock c2h4 --dist lpt
```

(The container is set up so that `mpirun` runs as root and may start more ranks than cores. Outside the container
you may need `mpirun --oversubscribe`.) Benzene works the same way, but takes a few minutes with 4 ranks.

**Look at the code.**

* `src/hfperf/parallel/mpi_fock.py`, `run()`: compute my rows → `Barrier` (here the fast ranks **wait** for the
  slowest) → `Allreduce` of J and K → rank 0 does Fock, DIIS, diagonalization → `Bcast` of the density.
* `src/hfperf/parallel/distribute.py`, `distribute()`: how pair rows are dealt to ranks: `block` (contiguous
  blocks), `cyclic` (round robin), `weighted`, `lpt` (a cost model: largest jobs first, each to the least-loaded rank).
  `pair_cost_model()` estimates the cost of a row.

**Checkpoint, and how to read it.** The last lines:

```
E(RHF) = ...  |dE vs ref| = ...  ranks = 4 x 1 threads  total ... s
per iteration (max over ranks, mean over iterations 2..): compute ... ms  wait ... ms  allreduce ... ms  bcast ... ms  ...
quartet imbalance (max/mean) = ...
```

`compute` is the slowest rank's own work. `wait` is time lost to imbalance. `allreduce` and `bcast` are the
messages. With `block`, `wait` is large and the imbalance is well above 1; with `lpt` both drop. The messages are a tiny
part.

Pete (benzene, 32 ranks on one node): with `block`, the ranks spend **49 %** of each iteration waiting; with the
cost model, 9 %. Messages take < 1 %. But an SCF that *stores* the integrals (so each iteration is very cheap) spends
59–72 % in communication, and two nodes are slower than one.

**Question.** A direct SCF sends 2N² numbers per iteration, but a stored-tensor SCF across nodes would need the N⁴
tensor distributed. Why does recomputing the integrals win across computers?

---

> **Instructor demo — a whole 32-core node and two nodes (Pete).**
> `python -m hfperf.parallel.scaling eri benzene --backend cpp-omp --threads 1 2 4 8 16 32` runs live in about a
> minute on one node. The batch scripts are in `demo/pete/` (`01_threads_benzene.sbatch`,
> `02_threads_naphthalene.sbatch` with its 6.1 GB tensor, `03_multiprocessing.sbatch`, `04_mpi.sbatch` for 1–2 nodes;
> see [demo/pete/README.md](demo/pete/README.md)). Multi-node MPI runs over TCP on the InfiniBand network.
>
> ![Thread scaling, Python counterexample and MPI breakdown](docs/figures/fig_parallel.png)

---

## Task 9: Precision: FP64, FP32 and mixed

A GPU, especially a consumer or laptop GPU, is much faster in **single precision** (FP32, ~7 significant digits)
than in **double precision** (FP64, ~16 digits). Apple GPUs have no FP64 at all. Is FP32 good enough for an SCF?
You can find out without a GPU: NumPy computes in FP32 exactly as a GPU would.

**Steps.**

```bash
python ext/cuda/precision_study.py h2o --target numpy
```

It computes the integrals once in FP64, then runs the SCF in five modes:

| mode | what is FP32 |
|---|---|
| `fp64` | nothing (the reference) |
| `fp32` | J/K and the linear algebra |
| `fp32-jk-only` | only J/K |
| `mixed` | the J/K of the *change* in the density, with an FP64 build ("re-anchoring") whenever the change has become small |
| `mixed-no-reanchor` | the same without the FP64 re-anchoring |

**Checkpoint.** On a development PC:

```
mode                E - E_ref (Eh)  iter  conv  FP64/FP32 J/K   wall s
fp64                     +5.68e-14    12  True     13/0          0.018
fp32                     +1.26e-06    11  True      0/12         0.018
fp32-jk-only             +4.98e-06    69  True      0/70         0.030
mixed                    +4.26e-14    13  True      3/11         0.018
mixed-no-reanchor        +3.74e-07    12  True      1/12         0.018
```

FP32 is off by ~10⁻⁶ Eh for H₂O. That is far below chemical accuracy (1 kcal/mol = 1.6×10⁻³ Eh), but 100× above
the 10⁻⁸ Eh the tests require. It grows with the molecule, and FP32 SCFs often fail to converge tightly. **Mixed
precision with FP64 re-anchoring** does 11 of its 14 J/K builds in FP32 and is back at FP64 accuracy.

**Look at the code.** `src/hfperf/backends/gpu/backend.py`, `GpuBackend.jk()`: the `precision` modes. In `mixed`,
FP32 is only used for ΔD, the change of the density, which is small, so its rounding error is small too.

**Questions.**

1. When is an FP32 result good enough for chemistry, and when not? (Think of a reaction energy of 0.5 kcal/mol, a
   geometry optimization, a frequency calculation.)
2. Why does re-anchoring help? What would happen without it after 100 iterations?

---

## Task 10: The GPU backend

`GpuBackend` keeps the integral tensor and the matrices on a device and runs J/K, matrix multiply and diagonalization
there. One small layer (`xp.py`) gives NumPy, CuPy (NVIDIA) and PyTorch (Apple MPS or NVIDIA) the same interface. In the
container there is no GPU, so it uses NumPy, and you can still test every code path.

**Steps.**

```bash
python -m hfperf h2o --backend gpu --opt target=numpy -q
python -m hfperf h2o --backend gpu --opt target=numpy --opt precision=fp32 --e-tol 1e-7 --d-tol 1e-5 -q
python -m hfperf h2o --backend gpu --opt target=numpy --opt precision=mixed -q
```

(An FP32 run never reaches the default thresholds of 10⁻¹⁰ Eh and 10⁻⁸; without `--e-tol`/`--d-tol` it runs 100
iterations and reports "NOT converged".)

**Look at the code.**

* `src/hfperf/backends/gpu/xp.py`: `NumpyTarget`, `CupyTarget`, `TorchTarget`, each with `asarray`, `to_numpy`,
  `matmul`, `eigh`, `jk`.
* `src/hfperf/backends/gpu/backend.py`, `GpuBackend.eri()`: the tensor is computed on the CPU (by the best compiled
  backend) and copied to the device **once**. Every later J/K build reads it there.
* `src/hfperf/backends/gpu/eri_md.cu` (instructor demo): the integrals themselves on an NVIDIA GPU, one GPU thread per
  unique quartet: `pair_kernel`, `schwarz_kernel`, `quartet_kernel`.

**Checkpoint.** On a development PC: FP64 and mixed both give `E(RHF) = -76.0105049953 Eh`; FP32 gives
`-76.0105003660 Eh`, off by 4.6×10⁻⁶ Eh, the same order as in Task 9.

---

## Task 11 (optional, native install only): a real GPU

A container cannot use your GPU. If you have a native install ([docs/SETUP.md](docs/SETUP.md)):

```bash
python ext/cuda/precision_study.py h2o --target mps     # Apple Silicon + PyTorch (FP32 only; untested by the authors)
python -m hfperf h2o --backend gpu --opt target=cupy     # NVIDIA + cupy-cuda12x
python -m pytest -q tests/test_gpu.py                    # GPU tests skip themselves without a device
```

On a Mac, `fp64` and `mixed` are skipped (Metal has no FP64). Tell the instructor what you see: this path has not
been tested on a Mac yet.

---

> **Instructor demo — NVIDIA A100 and L40S (Sooner).**
> `bash demo/sooner/setup_env.sh` once, then `sbatch demo/sooner/gpu_bench.sbatch` (A100) or
> `sbatch --constraint=public_l40s_quad -t 01:30:00 demo/sooner/gpu_bench.sbatch` (L40S), then
> `python ext/cuda/collect.py` (see [demo/sooner/README.md](demo/sooner/README.md)).
>
> * Benzene integrals on an A100 in FP64: **0.115 s**, against 47.7 s on one C++ core (~410×); naphthalene 0.58 s.
> * FP32 is only 2.2× faster than FP64 on the A100 (a data-centre GPU), but 11× on the L40S.
> * Pure-FP32 SCFs on the GPU: errors from 5×10⁻⁷ to 9×10⁻⁵ Eh, and 9 of 14 runs do not converge. Mixed precision:
>   within 4.5×10⁻¹² Eh everywhere.
> * C₂H₄ SCF on the A100: 0.133 s in total, of which **61 %** is in the one-electron integrals that still run on the CPU.
>
> ![GPU timings and precision](docs/figures/fig_gpu.png)

---

## Wrap-up

![All stages](docs/figures/fig_stages.png)

From 154 s to 0.075 s for H₂O, about 2,000×, with the same energy to 12 digits. Look back at the
[layer table in the README](README.md#who-decides-the-how):

1. The largest gains came from **algorithms**: symmetry, reuse, screening (Session 1).
2. Then from leaving the **interpreter**: compiled code (Session 2).
3. Then from **hardware parallelism**: threads, processes, GPUs (today).
4. Every step was limited by the part we did not touch (**Amdahl**), and that part was found by **measuring**,
   not by guessing.

Real quantum-chemistry programs (PySCF with libcint, Psi4, ORCA, Q-Chem, TeraChem, GPU4PySCF) use all of these, plus
ideas we did not cover: density fitting (fewer integrals), integral-direct SCF with incremental Fock builds, and
integral kernels generated for each angular momentum.

| you measured | the lesson |
|---|---|
| strong scaling, Amdahl fit | the serial fraction caps the speed-up |
| static vs dynamic, blocks vs stealing | how the work is split matters as much as how many cores |
| private vs atomic | avoid sharing; synchronization costs even without competition |
| Python threads vs processes | the GIL; processes pay start-up and copies |
| MPI compute / wait / messages | imbalance usually costs more than communication; recompute rather than move N⁴ data |
| FP64 / FP32 / mixed | precision is a chemistry question; mixed precision recovers FP64 accuracy |

Details and all measurements: [docs/stages/stage4_threads.md](docs/stages/stage4_threads.md),
[docs/stages/stage4_mpi.md](docs/stages/stage4_mpi.md), [docs/stages/stage5_gpu.md](docs/stages/stage5_gpu.md).
