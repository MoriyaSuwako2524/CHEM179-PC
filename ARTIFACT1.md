# Session 1 — The interpreter and the memory hierarchy (stages 0 and 1)

Today you run a Hartree–Fock code written exactly like the textbook equations, measure where its time goes,
and then make the slowest part about 600× faster **without leaving Python**. Along the way you measure
your own laptop: how fast it can multiply, and how fast it can move data.

Do the tasks in order. Every task has **steps** (type these), **look at the code** (open these files), a
**checkpoint** (what you should see) and **questions** (for discussion in the room; nothing is collected).

Reference numbers marked **Pete** were measured on one core of a Pete node (Intel Xeon Gold 6226R, 2.9 GHz)
unless another CPU is named. Your laptop will differ. Compare the *ratios* between steps, not the seconds.

All commands are typed in the **container terminal** (VS Code → *Terminal* → *New Terminal*, inside the dev
container), in the repository root. Setup is in the [README](README.md#setup-do-this-before-session-1).

| task | what you do | time |
|---|---|---|
| [0](#task-0-check-your-environment) | check the environment | 5 min |
| [1](#task-1-start-the-slow-calculation) | start the stage-0 H₂O calculation and let it run | 2 min |
| [2](#task-2-read-the-stage-0-code-while-it-runs) | read the stage-0 code while it runs | 10 min |
| [3](#task-3-profile-the-naive-code) | find the hot spot with cProfile | 5 min |
| [4](#task-4-a-first-optimization-remember-what-you-already-computed) | a first optimization: cache `hermite_E` | 10 min |
| [5](#task-5-the-matrix-multiply-ladder-in-python) | matrix multiply in Python, five ways | 5 min |
| [6](#task-6-the-matrix-multiply-ladder-in-c) | the same in C, and change the loop order yourself | 15 min |
| [7](#task-7-the-limits-of-your-laptop-roofline) | measure your laptop's limits and draw its roofline | 5 min |
| [8](#task-8-the-eri-ladder-in-numpy) | the ERI ladder: 150 s → 0.24 s in NumPy | 20 min |
| [9](#task-9-optional-jk-and-diagonalization-with-blaslapack) | (optional) J/K and diagonalization with BLAS/LAPACK | — |

---

## Task 0: Check your environment

**Steps.**

```bash
make doctor
make test
```

**Checkpoint.** `make doctor` lists `g++` and the Python packages. `make test` ends with something like
`61 passed, 90 skipped` and **no failures**. If not, fix it with the [Troubleshooting](README.md#troubleshooting)
table or follow the projector today.

Then make every timing today single-threaded, so that you compare one core with one core:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

(The container already sets the BLAS variables. The `export` lasts until you close this terminal. If you open
a new terminal, type it again.)

---

## Task 1: Start the slow calculation

The stage-0 code computes H₂O (19 basis functions) with plain Python loops. It takes a few minutes, so
start it first and keep reading while it runs.

**Steps.**

1. Open a **second** terminal: the `+` button in the terminal panel. You now have two terminals; call them T1
   and T2.
2. In **T1** type:

   ```bash
   python -m hfperf h2o --backend naive
   ```

   It prints one line, `RHF/6-31gs  h2o: 19 basis functions, 5 doubly occupied, backend=naive`, and then seems to do
   nothing. It is computing the two-electron integrals. Leave it running.
3. Look at the clock and note the start time.

**Checkpoint (later).** After a few minutes T1 prints about 12 SCF iterations and
`E(RHF) = -76.0105049953 Eh   converged=True`, then the kernel table. `ERI` should take ~99 % of the time.
Pete: 154 s in total. A recent desktop PC needs about 100 s for the ERI (estimated by timing 1 of the 19
rows of integrals; see Task 4).

---

## Task 2: Read the stage-0 code while it runs

The whole program is a driver that only calls a *backend*, plus the stage-0 backend written as loops.
Open the files in VS Code (`Ctrl/Cmd+P`, type the file name).

**Look at the code, in this order.**

1. `src/hfperf/scf.py`, function `rhf()`.
   * It builds the basis, then calls `be.overlap`, `be.kinetic`, `be.nuclear`, `be.eri`, and in the SCF loop
     `be.jk`, `be.matmul`, `be.eigh`.
   * Every call is wrapped in `with timer("..."):`. That is where the kernel table comes from.
   * The driver computes nothing itself. That is what lets us swap the backend later.
2. `src/hfperf/backends/naive/backend.py`, class `NaiveBackend`: seven small methods that forward to the
   modules below. Every later stage subclasses this class and overrides one or two methods.
3. `src/hfperf/backends/naive/integrals.py`:
   * `eri_tensor()`: four nested loops over all N⁴ = 19⁴ = 130,321 integrals (ij|kl). No symmetry is used.
   * `eri_contracted()`: four more nested loops, over the primitive Gaussians of each basis function.
   * `eri_prim()`: six nested loops over Hermite indices; it calls `hermite_E()` six times and `hermite_R()` once
     per term.
   * `hermite_E()` and `hermite_R()`: the McMurchie–Davidson recursions, written as recursive functions.
4. `src/hfperf/backends/naive/boys.py`, `boys()`: the Boys function as a power series.
5. `src/hfperf/backends/naive/fock.py`, `jk()` (four nested loops), and `linalg.py`, `matmul()` (triple loop)
   and `jacobi_eigh()` (Jacobi rotations).

**Questions.**

1. Count the loop levels between `eri_tensor()` and one multiplication in `eri_prim()`. How many times is the
   innermost line executed for H₂O, roughly?
2. Which of the seven kernels do you expect to dominate, and why?

---

## Task 3: Profile the naive code

Guessing is not measuring. `cProfile` (part of Python) counts every function call.

**Steps.** In **T2** (T1 is still busy), run the smallest molecule, H₂ (4 basis functions):

```bash
python -m hfperf.profiling h2 --backend naive --mode cprofile
```

**Checkpoint.** First the kernel table (ERI ~80–90 %), then a cProfile list sorted by cumulative time.
Find these rows (from a development PC; your times differ, the call counts do not):

```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
      256    0.003    0.000    0.047    0.000 .../naive/integrals.py:170(eri_contracted)
     4096    0.013    0.000    0.044    0.000 .../naive/integrals.py:101(eri_prim)
     4224    0.001    0.000    0.013    0.000 .../naive/integrals.py:35(hermite_R)
     4224    0.012    0.000    0.012    0.000 .../naive/boys.py:10(boys)
28224/26496  0.008    0.000    0.009    0.000 .../naive/integrals.py:14(hermite_E)
```

How to read it: `ncalls` is the number of calls (two numbers = all calls / calls not made by the function itself,
so `hermite_E` called itself 28224 − 26496 = 1728 times). `tottime` is the time inside the function only;
`cumtime` includes everything it called.

**Questions.**

1. H₂ has 4⁴ = 256 integrals (`eri_contracted` ncalls). Why are there 4096 `eri_prim` calls? (Each H basis
   function has how many primitives?)
2. `hermite_E(i, j, t, Qx, a, b)` depends only on two exponents, a distance and three small integers.
   How often do you think it is called with the *same* arguments?

---

## Task 4: A first optimization: remember what you already computed

Python can remember results with `functools.lru_cache`: the first call with given arguments computes the
value, every later call with the same arguments returns the stored value. This is the simplest form of the
"reuse" idea that Task 8 will push much further.

**Steps.**

1. In T2, time the first row of the H₂O integrals, (0 j|k l) for all j, k, l: 19³ = 6,859 integrals. Copy the whole
   block (all lines up to and including `EOF`) into the terminal:

   ```bash
   python - <<'EOF'
   import time
   from hfperf import load_molecule, build_basis
   from hfperf.backends.naive import integrals as I
   _, f = build_basis(load_molecule("h2o")); n = len(f)
   t = time.perf_counter()
   s = sum(I.eri_contracted(f[0], f[j], f[k], f[l]) for j in range(n) for k in range(n) for l in range(n))
   print(f"row 0: {n**3} integrals, checksum = {s:.12f}, {time.perf_counter() - t:.2f} s")
   if hasattr(I.hermite_E, "cache_info"):
       print(I.hermite_E.cache_info())
   EOF
   ```

   Note the time and the checksum. Multiply the time by 19 to estimate the whole ERI step. Compare that with T1 when
   it finishes.
2. Open `src/hfperf/backends/naive/integrals.py`. Add the import at the top, under `import math`:

   ```python
   from functools import lru_cache
   ```

   and put the decorator on the line directly above `def hermite_E(...)`:

   ```python
   @lru_cache(maxsize=None)
   def hermite_E(i, j, t, Qx, a, b):
   ```

   Save the file (`Ctrl/Cmd+S`). The package is installed in *editable* mode, so the next Python run uses your
   edit immediately.
3. Run the same block from step 1 again.

**Checkpoint.** The checksum is **identical** to the last digit (`83.244453210094` on every machine), so no
integral changed. The time is shorter, and the last line shows the cache statistics. On a development PC:
5.36 s → 3.02 s (1.8×), with `hits=8328229, misses=2333`.

**Questions.**

1. 8.3 million calls hit the cache and only 2,333 values were ever computed. Why is the speed-up then only 1.8×,
   not 3,000×? (What does a cache lookup cost in Python? Look at what the function call itself costs.)
2. `hermite_R` is called once per Hermite term and calls `boys()`. Would caching it help as much? Why not? (Its
   argument includes the distance between two *pair centers*, which is different for almost every quartet.)

**Undo the edit** before you go on, so the stage-0 numbers stay the reference:

```bash
git checkout -- src/hfperf/backends/naive/integrals.py
```

---

## Task 5: The matrix-multiply ladder in Python

Before more chemistry, the simplest possible kernel: C = A·B for N×N matrices, 2N³ floating-point operations.
The arithmetic is identical in every version below. Only the order of the loops and who runs them changes.

**Steps.**

```bash
cd benchmarks/matmul
python py_ladder.py --sizes 64 128 192 --out my_py.csv
```

(~1 minute.) It prints one line per version and size, with the time and the rate in GFLOP/s
(10⁹ floating-point operations per second).

Each output line has the form `py_ikj_list   N=  128   <seconds> s   <rate> GFLOP/s`.

**Look at the code.** `benchmarks/matmul/py_ladder.py`. The printed names map to these functions:

| printed as | function | what it does |
|---|---|---|
| `py_ijk_numpy` | `ijk_numpy` | textbook i-j-k loops, reading single elements of NumPy arrays |
| `py_ijk_list` | `ijk_list` | the same loops on Python lists |
| `py_ikj_list` | `ikj_list` | the two inner loops swapped (walk along rows) |
| `py_tB_list` | `tB_list` | transpose B first, then row-times-row |
| `py_blocked32_list` | `blocked_list` | work on 32×32 tiles |
| `np_row_vec`, `np_col_vec_strided` | `row_vec`, `col_vec_strided` | one NumPy call per row (or per column) |
| `np_matmul_blas` | `numpy_blas` | `A @ B`: one call to the BLAS routine `dgemm` |

**Checkpoint.** All the pure-Python loop orders run at about the same rate. Pete: ~0.026 GFLOP/s whatever the
order. `A @ B` is about 1,000–2,000× faster (Pete, N = 256: 2,088×).

**Question.** In Python the loop order makes almost no difference. Keep that in mind for Task 6.

---

## Task 6: The matrix-multiply ladder in C

The same loops in C. Now the interpreter is gone, and what is left is the hardware: caches and vector units.

**Steps.**

1. Build two versions of the C library, one optimized normally (`-O2`) and one for your exact CPU (`-O3 -march=native`):

   ```bash
   make libmm_O2.so libmm_O3native.so
   ```

   (Do not type plain `make`. It also builds an AVX-512 variant, which fails on Apple Silicon.) If the
   `O3native` build stops with an error about `-march=native`, build it without the CPU-specific flag:
   `make NATIVE= libmm_O2.so libmm_O3native.so`.
2. Run the ladder:

   ```bash
   python c_ladder.py --builds O2 O3native --sizes 128 256 512 1024 --out my_c.csv
   ```

   (~1–2 minutes.) Each line is `c_<build>_<loop>` (for example `c_O3native_ikj`, `c_O2_blocked64`), plus
   `blas_numpy_1thread` for `A @ B`. Every result is checked against `A @ B` before it is timed.
3. **Change the code yourself.** Open `benchmarks/matmul/matmul.c` and find `mm_ijk`:

   ```c
   for (int i = 0; i < n; i++)
       for (int j = 0; j < n; j++) {
           double s = 0.0;
           for (int k = 0; k < n; k++)
               s += A[(size_t)i * n + k] * B[(size_t)k * n + j];
           C[(size_t)i * n + j] = s;
       }
   ```

   The innermost loop runs over `k` and reads `B[k*n + j]`: it jumps by `n` doubles (one row of B) every step,
   so it touches a new 64-byte cache line for every multiply-add. Look at `mm_ikj` right below it. It swaps
   the two inner loops so the innermost loop walks along a row of B and C (stride 1). Copy the body of `mm_ikj` into
   `mm_ijk`, save, rebuild and rerun only the 1024 case:

   ```bash
   make libmm_O2.so libmm_O3native.so
   python c_ladder.py --builds O3native --sizes 1024 --out my_c_edit.csv
   ```

   The `c_O3native_ijk` line is now as fast as `c_O3native_ikj`. (If you made a mistake, the correctness
   check stops the script with an `AssertionError`.) Undo the change afterwards:

   ```bash
   git checkout -- matmul.c && make libmm_O2.so libmm_O3native.so
   ```

**Look at the code.** `matmul.c`: `mm_ijk`, `mm_ikj`, `mm_tB` (transpose B, then dot products), `mm_blocked` (tiles that
fit in cache). Each function has a comment explaining its memory access pattern.

**Checkpoint.** In C the loop order matters a lot, and more so as N grows. `ijk` falls off a cliff at large N,
`ikj` and `blocked` stay fast, and BLAS is another ~10× above the best C loop. Pete, N = 2048: C `ijk` 0.3 GFLOP/s,
`ikj`/blocked 4–10 GFLOP/s, OpenBLAS 95 GFLOP/s.

**Questions.**

1. Why does the loop order not matter in Python but matter by 10× in C?
2. What does BLAS do that the blocked C loop does not? (Several levels of blocking, hand-tuned vector
   instructions, packing the tiles into contiguous buffers.)

---

## Task 7: The limits of your laptop (roofline)

Two numbers describe a core: how many floating-point operations it can do per second (peak FLOP/s), and how
many bytes per second it can stream from main memory (bandwidth).

**Steps.** Still in `benchmarks/matmul`:

```bash
python c_ladder.py --builds O2 O3native --machine --out my_machine.json
cd ../..
```

It runs two tiny C kernels: `peak_fma` (independent multiply-adds, no memory traffic) and `stream_triad`
(`a[i] = b[i] + s*c[i]` over arrays far larger than the caches).

**Checkpoint.** Pete: FMA peak 117 GFLOP/s (one core, `-O3 -march=native`), STREAM triad 13.7 GB/s. The `-O2` build
reaches only a fraction of the peak. Look at your two numbers.

**The roofline.** A kernel that does F operations per byte it reads from memory (its *arithmetic intensity*) can
run at most at min(peak, bandwidth × F). The crossover is peak ÷ bandwidth: on Pete 117 ÷ 13.7 ≈ 8.6 FLOP/byte.

![Matmul ladder and roofline](docs/figures/fig_matmul_roofline.png)

**Questions.**

1. Matrix multiply reuses each number ~N times. J/K reads each 8-byte integral once and does 2 operations with it
   (0.25 FLOP/byte). Which one can ever reach the peak? What limits the other?
2. Compute *your* laptop's crossover from your two numbers.

---

## Task 8: The ERI ladder in NumPy

Back to chemistry. The stage-1 backend (`--backend numpy`) is still Python, but it applies five ideas, one at a
time. Each is a switch, so you can climb the ladder rung by rung and see what each idea is worth.

| rung | switch | idea |
|---|---|---|
| R0 | `--backend naive` | stage 0: all N⁴ integrals, one at a time |
| R1 | `--opt eri=sym8 --opt screening=0` | 8-fold permutational symmetry: (ij\|kl) = (ji\|kl) = (ij\|lk) = (kl\|ij) = … Compute only i ≥ j, k ≥ l, (ij) ≥ (kl) |
| R2 | `--opt eri=shell --opt screening=0 --opt boys=series` | loop over **shells** instead of functions, and compute the shell-pair data (Gaussian product centers, Hermite E tables) **once** |
| R3 | `--opt eri=shell --opt boys=series` | + Schwarz screening: skip a quartet if √((ij\|ij)(kl\|kl)) < 10⁻¹² |
| R4 | `--opt eri=shell` | + Boys function from a precomputed table instead of a power series |
| R5 | (no options: the default) | + all primitive quartets of a shell quartet in one NumPy array operation |

**Steps.**

1. Check that you are in the repository root (`pwd` ends in `chem179-hf-perf`) and that the threads are pinned
   (Task 0).
2. Run the default (R5) first, to see where we are going:

   ```bash
   python -m hfperf h2o --backend numpy
   ```

3. Climb the ladder. `-q` hides the iterations, so only the energy, the time and the table are printed:

   ```bash
   python -m hfperf h2o --backend numpy -q --opt eri=sym8  --opt screening=0                    # R1, ~20 s
   python -m hfperf h2o --backend numpy -q --opt eri=shell --opt screening=0 --opt boys=series  # R2
   python -m hfperf h2o --backend numpy -q --opt eri=shell --opt boys=series                    # R3
   python -m hfperf h2o --backend numpy -q --opt eri=shell                                      # R4
   python -m hfperf h2o --backend numpy -q                                                      # R5
   ```

   Write the `ERI` time of each rung in a small table, next to your stage-0 time from T1.

   (`--opt eri=sym8` without `--opt screening=0` stops with "Schwarz screening needs the shell-quartet variants".
   That is intended: screening only exists for shell quartets.)
4. The same ladder as one table, for two molecules:

   ```bash
   python -m hfperf.backends.numpy_opt.bench --molecules h2o nh3 --rungs R1 R2 R3 R4 R5 --out my_eri.json
   ```

**Look at the code.**

* `src/hfperf/backends/numpy_opt/backend.py`, `NumpyBackend.__init__`: the switches `eri`, `screening`, `boys`,
  `onee`, `jk`, `linalg`.
* `numpy_opt/eri.py`: `eri_sym8()` (R1) and `eri_shells()` (R2–R5) with `quartet_scalar()` (a Python loop over primitive
  pairs) and `quartet_vector()` (all primitive quartets in one array operation).
* `numpy_opt/shells.py`, `make_pair()`: the shell-pair data computed once. Compare it with Task 4: the
  `lru_cache` remembered the *same* values, but paid a Python lookup for every one of 8 million calls.
  `make_pair()` computes each table once and then indexes into an array.
* `numpy_opt/boys.py`: `boys_all()` (table + Taylor expansion + downward recursion) vs `boys_all_series()`.

**Checkpoint.** The energy is −76.0105049953 Eh on every rung. The ERI time drops at each step. The largest drop
is R1 → R2. R2 → R3 changes nothing for H₂O (no quartet is small enough to skip).

Pete, H₂O ERI in seconds: R0 150, R1 21.6, R2 1.02, R3 0.813, R4 0.798, R5 0.242 (621× in total). C₂H₄: 3353 → 3.47 s.
Shell-pair reuse alone gives 21× for H₂O and 34× for C₂H₄.

**Questions.**

1. Rank the rungs by speed-up. Which are *algorithm* (less work), which are *hardware* (same work, better
   suited to the machine)? Would the algorithmic ones also help in C?
2. Schwarz screening skips 0 quartets for H₂O and 4 % for benzene. For what kind of molecule would it skip
   most of them?
3. After R5, benzene still needs 93 s, about 139 µs of NumPy call overhead *per shell quartet*. What would remove
   that overhead? (Session 2.)

---

## Task 9 (optional): J/K and diagonalization with BLAS/LAPACK

The other kernels: the J/K contraction and the diagonalization, as Python loops vs one BLAS/LAPACK call.

```bash
python -m hfperf.backends.numpy_opt.bench --molecules h2o c2h4 --kernels --out my_kernels.json
```

Pete: BLAS beats the Python loops by 457–793× for J/K, and LAPACK beats the Jacobi loops by 681–10,065× for the
diagonalization. These kernels were a small share of the stage-0 time, but they matter once the ERI is fast.

---

## Instructor demo

No demo today: everything in Session 1 runs on a laptop. The instructor shows the Pete numbers quoted above,
from `results/naive/`, `results/memory/` and `docs/stages/stage1_memory.md`.

## Summary

| you measured | the lesson |
|---|---|
| stage 0: ERI ~99 % of the time, time ~N^4.5 | measure first: one kernel dominates |
| `lru_cache`: 8 M hits, only 1.8× faster | the Python call itself is the cost |
| matrix multiply: loop order matters in C, not in Python | the interpreter hides the memory hierarchy |
| peak FLOP/s and bandwidth: the roofline | J/K is limited by memory, matrix multiply by arithmetic |
| ERI ladder R1–R5: 600× | the biggest wins are *less work* (symmetry, reuse), then better use of the hardware |

Before you leave: `git status` should show no modified files under `src/` or `benchmarks/` except the `my_*`
outputs. (If you downloaded the repository as a ZIP, there is no git: undo your edits by hand.)

**Next time** ([ARTIFACT2.md](ARTIFACT2.md)): the same algorithms compiled in C++ and Rust, and the
profiling tools that tell you what to do next.

Details and all measurements: [docs/stages/stage1_memory.md](docs/stages/stage1_memory.md).
