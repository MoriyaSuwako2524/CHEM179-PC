# Session 2 — Compiled kernels and measuring (stages 2 and 3)

Last time, NumPy made the integrals ~600× faster, mostly by doing less work. What is left is the cost of
Python itself: every shell quartet still goes through the interpreter. Today you replace **one function**
of the program, the two-electron integrals (plus J/K), with compiled code: first C++, then Rust. You measure what the
compiler buys, what memory safety costs, and then you use profiling tools to find the next bottleneck.

As in Session 1, every task has **steps**, **look at the code**, a **checkpoint** and **questions**. All commands are
typed in the container terminal, in the repository root. **Pete** numbers are from one core of an Intel Xeon
Gold 6226R (2.9 GHz) unless another CPU is named. Compare ratios, not seconds.

| task | what you do | time |
|---|---|---|
| [0](#task-0-get-ready) | check the compilers, pin the threads | 3 min |
| [1](#task-1-build-the-c-extension) | build the C++ extension | 5 min |
| [2](#task-2-same-algorithm-compiled) | stage-0 algorithm, compiled: language vs algorithm | 5 min |
| [3](#task-3-the-better-algorithm-in-c-and-a-surprise) | the better algorithm in C++, and a surprise (Amdahl) | 10 min |
| [4](#task-4-optional-what-the-compiler-flags-buy) | (optional) compiler flags `-O0` … `-march=native` | — |
| [5](#task-5-build-the-rust-extension) | build the Rust extension | 5 min |
| [6](#task-6-rust-strict-vs-full) | Rust: only the integrals vs everything compiled | 5 min |
| [7](#task-7-what-a-bounds-check-protects) | break an index on purpose: what a bounds check protects | 10 min |
| [8](#task-8-kernel-timers-cpu-time-and-memory) | kernel timers, CPU time and memory | 10 min |
| [9](#task-9-add-your-own-timer) | add your own timer to the SCF code | 5 min |
| [10](#task-10-many-runs-one-table) | many runs, one table | 5 min |
| [11](#task-11-line-level-and-flame-graph-profilers) | line-level and flame-graph profilers | 10 min |

---

## Task 0: Get ready

**Steps.**

```bash
git status                     # no leftover edits from Session 1 under src/ or benchmarks/
make doctor                    # g++ (or c++), cargo and rustc must be found
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

**Checkpoint.** `make doctor` shows a version for `g++` and for `cargo`/`rustc`. The lines `stage 2 C++` and
`stage 2/4 Rust` still say `not available`: you build them now.

---

## Task 1: Build the C++ extension

`ext/cpp/hfcpp.cpp` contains the integrals and J/K in C++17. `pybind11` turns it into a Python module,
`hfperf.backends.cpp._hfcpp`, which `CppBackend` calls exactly like any other backend.

**Steps.**

```bash
python ext/cpp/build.py          # = make build-cpp; about 20–40 s
python -m pytest -q tests/test_cpp.py
```

**Look at the code.**

* `ext/cpp/build.py`: one compiler call. Open it and find the flags: `-O3`, `-march=native` (or `-mcpu=native` on
  ARM, after a test that the compiler accepts it), `-shared -fPIC`, and the pybind11 include path.
* `src/hfperf/backends/cpp/backend.py`, class `CppBackend(NaiveBackend)`: it overrides only `eri` and `jk`.
  S, T, V, matrix multiply and diagonalization are **still the stage-0 Python loops**. That is on purpose: any speed-up
  you see now comes from those two kernels alone.

**Checkpoint.** `build.py` ends without errors and a file `_hfcpp*.so` appears in `src/hfperf/backends/cpp/`. The
tests pass. `make doctor` now says `stage 2 C++: ok`.

---

## Task 2: Same algorithm, compiled

`hfcpp.cpp` contains two versions of the integrals. `eri_naive` is a line-by-line translation of the stage-0
Python: the same recursions, the same Boys series, all N⁴ integrals. Running it separates the effect of the
*language* from the effect of the *algorithm*.

**Steps.**

```bash
python -m hfperf h2o --backend cpp --opt eri_algorithm=naive -q
```

**Look at the code.** In `ext/cpp/hfcpp.cpp`, put `hermite_E`, `hermite_R`, `eri_prim`, `eri_contracted` and `eri_naive`
next to `backends/naive/integrals.py`. They are the same functions, line for line.

**Checkpoint.** The energy is −76.0105049953 Eh. The `ERI` row is tens of times faster than your stage-0 run from
Session 1. Pete: ERI 151.9 s (Python) → 3.42 s (C++): **44×, for exactly the same work**.

**Questions.**

1. Where do the 44× come from, if the arithmetic is the same? (Session 1, Task 4: what does Python do around
   every `a*b`?)
2. The compiler did *not* vectorize `eri_naive`. Why not? (Recursion, calls to `exp` and `pow`, divisions that
   depend on the previous result.)

---

## Task 3: The better algorithm in C++, and a surprise

The default `CppBackend` uses `eri_sym8`: 8-fold symmetry, Schwarz screening, and shell-pair data computed once.
These are the stage-1 ideas, now in compiled code.

**Steps.**

```bash
python -m hfperf h2o  --backend cpp -q
python -m hfperf c2h4 --backend cpp -q
python -m hfperf c2h4 --backend numpy -q      # compare: stage 1, all in NumPy
```

Look at the **kernel tables**, not only at the total time.

**Look at the code** (`ext/cpp/hfcpp.cpp`). `make_pair` (the pair data), `quartet` (one shell quartet; the R table is
built iteratively from one Boys evaluation), `eri_sym8` (the loops over unique quartets). For J/K: `jk` (one pass
over the tensor) vs `jk_twopass` and `jk_naive`.

**Checkpoint.** For H₂O the ERI is now a few hundredths of a second (Pete: 0.042 s). But for C₂H₄ the **ERI is no
longer the top row**: `diag` (the stage-0 Jacobi diagonalization in Python) is. And the whole C₂H₄ SCF is *slower*
with `cpp` than with `numpy`.

Pete, C₂H₄: `cpp` total 5.65 s, of which diag 50 %, S,T,V 19 %, matmul 17 % and ERI only 13 %. `numpy` total 3.3 s.

**Questions.**

1. Why is the whole calculation slower with the faster integrals? (Which kernels does `CppBackend` leave in
   stage-0 Python, and which ones does `NumpyBackend` replace with LAPACK?)
2. **Amdahl's law.** If the ERI is 13 % of the time, what is the best total speed-up you can get by making the ERI
   infinitely fast? Which kernel would you port next?

---

## Task 4 (optional): What the compiler flags buy

```bash
python ext/cpp/build.py --all-profiles --verbose     # builds _hfcpp_O0, _hfcpp_O2, _hfcpp_O3, and the native build
python ext/cpp/bench.py flags h2o                    # times eri_naive with each build
```

Pete: `-O0` → `-O2` gives only 1.45× on `eri_naive`, and `-march=native` gives almost nothing. The time goes into
`exp`, `pow`, recursion and divisions, which no flag removes. The big gains came from the algorithm (Task 3) and from
leaving the interpreter (Task 2).

---

## Task 5: Build the Rust extension

The same kernels in Rust (`ext/rust/src/`), exposed to Python with PyO3 as the module `hfperf_rust`. The build tool is
`maturin`. Rust checks every array index at run time unless you tell it not to, which makes it a good place to measure
what memory safety costs.

**Steps.**

```bash
cd ext/rust
maturin develop --release       # = make build-rust; first time ~1–2 min (it downloads and compiles the crates)
cd ../..
python -m pytest -q tests/test_rust.py
```

`--release` matters: without it you get an unoptimized debug build. Always benchmark release builds.

**Checkpoint.** maturin ends with `Installed hfperf_rust-...`. The tests pass. `make doctor` says
`stage 2/4 Rust: ok`.

---

## Task 6: Rust, strict vs full

`RustBackend` has two modes. *Strict* compiles only the ERI and J/K, like `CppBackend`. *Full* (the default) also
computes S, T, V in Rust and uses LAPACK for diagonalization and NumPy for matrix multiply.

**Steps.**

```bash
python -m hfperf h2o  --backend rust --opt linalg=naive --opt onee=naive -q    # strict
python -m hfperf h2o  --backend rust -q                                        # full
python -m hfperf c2h4 --backend rust --opt linalg=naive --opt onee=naive -q    # strict
python -m hfperf c2h4 --backend rust -q                                        # full
```

**Look at the code** (`ext/rust/src/`).

* `eri_tab.rs`: `build_pairs`, `quartet::<C>`, `eri_sym8_tab::<C>`. The constant generic parameter `C` switches the
  bounds checks on or off **at compile time**, so both versions exist in the same module.
* `fock.rs`: `jk_index::<C>` (index arithmetic) vs `jk_iter` (safe iterators).
* `lib.rs`: the `#[pyfunction]` wrappers that Python sees as `hfperf_rust.eri_sym8`, `hfperf_rust.jk`, …
* `src/hfperf/backends/rust/backend.py`: the options `linalg` and `onee`.

**Checkpoint.** Strict Rust is close to C++ (Task 3), and the diagonalization again dominates C₂H₄. Full Rust is
several times faster, because LAPACK replaced Jacobi. Pete totals: strict H₂O 0.99 s, C₂H₄ 6.88 s; full H₂O 0.116 s,
C₂H₄ 1.74 s, benzene 92.5 s.

**Question.** C++ and Rust give nearly the same speed for the same algorithm. What then should decide which one a
research group uses?

---

## Task 7: What a bounds check protects

**Steps.**

1. Open `ext/rust/src/fock.rs`, function `jk_index`. Find

   ```rust
   for kl in 0..n * n {
   ```

   and change it to read one element too far:

   ```rust
   for kl in 0..n * n + 1 {
   ```

   Save.
2. Rebuild (only the changed file is recompiled):

   ```bash
   cd ext/rust && maturin develop --release && cd ../..
   ```

3. Call the J/K kernel directly on small random arrays, first with bounds checks, then without. Copy the whole
   block:

   ```bash
   python - <<'EOF'
   import numpy as np, hfperf_rust
   n = 4
   rng = np.random.default_rng(0)
   G = rng.random((n, n, n, n)); D = rng.random((n, n))
   J, K = hfperf_rust.jk(G, D, mode="iter")
   print("iterator version (not edited):", J[0, 0])
   try:
       J, K = hfperf_rust.jk(G, D, mode="checked")
       print("checked:", J[0, 0])
   except BaseException as e:
       print("checked version stopped:", type(e).__name__, e)
   J, K = hfperf_rust.jk(G, D, mode="unchecked")
   print("unchecked:", J[0, 0], "(compare with the iterator version)")
   EOF
   ```

**Checkpoint.** The checked version stops with Rust's `index out of bounds` message, raised in Python as
`PanicException`. The unchecked version reads memory past the end of the arrays: it prints a wrong number without
any warning, or the whole Python process crashes (`Segmentation fault`). Both outcomes are the point.

4. **Undo the edit and rebuild:**

   ```bash
   git checkout -- ext/rust/src/fock.rs
   cd ext/rust && maturin develop --release && cd ../..
   python -m pytest -q tests/test_rust.py
   ```

**What it costs.** Pete: the bounds checks make the ERI loop **1.6×** slower (1.57–1.68×,
`results/rust/safety_bounds_checks.csv`). In J/K, the safe iterator version `jk_iter` is the fastest of the three,
because the compiler can prove that every index is in range and drops the checks itself.

**Questions.**

1. A bounds check protects *memory*. Does it protect the *physics*? (An off-by-one inside one record of a big flat
   table stays inside the array and is not caught. Only the comparison with PySCF in the tests catches it.)
2. Is 1.6× a fair price in a research code? In a production code that runs for years?

---

## Task 8: Kernel timers, CPU time and memory

From here on: **measure, don't guess**. Every kernel call in `scf.py` is wrapped in a timer, and
`python -m hfperf.profiling` adds CPU time, memory and the machine description to it.

**Steps.**

```bash
python -m hfperf.profiling h2o  --backend numpy
python -m hfperf.profiling c2h4 --backend cpp
python -m hfperf.profiling h2o  --backend numpy --mode memory
```

Then see what a wrong thread setting does. Open a **new** terminal, where the `export` of Task 0 is not active,
and set the BLAS threads explicitly to 4:

```bash
OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m hfperf.profiling h2o --backend numpy
```

**Look at the code.** `src/hfperf/timing.py`, `timer()`: it records wall time (`time.perf_counter`), CPU time
(`time.process_time`, summed over all threads of the process) and, in memory mode, the Python-heap peak
(`tracemalloc`). `src/hfperf/profiling/run.py`, `profile_run()`.

**Checkpoint, and how to read it.**

* The header line gives `wall`, `cpu` and `peak RSS` (the most memory the whole process ever used).
* `share`: the largest row is the next thing to optimize. For C₂H₄ with `cpp`, that is `diag`, as in Task 3.
* `cpu/wall`: ~1.0 for a kernel that keeps one core busy. **Clearly above 1** means several cores were busy:
  BLAS started threads behind your back. On a development PC without `MKL_NUM_THREADS=1`, the NumPy `ERI` row showed
  `cpu/wall` 5.56. Your four-thread run may show the same effect, depending on how much of the kernel goes through
  BLAS calls. For a fair single-core comparison, pin the threads.
* `--mode memory` adds a `peak MB` column: the ERI row shows the N⁴ tensor (Pete: 1.5 MB for H₂O, 16.9 MB for C₂H₄;
  0.87 GB for benzene). Never take timings from memory mode: tracing every allocation slows Python code 2–4×.

**Questions.**

1. `tracemalloc` cannot see memory allocated inside the C++ or Rust extension, but `peak RSS` can. Why?
   Run `python -m hfperf.profiling c2h4 --backend cpp --mode memory` and compare the ERI `peak MB` with the
   `peak RSS`.
2. For benzene the tensor alone is 102⁴ × 8 bytes. Check that this is 0.87 GB. What happens for 300 basis functions?

---

## Task 9: Add your own timer

The timers are not magic: you can put one around any piece of code.

**Steps.**

1. Open `src/hfperf/scf.py`. Find the DIIS extrapolation, the block that starts with

   ```python
               while m > 1 and err_max > 1e-12:
   ```

2. Wrap the whole `while` block in a timer. Add one line above it, and indent the entire block (the `while` line and
   everything inside it, down to and including `break`) by four more spaces:

   ```python
               with timer("DIIS"):
                   while m > 1 and err_max > 1e-12:
                       B = [[0.0] * (m + 1) for _ in range(m + 1)]
                       ...
                       break
   ```

   (Select the lines and press `Tab` to indent them all at once.) `timer` is already imported at the top of the file.
3. Run

   ```bash
   python -m hfperf h2o --backend numpy -q
   python -m pytest -q -m "not slow" tests/test_naive.py
   ```

**Checkpoint.** A new row `DIIS` appears in the kernel table, with as many calls as there were SCF iterations.
The energy and the tests are unchanged. Is DIIS worth optimizing? Read its `share`.

4. Keep the edit or undo it with `git checkout -- src/hfperf/scf.py`. Either is fine.

---

## Task 10: Many runs, one table

One run answers one question. A *sweep* runs many (backend × molecule × threads) combinations, each in a fresh
process, and writes one tidy CSV with a row per run and kernel.

**Steps.**

1. Write a small sweep specification:

   ```bash
   cat > my_sweep.json <<'EOF'
   {"runs": [
     {"label": "numpy", "backend": "numpy", "molecules": ["h2o", "c2h4"]},
     {"label": "cpp",   "backend": "cpp",   "molecules": ["h2o", "c2h4"]},
     {"label": "rust",  "backend": "rust",  "molecules": ["h2o", "c2h4"]}
   ]}
   EOF
   ```

2. Run it:

   ```bash
   python tools/bench_sweep.py my_sweep.json --out results/my_laptop
   ```

3. Look at the table:

   ```bash
   python - <<'EOF'
   import pandas as pd
   d = pd.read_csv("results/my_laptop/sweep.csv")
   print(d.pivot_table(index=["label", "molecule"], columns="kernel", values="wall_s").round(3))
   print("max |E - E_PySCF| =", d.energy_error.abs().max())
   EOF
   ```

   (`pandas` is installed in the container. In a native install: `pip install pandas`.)

**Look at the code.** `tools/bench_sweep.py`: every run is a subprocess with the thread variables pinned
(`OMP_NUM_THREADS`, `RAYON_NUM_THREADS`, the BLAS variables), so peak memory is per run and nothing leaks between runs.
`tools/sweeps/` holds the specifications of the reference runs on Pete.

**Checkpoint.** A table with one row per (label, molecule) and one column per kernel. All energy errors are ~10⁻¹²
Eh or smaller. Compare your table with the Pete table in the [README](README.md#reference-numbers-pete-and-sooner-not-laptop-numbers).

---

## Task 11: Line-level and flame-graph profilers

The kernel timers tell you *which kernel*. These tools tell you *which line* and *which function inside a library*.

**Steps.**

1. A tiny script to profile:

   ```bash
   cat > run_h2o.py <<'EOF'
   from hfperf import load_molecule, rhf
   rhf(load_molecule("h2o"), "numpy", verbose=False)
   EOF
   ```

2. **py-spy**, a sampling profiler. It looks at the running program ~100 times per second, without changing it:

   ```bash
   py-spy record -o flame.svg -- python run_h2o.py
   ```

   Open `flame.svg` in VS Code (right-click → *Open With…* → a browser preview, or download it). Each bar is a
   function; its width is the share of time; the bars above it are the functions it called. Find `eri_shells` and
   `quartet_vector`.
3. **scalene** separates time spent in Python from time spent in native code (NumPy/BLAS), line by line:

   ```bash
   scalene --cli --reduced-profile run_h2o.py
   ```

   Look at the lines of `numpy_opt/eri.py`: how much of their time is "Python" and how much "native"?
4. (optional) **line_profiler** times every line of one function. Add the line `@profile` directly above
   `def quartet_vector(` in `src/hfperf/backends/numpy_opt/eri.py`, then run

   ```bash
   kernprof -l -v run_h2o.py
   ```

   and **remove the `@profile` line afterwards** (without `kernprof`, Python does not know `profile` and the program
   stops).

If a tool is missing (`command not found`), install the optional profilers with `pip install -e '.[profile]'`.

**Questions.**

1. In the flame graph, how wide is the part of the ERI that is NumPy's own C code, compared with the Python code
   around it? What does that say about the "139 µs of overhead per shell quartet" from Session 1?
2. Which tool would you use to find out why one *line* is slow? Which one for a program you cannot modify?

---

> **Instructor demo — hardware counters (`perf`, Pete).**
> `tools/perf_stat.sh benzene numpy out.csv` and `tools/perf_stat.sh benzene rust out.csv` count what the CPU
> itself saw. For the same benzene integrals, the NumPy ERI runs at **1.56 instructions per cycle (IPC)** and causes
> **191 million** last-level-cache misses. The Rust ERI runs at **IPC 3.08** with **1.8 million** misses.
> NumPy streams large temporary arrays through main memory; the compiled loop keeps its working set in the L1
> cache. (`results/sweep/perf_counters.csv`. A container on macOS or Windows runs in a virtual machine that
> does not expose these counters, so this one is a demo.)

---

## Summary

| you measured | the lesson |
|---|---|
| same algorithm, Python → C++ / Rust: ~44–80× | the interpreter was most of the cost |
| default C++: ERI 13 % of C₂H₄, Jacobi 50 % | Amdahl: speed up one kernel and the next one dominates |
| compiler flags: small effect | the algorithm and leaving Python matter more than `-O3` |
| bounds checks: 1.6× in the ERI loop; iterators are free | safety has a price, but not always; and it protects memory, not physics |
| timers, `cpu/wall`, peak memory, sweeps, flame graphs | decide from data; pin your threads before you compare |

Before you leave: `git status` shows no edits under `src/` or `ext/` except, if you kept it, the DIIS timer.
The built extensions (`_hfcpp*.so`, `hfperf_rust`) stay installed for Session 3.

**Next time** ([ARTIFACT3.md](ARTIFACT3.md)): all your cores, several computers, and a GPU.

Details and all measurements: [docs/stages/stage2_cpp.md](docs/stages/stage2_cpp.md),
[docs/stages/stage2_rust.md](docs/stages/stage2_rust.md), [docs/stages/stage3_profiling.md](docs/stages/stage3_profiling.md).
