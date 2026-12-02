# Chem179 — Where does the computing time go? A Hartree–Fock performance module

This repository holds `hfperf`, a restricted Hartree–Fock program (RHF/6-31G\*) written from scratch.
Every expensive step can be swapped for a faster implementation **without touching the physics**.
One SCF driver (`src/hfperf/scf.py`) asks a *backend* for seven kernels: the overlap S, kinetic T and
nuclear-attraction V matrices, the two-electron integrals (ERI), the Coulomb and exchange matrices J/K,
matrix multiply, and diagonalization. Each stage of the course is a backend that replaces one or two of these
kernels, so every speed-up can be traced to one change.

You already know the theory (Roothaan–Hall equations, the Fock matrix, the SCF cycle). This module is about
the *computer*: the interpreter, the memory hierarchy, compilers, profilers, cores, nodes and GPUs. We use one
calculation you understand completely as the test case. For every stage, the H₂O energy must stay
**−76.0105049953 Eh**, the same as PySCF.

There is no grading, no rubric and no written report. The tests check the code, not you.

---

## How the module works

Three class sessions. In each one the instructor explains a slide, then you run the step on your own laptop
and look at the code. The steps are written out in full in one file per session:

| session | file | stages | the question |
|---|---|---|---|
| 1 | [ARTIFACT1.md](ARTIFACT1.md) | 0 Python loops, 1 NumPy and the memory hierarchy | Why is the textbook code so slow? How much is *algorithm* and how much is *hardware*? |
| 2 | [ARTIFACT2.md](ARTIFACT2.md) | 2 C++ and Rust kernels, 3 profiling | What does a compiler buy, and how do we find the next bottleneck? |
| 3 | [ARTIFACT3.md](ARTIFACT3.md) | 4 threads and MPI, 5 GPU | What happens with more cores, more computers, a GPU? |

Who does what:

* **You**: finish [Setup](#setup-do-this-before-session-1) before Session 1. In class, follow the
  `ARTIFACT` file of the day step by step. Each step says what to type, which file and function to open,
  and what you should see.
* **The instructor**: presents the slides (`docs/slides/chem179_hf_performance.pdf`), runs the same steps on the
  projector, and runs the **instructor demos**. These need hardware a laptop does not have: a 32-core node,
  several nodes, or a data-centre GPU (OSU Pete and OU Sooner). They are marked with a box in each `ARTIFACT` file,
  and their results are stored in `results/`.

Every stage lives in the same checkout. You switch stages with one command-line flag (`--backend naive`,
`--backend numpy`, `--backend cpp`, ...), never with `git checkout`.

---

## Learning objectives

By the end of the module you should be able to:

| stage | backend | objective |
|---|---|---|
| 0 | `naive` | Explain why a correct, textbook-faithful Python loop is ~10³–10⁴× slower than it could be. Show that the ERI step is ~99 % of the time and grows like ~N^4.5. |
| 1 | `numpy` | Separate the two kinds of speed-up. *Doing less work* (8-fold symmetry, shell-pair reuse, screening) is one. *Doing the same work closer to the hardware* (memory layout, BLAS/LAPACK) is the other. Read a roofline: J/K is limited by memory bandwidth, matrix multiply by arithmetic. |
| 2 | `cpp`, `rust` | Measure what a compiled language buys for the *same* algorithm (~50–80×), and what compiler flags do not buy. State the memory-safety trade-off: bounds checks cost 1.6× in the ERI loop. |
| 3 | `hfperf.profiling` | Find the bottleneck from data (kernel timers, cProfile, line and flame profilers, hardware counters). Apply Amdahl's law: speeding up one kernel makes the next one dominant. |
| 4 | `cpp-omp`, `rust-rayon`, MPI | Parallelize the integral loop with threads (OpenMP, Rayon) and processes (MPI). Diagnose load imbalance, write conflicts and the serial fraction. Explain why Python threads do not help. |
| 5 | `gpu` | Explain what moves to a GPU and what the transfers cost. Quantify the FP32 vs FP64 accuracy problem and how mixed precision with FP64 re-anchoring solves it. |

## Who decides the *how*?

At each layer you write less of the "how" yourself and hand more of it to a tool or to the hardware.
Knowing where that boundary sits tells you which knob can still make a difference.

| layer (stage) | what **you** write | what the **tool / hardware** decides |
|---|---|---|
| Python loops (0) | every loop, index and recursion, one number at a time | the interpreter: type checks, boxing, reference counting on every `a*b`; the caches are invisible behind ~100 ns of overhead per operation |
| Memory layout, NumPy, BLAS/LAPACK (1) | the algorithm (symmetry, reuse, screening) and the array shapes; which operations become one array call | NumPy/BLAS: loop order, cache blocking, SIMD, `dgemm`/`dsyevd` internals; the memory hierarchy decides whether a kernel is limited by bandwidth or by arithmetic |
| Compiled C++ / Rust (2) | the same loops, now with explicit types and memory layout; the safety policy (checked vs unchecked indexing) | the compiler: register allocation, inlining, vectorization (often less than you hope); `-O2`, `-march=native` |
| Profiling (3) | the question ("which kernel? which line? cache misses?") | timers, cProfile, line_profiler, scalene, py-spy, `perf`: they report where time and memory went |
| Threads (4a) | which loop is parallel, how rows are handed out (static/dynamic/stealing), private vs atomic accumulation | the OpenMP runtime or Rayon scheduler and the OS: thread placement, P- vs E-cores, turbo clocks, shared memory bandwidth |
| MPI (4b) | how the work is split across ranks, and when they communicate (Allreduce, Bcast) | the MPI library and the network: message transport, latency, bandwidth; the slowest rank sets the pace |
| GPU (5) | what lives on the device, the precision, and (instructor demo) one GPU thread per integral quartet | the GPU: warps of 32 threads in lock-step, cuBLAS/cuSOLVER, the FP64:FP32 throughput ratio, PCIe transfers |

---

## Setup (do this before Session 1)

Plan 30–45 minutes, most of it waiting for downloads. **Do it at home, not in class.** The first container
build downloads ~1–2 GB.

There are three ways to get a working environment. Use the first one unless you have a reason not to.

| option | best for | what it cannot do |
|---|---|---|
| **A. Docker dev container** (recommended) | everyone: macOS (Apple Silicon or Intel), Windows, Linux | use a GPU; show P-/E-core effects; hardware counters on macOS/Windows |
| B. GitHub Codespaces | a laptop where Docker will not install | it gives 2 cores by default, so the thread experiments in Session 3 are limited |
| C. Native install ([docs/SETUP.md](docs/SETUP.md)) | the optional GPU part of Session 3 (Apple MPS or NVIDIA CuPy) | it is harder to set up, and the macOS compiler path is untested |

The container is one Linux system with every tool already installed: Python 3.12, NumPy/SciPy, g++ with OpenMP,
Rust with maturin, pybind11, Open MPI with mpi4py, and the profilers. Everyone then runs the same commands, and
your numbers can be compared with the Pete reference numbers.

### Option A: Docker dev container

**Step A1. Install three programs.**

1. Docker:
   * macOS: [Docker Desktop for Mac](https://docs.docker.com/desktop/setup/install/mac-install/). Choose the
     **Apple Silicon** download on an M1/M2/M3/M4 Mac and the **Intel** download otherwise. On the wrong one,
     everything runs under emulation and is several times slower.
   * Windows: [Docker Desktop for Windows](https://docs.docker.com/desktop/setup/install/windows-install/) with
     the **WSL 2 backend** (the installer's default). Reboot when it asks.
   * Linux: Docker Engine from your distribution, then add yourself to the `docker` group
     (`sudo usermod -aG docker $USER`, log out and back in).
2. [Visual Studio Code](https://code.visualstudio.com/).
3. In VS Code, the **Dev Containers** extension (Extensions panel → search "Dev Containers" → Install;
   publisher: Microsoft).

Check: open a terminal and run `docker run --rm hello-world`. It should print "Hello from Docker!".

**Step A2. Give Docker your CPUs and memory** (macOS and Windows only; Linux uses all of them).

Docker Desktop runs containers in a small virtual machine. By default it gets only part of your laptop.

* Docker Desktop → Settings (gear icon) → **Resources** → set **CPU limit** to *all* cores and **Memory limit**
  to at least **8 GB** (or half your RAM if you have 8 GB in total) → *Apply & restart*.
* Windows with the WSL 2 backend has no Resources sliders. Docker uses WSL's limits, which by default are all cores
  and half the memory. That is fine.

Session 3 measures how the speed changes with the number of cores. With only 2 cores given to Docker, you will see
almost nothing.

**Step A3. Get the repository.**

```bash
git clone https://github.com/MoriyaSuwako2524/CHEM179-PC.git chem179-hf-perf
```

(No git? On the GitHub page: *Code* → *Download ZIP*, then unzip.) On Windows, clone into your normal user
folder, for example `C:\Users\<you>\chem179-hf-perf`.

**Step A4. Open it in the container.**

1. VS Code → *File* → *Open Folder…* → choose `chem179-hf-perf`.
2. A pop-up says "Folder contains a Dev Container configuration file". Click **Reopen in Container**. If you
   miss it: press `Ctrl+Shift+P` (macOS: `Cmd+Shift+P`), type `Dev Containers: Reopen in Container`, press Enter.
3. The first time, Docker builds the image (**5–15 minutes**). Click *show log* to watch it. Later openings take
   seconds.
4. When it is done, the bottom-left corner of VS Code says **Dev Container: chem179-hf-perf**. Open a terminal
   with *Terminal* → *New Terminal*. That terminal runs **inside** the container, in the repository folder, with
   the environment already active. Every command in the `ARTIFACT` files is typed there.

The build ends by running `python tools/doctor.py` for you. Its output is in the build log.

**Step A4, without VS Code: the command line.** The same container with plain `docker` commands. Run them in a
terminal (macOS: Terminal; Windows: PowerShell; Linux: any shell), inside the `chem179-hf-perf` folder.

1. Build the image, once (5–15 minutes):

   ```bash
   docker build -t chem179 .devcontainer
   ```

2. Create the container and open a shell in it, once:

   * macOS / Linux:

     ```bash
     docker run -it --name chem179 --cap-add=SYS_PTRACE \
         -v "$PWD":/workspaces/chem179-hf-perf -w /workspaces/chem179-hf-perf chem179 bash
     ```

   * Windows PowerShell (one line):

     ```powershell
     docker run -it --name chem179 --cap-add=SYS_PTRACE -v "${PWD}:/workspaces/chem179-hf-perf" -w /workspaces/chem179-hf-perf chem179 bash
     ```

   * Windows Git Bash: the macOS/Linux command, with `MSYS_NO_PATHCONV=1 ` in front of `docker` (otherwise Git
     Bash rewrites `/workspaces/...` into a Windows path).

   `-v` makes your repository folder visible inside the container as `/workspaces/chem179-hf-perf`: edits you
   make with any editor on your laptop are seen inside at once, and files written inside (results, compiled
   extensions) appear on your laptop. `--cap-add=SYS_PTRACE` is needed only by `py-spy` in Session 2.
3. Inside the container (the prompt starts with `root@`), install the package, once:

   ```bash
   pip install -e '.[dev,mpi]' && (pip install -e '.[profile]' || echo 'optional profilers not installed')
   ```

4. Leave with `exit` (this stops the container). **Every later time**, re-enter the same container, with everything
   you installed and built still in place:

   ```bash
   docker start -ai chem179
   ```

   A second terminal into the running container: `docker exec -it chem179 bash`. To start over from scratch:
   `docker rm chem179`, then step 2 again.

Then continue with Step A5 in that shell. In the `ARTIFACT` files, "the container terminal" means this shell.

**Step A5. Check that it works.** In the VS Code terminal:

```bash
uname -m                              # x86_64 on Intel/AMD, aarch64 on Apple Silicon
nproc                                 # the CPU count Docker gave you (Step A2)
make doctor                           # which compilers, libraries and GPU paths this environment has
make test                             # ~10 s
python -m hfperf h2 --backend naive   # the first RHF calculation, well under a second
```

What you should see:

* `uname -m`: `aarch64` on an Apple Silicon Mac. If it says `x86_64` there, you installed the Intel Docker
  Desktop. Reinstall the Apple Silicon one, or every timing will be wrong.
* `make doctor`: `g++`, `cargo`, `rustc` and `mpirun` are found, and the line `stage 4 MPI` says `ok`. The C++,
  OpenMP and Rust lines say `not available` until you build them in Sessions 2 and 3. GPU says CPU fallback.
  That is expected in a container.
* `make test`: a summary such as `61 passed, 90 skipped` (the exact counts depend on what is installed). Skipped
  tests belong to extensions you have not built yet. There must be **no failures**.
* The H₂ run converges in 5 iterations and ends like this (from a development PC; your times will differ,
  the energy must not):

  ```
  converged: E(RHF) = -1.1267553135 Eh
  E(RHF) = -1.1267553135 Eh   converged=True
  wall time 0.033 s
  kernel          calls     wall s   share  cpu/wall
  ERI                 1     0.0192   81.2%         -
  diag                7     0.0019    7.9%         -
  S,T,V               1     0.0015    6.5%         -
  JK                  6     0.0006    2.4%         -
  matmul             24     0.0005    2.1%         -
  ```

If all five work, you are ready for Session 1. If not, see [Troubleshooting](#troubleshooting).

### Option B: GitHub Codespaces

1. Sign in to GitHub, open https://github.com/MoriyaSuwako2524/CHEM179-PC.
2. *Code* → *Codespaces* → *Create codespace on main*. It builds the same container in the cloud (~10 min the first
   time).
3. Do Step A5 in its terminal.

A personal GitHub account includes a monthly free allowance of Codespaces hours. **Stop the codespace after class**
(*Codespaces* page → … → *Stop*), or it keeps using that allowance. The default machine has 2 cores. Ask the
instructor before Session 3 if you need more.

### Option C: native install

Follow [docs/SETUP.md](docs/SETUP.md) (macOS with Homebrew, Linux, or Windows through WSL). You need it only for the
optional GPU step at the end of Session 3 (Apple MPS or an NVIDIA GPU), because a container cannot use your GPU.
You can keep the container for everything else.

---

## Everyday commands

All of them are run from the repository root, in the container terminal.

```bash
python -m hfperf MOLECULE --backend NAME [--opt KEY=VALUE ...] [-q] [--json out.json]
#   MOLECULE: h2 (4 basis functions), h2o (19), nh3 (21), ch4 (23), c2h4 (38), benzene (102), naphthalene (166)
#   NAME:     naive | numpy | cpp | rust | cpp-omp | rust-rayon | gpu
#   --opt:    constructor options of the backend, e.g. --opt eri_algorithm=naive
python -m hfperf.profiling MOLECULE --backend NAME [--mode timers|memory|cprofile]
make test            # correctness against stored PySCF numbers (skips what is not built)
make doctor          # what this environment can run
make build-cpp       # Session 2: C++ extension        make build-rust   # Session 2: Rust extension
make build-omp       # Session 3: OpenMP extension
```

Every run prints the SCF iterations, then `E(RHF) = ... Eh   converged=True`, the wall time and a table with
one row per kernel:

| column | meaning |
|---|---|
| `kernel` | `ERI` (two-electron integrals), `JK` (Coulomb + exchange from the ERIs), `S,T,V` (one-electron integrals), `diag` (diagonalization), `matmul` (matrix products) |
| `calls`, `wall s` | how often the kernel ran and its total time |
| `share` | its fraction of all kernel time. **The largest share is the next thing to optimize.** |
| `cpu/wall` | CPU time ÷ wall time: ~1 for one busy core, ~T when T cores are busy. Shown only for kernels ≥ 50 ms. |

The energy of each molecule must not change between backends. `make test` checks that.

---

## Repository map

| path | contents |
|---|---|
| `ARTIFACT1.md`, `ARTIFACT2.md`, `ARTIFACT3.md` | the step-by-step instructions for Sessions 1, 2 and 3 |
| `src/hfperf/scf.py` | the RHF driver with DIIS (the same for every stage) |
| `src/hfperf/cli.py` | `python -m hfperf ...` |
| `src/hfperf/backends/naive/` | stage 0: `integrals.py` (`hermite_E`, `hermite_R`, `eri_tensor`), `boys.py`, `fock.py` (`jk`), `linalg.py` (`matmul`, `jacobi_eigh`) |
| `src/hfperf/backends/numpy_opt/` | stage 1: `backend.py` (switches), `eri.py` (ERI ladder R0–R5), `shells.py`, `hermite.py`, `boys.py`, `onee.py`, `bench.py` |
| `benchmarks/matmul/` | stage 1: matrix-multiply ladder in Python (`py_ladder.py`) and C (`matmul.c`, `c_ladder.py`, STREAM + FMA peak) |
| `ext/cpp/`, `src/hfperf/backends/cpp/` | stages 2 and 4: C++17 + pybind11 kernels (`hfcpp.cpp`), `build.py`, benchmarks |
| `ext/rust/`, `src/hfperf/backends/rust/` | stages 2 and 4: Rust + PyO3 kernels (`src/*.rs`), built with maturin |
| `src/hfperf/timing.py`, `src/hfperf/profiling/` | stage 3: per-kernel timers, `python -m hfperf.profiling` |
| `src/hfperf/parallel/` | stage 4: `scaling.py` (strong scaling), `mp_eri.py` (Python multiprocessing counterexample), `mpi_fock.py` + `distribute.py` (MPI) |
| `src/hfperf/backends/gpu/`, `ext/cuda/` | stage 5: device layer `xp.py`, `GpuBackend`, CUDA ERI kernel `eri_md.cu`, precision study |
| `tools/` | `doctor.py`, `bench_sweep.py` + `sweeps/*.json`, `perf_stat.sh`, `make_reference.py` |
| `demo/pete/`, `demo/sooner/` | Slurm scripts for the instructor demos ([Pete](demo/pete/README.md), [Sooner](demo/sooner/README.md)) |
| `tests/` | pytest suite; `tests/data/` holds the PySCF reference energies and integrals |
| `results/` | the measured data behind every number in these documents |
| `docs/stages/` | one detailed write-up per stage ([index](docs/stages/README.md)); `docs/figures/`; `docs/slides/` (the lecture slides) |
| `.devcontainer/` | the container definition (`Dockerfile`, `devcontainer.json`) |
| `Makefile` | `make test`, `make doctor`, `make build-cpp`, `make build-rust`, `make build-omp`, ... |

---

## The whole story in one figure

![Total SCF time per stage and C2H4 time breakdown](docs/figures/fig_stages.png)

**(a)** Total RHF wall time against basis size for each stage. For H₂O it drops from 154 s (Python loops,
one core) to 0.075 s (C++ OpenMP, 32 cores), about 2,000×, with identical energies. **(b)** The share of
each kernel in the C₂H₄ SCF time. Every speed-up of one kernel hands the bottleneck to the next one. After
the ERI is compiled, the hand-written diagonalization takes half of the time. At 32 cores the
single-threaded one-electron integrals dominate (Amdahl's law). Measured on Pete (Xeon Gold 6226R) and
Sooner (A100).

## Reference numbers (Pete and Sooner, not laptop numbers)

One Pete node (Intel Xeon Gold 6226R, 2.9 GHz), one core per run unless noted. Total SCF wall time in seconds.
Source: [docs/stages/stage3_profiling.md](docs/stages/stage3_profiling.md),
[results/sweep/sweep_pete_6226R.csv](results/sweep/sweep_pete_6226R.csv).

| stage (backend) | cores | H₂O (19 bf) | C₂H₄ (38 bf) | benzene (102 bf) |
|---|---|---|---|---|
| 0 Python loops (`naive`) | 1 | 154 | 3258 | not run |
| 1 NumPy + algorithmic tricks (`numpy`) | 1 | 0.36 | 3.3 | 111 |
| 2 C++, same algorithm as stage 0 (`cpp --opt eri_algorithm=naive`) | 1 | 4.17 | 70.3 | not run |
| 2 C++ ERI + J/K only (`cpp`) | 1 | 0.659 | 5.65 | 151 |
| 2 Rust + LAPACK (`rust`) | 1 | 0.116 | 1.74 | 92.5 |
| 4 C++ OpenMP (`cpp-omp`) | 32 | 0.075 | 0.226 | 2.83 |
| 4 Rust Rayon (`rust-rayon`) | 32 | 0.0287 | 0.15 | 3.95 |
| 5 A100 GPU, FP64, CUDA ERI (Sooner) | 1 GPU | — | 0.133 | — |

All energies agree with PySCF to ~5×10⁻¹² Eh (the tests require 10⁻⁸ Eh). Each `ARTIFACT` file repeats the numbers
that belong to its steps.

**Caveats.** Most numbers are single runs (expect ~10–15 % noise, more on a laptop). The stage-4 thread and MPI
numbers come from Gold 6130F nodes (2.1 GHz, ~1.3× slower per core), and MPI was measured on 1–2 nodes only. The macOS
native build path and the Apple MPS GPU path were written but not run by the authors. **Compare ratios between
stages, not absolute seconds:** a laptop core often turbos higher than a server core, but a laptop has fewer cores,
less memory bandwidth and P/E-core asymmetry. The full N⁴ ERI tensor needs 0.87 GB for benzene and 6.1 GB for
naphthalene; with 8 GB for Docker, stop at benzene.

---

## Troubleshooting

| symptom | fix |
|---|---|
| "Reopen in Container" never appears | `Ctrl/Cmd+Shift+P` → `Dev Containers: Reopen in Container`. Check that the Dev Containers extension is installed and Docker Desktop is running (whale icon). |
| The container build fails while downloading | Check your network (university Wi-Fi sometimes blocks Docker Hub; try another network), then `Ctrl/Cmd+Shift+P` → `Dev Containers: Rebuild Container`. |
| Everything is very slow on an Apple Silicon Mac | `uname -m` says `x86_64`: you have the Intel build of Docker Desktop. Install the Apple Silicon build. |
| `docker run` says `Unable to find image 'chem179:latest'` / `pull access denied for chem179` | The image has not been built yet: run `docker build -t chem179 .devcontainer` first (Step A4, command line, step 1). `chem179` is a local image, so `docker login` does not help. |
| `nproc` shows 2 (or another small number) | Docker Desktop → Settings → Resources → CPU limit (Step A2). |
| A run is killed (`Killed` or exit code 137) | Docker ran out of memory: raise the memory limit, or use a smaller molecule. |
| `make test` reports failures (not skips) | Run `git status`: did you leave an edit from an exercise in place? `git checkout -- <file>` restores a file. Otherwise tell the instructor. |
| `ModuleNotFoundError: hfperf` | You are not in the container terminal, or the post-create step failed: run `pip install -e '.[dev,mpi]'` in the repository root. |
| A build in Session 2 or 3 fails | Do not lose time in class: follow the instructor's screen and fix it afterwards. The error message plus `make doctor` output is what the instructor needs. |
| The VS Code terminal says `root@...` | That is normal. You are the root user *inside* the container only. |

---

## Credits

* Basis set: 6-31G\* from the [Basis Set Exchange](https://www.basissetexchange.org/)
  (`src/hfperf/data/6-31gs.json`).
* [PySCF](https://pyscf.org/) was used **only** to generate the reference energies and integrals in
  `tests/data/` (`tools/make_reference.py`). `hfperf` itself does not depend on it.
* Integrals follow the McMurchie–Davidson scheme (Hermite Gaussians, Boys function).
* Compute: OSU High Performance Computing Center (Pete) and OU Supercomputing Center for Education &
  Research (OSCER, Sooner).
* Developed for Chem179 (theory & computational chemistry seminar), Brandeis University.
