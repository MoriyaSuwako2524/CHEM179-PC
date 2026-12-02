# Laptop setup

> **Recommended: use the Docker dev container** described in the [README](../README.md#setup-do-this-before-session-1).
> It has every tool of every session preinstalled. This page is the *native* install, which you need only for
> the optional GPU step of Session 3 (Apple MPS or an NVIDIA GPU), or if Docker cannot run on your laptop.

Do this **before the first session**. It takes 15–30 minutes, most of it downloads. What you need per stage:

| stage | needs | required? |
|---|---|---|
| 0, 1, 3 | Python ≥ 3.10, NumPy, SciPy, pytest | yes |
| 1 (matmul ladder in C), 2 C++ | a C++17 compiler + `pybind11` | strongly recommended |
| 2 Rust, 4 Rayon | `rustup` + `maturin` | recommended |
| 4 OpenMP | compiler with OpenMP (`libomp` on macOS) | recommended |
| 4 MPI | an MPI library + `mpi4py` | optional |
| 5 GPU | `cupy-cuda12x` (NVIDIA) or `torch` (Apple Silicon) | optional (a CPU fallback exists) |

If any optional part fails to install, skip it. Every stage has an instructor demo and stored results
(see [the last section](#if-a-stage-does-not-build)).

## 1. Get the code and a Python environment

All platforms (inside WSL on Windows):

```bash
git clone https://github.com/MoriyaSuwako2524/CHEM179-PC.git chem179-hf-perf
cd chem179-hf-perf
python3 -m venv .venv                 # or: conda create -n chem179 python=3.12 && conda activate chem179
source .venv/bin/activate             # every new terminal: activate again
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"     # = make install
```

An **activated** virtualenv or conda environment matters for the Rust stage: `maturin develop` installs into
the active environment.

## 2. Platform-specific tools

### macOS (Apple Silicon or Intel)

```bash
xcode-select --install                # Apple clang + linker (needed by C++ and Rust)
# Homebrew, if you do not have it: https://brew.sh
brew install python@3.12              # if your python3 is older than 3.10
brew install libomp                   # OpenMP runtime for Apple clang (stage 4)
brew install open-mpi                 # optional, stage 4 MPI
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
source "$HOME/.cargo/env"
python -m pip install pybind11 maturin
```

The macOS build path (Apple clang, `-undefined dynamic_lookup`, `-mcpu=native`, brew libomp) is written in
`ext/cpp/build.py` but has **not been tested** by the authors. Please tell the instructor what happens.

### Linux (Ubuntu/Debian; adapt package names for other distributions)

```bash
sudo apt update
sudo apt install build-essential python3-venv python3-dev      # g++ (OpenMP included), headers
sudo apt install libopenmpi-dev openmpi-bin                    # optional, stage 4 MPI
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
source "$HOME/.cargo/env"
python -m pip install pybind11 maturin
```

### Windows: use WSL

The compiled stages do not support native Windows (MSVC). Use the Windows Subsystem for Linux:

1. In PowerShell **as administrator**: `wsl --install` (installs Ubuntu), then reboot.
2. Open the *Ubuntu* app, create a user, and follow the **Linux** instructions above inside it.
3. Clone the repository inside the Linux file system (`~/chem179-hf-perf`), not under `/mnt/c/...`. File
   access across the Windows boundary is much slower and distorts timings.
4. VS Code: install the *WSL* extension and run `code .` from the Ubuntu terminal.

Stages 0, 1 and 3 also run in native Windows Python (`python -m pip install -e ".[dev]"`). The authors
developed those stages that way, but we will not support it in class.

### Alternative: dev container

`.devcontainer/` holds a Docker image (Python 3.12, g++ with OpenMP, Open MPI, Rust, perf). To use it, open the repository
in VS Code and run *Dev Containers: Reopen in Container*. Requires Docker
Desktop. Timings inside Docker on macOS run in a VM and are not representative.

## 3. Check: `make doctor`

```bash
make doctor          # or: python tools/doctor.py
make test            # or: python -m pytest -q -m "not slow"
```

`doctor` prints your platform, NumPy's BLAS library, the compilers found (`c++`, `g++`, `clang++`, `cargo`,
`rustc`, `mpirun`), `libomp` on macOS, and one line per optional stage:

```
stage 2 C++      : not available (ModuleNotFoundError)   <- normal until you run python ext/cpp/build.py
stage 4 OpenMP   : not available (ModuleNotFoundError)   <- until python ext/cpp/build.py --openmp
stage 2/4 Rust   : not available (ModuleNotFoundError)   <- until maturin develop --release
stage 4 MPI      : not available (ModuleNotFoundError)   <- until pip install mpi4py
GPU      : no cupy/torch installed (CPU fallback)
```

The compiled modules are built **in class**. Before the first session it is enough that the compilers and
`cargo` are found and `make test` passes. Tests for unbuilt extensions show as `s` (skipped).

Optional, before session 2 (saves class time):

```bash
python ext/cpp/build.py                       # C++ module, a few seconds
python ext/cpp/build.py --openmp              # OpenMP module (macOS: needs brew libomp)
cd ext/rust && maturin develop --release && cd ../..    # Rust module, ~30 s the first time
python -m pip install -e ".[profile]"         # line_profiler, scalene, py-spy, memray (not on Windows)
python -m pip install -e ".[mpi]"             # mpi4py; needs the MPI library installed above
make doctor
```

## 4. Optional GPU extras (stage 5)

| your laptop | install | notes |
|---|---|---|
| NVIDIA GPU, Linux or WSL | `python -m pip install cupy-cuda12x` | needs a recent NVIDIA driver (on WSL: the Windows driver; do not install a Linux driver inside WSL) |
| Apple Silicon (M1–M4) | `python -m pip install torch` | Metal (MPS) has **no FP64**: FP32 and mixed precision only; `eigh` may fall back to the CPU; untested by the authors |
| anything else | nothing | `--target numpy` runs the same code on the CPU and emulates FP32 exactly |

Check with `make doctor` (`GPU : CuPy ...` or `GPU : Apple MPS via PyTorch (FP32 only)`).

## If a stage does not build

Do not spend class time debugging a toolchain. Skip the build and:

1. Follow the instructor's screen. Every live demo uses the same commands as the ARTIFACT files.
2. Read the measured numbers in the stage doc ([index](stages/README.md)) and in `results/`.
3. Continue with the next stage. Each backend depends only on stage 0/1, which always works. The test suite skips
   whatever is missing.

Common problems:

* `maturin develop`: "Couldn't find a virtualenv or conda environment" → activate one, or use
  `python -m pip install ./ext/rust`.
* `ImportError ... python ext/cpp/build.py --openmp` from `--backend cpp-omp` → the OpenMP module is not
  built (macOS: `brew install libomp` first).
* A rebuilt extension is not picked up → start a **new** Python process; a running interpreter keeps the old module.
* `mpirun` hostname errors on macOS → prefix with `OMPI_MCA_btl_tcp_if_include=lo0`; more ranks than cores
  need `--oversubscribe`.
* Instructor-only machines (Pete, Sooner): [demo/pete/README.md](../demo/pete/README.md),
  [demo/sooner/README.md](../demo/sooner/README.md).
