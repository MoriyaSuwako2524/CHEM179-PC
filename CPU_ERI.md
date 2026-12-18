# CPU ERI optimization

This version changes the full-tensor paths of `cpp-omp` and `rust-rayon` from CHEM179-PC commit `fada77513dcf46818f9c385f248b13c40f807da7`. The original single-thread teaching backends, direct J/K integral algorithm, MPI partitioning and GPU kernels remain available. Timing tables in the course material describe the original code.

## Algorithm

Each pair of shells has a common set of primitive product centers and exponents. For each surviving primitive shell quartet, the code evaluates a single Boys vector and an in-place McMurchie–Davidson Coulomb table for all its Cartesian components. It skips exactly zero Hermite coefficients. The original AO-pair order determines which pair is the bra, including for interleaved shell pairs. Screening still uses each AO pair's own Schwarz factor with the default threshold of 1e-12. The API still returns a dense FP64 tensor of shape (N,N,N,N).

* C++ uses parallel first touch on large outputs. It retains the original quartet kernel for pure s bases and for angular momenta above d. Time to clear the output is included in setup.
* Rust partitions the packed triangle into disjoint mutable rows, groups them by shell pair, and expands contiguous runs before mirroring the ket triangle. Explicit thread counts reuse the last Rayon pool on the calling thread until the thread count or process changes.
* Scheduling and block sizes in the optimized tensor loop refer to shell-pair groups. Statistics for computed and screened integrals still count unique AO quartets.

## Reproduce

From the repository root in an activated Linux virtual environment with g++, OpenMP and Rust installed, run

```bash
python -m pip install -e ".[dev]" pybind11 maturin pyscf
make build-omp
make build-rust
python -m pytest -q tests/test_parallel.py
THREADS=8 python tools/benchmark_cpu_eri.py h2o c2h4 benzene
```

Omit the molecule list to include all seven systems. Allow at least 10 GiB available RAM for naphthalene. To measure the unmodified version, use the same script from the root of a separately compiled baseline checkout. The optional PySCF dependency is used by the benchmark only.

## Reading the measurements

See `results/cpu_eri/summary.csv` for wall times in seconds. Ratios named `speedup` divide the original backend time by its optimized time. Ratios named `optimized_over` divide optimized time by the PySCF time. All include allocation and materialization. Molecular setup, reference normalization, J/K, diagonalization and SCF are outside the timed region.

* PySCF s1 directly generates the dense tensor. The s8 restored measurement includes both compressed integral evaluation and `ao2mo.restore(1, ...)`. Packed-only time is a separate measurement of a smaller output.
* Intel Core Ultra 7 255H, Ubuntu on WSL2, eight threads, Python 3.12, NumPy 2.5.5, PySCF 2.15.1, GCC 15.2 with -O3 -march=native -fopenmp, Rust 1.93.1 release profile. All systems use the bundled Cartesian 6-31G* basis and geometries.
* The median of seven runs is reported for systems up to 38 functions, three for benzene and one run for naphthalene. Repeated cases have one warm-up. Short calls are sensitive to scheduling. A single naphthalene measurement is sensitive to memory pressure and page faults.
* `max_abs_change` compares each backend against its own original FP64 results. Rust tensors were checked by SHA-256. For C++ the largest molecule was checked against the original packed unique values with permutation symmetry verified. The separate RHF validation table compares converged energies with the repository's PySCF references.
