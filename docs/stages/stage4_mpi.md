# Stage 4b — Distributed memory: MPI direct SCF with mpi4py

**What changes:** the work of one Fock build is split across **processes** that share no memory. These are MPI
"ranks", possibly on different computers. Each rank computes part of the two-electron integrals and builds a
*partial* J and K. One collective operation, `MPI_Allreduce`, sums the partial matrices so that every rank holds the
full J and K. This is the classic replicated-data **parallel direct SCF**:

* **replicated data:** every rank holds the basis set, D, J, K and F. These are N×N, i.e. small (benzene: 83 kB each).
* **distributed work:** the unique pair rows `ij` (all quartets `(ij|kl)`, `kl ≤ ij`) are divided among the ranks.
* **communication per iteration:**
  * one Allreduce of 2N² doubles (benzene 166 kB, naphthalene 441 kB);
  * one Bcast of the new density D (N² doubles) from rank 0, which does the cheap N×N steps (Fock matrix, energy,
    DIIS, diagonalization).

Each rank runs the compiled integral-direct kernel from stage 4a (`DirectJK`, C++ or Rust), restricted to its own
rows, optionally with threads inside the rank ("hybrid MPI + OpenMP").

| file | role |
|---|---|
| `src/hfperf/parallel/mpi_fock.py` | the mpi4py driver (SCF loop, timing of compute / wait / Allreduce / Bcast per iteration and rank) |
| `src/hfperf/parallel/distribute.py` | how rows are split: `block`, `cyclic`, `weighted`, `lpt` (+ `pair_cost_model`) |
| `ext/cpp/hfcpp.cpp` `DirectJK(rows=...)`, `ext/rust/src/par.rs` `DirectCore` | the per-rank kernel (owns only its rows) |
| `tests/test_parallel.py` | rank partitions sum to the full J/K; 1- and 2-rank SCF reproduce the reference energy |
| `demo/pete/04_mpi.sbatch` | the instructor runs (`sbatch -N 1/2/4 ...`) |

## The driver in brief

```python
rows = distribute(npair, size, rank, "lpt", costs)      # my share of the pair rows
djk  = ext.DirectJK(*basis_arrays, tol, store, rows, threads)
for it in range(max_iter):
    Jl, Kl = djk.build(D, threads, "private", "dynamic", 1)   # compute: only my quartets
    comm.Barrier()                                             # wait: = load imbalance
    comm.Allreduce(np.stack([Jl, Kl]), JK, op=MPI.SUM)         # communication
    if rank == 0:  F = H + J - K/2; DIIS; diagonalize; D = new density   # serial
    comm.Bcast(D, root=0)
```

The Barrier is there only so that the time spent waiting for the slowest rank (imbalance) is not mixed into the
Allreduce time. `--no-barrier` removes it.

### How to split the rows: count is not cost

| scheme | rule | balanced in |
|---|---|---|
| `block` | equal number of contiguous rows | nothing: row `ij` holds `ij+1` quartets, so the last rank gets ~2× the mean |
| `weighted` | contiguous rows, equal number of quartets | quartet **count** only |
| `cyclic` | round robin r, r+P, r+2P, … | count; cost roughly |
| `lpt` | greedy "longest processing time first" with a cost model: pair weight w_ij = (#primitive pairs) × (#Hermite terms); row cost ≈ w_ij · Σ_kl≤ij w_kl | estimated **time** |

A (dd|dd) quartet costs hundreds of times more than an (ss|ss) quartet. Contiguous blocks of rows group pairs of the
same type, so equal quartet counts do **not** mean equal time (see the `weighted` rows below).

## Commands

Laptop (one machine; MPI ranks are separate processes communicating through shared memory):

```bash
pip install mpi4py            # needs an MPI library: macOS `brew install open-mpi`; Ubuntu `sudo apt install libopenmpi-dev openmpi-bin`
python ext/cpp/build.py --openmp   # (or the serial build) - the per-rank kernel
mpirun -n 2 python -m hfperf.parallel.mpi_fock c2h4
mpirun -n 4 python -m hfperf.parallel.mpi_fock benzene --dist cyclic
mpirun -n 4 python -m hfperf.parallel.mpi_fock benzene --dist block       # imbalance: watch "wait"
mpirun -n 4 python -m hfperf.parallel.mpi_fock benzene --dist lpt
mpirun -n 2 python -m hfperf.parallel.mpi_fock benzene --threads 2        # hybrid 2 ranks x 2 threads
# the same algorithm with threads instead of ranks, for comparison:
python -m hfperf.parallel.scaling scf benzene --backend cpp-omp --threads 4 --opt fock=direct
```

On a laptop, use at most as many ranks as physical cores. With more, add `--oversubscribe` (Open MPI) and expect
slowdowns. On macOS, if `mpirun` cannot resolve the hostname, prefix the command with
`OMPI_MCA_btl_tcp_if_include=lo0`. The laptop commands were not run by the authors.

Pete (instructor): `module load openmpi-4.1.1/gcc11`, mpi4py 4.1.2 built against it
(`MPICC=$(which mpicc) pip install --no-binary=mpi4py mpi4py`), then `sbatch -N 2 demo/pete/04_mpi.sbatch`.
**Interconnect:** this Open MPI build has no PSM2 component, and its verbs BTL fails to initialize the Omni-Path
adapter ("error in device init"). The first multi-node attempt with TCP on all interfaces hung, because ranks
connected through different NICs. The working setting is TCP over IPoIB:
`OMPI_MCA_btl=self,vader,tcp OMPI_MCA_btl_tcp_if_include=ib0 OMPI_MCA_oob_tcp_if_include=ib0` (set in the script).

## Measured results

Pete, partition `express` restricted to Xeon Gold 6130F nodes (32 cores, 2.1 GHz), one rank per core,
`OMP_NUM_THREADS=1` unless "hybrid". Open MPI 4.1.1, C++ `DirectJK` kernel (g++ 11.2). Times per SCF iteration are
in **milliseconds**, taken as the maximum over ranks and averaged over iterations 2…end. "compute" is the slowest
rank's local build, "wait" the longest Barrier wait, and "Bcast" includes waiting for rank 0's serial step.
Single runs.

### 1. Strong scaling across ranks and nodes

| run | nodes | ranks × threads | split | SCF total (s) | compute | wait (imbalance) | Allreduce | Bcast | rank-0 serial | quartet imbalance | abs. error (Eh) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| benzene | 1 | 4×1 | cyclic | 132.24 | 10065.4 | 1144.5 | 0.43 | 2.78 | 2.70 | 1.001 | 2.6e-12 |
| benzene | 1 | 16×1 | cyclic | 36.24 | 2698.7 | 332.6 | 0.57 | 3.03 | 2.88 | 1.007 | 2.7e-12 |
| benzene | 1 | 32×1 | cyclic | 21.63 | 1582.3 | 184.3 | 0.73 | 3.79 | 3.54 | 1.009 | 2.6e-12 |
| benzene | 1 | 32×1 | lpt | 21.44 | 1563.2 | 162.3 | 0.74 | 3.79 | 3.55 | 1.059 | 2.8e-12 |
| benzene | 2 | 64×1 | cyclic | 12.58 | 882.7 | 223.4 | 3.63 | 4.28 | 3.09 | 1.016 | 3.0e-12 |
| benzene | 2 | 64×1 | lpt | 11.72 | 809.0 | 134.6 | 4.00 | 4.63 | 3.32 | 1.092 | 2.7e-12 |
| benzene hybrid | 1 | 1×32 | cyclic | 20.70 | 1489.1 | 0.0 | 0.23 | 0.01 | 3.36 | 1.000 | 2.8e-12 |
| benzene hybrid | 2 | 2×32 | lpt | 11.20 | 760.9 | 4.3 | 0.65 | 3.38 | 3.16 | 1.004 | 2.7e-12 |
| naphthalene | 1 | 32×1 | cyclic | 136.83 | 8390.6 | 1053.7 | 1.52 | 8.50 | 7.83 | 1.016 | 5.3e-12 |
| naphthalene | 1 | 32×1 | lpt | 138.92 | 8517.2 | 1121.0 | 1.67 | 8.63 | 7.72 | 1.055 | 4.9e-12 |
| naphthalene | 2 | 64×1 | cyclic | 73.99 | 4452.8 | 913.6 | 2.55 | 8.52 | 7.77 | 1.044 | 5.1e-12 |
| naphthalene | 2 | 64×1 | lpt | 71.68 | 4313.3 | 763.4 | 2.47 | 8.47 | 7.75 | 1.107 | 5.3e-12 |
| naphthalene hybrid | 1 | 1×32 | cyclic | 127.70 | 7822.3 | 0.0 | 0.46 | 0.01 | 8.53 | 1.000 | 4.7e-12 |
| naphthalene hybrid | 2 | 2×32 | lpt | 66.01 | 3970.8 | 68.1 | 1.21 | 8.46 | 8.20 | 1.005 | 4.8e-12 |

Reference points: one direct Fock build on **one** thread takes 35.6 s (benzene) and 197 s (naphthalene)
on this CPU (stage 4a, table 5).

* Benzene, 64 ranks on 2 nodes: 809 ms per build
  → speedup 44× on the compute part. Naphthalene, 64 ranks:
  4313 ms → 46×.
  Going from 1 node to 2 nodes halves the compute time almost exactly.
* **Communication is negligible for these molecules.** The Allreduce of J and K takes 0.4–4 ms and the Bcast 3–9 ms,
  against 0.8–8.5 s of compute per iteration, i.e. < 1 % of the iteration. The cross-node Allreduce (2 nodes,
  ~4 ms) is ~5× slower than the on-node one (~0.7 ms), but that hardly matters here.
* **The real loss is imbalance.** Even with `cyclic` or `lpt`, the slowest rank waits 11–25 % of the compute time (1 node: 12–13 %; 2 nodes: 17–25 %).
  `lpt` helps a little (benzene, 2 nodes: wait 135 ms vs 223 ms), but its cost model is crude: it ignores Schwarz
  screening, the Boys-function branches and per-core clock differences.
* **Hybrid is the best layout:** one rank per node × 32 OpenMP threads (`dynamic` schedule inside the node). Benzene
  on 2 nodes takes 11.2 s vs 11.7 s
  with 64 single-thread ranks. Naphthalene takes 66.0 s vs
  71.7 s. Inside a node the dynamic schedule balances the work, so only
  2 "big" ranks need a static split. The data are reduced over 2 ranks instead of 64.
* **4 nodes were not measured.** The `express` partition allows at most 2 nodes per job, and the 4-node job on the `skylake` partition never left the queue (low fair-share priority) before this report was written. The 4-node rows are therefore missing; rerun `sbatch -N 4 demo/pete/04_mpi.sbatch`.

### 2. Static work distributions (benzene)

| run | nodes | ranks × threads | split | SCF total (s) | compute | wait (imbalance) | Allreduce | Bcast | rank-0 serial | quartet imbalance | abs. error (Eh) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| benzene | 1 | 32×1 | block | 47.43 | 3565.4 | 3503.0 | 0.87 | 3.64 | 3.40 | 1.948 | 2.8e-12 |
| benzene | 1 | 32×1 | weighted | 39.45 | 2956.3 | 2296.2 | 0.81 | 3.50 | 3.26 | 1.015 | 2.8e-12 |
| benzene | 1 | 32×1 | cyclic | 21.63 | 1582.3 | 184.3 | 0.73 | 3.79 | 3.54 | 1.009 | 2.6e-12 |
| benzene | 1 | 32×1 | lpt | 21.44 | 1563.2 | 162.3 | 0.74 | 3.79 | 3.55 | 1.059 | 2.8e-12 |
| benzene | 2 | 64×1 | block | 24.23 | 1774.2 | 1762.9 | 3.61 | 4.42 | 3.19 | 1.997 | 2.6e-12 |
| benzene | 2 | 64×1 | weighted | 21.50 | 1566.7 | 1244.8 | 3.73 | 4.90 | 3.20 | 1.019 | 2.6e-12 |
| benzene | 2 | 64×1 | cyclic | 12.58 | 882.7 | 223.4 | 3.63 | 4.28 | 3.09 | 1.016 | 3.0e-12 |
| benzene | 2 | 64×1 | lpt | 11.72 | 809.0 | 134.6 | 4.00 | 4.63 | 3.32 | 1.092 | 2.7e-12 |

* `block` (equal numbers of contiguous rows): quartet imbalance 1.95–2.0, and the rank with the last rows makes
  everybody wait ~3.5 s (1 node) every iteration. The SCF takes 2.2× longer than `cyclic`.
* `weighted` (equal quartet *counts*, contiguous): the count imbalance is only 1.015, yet the wait is still 2.3 s
  (1 node). The cost per quartet varies too much between (ss|ss)-like and (dd|dd)-like rows.
* `cyclic` and `lpt` interleave the rows, so cheap and expensive rows are mixed on every rank.

### 3. Where communication starts to dominate

| run | nodes | ranks | compute (ms) | wait (ms) | Allreduce (ms) | Bcast (ms) | (Allreduce+Bcast)/iteration |
|---|---|---|---|---|---|---|---|
| H₂O (19 bf) | 1 | 32 | 4.61 | 3.69 | 0.53 | 0.68 | 12.2 % |
| H₂O (19 bf) | 2 | 64 | 2.84 | 2.59 | 0.66 | 0.73 | 19.2 % |
| C₂H₄ (38 bf) | 1 | 32 | 48.07 | 25.62 | 0.15 | 0.77 | 1.2 % |
| C₂H₄ (38 bf) | 2 | 64 | 30.01 | 20.23 | 1.36 | 1.51 | 5.3 % |
| benzene, semi-direct (store) | 1 | 32 | 2.08 | 0.30 | 0.46 | 2.98 | 40.1 % |
| benzene, semi-direct (store) | 2 | 64 | 1.88 | 1.32 | 3.48 | 4.63 | 57.6 % |
| benzene, IPoIB (ib0) | 2 | 64 | 809.04 | 134.56 | 4.00 | 4.63 | 0.9 % |
| benzene, Ethernet (en0) | 2 | 64 | 815.26 | 137.25 | 60.36 | 29.12 | 8.6 % |

* For small molecules, the compute per rank is only milliseconds. H₂O on 64 ranks has 2.8 ms of compute and ~1.4 ms
  of Allreduce + Bcast. Going from 32 to 64 ranks no longer pays off: 0.137 s → 0.141 s total.
* **Semi-direct (`--store`):** once each rank caches its integrals, a build takes ~2 ms. Communication then accounts
  for **40 % (1 node) to 58 % (2 nodes)** of the iteration, and adding the second node makes the iteration *slower*
  (Allreduce 0.46 → 3.5 ms).
* **The network matters when communication matters.** Over Ethernet (`en0`) the 2-node Allreduce takes 60 ms instead
  of 4 ms over IPoIB (15× slower), and the Bcast 29 ms instead of 5 ms. For direct benzene this is still only ~9 %
  of the iteration (12.4 s vs 11.7 s total). For the semi-direct variant it would dominate completely (estimate,
  not measured).
* Rule of thumb: communication matters once the compute per rank per iteration falls to roughly 10–100× the latency
  of one collective (a few ms across nodes here).

### 4. "Laptop" experiment: P MPI ranks vs P threads on one machine (benzene, direct SCF, 1 node)

| P | MPI: P ranks (s) | OpenMP: P threads (s) | MPI / threads |
|---|---|---|---|
| 4 | 132.2 | 124.5 | 1.06 |
| 16 | 36.2 | 34.4 | 1.05 |
| 32 | 21.6 | 20.7 (1 rank × 32 threads) | 1.04 |


On one machine, MPI ranks and OpenMP threads run the same direct algorithm at nearly the same speed: the MPI version
is 4–6 % slower. The extra MPI costs are the static split (wait 11–12 %; the threads use a dynamic schedule), plus
Python start-up and the redundant basis setup in every rank. Communication through shared memory is < 1 ms.
On a laptop, MPI buys nothing over threads. It only pays off once the work no longer fits on one machine.

## Accuracy

Every MPI run reproduces the reference RHF energy within 1e-8 Eh. The largest deviation is 5.3e-12 Eh (naphthalene);
benzene is 2.6–3.0e-12 Eh for every rank count, distribution, network and hybrid layout (`abs_err_vs_ref` in
`results/parallel/mpi.csv`). `tests/test_parallel.py` checks that the partial J/K of 5 row partitions sum to the full
J/K, that empty partitions are handled, and that 1- and 2-rank SCF (cyclic, block, lpt) give the reference energy.
All passed on Pete.

## Notes and caveats

* **Partition and CPU.** The data come from Gold 6130F nodes (express partition, skylake node list), not from
  cascadelake as originally planned. They are consistent with stage 4a, which ran on the same CPU type.
* **Missing data.** 4-node runs are missing (see above). The multi-node data cover 1–2 nodes (32–64 ranks).
* **Single runs.** Each value is a single run. The barrier-separated timing adds one `MPI_Barrier` per iteration;
  that costs < 1 ms.
* **Laptop path.** The laptop commands (macOS/Linux `mpirun -n 2/4`) were not run by the authors. The 1-node rows
  with 4 and 16 ranks emulate that experiment on a cluster node.
