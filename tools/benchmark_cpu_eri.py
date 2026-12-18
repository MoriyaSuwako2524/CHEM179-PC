"""CPU ERI timing for CHEM179-PC, commit fada775.
Run from the repository root with both CPU extensions and PySCF installed.
    python tools/benchmark_cpu_eri.py > timings.csv
    python tools/benchmark_cpu_eri.py --s8-only > symmetry.csv
Use THREADS=8 by default. Allow 10 GiB available RAM for naphthalene.
One untimed warm-up per method except for naphthalene. Output in seconds.
"""
import csv
import os
import statistics
import sys
import time
from pathlib import Path

threads = int(os.environ.get("THREADS", "8"))
os.environ.update(OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", OMP_DYNAMIC="FALSE")
sys.path[:0] = [str(Path.cwd() / p) for p in ("src", "tools", ".")]
import pyscf
from pyscf import ao2mo
from make_reference import pyscf_basis, load_molecule, ALL
from hfperf import build_basis
from hfperf.backends.cpp.backend import CppOmpBackend
from hfperf.backends.rust.backend import RustRayonBackend

pyscf.lib.num_threads(threads)
print("PySCF", pyscf.__version__, "threads", pyscf.lib.num_threads(), file=sys.stderr)

def measure(call, repeats):
    if repeats > 1:
        call()
    times = []
    for i in range(repeats):
        t = time.perf_counter()
        result = call()
        times.append(time.perf_counter() - t)
        del result
    return statistics.median(times)

def benchmark(name, symmetry_only):
    m = load_molecule(name)
    funcs = build_basis(m)[1]
    mol = pyscf.gto.M(atom=list(zip(m.symbols, m.coords)), unit="Bohr",
                      basis=pyscf_basis(), cart=True, charge=m.charge, verbose=0)
    n = len(funcs)
    assert mol.nao == n
    repeats = 7 if n <= 38 else (3 if n <= 102 else 1)
    out = [name, n, threads, repeats]
    if not symmetry_only:
        out.append(measure(lambda: mol.intor("int2e", aosym="s1"), repeats))
        for cls in (CppOmpBackend, RustRayonBackend):
            backend = cls(threads=threads)
            out.append(measure(lambda: backend.eri(funcs), repeats))
    packed_times = []
    def restore():
        t = time.perf_counter()
        packed = mol.intor("int2e", aosym="s8")
        packed_times.append(time.perf_counter() - t)
        return ao2mo.restore(1, packed, n)
    whole = measure(restore, repeats)
    out.extend([statistics.median(packed_times[-repeats:]), whole])
    return out

only = "--s8-only" in sys.argv
columns = ["molecule", "nbf", "threads", "repeats"]
if not only:
    columns += ["pyscf_s1_s", "cpp_omp_s", "rust_rayon_s"]
columns += ["pyscf_s8_packed_s", "pyscf_s8_restored_s"]
writer = csv.writer(sys.stdout)
writer.writerow(columns)
for name in [arg for arg in sys.argv[1:] if arg != "--s8-only"] or ALL:
    row = benchmark(name, only)
    print(row, file=sys.stderr, flush=True)
    writer.writerow(row)
    sys.stdout.flush()
