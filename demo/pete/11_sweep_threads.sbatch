#!/bin/bash
#SBATCH -J hf_sweep_threads
#SBATCH -p express
#SBATCH --exclude=n[001-164]
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 00:59:00
# Phase-3 thread sweep on a whole Gold 6226R node (32 cores).
set -e
WORK=$PWD; mkdir -p repo out && tar xzf chem179-hf-perf.tar.gz -C repo && cd repo
source /etc/profile; module load openmpi-4.1.1/gcc11
VENV=/scratch/moriya/chem179/venv; PYLIB=$WORK/pylib
export PATH=$VENV/bin:$PATH PYTHONPATH=$PYLIB:$PWD/src OMPI_MCA_btl=^openib
export RUSTUP_HOME=/scratch/moriya/chem179/rust/rustup CARGO_HOME=/scratch/moriya/chem179/rust/cargo
export PATH=$CARGO_HOME/bin:$PATH CARGO_BUILD_JOBS=${SLURM_CPUS_PER_TASK:-4}
lscpu > ../out/lscpu_$SLURM_JOB_ID.txt; echo "node $(hostname)"
python ext/cpp/build.py > ../out/build_$SLURM_JOB_ID.log 2>&1
python ext/cpp/build.py --openmp >> ../out/build_$SLURM_JOB_ID.log 2>&1
(cd ext/rust && rm -rf wheels && maturin build --release -o wheels) >> ../out/build_$SLURM_JOB_ID.log 2>&1
python -m pip install -q --no-deps --target $PYLIB ext/rust/wheels/*.whl
python tools/doctor.py > ../out/doctor_$SLURM_JOB_ID.txt 2>&1 || true

export OMP_PROC_BIND=close OMP_PLACES=cores
python tools/bench_sweep.py tools/sweeps/stage_e_threads.json --out ../out/stage_e_threads > ../out/stage_e_threads.log 2>&1
for t in 1 32; do OMP_NUM_THREADS=$t RAYON_NUM_THREADS=$t OPENBLAS_NUM_THREADS=1 bash tools/perf_stat.sh benzene cpp-omp ../out/perf_benzene_cppomp_t$t.csv; done
echo SWEEP_DONE
