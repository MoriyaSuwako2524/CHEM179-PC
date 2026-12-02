#!/bin/bash
#SBATCH -J hf_sweep_single
#SBATCH -p express
#SBATCH --exclude=n[001-164]
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -t 00:59:00
# Phase-3 unified single-core sweep on a Gold 6226R node (n165-200): one process per core.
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

i=0
for s in stage_a_naive stage_b_numpy stage_c_cpp stage_d_rust; do
  taskset -c $i python tools/bench_sweep.py tools/sweeps/$s.json --out ../out/$s > ../out/$s.log 2>&1 &
  i=$((i+1))
done
# hardware counters, benzene, one core each (cores 4-6) - run after a short delay
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
(taskset -c 4 bash tools/perf_stat.sh benzene numpy ../out/perf_benzene_numpy.csv) &
(taskset -c 5 bash tools/perf_stat.sh benzene rust ../out/perf_benzene_rust.csv) &
(taskset -c 6 bash tools/perf_stat.sh c2h4 cpp ../out/perf_c2h4_cpp.csv; taskset -c 6 bash tools/perf_stat.sh c2h4 cpp ../out/perf_c2h4_cpp_naive.csv --opt eri_algorithm=naive) &
(taskset -c 7 python -m hfperf.profiling h2o --backend naive --mode cprofile --out ../out/cprofile_h2o_naive.json > ../out/cprofile_h2o_naive.log 2>&1) &
wait
echo SWEEP_DONE
