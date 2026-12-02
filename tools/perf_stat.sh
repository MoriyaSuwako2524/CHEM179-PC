#!/bin/bash
# Hardware counters for one RHF run (Linux only; needs perf_event_paranoid <= 2 for :u events).
#   tools/perf_stat.sh <molecule> <backend> <out.csv> [extra hfperf.profiling args]
mol=$1; be=$2; out=$3; shift 3
perf stat -x, -o "$out" \
  -e cycles:u,instructions:u,cache-references:u,cache-misses:u,L1-dcache-loads:u,L1-dcache-load-misses:u,LLC-loads:u,LLC-load-misses:u,branch-misses:u \
  python -m hfperf.profiling "$mol" --backend "$be" "$@" > "${out%.csv}.log" 2>&1
