#!/usr/bin/env bash
# Runs all cases in parallel. Usage: ./run_all.sh [threads_per_B_case] [A|B|all]
# Default: A cases with 1 thread each, B cases with 2 threads each (8 A + 9 B on 24 cores: 8 + 18 = 26 threads;
# A finish within ~1 h, so B can take 2 threads each).
set -e
cd "$(dirname "$0")"
TB=${1:-2}; WHICH=${2:-all}
[ -x spectralbars ] || make
export MAPEVERY=${MAPEVERY:-10} MORPHFAC=${MORPHFAC:-1}
run() { ( cd "$1" && s=$(date +%s) && OMP_NUM_THREADS=$2 ../../../spectralbars > log 2>&1; echo "finished $1 in $(( $(date +%s) - s )) s" ) & }
if [ "$WHICH" != "B" ]; then for d in cases/A/*/; do run "$d" 1; done; fi
if [ "$WHICH" != "A" ]; then for d in cases/B/*/; do run "$d" "$TB"; done; fi
wait
echo "all done"
