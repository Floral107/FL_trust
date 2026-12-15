#!/usr/bin/env bash
# One direction-B scoring lane: runs a job list, one robustness.py job per line.
#   run_jobs.sh <jobfile> [run_dir]     job line: <dataset> <partition> <K> <seed> <method> [column=value]
# Leave column=value out for the default group A (female). Raw CSVs, one per (dataset, seed, method, K)
# so lanes split by K never share a file, and logs/ (fills.log in UTC, one log per job) go to run_dir,
# default <repo root>/_direction_b. robustness.py resumes its own rows and refuses other code's.
# Fixed by design, not by option: rounds 2 and 10, reliability L = 100, evaluation on CPU. One
# exception: figure B's base cells (combo methods for GTG K = 20 `_shapley`) run
# round 10 alone, with FLR_ROUND_ORDER=10 set by the caller.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
JOBS="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"   # resolve before changing directory
RUN_DIR="${2:-$ROOT/_direction_b}"
mkdir -p "$RUN_DIR/logs" && cd "$RUN_DIR" || exit 1
PY="$ROOT/.venv/Scripts/python.exe"; [ -x "$PY" ] || PY="$ROOT/.venv/bin/python"
# CPU unless the lane opts in with FLR_GPU=1 (CelebA). On GPU, CUDA's async allocator: with TF's default one
# the N = 5000 image rel ran out of a 12 GB card inside a GTG job. Numbers unchanged.
if [ "${FLR_GPU:-0}" = "1" ]; then export TF_GPU_ALLOCATOR=cuda_malloc_async; else export CUDA_VISIBLE_DEVICES=; fi
export OMP_NUM_THREADS=4
export TF_CPP_MIN_LOG_LEVEL=3
export FLR_ROUND_ORDER=${FLR_ROUND_ORDER:-2,10}   # round 1 is pre-stabilization; 2 and 10 are the scored rounds
export FLR_NOISE_SAMPLES=100          # the paper's L
while read -r ds part K sd m attr; do
  [ -z "${ds:-}" ] && continue
  case "$ds" in \#*) continue;; esac
  case "$ds:${attr:-}" in   # mirror robustness.sensitive_spec, so the tag below matches its output name
    adult*:sex|adult*:sex=Female|celeba*:Male=0) attr="";;
    adult*:race) attr="race=White";;
  esac
  tag=${attr:+_s-${attr//[^A-Za-z0-9]/-}}   # the same tag robustness.py adds to the output name
  log="logs/job_${ds}_${K}_${sd}_${m}${tag}.log"
  echo "[$(date -u +%H:%M:%S)] START $ds K=$K seed=$sd $m${attr:+ attr=$attr}" >> logs/fills.log
  t0=$(date +%s)
  seed=$sd FLR_OUT_SUFFIX="_K$K" "$PY" "$ROOT/code/robustness.py" --dataset "$ds" --partition "$part" --num_rounds 10 \
       --seed "$sd" --num_clients "$K" --method "$m" ${attr:+--sensitive_attr "$attr"} > "$log" 2>&1
  rc=$?
  f="results_${ds}_${sd}_${m}${tag}_K${K}_fedavg.csv"
  rows=$(( $(wc -l < "$f" 2>/dev/null || echo 1) - 1 ))
  echo "[$(date -u +%H:%M:%S)] DONE  $ds K=$K seed=$sd $m${attr:+ attr=$attr} rc=$rc rows=$rows ($(( ($(date +%s)-t0)/60 ))m)" >> logs/fills.log
done < <(tr -d '\r' < "$JOBS")   # a job list saved with CRLF would glue \r to the last field
echo "[$(date -u +%H:%M:%S)] LANE $1 COMPLETE" >> logs/fills.log
