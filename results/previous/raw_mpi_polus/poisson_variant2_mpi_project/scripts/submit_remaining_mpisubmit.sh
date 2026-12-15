#!/usr/bin/env bash
# Launches remaining MPI experiments on Polus via its supported mpisubmit.pl wrapper.
# Usage: bash scripts/submit_remaining_mpisubmit.sh [--checks|--bench|--all] [--repeats N]
set -euo pipefail
cd "$(dirname "$0")/.."
PROJECT_DIR="$PWD"
MODE=all
REPEATS=3
while (($#)); do
  case "$1" in
    --checks) MODE=checks; shift;;
    --bench) MODE=bench; shift;;
    --all) MODE=all; shift;;
    --repeats) REPEATS="${2:?Missing repeat count}"; shift 2;;
    *) echo "Unknown argument: $1" >&2; exit 2;;
  esac
done
[[ "$REPEATS" =~ ^[1-9][0-9]*$ ]] || { echo 'Repeats must be positive integer' >&2; exit 2; }
command -v mpisubmit.pl >/dev/null || { echo 'Run: module load SpectrumMPI/10.1.0' >&2; exit 1; }
[[ -x ./poisson ]] || { echo 'Missing ./poisson. Run make with SpectrumMPI loaded.' >&2; exit 1; }
RUN_ID="$(date +%Y%m%d_%H%M%S)_$$"
RUN_DIR="$PROJECT_DIR/run_records/mpisubmit_$RUN_ID"
mkdir -p "$RUN_DIR/logs" "$RUN_DIR/csv"
printf 'kind\tM\tN\tprocesses\tpx\tpy\trepeat\tstdout\tstderr\toutput_csv\n' > "$RUN_DIR/manifest.tsv"

submit_one() {
  local kind="$1" m="$2" n="$3" p="$4" px="$5" py="$6" rep="$7" save_csv="$8"
  local tag="${kind}_${m}x${n}_p${p}_r${rep}"
  local out="$RUN_DIR/logs/${tag}.out" err="$RUN_DIR/logs/${tag}.err" csv=none
  if [[ "$save_csv" == yes ]]; then csv="$RUN_DIR/csv/${tag}.csv"; fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$kind" "$m" "$n" "$p" "$px" "$py" "$rep" "$out" "$err" "$csv" >> "$RUN_DIR/manifest.tsv"
  echo "Submitting $tag"
  # Keep module loaded in this shell. The wrapper generates the actual LSF job script.
  mpisubmit.pl -p "$p" -t 1 -w 00:15 \
    --stdout "$out" --stderr "$err" \
    "$PROJECT_DIR/poisson" -- --mode mpi --M "$m" --N "$n" \
    --px "$px" --py "$py" --tol 1e-8 --output "$csv" \
    | tee -a "$RUN_DIR/submission.log"
}

if [[ "$MODE" == all || "$MODE" == checks ]]; then
  # 4 processes, 2x2 was already tested successfully as job 1627871.
  submit_one correctness 80 80 1 1 1 1 yes
  submit_one correctness 80 80 2 1 2 1 yes
  submit_one correctness 80 80 8 2 4 1 yes
fi

if [[ "$MODE" == all || "$MODE" == bench ]]; then
  # Confirming correctness first is recommended before submission of the full benchmark.
  while read -r m n p px py; do
    for ((rep=1;rep<=REPEATS;rep++)); do
      submit_one benchmark "$m" "$n" "$p" "$px" "$py" "$rep" no
    done
  done <<'CONFIGS'
400 600 2 1 2
400 600 4 2 2
400 600 8 2 4
400 600 16 4 4
800 1200 4 2 2
800 1200 8 2 4
800 1200 16 4 4
800 1200 32 4 8
CONFIGS
fi
printf '%s\n' "$RUN_DIR" > "$PROJECT_DIR/last_mpisubmit_run.txt"
printf '\nSaved run directory: %s\n' "$RUN_DIR"
printf 'Check queue: bjobs\nAfter all jobs finish: python3 scripts/collect_mpisubmit.py "%s"\n' "$RUN_DIR"
