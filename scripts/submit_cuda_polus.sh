#!/usr/bin/env bash
# Polus: OpenMPI 4.0.0 executable must be launched under OpenMPI, not mpisubmit.pl/SpectrumMPI.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE="$PWD"
[[ -x "$BASE/poisson_cuda" ]] || { echo 'Build first: module load OpenMPI/4.0.0; make' >&2; exit 1; }
command -v bsub >/dev/null || { echo 'bsub not found' >&2; exit 1; }
MODE="${1:---checks}"
REPEATS="${2:-3}"
[[ "$MODE" == --checks || "$MODE" == --probe || "$MODE" == --bench ]] || { echo 'Usage: bash scripts/submit_cuda_polus.sh --checks|--probe|--bench [repeats]' >&2; exit 1; }
[[ "$REPEATS" =~ ^[1-9][0-9]*$ ]] || { echo 'repeats must be a positive integer' >&2; exit 1; }
RUN="$BASE/run_records/cuda_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$RUN/logs" "$RUN/csv" "$RUN/jobs"
printf '%s\n' "$RUN" > "$BASE/last_cuda_run.txt"
printf 'type,M,N,gpus,rep,jobid,output,stdout,stderr\n' > "$RUN/manifest.csv"
submit(){
  local typ="$1" m="$2" n="$3" ngpu="$4" rep="$5" output="$6"
  local id="${typ}_${m}x${n}_gpu${ngpu}_r${rep}"
  local out="$RUN/logs/$id.out" err="$RUN/logs/$id.err" job="$RUN/jobs/$id.lsf"
  local extra=''
  if [[ "$typ" == probe ]]; then extra=' --probe 60'; fi
  # Deliberately do not source /polusfs/setenv/setup.SMPI: binary is OpenMPI-linked.
  cat > "$job" <<JOB
#!/bin/bash
#BSUB -J $id
#BSUB -q short
#BSUB -n $ngpu
#BSUB -W 00:25
#BSUB -gpu "num=$ngpu:mode=exclusive_process"
#BSUB -o $out
#BSUB -e $err
set -e
cd "$BASE"
module unload SpectrumMPI/10.1.0 2>/dev/null || true
module load OpenMPI/4.0.0
export OMP_NUM_THREADS=1
export LD_LIBRARY_PATH=/usr/local/cuda-10.2/lib64:\${LD_LIBRARY_PATH:-}
mpirun -np $ngpu "$BASE/poisson_cuda" --mode cuda --M $m --N $n --px $ngpu --py 1 --tol 1e-8 --output "$output"$extra
JOB
  local message jobid
  message="$(bsub < "$job" 2>&1)" || { printf '%s\n' "$message" >&2; exit 1; }
  echo "$id: $message"
  jobid="$(printf '%s\n' "$message" | sed -n 's/.*Job <\([0-9][0-9]*\)>.*/\1/p' | head -1)"
  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s\n' "$typ" "$m" "$n" "$ngpu" "$rep" "${jobid:-unknown}" "$output" "$out" "$err" >> "$RUN/manifest.csv"
}
if [[ "$MODE" == --checks ]]; then
  submit correctness 80 80 1 1 "$RUN/csv/solution_80x80_gpu1.csv"
  submit correctness 80 80 2 1 "$RUN/csv/solution_80x80_gpu2.csv"
  submit correctness 81 79 2 1 "$RUN/csv/solution_81x79_gpu2.csv"
elif [[ "$MODE" == --probe ]]; then
  for grid in '800 1200' '1600 2400' '3200 4800'; do
    read -r m n <<< "$grid"
    submit probe "$m" "$n" 1 1 none
  done
else
  for grid in '800 1200' '1600 2400'; do
    read -r m n <<< "$grid"
    for g in 1 2; do
      for ((r=1; r<=REPEATS; r++)); do submit benchmark "$m" "$n" "$g" "$r" none; done
    done
  done
fi
printf 'RUN_DIR=%s\n' "$RUN"
printf 'Check: bjobs; collect: python3 scripts/collect_cuda.py "%s"\n' "$RUN"
