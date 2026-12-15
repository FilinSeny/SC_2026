#!/usr/bin/env bash
# OpenMPI/4.0.0 + LSF, Polus, task GPU 2026. CPU/GPU identical iteration counts.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE="$PWD"
MODE="${1:---help}"
BIG_M="${BIG_M:-12000}"; BIG_N="${BIG_N:-18000}"
STEPS="${STEPS:-60}"; REPEATS="${REPEATS:-3}"; TOL="${TOL:-1e-8}"
[[ "$BIG_M" =~ ^[0-9]+$ && "$BIG_N" =~ ^[0-9]+$ && "$STEPS" =~ ^[0-9]+$ && "$REPEATS" =~ ^[0-9]+$ ]] || { echo 'Invalid integer config' >&2; exit 2; }
if [[ "$MODE" == --help ]]; then
  cat <<EOF
Usage: bash scripts/submit_gpu2026.sh --checks|--accuracy|--probe|--stage3|--full
Environment: BIG_M=$BIG_M BIG_N=$BIG_N STEPS=$STEPS REPEATS=$REPEATS TOL=$TOL
--checks: seq, MPI20, Hybrid20x8, CUDA 1/2 on 80x80; CUDA2 on 81x79.
--accuracy: full solver 800x1200 seq, CUDA1, CUDA2, with field CSV comparison.
--stage3: required hybrid 2×(1,2,4,8) and 4×(1,2,4,8), 3 repeats.
--probe: one GPU, fixed steps on 800x1200 and target big grid.
--full: seq, mpi20, hybrid20x8, cuda1, cuda2 on 800x1200 + big grid, 3 repeats.
Note: GPU experiments need validated OpenMPI runtime, one node with 2 GPUs and ~20 CPU slots.
EOF
  exit 0
fi
[[ "$MODE" == --checks || "$MODE" == --accuracy || "$MODE" == --probe || "$MODE" == --stage3 || "$MODE" == --full ]] || { echo "Bad mode $MODE" >&2; exit 2; }
for app in poisson_cuda cpu_reference/poisson_local cpu_reference/poisson; do
  [[ -x "$app" ]] || { echo "Missing $app: make ARCH=sm_35 HOST_COMP=mpicc cpu" >&2; exit 1; }
done
command -v bsub >/dev/null || { echo 'bsub required' >&2; exit 1; }
RUN="$BASE/run_records/gpu2026_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$RUN/logs" "$RUN/jobs" "$RUN/csv"
[[ "$MODE" == --full ]] && printf '%s\n' "$RUN" > last_gpu2026_full.txt
printf '%s\n' "$RUN" > last_gpu2026_run.txt
printf 'kind,mode,M,N,ranks,threads,gpus,fixed_steps,rep,jobid,stdout,stderr,output\n' > "$RUN/manifest.csv"
submit(){
  local kind="$1" mode="$2" M="$3" N="$4" ranks="$5" threads="$6" gpus="$7" steps="$8" rep="$9" save="${10}"
  local id="${kind}_${mode}_${M}x${N}_r${ranks}_t${threads}_g${gpus}_${rep}"
  local logfile="$RUN/logs/$id.out" errfile="$RUN/logs/$id.err" job="$RUN/jobs/$id.lsf"
  local cmd
  local input_args="--M $M --N $N --tol $TOL --output $save"
  if [[ "$steps" != 0 ]]; then
    if [[ "$gpus" != 0 ]]; then input_args+=" --probe $steps"; else input_args+=" --fixed-steps $steps"; fi
  fi
  if [[ "$gpus" != 0 ]]; then
    cmd="mpirun -np $ranks '$BASE/poisson_cuda' --mode cuda --px $ranks --py 1 $input_args"
  elif [[ "$mode" == seq ]]; then
    cmd="'$BASE/cpu_reference/poisson_local' --mode seq $input_args"
  else
    cmd="mpirun -np $ranks '$BASE/cpu_reference/poisson' --mode $mode --threads $threads $input_args"
  fi
  cat > "$job" <<EOF
#!/bin/bash
#BSUB -J $id
#BSUB -q short
#BSUB -n $ranks
#BSUB -W 00:25
#BSUB -o $logfile
#BSUB -e $errfile
EOF
  if [[ "$gpus" != 0 ]]; then
    echo "#BSUB -gpu \"num=$gpus:mode=exclusive_process\"" >> "$job"
  fi
  # For twenty ranks, force all ranks onto one node, with at most 20 slots per node.
  if [[ "$ranks" == 20 ]]; then echo '#BSUB -R "span[ptile=20]"' >> "$job"; fi
  cat >> "$job" <<EOF
set -e
cd '$BASE'
module unload SpectrumMPI/10.1.0 2>/dev/null || true
module load OpenMPI/4.0.0
export OMP_NUM_THREADS=$threads
export OMP_DYNAMIC=FALSE
export LD_LIBRARY_PATH=/usr/local/cuda-10.2/lib64:\${LD_LIBRARY_PATH:-}
echo "TASK_KIND=$kind MODE=$mode STEPS=$steps GPU=$gpus CPU_RANKS=$ranks THREADS=$threads"
echo "LSB_HOSTS=\${LSB_HOSTS:-unknown}"
echo "CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-unset}"
if command -v nvidia-smi >/dev/null && [ '$gpus' -gt 0 ]; then nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader; fi
$cmd
EOF
  local result jobid
  result="$(bsub < "$job")" || { echo "$result" >&2; exit 1; }
  echo "$id: $result"
  jobid="$(echo "$result"|sed -n 's/.*Job <\([0-9][0-9]*\)>.*/\1/p')"
  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' "$kind" "$mode" "$M" "$N" "$ranks" "$threads" "$gpus" "$steps" "$rep" "${jobid:-unknown}" "$logfile" "$errfile" "$save" >> "$RUN/manifest.csv"
}
if [[ "$MODE" == --checks ]]; then
  submit check seq 80 80 1 1 0 0 1 "$RUN/csv/seq_80x80.csv"
  submit check mpi 80 80 20 1 0 0 1 "$RUN/csv/mpi20_80x80.csv"
  submit check hybrid 80 80 20 8 0 0 1 "$RUN/csv/hybrid20x8_80x80.csv"
  submit check cuda 80 80 1 1 1 0 1 "$RUN/csv/cuda1_80x80.csv"
  submit check cuda 80 80 2 1 2 0 1 "$RUN/csv/cuda2_80x80.csv"
  submit check seq 81 79 1 1 0 0 1 "$RUN/csv/seq_81x79.csv"
  submit check cuda 81 79 2 1 2 0 1 "$RUN/csv/cuda2_81x79.csv"
elif [[ "$MODE" == --accuracy ]]; then
  submit check seq 800 1200 1 1 0 0 1 "$RUN/csv/seq_800x1200.csv"
  submit check cuda 800 1200 1 1 1 0 1 "$RUN/csv/cuda1_800x1200.csv"
  submit check cuda 800 1200 2 1 2 0 1 "$RUN/csv/cuda2_800x1200.csv"
elif [[ "$MODE" == --stage3 ]]; then
  for pair in '400 600 2' '800 1200 4'; do
    read -r M N P <<< "$pair"
    for t in 1 2 4 8; do
      for ((rep=1;rep<=REPEATS;rep++)); do
        submit stage3 hybrid "$M" "$N" "$P" "$t" 0 0 "$rep" none
      done
    done
  done
elif [[ "$MODE" == --probe ]]; then
  submit probe cuda 800 1200 1 1 1 "$STEPS" 1 none
  submit probe cuda "$BIG_M" "$BIG_N" 1 1 1 "$STEPS" 1 none
else
  for pair in '800 1200' "$BIG_M $BIG_N"; do
    read -r M N <<< "$pair"
    for ((rep=1;rep<=REPEATS;rep++)); do
      submit benchmark seq "$M" "$N" 1 1 0 "$STEPS" "$rep" none
      submit benchmark mpi "$M" "$N" 20 1 0 "$STEPS" "$rep" none
      submit benchmark hybrid "$M" "$N" 20 8 0 "$STEPS" "$rep" none
      submit benchmark cuda "$M" "$N" 1 1 1 "$STEPS" "$rep" none
      submit benchmark cuda "$M" "$N" 2 1 2 "$STEPS" "$rep" none
    done
  done
fi
printf '\nRUN_DIR=%s\nCollect after completion: python3 scripts/collect_gpu2026.py "%s"\n' "$RUN" "$RUN"
