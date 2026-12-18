#!/usr/bin/env bash
# Submit exactly ONE LSF allocation; sequentially audit CUDA1 and CUDA2.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE="$PWD"
M="${BIG_M:-12000}"
N="${BIG_N:-18000}"
STEPS="${STEPS:-60}"
[[ "$M" =~ ^[0-9]+$ && "$N" =~ ^[0-9]+$ && "$STEPS" =~ ^[0-9]+$ ]] || { echo 'BIG_M,BIG_N,STEPS must be integers' >&2; exit 2; }
(( M>=3 && N>=3 && STEPS>=1 )) || { echo 'M,N must be >=3 and STEPS >=1' >&2; exit 2; }
[[ -x "$BASE/poisson_cuda" ]] || { echo 'Missing executable ./poisson_cuda; build project first.' >&2; exit 1; }
command -v bsub >/dev/null || { echo 'LSF bsub not found; run this on Polus login node.' >&2; exit 1; }
TAG="memory_$(date +%Y%m%d_%H%M%S)_$$"
RUN="$BASE/run_records/$TAG"
mkdir -p "$RUN/logs"
printf '%s\n' "$RUN" > last_memory_audit_run.txt
cat > "$RUN/job.lsf" <<JOB
#!/usr/bin/env bash
#BSUB -J gpu_mem_v2
#BSUB -q short
#BSUB -n 2
#BSUB -R "span[hosts=1]"
#BSUB -W 00:25
#BSUB -gpu "num=2:mode=exclusive_process"
#BSUB -o $RUN/logs/lsf.out
#BSUB -e $RUN/logs/lsf.err
set -uo pipefail
cd '$BASE' || exit 1
module unload SpectrumMPI/10.1.0 2>/dev/null || true
module load OpenMPI/4.0.0 || exit 1
export LD_LIBRARY_PATH=/usr/local/cuda-10.2/lib64:\${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=1
export OMP_DYNAMIC=FALSE
RUN='$RUN'
mkdir -p "\$RUN/logs"
echo "RUN=\$RUN"
echo "HOST=\$(hostname)"
echo "CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-unset}"
echo "MPI=\$(which mpirun)"
echo "COMMAND=./poisson_cuda --M $M --N $N --probe $STEPS --output none"
command -v nvidia-smi >/dev/null || { echo 'ERROR: nvidia-smi unavailable'; exit 2; }
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader,nounits > "\$RUN/devices_before.csv" || exit 2
printf 'timestamp_utc,epoch_s,phase,gpu_index,uuid,total_mib,used_mib\n' > "\$RUN/gpu_memory_trace.csv"
# Poll from before mpirun launch through after process exit, including CUDA initialization.
sample() {
  phase="\$1"
  while [[ ! -f "\$RUN/stop_\$phase" ]]; do
    now="\$(date -u '+%Y-%m-%dT%H:%M:%SZ')"; epoch="\$(date +%s.%N)"
    nvidia-smi --query-gpu=index,uuid,memory.total,memory.used --format=csv,noheader,nounits 2>/dev/null | \\
      while IFS=, read -r gi uuid total used; do
        gi="\${gi// /}";uuid="\${uuid// /}";total="\${total// /}";used="\${used// /}"
        printf '%s,%s,%s,%s,%s,%s,%s\\n' "\$now" "\$epoch" "\$phase" "\$gi" "\$uuid" "\$total" "\$used" >> "\$RUN/gpu_memory_trace.csv"
      done
    sleep 0.15
  done
}
failed=0
for phase in cuda1 cuda2; do
  if [[ "\$phase" == cuda1 ]]; then ranks=1; else ranks=2; fi
  echo "START_\${phase}=\$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  # Remove any stale marker and start sampler before launching the program.
  rm -f "\$RUN/stop_\$phase"
  sample "\$phase" & sampler_pid=\$!
  # Wall-clock time without GNU /usr/bin/time (unavailable on Polus compute nodes).
  t_start=\$(date +%s.%N)
  mpirun -np "\$ranks" '$BASE/poisson_cuda' --mode cuda --px "\$ranks" --py 1 \
    --M '$M' --N '$N' --tol 1e-8 --probe '$STEPS' --output none \
    > "\$RUN/logs/\$phase.out" 2> "\$RUN/logs/\$phase.err"
  rc=\$?
  t_end=\$(date +%s.%N)
  wall_s=\$(awk -v start="\$t_start" -v finish="\$t_end" 'BEGIN { printf "%.6f", finish-start }')
  printf 'WALL_TIME_S=%s\\nEXIT_STATUS=%s\\n' "\$wall_s" "\$rc" > "\$RUN/logs/\$phase.time"
  touch "\$RUN/stop_\$phase"
  wait "\$sampler_pid" || true
  rm -f "\$RUN/stop_\$phase"
  printf '%s\\n' "\$rc" > "\$RUN/logs/\$phase.exitcode"
  echo "END_\${phase}=\$(date -u '+%Y-%m-%dT%H:%M:%SZ') EXIT=\$rc"
  grep -E 'Iterations:|Solver time|Total program rank0|Relative true residual|TIMING_CSV_DATA' "\$RUN/logs/\$phase.out" || true
  [[ "\$rc" -eq 0 ]] || failed=1
done
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader,nounits > "\$RUN/devices_after.csv" || true
python '$BASE/scripts/summarize_memory_audit.py' "\$RUN" || failed=1
archive='$BASE/run_records/'"\$(basename "\$RUN")"'_evidence.tar.gz'
tar -czf "\$archive" -C "\$RUN" . || failed=1
echo "EVIDENCE_ARCHIVE=\$archive"
echo "JOB_RESULT=\$failed"
exit "\$failed"
JOB
printf 'Submitting one LSF job (2 GPUs on one node; CUDA1 then CUDA2).\n'
printf 'Target: M=%s N=%s steps=%s\n' "$M" "$N" "$STEPS"
result="$(bsub < "$RUN/job.lsf")"
echo "$result"
echo "RUN_DIR=$RUN"
echo "Follow: bjobs -a; cat '$RUN/logs/lsf.out'"
echo "After completion: python scripts/summarize_memory_audit.py '$RUN'"
