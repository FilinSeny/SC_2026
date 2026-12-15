#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"
if ! command -v bsub >/dev/null 2>&1; then echo 'ERROR: bsub (LSF) not found' >&2; exit 1; fi
if ! command -v mpirun >/dev/null 2>&1; then echo 'ERROR: mpirun not found; load MPI module first' >&2; exit 1; fi
if ! command -v mpic++ >/dev/null 2>&1; then echo 'ERROR: mpic++ not found; load MPI module first' >&2; exit 1; fi
make
RUN_ID="$(date -u +'%Y%m%d_%H%M%S')_$$"
RUN_DIR="$PROJECT_DIR/run_records/$RUN_ID"
mkdir -p "$RUN_DIR"
parse_jobid() { sed -n 's/.*Job <\([0-9][0-9]*\)>.*/\1/p'; }
TEST_SUBMIT=$(bsub -J poisson_check -q normal -n 4 -W 00:30 -R 'span[hosts=1]' \
  -o "$RUN_DIR/correctness.%J.out" -e "$RUN_DIR/correctness.%J.err" \
  bash "$PROJECT_DIR/scripts/run_correctness_job.sh" "$RUN_DIR")
echo "$TEST_SUBMIT"
TEST_ID=$(printf '%s\n' "$TEST_SUBMIT" | parse_jobid)
if [ -z "$TEST_ID" ]; then echo 'Cannot determine correctness job ID' >&2; exit 1; fi
BENCH_SUBMIT=$(bsub -J poisson_mpi_bench -q normal -n 32 -W 02:00 \
  -o "$RUN_DIR/benchmark.%J.out" -e "$RUN_DIR/benchmark.%J.err" \
  bash "$PROJECT_DIR/scripts/run_benchmark_job.sh" "$RUN_DIR")
echo "$BENCH_SUBMIT"
BENCH_ID=$(printf '%s\n' "$BENCH_SUBMIT" | parse_jobid)
if [ -z "$BENCH_ID" ]; then echo 'Cannot determine benchmark job ID' >&2; exit 1; fi
printf 'run_dir=%s\ncorrectness_job=%s\nbenchmark_job=%s\n' "$RUN_DIR" "$TEST_ID" "$BENCH_ID" > "$RUN_DIR/job_ids.txt"
# LSF ended() runs after success OR failure, so failed jobs are still archived.
COLLECT_SUBMIT=$(bsub -J poisson_collect -q normal -n 1 -W 00:10 \
  -w "ended($TEST_ID) && ended($BENCH_ID)" \
  -o "$RUN_DIR/collector.%J.out" -e "$RUN_DIR/collector.%J.err" \
  bash "$PROJECT_DIR/scripts/collect_results.sh" "$RUN_DIR" "$TEST_ID" "$BENCH_ID")
echo "$COLLECT_SUBMIT"
COLLECT_ID=$(printf '%s\n' "$COLLECT_SUBMIT" | parse_jobid)
printf 'collector_job=%s\n' "$COLLECT_ID" >> "$RUN_DIR/job_ids.txt"
printf '\nRUN_DIR=%s\nJob IDs: test=%s benchmark=%s collector=%s\n' "$RUN_DIR" "$TEST_ID" "$BENCH_ID" "$COLLECT_ID"
printf 'When completed, find archive: ls -lh "%s"/*.tar.gz\n' "$RUN_DIR"
