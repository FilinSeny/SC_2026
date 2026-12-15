#!/usr/bin/env bash
set -euo pipefail
# Can be run manually or by the dependent LSF collector job.
if [ "$#" -lt 1 ]; then echo "Usage: $0 RUN_DIRECTORY [CORRECTNESS_JOBID] [BENCHMARK_JOBID]" >&2; exit 2; fi
RUN_DIR="$(cd "$1" && pwd)"
TEST_JOB="${2:-}"
BENCH_JOB="${3:-}"
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$RUN_DIR/collected"
mkdir -p "$OUT/lsf" "$OUT/mpi_runs" "$OUT/correctness" "$OUT/meta"
# Collector may start just before LSF finishes flushing output; wait briefly for expected files.
for pattern in 'correctness.*.out' 'benchmark.*.out'; do
  i=0
  while ! compgen -G "$RUN_DIR/$pattern" > /dev/null && [ "$i" -lt 15 ]; do sleep 2; i=$((i+1)); done
done
shopt -s nullglob
for f in "$RUN_DIR"/*.out "$RUN_DIR"/*.err "$RUN_DIR"/correctness_details.log; do
  if [ -f "$f" ]; then cp -p "$f" "$OUT/lsf/"; fi
done
for f in "$RUN_DIR"/mpi_runs/*; do cp -p "$f" "$OUT/mpi_runs/"; done
if [ -d "$RUN_DIR/correctness_output" ]; then
  cp -a "$RUN_DIR/correctness_output/." "$OUT/correctness/"
fi
for f in "$RUN_DIR"/measurements.csv "$RUN_DIR"/job_ids.txt; do
  if [ -f "$f" ]; then cp -p "$f" "$OUT/meta/"; fi
done
{
 echo "Collection UTC: $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
 echo "Run directory: $RUN_DIR"
 echo "Host: $(hostname)"
 echo "LSF IDs: correctness=$TEST_JOB benchmark=$BENCH_JOB"
 echo "MPI launcher: ${MPI_LAUNCHER:-mpirun}"
} > "$OUT/meta/manifest.txt"
if command -v bjobs >/dev/null 2>&1; then
  for JOB in "$TEST_JOB" "$BENCH_JOB"; do
    if [ -n "$JOB" ]; then
      bjobs -a -l "$JOB" > "$OUT/meta/lsf_${JOB}.txt" 2>&1 || true
    fi
  done
fi
# Include complete source and scripts so the results are reproducible.
mkdir -p "$OUT/project"
cp -a "$PROJECT_DIR/src" "$PROJECT_DIR/scripts" "$PROJECT_DIR/tests" "$PROJECT_DIR/Makefile" "$PROJECT_DIR/README.md" "$OUT/project/"
if [ -f "$PROJECT_DIR/mpi_internal" ]; then :; fi
if [ -f "$RUN_DIR/correctness_details.log" ] && grep -q 'ALL TESTS PASSED' "$RUN_DIR/correctness_details.log"; then
  echo 'PASS' > "$OUT/meta/correctness_status.txt"
else
  echo 'FAIL_OR_MISSING; inspect logs' > "$OUT/meta/correctness_status.txt"
fi
if [ -f "$RUN_DIR/measurements.csv" ]; then
  python3 - "$RUN_DIR/measurements.csv" "$OUT/meta/benchmark_status.txt" <<'PYSTATUS'
import csv,sys
with open(sys.argv[1]) as f: rows=list(csv.DictReader(f))
status='PASS' if len(rows)==24 and all(x['converged']=='yes' for x in rows) else 'INCOMPLETE; %d/24 rows' % len(rows)
open(sys.argv[2],'w').write(status+'\n')
PYSTATUS
else
  echo 'MISSING' > "$OUT/meta/benchmark_status.txt"
fi
ARCHIVE="$RUN_DIR/polus_mpi_results_$(basename "$RUN_DIR").tar.gz"
# Archive is outside collected/; running collection again won't recursively include itself.
tar -czf "$ARCHIVE" -C "$RUN_DIR" collected
sha256sum "$ARCHIVE" > "$ARCHIVE.sha256"
printf '\nARCHIVE_READY=%s\n' "$ARCHIVE"
printf 'Download from your LOCAL machine:\nscp USER@polus.hpc.cs.msu.ru:%s .\n' "$ARCHIVE"
