#!/usr/bin/env bash
set -euo pipefail
RUN_DIR="$(cd "$1" && pwd)"
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"
export OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE
export TEST_RESULT_DIR="$RUN_DIR/correctness_output"
mkdir -p "$TEST_RESULT_DIR"
{
  printf 'Correctness run: %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  printf 'Host: %s\n' "$(hostname)"
  make
  make test
} 2>&1 | tee "$RUN_DIR/correctness_details.log"
