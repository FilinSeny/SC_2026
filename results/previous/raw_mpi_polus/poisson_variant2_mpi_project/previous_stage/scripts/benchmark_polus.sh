#!/usr/bin/env bash
set -euo pipefail
# Only OpenMP for assignment's large grids.
./benchmark.sh 400 600 "${1:-3}"
./benchmark.sh 800 1200 "${1:-3}"
