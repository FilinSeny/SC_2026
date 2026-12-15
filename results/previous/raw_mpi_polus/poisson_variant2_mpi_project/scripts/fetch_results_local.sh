#!/usr/bin/env bash
set -euo pipefail
# Run on your LOCAL Linux machine, not inside the Polus SSH session.
if [ "$#" -lt 2 ]; then
  echo 'Usage: bash fetch_results_local.sh LOGIN RUN_DIR_ON_POLUS [LOCAL_DEST]' >&2
  exit 2
fi
LOGIN="$1"; REMOTE_RUN_DIR="$2"; LOCAL_DEST="${3:-.}"
mkdir -p "$LOCAL_DEST"
scp "${LOGIN}@polus.hpc.cs.msu.ru:${REMOTE_RUN_DIR}/polus_mpi_results_$(basename "$REMOTE_RUN_DIR").tar.gz" "$LOCAL_DEST/"
