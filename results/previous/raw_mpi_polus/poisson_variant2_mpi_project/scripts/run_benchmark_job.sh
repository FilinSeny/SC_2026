#!/usr/bin/env bash
set -euo pipefail
RUN_DIR="$(cd "$1" && pwd)"
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"
export OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE
LAUNCH="${MPI_LAUNCHER:-mpirun}"
mkdir -p "$RUN_DIR/mpi_runs"
printf 'grid_m,grid_n,processes,px,py,repeat,iterations,solver_seconds,relative_residual,converged,log\n' > "$RUN_DIR/measurements.csv"
# Table 2: 400x600 (2,4,8,16); 800x1200 (4,8,16,32).
while read -r M N P PX PY; do
  for REP in 1 2 3; do
    OUT="$RUN_DIR/mpi_runs/mpi_${M}x${N}_p${P}_r${REP}.log"
    printf 'GRID=%s x %s PROCESSES=%s PX=%s PY=%s REP=%s\n' "$M" "$N" "$P" "$PX" "$PY" "$REP"
    "$LAUNCH" -np "$P" ./poisson --mode mpi --M "$M" --N "$N" --px "$PX" --py "$PY" --tol 1e-8 --output none 2>&1 | tee "$OUT"
    python3 - "$OUT" "$RUN_DIR/measurements.csv" "$M" "$N" "$P" "$PX" "$PY" "$REP" <<'PYCSV'
import sys, re, csv, os
log, dest, m, n, p, px, py, rep = sys.argv[1:]
s = open(log).read()
def get(pattern):
    found = re.search(pattern, s)
    if not found: raise SystemExit('Missing result field '+pattern+' in '+log)
    return found.group(1)
iterations = get(r'PCG iterations:\s*(\d+)')
seconds = get(r'Solver time \(s\):\s*([\d.eE+-]+)')
residual = get(r'Relative true residual:\s*([\d.eE+-]+)')
converged = get(r'Converged by step criterion:\s*(yes|no)')
if converged != 'yes': raise SystemExit('PCG not converged: '+log)
with open(dest,'a',newline='') as f:
    csv.writer(f).writerow([m,n,p,px,py,rep,iterations,seconds,residual,converged,os.path.relpath(log,os.path.dirname(dest))])
PYCSV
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
