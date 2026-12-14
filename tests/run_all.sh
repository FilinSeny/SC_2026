#!/bin/bash
# Runs correctness checks, no benchmark measurements. Requires full MPI build.
set -euo pipefail
cd "$(dirname "$0")/.."
LAUNCH=${MPI_LAUNCHER:-mpirun}
PYTHON=${PYTHON:-python3}
RESULT_DIR=${TEST_RESULT_DIR:-tests/output}
mkdir -p "$RESULT_DIR"
M=${TEST_M:-80}
N=${TEST_N:-80}
TOL=${TEST_TOL:-1e-8}

run_mpi() {
    local n=$1
    shift
    "$LAUNCH" -np "$n" "$@"
}

check_summary() {
    local file=$1
    "$PYTHON" tests/check_log.py "$file"
}

printf '\n[1/5] Sequential solution and CSV checks\n'
./poisson --mode seq --M "$M" --N "$N" --tol "$TOL" --output "$RESULT_DIR/seq.csv" > "$RESULT_DIR/seq.log"
check_summary "$RESULT_DIR/seq.log"
"$PYTHON" tests/verify_solution.py "$RESULT_DIR/seq.csv"

printf '\n[2/5] OpenMP reproducibility (1, 2, 4 threads)\n'
for t in 1 2 4; do
    ./poisson --mode omp --threads "$t" --M "$M" --N "$N" --tol "$TOL" --output "$RESULT_DIR/omp${t}.csv" > "$RESULT_DIR/omp${t}.log"
    check_summary "$RESULT_DIR/omp${t}.log"
    "$PYTHON" tests/verify_solution.py "$RESULT_DIR/seq.csv" "$RESULT_DIR/omp${t}.csv"
done

printf '\n[3/5] MPI internal tests: decomposition, halo, operator\n'
run_mpi 1 ./mpi_internal "$M" "$N" 1 1
run_mpi 2 ./mpi_internal "$M" "$N" 1 2
run_mpi 4 ./mpi_internal "$M" "$N" 2 2
# Non-divisible interior sizes to catch off-by-one errors
run_mpi 4 ./mpi_internal 42 63 2 2

printf '\n[4/5] MPI PCG and full-field comparison\n'
for p in 1 2 4; do
    case $p in 1) px=1;py=1;; 2) px=1;py=2;; 4) px=2;py=2;; esac
    run_mpi "$p" ./poisson --mode mpi --M "$M" --N "$N" --px "$px" --py "$py" --tol "$TOL" --output "$RESULT_DIR/mpi${p}.csv" > "$RESULT_DIR/mpi${p}.log"
    check_summary "$RESULT_DIR/mpi${p}.log"
    "$PYTHON" tests/verify_solution.py "$RESULT_DIR/seq.csv" "$RESULT_DIR/mpi${p}.csv"
done

printf '\n[5/5] Negative test: PCG must report nonconvergence with one iteration\n'
if ./poisson --mode seq --M "$M" --N "$N" --max-iter 1 --tol 1e-12 --output "$RESULT_DIR/nonconverged.csv" > "$RESULT_DIR/nonconverged.log"; then
    echo 'FAIL: expected a non-zero exit status' >&2
    exit 1
fi
"$PYTHON" tests/check_log.py "$RESULT_DIR/nonconverged.log" --expect-not-converged

printf '\nALL TESTS PASSED\n'
