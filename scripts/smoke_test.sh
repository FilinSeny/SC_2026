#!/bin/bash
set -e
cd "$(dirname "$0")/.."
MPI_LAUNCHER=${MPI_LAUNCHER:-mpirun}
./poisson --mode seq --M 80 --N 80 --output seq80.csv
for p in 1 2 4; do
    $MPI_LAUNCHER -np "$p" ./poisson --mode mpi --M 80 --N 80 --output "mpi80_p${p}.csv"
    python3 tests/compare_csv.py seq80.csv "mpi80_p${p}.csv"
done
