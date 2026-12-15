# Poisson variant 2 — unified sequential / OpenMP solver

One source and one executable, with explicit runtime mode selection. Both modes solve the same discrete fictitious-domain Poisson problem using matrix-free Jacobi-preconditioned conjugate gradients.

## Build (GCC 4.8.5 / C++11)

```bash
make clean
make
```

The compiler uses `-std=c++11 -fopenmp`. This version does not require C++17. GCC 4.8.5 compatibility is targeted; compilation was tested with a newer GCC in C++11 mode, not with GCC 4.8.5 itself.

## Run

```bash
./poisson --mode seq --M 80 --N 80 --tol 1e-8 --output seq.csv
./poisson --mode omp --threads 4 --M 80 --N 80 --tol 1e-8 --output omp.csv
python3 check_results.py seq.csv omp.csv
```

`seq` (default) uses ordinary serial loops without OpenMP parallel regions. `omp` uses OpenMP for assembly, matrix-free stencil, vector operations and reductions. The `--threads` option is only accepted in `omp` mode. `--threads 0` or omission leaves the number of threads to the OpenMP runtime.

## Benchmark

```bash
./benchmark.sh 400 600 3
```

`benchmark.csv` includes both `seq` and `omp` with 1, 2, 4, 8, 16 threads. Compare speedup against `seq`, not OpenMP 1-thread. The solver timer includes the PCG loop only; grid construction and final true-residual check are excluded.

## Implementation

All mode-sensitive computations branch into plain serial loops versus OpenMP parallel loops, while sharing one numerical implementation of the PCG algorithm. OpenMP reduction order can cause small floating-point differences. No MPI is used.

## Polus: large-grid policy

The assignment grids **400x600** and **800x1200** are restricted to `--mode omp` by the program itself. Trying `--mode seq` with either grid returns an error. Smaller test grids retain both modes.

```bash
make
./poisson --mode seq --M 80 --N 80 --output seq80.csv
./poisson --mode omp --threads 4 --M 400 --N 600 --output /dev/null
./poisson --mode omp --threads 16 --M 800 --N 1200 --output /dev/null
./benchmark.sh 400 600 3
./benchmark.sh 800 1200 3
# or both grids:
./benchmark_polus.sh 3
```

`benchmark.sh` tests `omp:1,2,4,8,16,32` on these two grids, never `seq`; for other sizes, it retains the sequential baseline. Results are saved separately to `benchmark_400x600.csv` and `benchmark_800x1200.csv`. `--output /dev/null` avoids generating huge solution files during timing; use a named CSV if you need the actual solution. The `omp:1` time is the baseline when a sequential run is intentionally excluded, so its ratio is **OpenMP scaling**, not speedup versus a sequential algorithm.

On a shared cluster use the threads/core counts allocated by the scheduler; 32 threads is only appropriate if 32 CPUs are available in your job. Execute benchmarks on a reserved compute node, not the login node.
