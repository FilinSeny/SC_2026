#!/usr/bin/env bash
set -euo pipefail
# Usage: ./benchmark.sh [M] [N] [repetitions]
M="${1:-400}"
N="${2:-600}"
REPS="${3:-3}"
if ! [[ "$M" =~ ^[0-9]+$ && "$N" =~ ^[0-9]+$ && "$REPS" =~ ^[0-9]+$ ]] || (( M < 2 || N < 2 || REPS < 1 )); then
    echo "Usage: $0 M N repetitions (positive integers, M,N >= 2)" >&2
    exit 1
fi
export OMP_DYNAMIC=FALSE
# OpenMP 4.x placement variables are omitted for compatibility with older GCC runtimes.
FILE="benchmark_${M}x${N}.csv"
printf 'M,N,mode,threads,rep,iterations,seconds,relative_residual\n' > "$FILE"
configs=(seq:1 omp:1 omp:2 omp:4 omp:8 omp:16)
if { (( M == 400 && N == 600 )); } || { (( M == 800 && N == 1200 )); }; then
    configs=(omp:1 omp:2 omp:4 omp:8 omp:16 omp:32)
fi
for config in "${configs[@]}"; do
    mode="${config%%:*}"
    threads="${config##*:}"
    for ((rep=1; rep<=REPS; rep++)); do
        args=(--M "$M" --N "$N" --mode "$mode" --tol 1e-8 --output /dev/null)
        if [[ "$mode" == omp ]]; then args+=(--threads "$threads"); fi
        output=$(./poisson "${args[@]}")
        iterations=$(awk '/^PCG iterations:/{print $3}' <<< "$output")
        seconds=$(awk '/^Solver time \(s\):/{print $4}' <<< "$output")
        residual=$(awk '/^Relative true residual:/{print $4}' <<< "$output")
        printf '%s,%s,%s,%s,%s,%s,%s,%s\n' "$M" "$N" "$mode" "$threads" "$rep" "$iterations" "$seconds" "$residual" >> "$FILE"
        echo "grid=${M}x${N} mode=$mode threads=$threads rep=$rep time=$seconds iterations=$iterations"
    done
done
echo "Saved: $FILE"
