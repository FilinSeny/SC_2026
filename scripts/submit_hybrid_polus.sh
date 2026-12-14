#!/usr/bin/env bash
# IBM Polus: Spectrum MPI / mpisubmit.pl. Run from project root:
# bash scripts/submit_hybrid_polus.sh --checks
# bash scripts/submit_hybrid_polus.sh --bench --repeats 3
set -euo pipefail
cd "$(dirname "$0")/.."
PROJECT="$PWD"
MODE=checks
REPEATS=3
while (($#)); do
 case "$1" in
   --checks) MODE=checks; shift;;
   --bench) MODE=bench; shift;;
   --all) MODE=all; shift;;
   --repeats) REPEATS="${2:?Missing repeat count}"; shift 2;;
   *) echo "Unknown argument: $1" >&2; exit 2;;
 esac
done
[[ "$REPEATS" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid repeat count' >&2; exit 2; }
command -v mpisubmit.pl >/dev/null || { echo 'Use: module load SpectrumMPI/10.1.0' >&2; exit 1; }
command -v mpic++ >/dev/null || { echo 'Missing MPI C++ compiler (module load SpectrumMPI/10.1.0)' >&2; exit 1; }
[[ -x "$PROJECT/poisson" ]] || { echo 'Build: make clean && make' >&2; exit 1; }
ID="$(date +%Y%m%d_%H%M%S)_$$"
DIR="$PROJECT/run_records/hybrid_$ID"
mkdir -p "$DIR/logs" "$DIR/csv"
printf 'kind\tM\tN\tprocesses\tthreads\tpx\tpy\trepeat\tstdout\tstderr\toutput_csv\n' > "$DIR/manifest.tsv"
submit() {
 local kind="$1" m="$2" n="$3" p="$4" t="$5" px="$6" py="$7" rep="$8" save="$9"
 local tag="${kind}_${m}x${n}_p${p}_t${t}_r${rep}"
 local stdout="$DIR/logs/${tag}.out" stderr="$DIR/logs/${tag}.err" csv=none
 [[ "$save" == yes ]] && csv="$DIR/csv/${tag}.csv"
 printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
   "$kind" "$m" "$n" "$p" "$t" "$px" "$py" "$rep" "$stdout" "$stderr" "$csv" >> "$DIR/manifest.tsv"
 echo "Submitting $tag (MPI=$p, OMP=$t)"
 # One rank per physical core is a policy goal; actual pinning is MPI/LSF specific.
 # -t asks the Polus wrapper to allocate threads; --threads sets OpenMP team size.
 OMP_DYNAMIC=FALSE OMP_NUM_THREADS="$t" mpisubmit.pl -p "$p" -t "$t" -w 00:15 \
   --stdout "$stdout" --stderr "$stderr" "$PROJECT/poisson" -- \
   --mode hybrid --M "$m" --N "$n" --px "$px" --py "$py" \
   --threads "$t" --tol 1e-8 --output "$csv" | tee -a "$DIR/submission.log"
}
if [[ "$MODE" == checks || "$MODE" == all ]]; then
 # Baseline: one rank, one thread; compare all output CSVs afterwards.
 submit correctness 80 80 1 1 1 1 1 yes
 submit correctness 80 80 1 4 1 1 1 yes
 submit correctness 80 80 2 1 1 2 1 yes
 submit correctness 80 80 2 4 1 2 1 yes
fi
if [[ "$MODE" == bench || "$MODE" == all ]]; then
 # Exactly the 8 configurations of Table 3 in the original assignment.
 while read -r m n p px py; do
   for t in 1 2 4 8; do
     for ((rep=1;rep<=REPEATS;rep++)); do
       submit benchmark "$m" "$n" "$p" "$t" "$px" "$py" "$rep" no
     done
   done
 done <<'CONFIGS'
400 600 2 1 2
800 1200 4 2 2
CONFIGS
fi
printf '%s\n' "$DIR" > "$PROJECT/last_hybrid_run.txt"
echo "RUN_DIR=$DIR"
echo "Queue: bjobs; collect AFTER completed: python3 scripts/collect_hybrid.py '$DIR'"
echo 'Save the RUN_DIR path; checks and bench have separate directories.'
