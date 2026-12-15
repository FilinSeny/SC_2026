Polus MPI runs via SpectrumMPI/10.1.0 and mpisubmit.pl

1. On Polus, in the project directory:
   module load SpectrumMPI/10.1.0
   make

2. Start correctness checks for 80x80 (p=1,2,8; p=4 was completed previously):
   bash scripts/submit_remaining_mpisubmit.sh --checks

3. Once checks pass, start the benchmark (8 configurations x 3 repeats = 24 jobs):
   bash scripts/submit_remaining_mpisubmit.sh --bench --repeats 3
   NOTE: Submissions are asynchronous and jobs may wait in the short queue.

4. Check the status:
   bjobs
   bjobs -a

5. After every job finishes, collect results for the latest run:
   python3 scripts/collect_mpisubmit.py "$(cat last_mpisubmit_run.txt)"

The collector writes measurements.csv and a tar.gz archive in the run_records directory.
The --checks and --bench modes produce distinct run directories; collect them separately.
To fetch your archive to your own computer, use scp from a LOCAL terminal.

To run checks AND benchmark at once, use --all (27 jobs); prefer --checks followed by --bench.
Existing original scripts were not modified.
