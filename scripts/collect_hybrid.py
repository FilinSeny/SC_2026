#!/usr/bin/env python3
"""Parse LSF output, verify convergence and solution CSVs, package run results."""
import csv
import re
import sys
import tarfile
from pathlib import Path
from statistics import median

if len(sys.argv) != 2:
    sys.exit('Usage: python3 scripts/collect_hybrid.py RUN_DIR')
root = Path(sys.argv[1]).expanduser().resolve()
with (root/'manifest.tsv').open(newline='') as f:
    rows = list(csv.DictReader(f, delimiter='\t'))
if not rows:
    sys.exit('Manifest is empty')
patterns = dict(
    iterations=r'PCG iterations:\s*(\d+)',
    solver_seconds=r'Solver time \(s\):\s*([\d.eE+\-]+)',
    residual=r'Relative true residual:\s*([\d.eE+\-]+)',
    converged=r'Converged by step criterion:\s*(yes|no)',
    ranks=r'MPI ranks:\s*(\d+)',
    threads_reported=r'OpenMP threads per rank:\s*(\d+)',
)
for r in rows:
    log = Path(r['stdout'])
    r['status'] = 'PENDING'
    for field in patterns: r[field] = ''
    if not log.exists(): continue
    text = log.read_text(errors='replace')
    for field, regex in patterns.items():
        matches = re.findall(regex, text)
        if matches: r[field] = matches[-1]
    if 'Successfully completed.' not in text:
        if 'Exited with exit code' in text or 'Exited' in text: r['status']='FAIL'
        continue
    correct = (r['converged']=='yes' and r['solver_seconds']
               and r['ranks']==r['processes']
               and r['threads_reported']==r['threads']
               and (r['output_csv']=='none' or Path(r['output_csv']).is_file()))
    r['status'] = 'PASS' if correct else 'FAIL'
with (root/'measurements.csv').open('w', newline='') as f:
    writer=csv.DictWriter(f, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
print('PASS=%d FAIL=%d PENDING=%d'%tuple(sum(r['status']==s for r in rows) for s in ('PASS','FAIL','PENDING')))
if any(r['status']!='PASS' for r in rows):
    sys.exit('Some jobs incomplete or failed; see measurements.csv. Archive not created.')

if all(r['kind']=='correctness' for r in rows):
    baseline=next((r for r in rows if r['processes']=='1' and r['threads']=='1'),None)
    if baseline:
        with open(baseline['output_csv']) as f:
            vals={(int(r['i']),int(r['j'])):float(r['u']) for r in csv.DictReader(f)}
        with (root/'correctness_comparison.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['processes','threads','iterations','max_abs_difference','pass_1e-6'])
            for run in rows:
                with open(run['output_csv']) as ff:
                    compared={(int(r['i']),int(r['j'])):float(r['u']) for r in csv.DictReader(ff)}
                assert vals.keys()==compared.keys(), 'Grid node mismatch'
                difference=max(abs(vals[k]-compared[k]) for k in vals)
                ok=difference<=1e-6
                w.writerow([run['processes'],run['threads'],run['iterations'],'%.12g'%difference,ok])
                if not ok:sys.exit('Hybrid correctness mismatch; no archive created.')
        print('Correctness comparisons: PASS')

bench=[r for r in rows if r['kind']=='benchmark']
if bench:
    groups={}
    for r in bench:
        key=(int(r['M']),int(r['N']),int(r['processes']),int(r['threads']))
        groups.setdefault(key,[]).append(r)
    # Previous standalone sequential measurements on Polus; cross-series reference ONLY.
    seq_reference={(400,600):1.9210,(800,1200):16.0064}
    with (root/'table3.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['M','N','mpi_processes','omp_threads_per_process','total_threads','iterations','median_solver_seconds','speedup_vs_previous_seq','speedup_note'])
        for key in sorted(groups):
            m,n,p,t=key
            runs=groups[key]
            times=[float(r['solver_seconds']) for r in runs]
            iteration_set={r['iterations'] for r in runs}
            iterations=next(iter(iteration_set)) if len(iteration_set)==1 else 'VARIES'
            med=median(times)
            w.writerow([m,n,p,t,p*t,iterations,'%.9f'%med,'%.5f'%(seq_reference[(m,n)]/med),'cross-series approximate; same-grid previous sequential baseline'])
    print('Table 3:',root/'table3.csv')
archive=root.parent/('polus_hybrid_results_'+root.name+'.tar.gz')
with tarfile.open(str(archive),'w:gz') as f:
    f.add(str(root),arcname=root.name)
print('Archive:',archive)
