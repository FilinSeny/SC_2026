#!/usr/bin/env python3
"""Parse completed Polus mpisubmit.pl LSF stdout logs; package results only if all are ready."""
import csv
import os
import re
import sys
import tarfile
from pathlib import Path

if len(sys.argv) != 2:
    sys.exit('Usage: python3 scripts/collect_mpisubmit.py RUN_DIRECTORY')
root = Path(sys.argv[1]).expanduser().resolve()
manifest = root / 'manifest.tsv'
if not manifest.is_file():
    sys.exit('Missing manifest: ' + str(manifest))
rows = []
with manifest.open(newline='') as f:
    entries = list(csv.DictReader(f, delimiter='\t'))
if not entries:
    sys.exit('Empty manifest')
all_done = True
for x in entries:
    fn = Path(x['stdout'])
    result = dict(x)
    result.update(status='PENDING', iterations='', solver_seconds='', relative_residual='', converged='', notes='')
    if fn.is_file():
        s = fn.read_text(errors='replace')
        # LSF's completion footer is the authoritative indication of a completed job.
        completed = 'Successfully completed.' in s
        fields = {
            'iterations': r'PCG iterations:\s*(\d+)',
            'solver_seconds': r'Solver time \(s\):\s*([\d.eE+\-]+)',
            'relative_residual': r'Relative true residual:\s*([\d.eE+\-]+)',
            'converged': r'Converged by step criterion:\s*(yes|no)',
        }
        for key, pattern in fields.items():
            matches = re.findall(pattern, s)
            if matches:
                result[key] = matches[-1]
        if completed and result['converged'] == 'yes' and result['solver_seconds']:
            result['status'] = 'PASS'
            if x['output_csv'] != 'none' and not Path(x['output_csv']).is_file():
                result['status'] = 'INCOMPLETE'
                result['notes'] = 'Solution CSV missing'
        elif completed:
            result['status'] = 'FAIL'
            result['notes'] = 'Finished without expected successful PCG result'
        elif 'Exited with exit code' in s or 'TERM_' in s or 'Exited' in s:
            result['status'] = 'FAIL'
            result['notes'] = 'LSF reported failed job'
        else:
            result['notes'] = 'Awaiting LSF completion footer'
    else:
        result['notes'] = 'No stdout yet'
    if result['status'] in ('PENDING', 'INCOMPLETE'):
        all_done = False
    rows.append(result)

report = root / 'measurements.csv'
with report.open('w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    wr.writeheader()
    wr.writerows(rows)
for status in ('PASS', 'FAIL', 'INCOMPLETE', 'PENDING'):
    print('%s: %d' % (status, sum(1 for x in rows if x['status'] == status)))
print('Report:', report)
if not all_done:
    print('Some jobs are still pending or incomplete. Re-run after they finish. No final archive created.')
    sys.exit(2)
archive = root.parent / ('polus_mpi_results_' + root.name + '.tar.gz')
with tarfile.open(str(archive), 'w:gz') as tar:
    tar.add(str(root), arcname=root.name)
print('Archive:', archive)
if any(x['status'] != 'PASS' for x in rows):
    sys.exit('Archive includes failed experiments; inspect measurements.csv and stderr logs.')
