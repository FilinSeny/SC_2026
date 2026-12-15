#!/usr/bin/env python3
"""Audit numerical validity of collector measurements.csv, not just LSF status."""
import argparse, csv, pathlib, sys
p=argparse.ArgumentParser(description='Verify numerical residual of CUDA benchmarks')
p.add_argument('measurements',type=pathlib.Path)
p.add_argument('--tol',type=float,default=1e-8)
a=p.parse_args()
rows=list(csv.DictReader(a.measurements.open()))
invalid=0
for r in rows:
    if r.get('type')=='probe':
        print(f"PROBE M={r['M']} N={r['N']}: {r.get('iterations')} iterations, not a convergence test")
        continue
    try: residual=float(r['residual'])
    except (ValueError,TypeError): residual=float('inf')
    good=r['status']=='PASS' and residual<a.tol
    invalid+=not good
    print(f"{'VALID' if good else 'INVALID'} {r['type']} {r['M']}x{r['N']} GPU={r['gpus']} rep={r['rep']} iter={r['iterations']} residual={residual:.6g}")
print(f'Numerically invalid/incomplete: {invalid}')
sys.exit(1 if invalid else 0)
