#!/usr/bin/env python3
"""Check included correctness measurements (does not launch MPI)."""
import csv
from pathlib import Path
r=Path(__file__).resolve().parents[1]/'results'
with (r/'correctness_comparison.csv').open() as f:
    rows=list(csv.DictReader(f))
if len(rows)!=4:
    raise SystemExit('Expected 4 correctness configurations, got %d' % len(rows))
for row in rows:
    value=float(row['max_abs_difference'])
    if value>1e-6:
        raise SystemExit('Mismatch: %s' % row)
print('PASS: 4 control configurations, maximum discrepancy %.3e' % max(float(x['max_abs_difference']) for x in rows))
print('Benchmark cells in results/table3.csv remain unmeasured pending Polus runs.')
