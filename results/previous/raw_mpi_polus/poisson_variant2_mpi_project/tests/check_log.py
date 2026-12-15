#!/usr/bin/env python3
"""Verify solver status in captured log; failure exits nonzero."""
import argparse
import re
import sys

p = argparse.ArgumentParser()
p.add_argument('filename')
p.add_argument('--expect-not-converged', action='store_true')
a = p.parse_args()
with open(a.filename) as file:
    data = file.read()

def numeric(label):
    match = re.search(r'^'+re.escape(label)+r':\s*([\deE+.-]+)\s*$',data,re.M)
    if not match:
        raise ValueError('Missing '+label)
    return float(match.group(1))

try:
    iters = numeric('PCG iterations')
    step = numeric('Step norm (E)')
    residual = numeric('Relative true residual')
    if not all(v >= 0 and v < float('inf') for v in (iters,step,residual)):
        raise ValueError('Invalid numeric output')
    expected = 'no' if a.expect_not_converged else 'yes'
    match = re.search(r'^Converged by step criterion:\s*(yes|no)\s*$',data,re.M)
    if not match or match.group(1) != expected:
        raise ValueError('Expected converged={} but got {}'.format(expected,match.group(1) if match else 'missing'))
    if not a.expect_not_converged and residual >= 1e-6:
        raise ValueError('Relative true residual too high: {}'.format(residual))
    print('PASS log {}: iterations={}, step norm={:.3e}, residual={:.3e}, converged={}'.format(
        a.filename,int(iters),step,residual,expected))
except ValueError as exc:
    sys.exit('FAIL {}: {}'.format(a.filename,exc))
