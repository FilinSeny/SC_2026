#!/usr/bin/env python3
"""Compare solution CSV files produced by sequential and OpenMP solvers."""
import argparse
import csv
import math


def load(path):
    with open(path, newline='') as f:
        return {(int(r['i']), int(r['j'])): float(r['u']) for r in csv.DictReader(f)}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('reference')
    p.add_argument('candidate')
    p.add_argument('--max-diff', type=float, default=1e-8)
    args = p.parse_args()
    a, b = load(args.reference), load(args.candidate)
    if a.keys() != b.keys():
        raise SystemExit('ERROR: grids differ')
    differences = [abs(a[k]-b[k]) for k in a]
    max_error = max(differences)
    rms = math.sqrt(sum(d*d for d in differences)/len(differences))
    print(f'Grid points: {len(differences)}')
    print(f'Max absolute difference: {max_error:.12g}')
    print(f'RMS difference: {rms:.12g}')
    if max_error > args.max_diff:
        raise SystemExit('FAIL: discrepancy exceeds tolerance')
    print('PASS')
