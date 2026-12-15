#!/usr/bin/env python3
"""Dependency-free checks for solution CSV files produced by poisson."""
import argparse
import csv
import math
import sys


def load(filename):
    values = {}
    fields = {}
    with open(filename, newline='') as handle:
        for row in csv.DictReader(handle):
            i, j = int(row['i']), int(row['j'])
            key = i, j
            if key in values:
                raise ValueError('Duplicate grid node: {}'.format(key))
            values[key] = float(row['u'])
            fields[key] = {name: float(row[name]) for name in ('x', 'y', 'inside_fraction', 'Q', 'F')}
    if not values:
        raise ValueError('Empty CSV: {}'.format(filename))
    return values, fields


def check(path, grid_tol=1e-9):
    values, fields = load(path)
    M = max(i for i, j in values)
    N = max(j for i, j in values)
    assert len(values) == (M+1)*(N+1), 'Grid incomplete'
    assert min(i for i, j in values) == min(j for i, j in values) == 0
    hx, hy = 3.0/M, 2.0/N
    penalty = 1.0 / max(hx, hy)**4
    max_boundary_err = 0.0
    total_area_fraction = 0.0
    for (i, j), u in values.items():
        row = fields[i, j]
        assert all(math.isfinite(v) for v in (u, row['x'], row['y'], row['inside_fraction'], row['Q'], row['F'])), 'Nonfinite data'
        x, y = -1.5+i*hx, -0.5+j*hy
        assert abs(row['x']-x) < grid_tol and abs(row['y']-y) < grid_tol, 'Coordinates mismatch'
        theta = row['inside_fraction']
        total_area_fraction += theta
        assert -1e-12 <= theta <= 1+1e-12, 'Invalid area fraction'
        assert abs(theta-row['F']) < 1e-10, 'F and fraction mismatch'
        if i in (0, M) or j in (0, N):
            max_boundary_err = max(max_boundary_err, abs(u-math.sin(x+y)))
        else:
            assert abs(row['Q']-(1-theta)*penalty) < max(1e-6, 1e-9*penalty), 'Q inconsistent'
    assert max_boundary_err < 1e-10, 'Outer rectangle Dirichlet boundary error'
    area = total_area_fraction*hx*hy
    assert abs(area - 0.5) < 1e-8, 'Integrated triangle area must equal 0.5, got {}'.format(area)
    print('PASS CSV {}: {}x{}, {} nodes, boundary max error {:.3e}, triangle area {:.12f}'.format(path, M, N, len(values), max_boundary_err, area))
    return values


def compare(one, other, tol):
    a, b = load(one)[0], load(other)[0]
    assert a.keys() == b.keys(), 'Grid indices differ'
    maximum = max(abs(a[k]-b[k]) for k in a)
    rms = math.sqrt(sum((a[k]-b[k])**2 for k in a)/len(a))
    if maximum > tol:
        raise AssertionError('Difference {:.3e} > {:.3e}'.format(maximum, tol))
    print('PASS comparison: max |du|={:.3e} RMS={:.3e} tol={:.3e}'.format(maximum,rms,tol))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('files', nargs='+')
    p.add_argument('--tol', type=float, default=1e-6)
    args = p.parse_args()
    if len(args.files) > 2:
        p.error('Give one CSV to validate or two to validate and compare')
    for name in args.files:
        check(name)
    if len(args.files) == 2:
        compare(args.files[0], args.files[1], args.tol)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, AssertionError, OSError) as exc:
        sys.exit('FAIL: {}'.format(exc))
