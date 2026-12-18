#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Polus CUDA memory audit summary; works on Python 2.7 and Python 3.x."""
from __future__ import print_function
import csv
import os
import re
import sys

FIELDS = ['phase', 'gpu_index', 'gpu_uuid', 'samples', 'total_mib',
          'baseline_used_mib', 'peak_used_mib', 'peak_percent_of_total',
          'peak_increase_mib', 'wall_time_s', 'total_program_rank0_s',
          'solver_time_s', 'iterations', 'exit_code',
          'sampled_memory_not_guaranteed_true_peak']

def read_file(path):
    if not os.path.isfile(path):
        return ''
    with open(path, 'rb') as f:
        data = f.read()
    if not isinstance(data, str):
        data = data.decode('utf-8', 'replace')
    return data

def number(value):
    try:
        return float(value.strip())
    except (ValueError, AttributeError, TypeError):
        return None

def extract(data, pattern):
    match = re.search(pattern, data, re.MULTILINE)
    return match.group(1).strip() if match else ''

def main(root):
    root = os.path.abspath(os.path.expanduser(root))
    trace = os.path.join(root, 'gpu_memory_trace.csv')
    if not os.path.isfile(trace):
        sys.stderr.write('ERROR: missing gpu_memory_trace.csv\n')
        return 2
    with open(trace, 'r') as f:
        trace_rows = list(csv.DictReader(f))

    baselines = {}
    before = os.path.join(root, 'devices_before.csv')
    if os.path.isfile(before):
        with open(before, 'r') as f:
            for row in csv.reader(f):
                if len(row) >= 5:
                    baselines[row[1].strip()] = number(row[4])

    results = []
    for phase in ('cuda1', 'cuda2'):
        grouped = {}
        for row in trace_rows:
            if row.get('phase') != phase:
                continue
            uuid = row.get('uuid', '').strip()
            used = number(row.get('used_mib'))
            total = number(row.get('total_mib'))
            if not uuid or used is None or total is None or total <= 0:
                continue
            if uuid not in grouped:
                grouped[uuid] = {'index': row.get('gpu_index', '').strip(),
                                 'total': total, 'n': 0, 'peak': used,
                                 'first': used}
            value = grouped[uuid]
            value['n'] += 1
            value['peak'] = max(value['peak'], used)

        logdir = os.path.join(root, 'logs')
        stdout = read_file(os.path.join(logdir, phase + '.out'))
        timing = read_file(os.path.join(logdir, phase + '.time'))
        exit_code = read_file(os.path.join(logdir, phase + '.exitcode')).strip() or 'missing'
        for uuid in sorted(grouped, key=lambda u: grouped[u]['index']):
            value = grouped[uuid]
            baseline = baselines.get(uuid)
            if baseline is None:
                baseline = value['first']
            record = {
                'phase': phase, 'gpu_index': value['index'], 'gpu_uuid': uuid,
                'samples': value['n'], 'total_mib': value['total'],
                'baseline_used_mib': baseline, 'peak_used_mib': value['peak'],
                'peak_percent_of_total': round(100.0 * value['peak'] / value['total'], 2),
                'peak_increase_mib': round(value['peak'] - baseline, 1),
                'wall_time_s': extract(timing, r'WALL_TIME_S=([^\s]+)'),
                'total_program_rank0_s': extract(stdout, r'Total program rank0 \(s\):\s*([^\s]+)'),
                'solver_time_s': extract(stdout, r'Solver time \(s\):\s*([^\s]+)'),
                'iterations': extract(stdout, r'Iterations:\s*([^\s]+)'),
                'exit_code': exit_code,
                'sampled_memory_not_guaranteed_true_peak': 'yes'
            }
            results.append(record)
        if not grouped:
            print('WARNING: no memory samples for', phase, file=sys.stderr)

    out = os.path.join(root, 'memory_audit_summary.csv')
    # Python 2 csv requires binary mode; Python 3 csv expects newline=''.
    if sys.version_info[0] < 3:
        stream = open(out, 'wb')
    else:
        stream = open(out, 'w', newline='')
    try:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(results)
    finally:
        stream.close()
    print('MEMORY_AUDIT_SUMMARY:', out)
    print('Samples:', len(trace_rows))
    for record in results:
        print('{phase} GPU{gpu_index}: peak={peak_used_mib} MiB ({peak_percent_of_total}%), '
              'baseline={baseline_used_mib} MiB, delta={peak_increase_mib} MiB, '
              'wall={wall_time_s}s, rank0={total_program_rank0_s}s, exit={exit_code}'
              .format(**record))
    print('Interpretation: GPU-wide sampled memory, not guaranteed true peak.')
    if not results:
        return 1
    return 0

if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.stderr.write('Usage: python summarize_memory_audit.py RUN_DIR\n')
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
