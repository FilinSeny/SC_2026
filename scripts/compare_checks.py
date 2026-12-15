#!/usr/bin/env python3
import argparse, csv, math
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('run_dir');p.add_argument('--tolerance',type=float,default=1e-10)
a=p.parse_args();root=Path(a.run_dir)/'csv'

def load(f):
    with f.open(newline='') as h:
        return {(int(row['i']),int(row['j'])):float(row['u']) for row in csv.DictReader(h)}

with (Path(a.run_dir)/'correctness_comparison.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['grid','candidate','points','max_abs','rms','pass'])
    for key in ['80x80','81x79','800x1200']:
        baseline=root/('seq_'+key+'.csv')
        if not baseline.exists():continue
        base=load(baseline)
        for candidate in sorted(root.glob('*_'+key+'.csv')):
            if candidate==baseline:continue
            v=load(candidate)
            if v.keys()!=base.keys():raise SystemExit('Mismatch keys '+str(candidate))
            maximum=max(abs(v[k]-base[k]) for k in base)
            rms=math.sqrt(sum((v[k]-base[k])**2 for k in base)/len(base))
            w.writerow([key,candidate.name,len(base),maximum,rms,int(maximum<a.tolerance)])
            print(key,candidate.name,'max_abs=',maximum,'PASS' if maximum<a.tolerance else 'FAIL')
