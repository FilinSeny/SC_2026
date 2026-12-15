#!/usr/bin/env python3
import csv,sys
if len(sys.argv)!=3:
    sys.exit('Usage: python3 tests/compare_csv.py seq.csv mpi.csv')
def load(path):
    with open(path) as f:
        return {(int(r['i']),int(r['j'])):float(r['u']) for r in csv.DictReader(f)}
a,b=load(sys.argv[1]),load(sys.argv[2]);assert a.keys()==b.keys(),'Grid nodes differ'
maxerr=max(abs(a[k]-b[k]) for k in a)
print('Grid nodes:',len(a),'max abs difference:',format(maxerr,'.12e'))
if maxerr>1e-6:sys.exit('FAIL: difference above 1e-6')
print('PASS')
