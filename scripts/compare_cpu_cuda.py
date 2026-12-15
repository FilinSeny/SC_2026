#!/usr/bin/env python3
# Compare the full numerical field of two identical grids (same i,j row order).
import csv,sys,math
if len(sys.argv)!=3:raise SystemExit('Usage: python3 scripts/compare_cpu_cuda.py CPU.csv CUDA.csv')
def load(path):
    data={}
    with open(path,newline='') as f:
        for row in csv.DictReader(f):data[(int(row['i']),int(row['j']))]=float(row['u'])
    return data
a,b=map(load,sys.argv[1:]);assert a.keys()==b.keys(),'Grid keys mismatch'
errors=[abs(a[k]-b[k]) for k in a]
print('Points:',len(errors),'Max abs difference:',max(errors),'RMS:',math.sqrt(sum(v*v for v in errors)/len(errors)))
