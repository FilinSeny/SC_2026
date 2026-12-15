#!/usr/bin/env python3
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('run_dir');a=p.parse_args();r=Path(a.run_dir)
rows=list(csv.DictReader((r/'speedup_gpu2026.csv').open()))
for m,n in sorted({(int(x['M']),int(x['N'])) for x in rows}):
    items=[x for x in rows if int(x['M'])==m and int(x['N'])==n and x['speedup_vs_original_seq']]
    if len(items)<2:continue
    fig,ax=plt.subplots(figsize=(8,4.2))
    labels=[x['mode']+ (' '+x['GPUs']+' GPU' if x['mode']=='cuda' else '') for x in items]
    values=[float(x['speedup_vs_original_seq']) for x in items]
    ax.bar(labels,values);ax.axhline(1,ls='--',c='gray',lw=1)
    ax.set_ylabel('Acceleration vs seq CPU');ax.set_title('%d×%d, fixed %s steps'%(m,n,items[0]['steps']))
    ax.tick_params(axis='x',rotation=15);fig.tight_layout()
    out=r/('speedup_%dx%d.png'%(m,n));fig.savefig(out,dpi=160);plt.close(fig);print(out)
