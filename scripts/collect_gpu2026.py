#!/usr/bin/env python3
"""Parse LSF jobs, detailed timings, compare fixed step workloads and compute speedups.
Never treat nonconvergent fixed-step runs as converged solutions.
"""
import argparse, csv, re, statistics, tarfile
from pathlib import Path

def val(s,label):
    m=re.search(r'^'+re.escape(label)+r':\s*(.*?)\s*$',s,re.M)
    return m.group(1).strip() if m else ''

def gettimings(log):
    head=val(log,'TIMING_CSV_HEADER')
    data=val(log,'TIMING_CSV_DATA')
    if not head or not data: return {}
    fields=next(csv.reader([head]));values=next(csv.reader([data]))
    return dict(zip(fields,values)) if len(fields)==len(values) else {}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('run_dir');args=ap.parse_args()
    root=Path(args.run_dir).expanduser().resolve()
    manifest=list(csv.DictReader((root/'manifest.csv').open()))
    rows=[]
    for j in manifest:
        out=Path(j['stdout']);err=Path(j['stderr'])
        log=out.read_text(errors='replace') if out.exists() else ''
        errors=err.read_text(errors='replace') if err.exists() else ''
        fixed=int(j['fixed_steps']);count=val(log,'PCG iterations')
        success=('Successfully completed.' in log and bool(gettimings(log))
                 and (fixed==0 and val(log,'Converged by step criterion')=='yes'
                      or fixed>0 and val(log,'Fixed steps complete' if j['gpus']=='0' else 'Probe completed')=='yes'
                      and count==str(fixed)))
        d=dict(j)
        d.update(gettimings(log))
        d.update(status='PASS' if success else 'FAIL_OR_INCOMPLETE',pcg_iterations=count,
                 relative_true_residual=val(log,'Relative true residual'),stderr_bytes=str(len(errors.encode())))
        rows.append(d)
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (root/'measurements_gpu2026.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    benchmark={}
    for r in rows:
        if r['kind']!='benchmark' or r['status']!='PASS':continue
        key=(int(r['M']),int(r['N']),r['mode'],r['gpus'],r['fixed_steps'])
        try: sec=float(r['solver_s'])
        except (ValueError,KeyError):continue
        benchmark.setdefault(key,[]).append(sec)
    summary=[]
    for (m,n,mode,gpu,steps),a in sorted(benchmark.items()):
        seq=benchmark.get((m,n,'seq','0',steps),[])
        base=statistics.median(seq) if seq else None
        t=statistics.median(a)
        speed=base/t if base else None
        resources={'seq':1,'mpi':20,'hybrid':20}.get(mode, None)
        # GPU efficiency S/p is not a meaningful physical comparison with CPU cores.
        efficiency=speed/resources if resources and speed else None
        summary.append(dict(M=m,N=n,mode=mode,GPUs=gpu,steps=steps,
                            samples=len(a),median_solver_s=t,
                            seq_baseline_s=base if base is not None else '',
                            speedup_vs_original_seq=speed if speed is not None else '',
                            cpu_core_efficiency=efficiency if efficiency is not None else '',
                            gpu_efficiency_note='N/A (heterogeneous devices)' if int(gpu)>0 else ''))
    with (root/'speedup_gpu2026.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['M','N','mode','GPUs','steps','samples','median_solver_s','seq_baseline_s','speedup_vs_original_seq','cpu_core_efficiency','gpu_efficiency_note'])
        w.writeheader();w.writerows(summary)
    stage3={}
    for r in rows:
        if r['kind']!='stage3' or r['status']!='PASS':continue
        key=(int(r['M']),int(r['N']),int(r['ranks']),int(r['threads']))
        try:sec=float(r['solver_s'])
        except (ValueError,KeyError):continue
        stage3.setdefault(key,[]).append(sec)
    with (root/'stage3_table.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['M','N','MPI_ranks','OpenMP_threads_per_rank','repeats_passed','median_solver_s'])
        for (m,n,p,t),seconds in sorted(stage3.items()):
            w.writerow([m,n,p,t,len(seconds),statistics.median(seconds)])
    n_pass=sum(r['status']=='PASS' for r in rows)
    (root/'status_gpu2026.txt').write_text(f'Submitted: {len(rows)}\nPASS: {n_pass}\nFAIL_OR_INCOMPLETE: {len(rows)-n_pass}\n'
        +''.join(r['jobid']+' '+r['mode']+' '+r['status']+'\n' for r in rows))
    archive=root.parent/('polus_gpu2026_'+root.name+'.tar.gz')
    with tarfile.open(archive,'w:gz') as f:f.add(root,arcname=root.name)
    print(f'{n_pass}/{len(rows)} PASS; measurements: {root/"measurements_gpu2026.csv"}; speedups: {root/"speedup_gpu2026.csv"}; archive: {archive}')
    if n_pass<len(rows):print('Some runs failed or are still pending. Inspect logs and bjobs -a before benchmarking.')
if __name__=='__main__':main()
