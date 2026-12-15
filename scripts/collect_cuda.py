#!/usr/bin/env python3
import argparse, csv, re, statistics, tarfile
from pathlib import Path

def value(text, field):
    m=re.search(r'^'+re.escape(field)+r':\s*(.*?)\s*$',text,re.MULTILINE)
    return m.group(1).strip() if m else None

def main():
    a=argparse.ArgumentParser();a.add_argument('run_dir');args=a.parse_args()
    root=Path(args.run_dir).expanduser().resolve()
    if not (root/'manifest.csv').exists():raise SystemExit('Missing manifest: '+str(root))
    entries=list(csv.DictReader((root/'manifest.csv').open()))
    results=[];missing=[]
    for e in entries:
        name=Path(e['stdout']);err=Path(e['stderr'])
        if not name.exists():missing.append((e['jobid'],'NO_LOG',str(name)));continue
        log=name.read_text(errors='replace')
        stderr=err.read_text(errors='replace') if err.exists() else ''
        status='PASS' if 'Successfully completed.' in log and (value(log,'Converged by step criterion')=='yes' or (e['type']=='probe' and value(log,'Probe completed')=='yes')) else 'FAILED_OR_INCOMPLETE'
        if status!='PASS':missing.append((e['jobid'],status,str(name)))
        results.append(dict(e,status=status,iterations=value(log,'PCG iterations'),
                  seconds=value(log,'Solver time (s)'),residual=value(log,'Relative true residual'),
                  stderr_bytes=len(stderr.encode()),throughput=value(log,'Million node updates/s')))
    fieldnames=list(entries[0].keys())+['status','iterations','seconds','residual','stderr_bytes','throughput'] if entries else []
    with (root/'measurements.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fieldnames);w.writeheader();w.writerows(results)
    grouped={}
    for row in results:
        if row['type']!='benchmark' or row['status']!='PASS' or row['seconds'] is None:continue
        key=(int(row['M']),int(row['N']),int(row['gpus']))
        grouped.setdefault(key,[]).append(float(row['seconds']))
    with (root/'cuda_table.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['M','N','GPU','repeats_passed','median_seconds','speedup_vs_1gpu'])
        for (m,n,g),vals in sorted(grouped.items()):
            base=grouped.get((m,n,1),[])
            median=statistics.median(vals)
            speed=statistics.median(base)/median if base else ''
            w.writerow([m,n,g,len(vals),format(median,'.9g'),format(speed,'.5g') if speed!='' else ''])
    with (root/'status.txt').open('w') as f:
        f.write('Submitted: '+str(len(entries))+'\nPASS: '+str(sum(r['status']=='PASS' for r in results))+'\n')
        for r in missing:f.write('INCOMPLETE: '+str(r)+'\n')
    archive=root.parent/('polus_cuda_results_'+root.name+'.tar.gz')
    with tarfile.open(archive,'w:gz') as f:
        f.add(root,arcname=root.name)
    print('Parsed:',len(results),'of',len(entries),'jobs')
    print('Incomplete:',len(missing))
    print('Measurements:',root/'measurements.csv')
    print('CUDA table:',root/'cuda_table.csv')
    print('Archive:',archive)
    if missing:print('Not all jobs finished. Re-run collector after they complete.')
if __name__=='__main__':main()
