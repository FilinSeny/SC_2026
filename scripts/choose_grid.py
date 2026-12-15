#!/usr/bin/env python3
"""Estimate largest 2:3 shape using chosen fraction of free GPU bytes.
This only estimates CUDA-array allocation; leave safety margin for context/driver.
"""
import argparse,math
p=argparse.ArgumentParser()
p.add_argument('--free-gib',type=float,required=True,help='GPU memory.free from nvidia-smi')
p.add_argument('--fraction',type=float,default=.75)
a=p.parse_args()
if not (0<a.fraction<.9):p.error('fraction should be in (0,0.9)')
# 7 full double-precision CUDA buffers: Q, RHS, invDiag, w, r, p, Ap.
pts=int(a.free_gib*1024**3*a.fraction/56)
k=math.sqrt(pts/6.)
M=int(2*k)//100*100;N=int(3*k)//100*100
print('Suggested BIG_M=%d BIG_N=%d, estimated seven double CUDA arrays: %.2f GiB' % (M,N,56*(M+1)*(N+1)/1024**3))
print('Command: BIG_M=%d BIG_N=%d STEPS=60 REPEATS=3 bash scripts/submit_gpu2026.sh --full' % (M,N))
print('Validate with --probe first; CPU memory and wall-time are separate limits.')
