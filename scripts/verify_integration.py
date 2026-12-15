#!/usr/bin/env python3
"""Static source integration audit (not a replacement for GPU runtime tests)."""
from pathlib import Path
import sys
root = Path(__file__).resolve().parents[1]
shared = (root/'common/variant2_domain.hpp').read_text()
mpi = (root/'cpu_reference/src/mpi_solver.cpp').read_text()
cuda = (root/'src/cuda_main.cu').read_text()
make = (root/'Makefile').read_text()
checks = {
    'CPU and CUDA include same Domain': '../../common/variant2_domain.hpp' in mpi and '../common/variant2_domain.hpp' in cuda,
    'one shared Domain implementation': shared.count('struct Domain {') == 1 and 'struct Domain {' not in mpi and 'struct Domain {' not in cuda,
    'same theta/Q/B/invDiag assembly': 'void assemble()' in shared and 'void assemble()' not in cuda and 'void assemble()' not in mpi,
    'same CSV writer': 'inline void saveCSV(' in shared and 'void saveCSV(' not in mpi and 'void saveCSV(' not in cuda,
    'no CUDA shared memory': '__shared__' not in cuda,
    'no CUDA forbidden libraries': all(x not in cuda for x in ('cublas', 'cusparse', '#include <cub/')),
    'required Makefile vars': 'ARCH ?=' in make and 'HOST_COMP ?=' in make and '-arch=$(ARCH)' in make and '-ccbin $(HOST_COMP)' in make,
    'CUDA copies shared Q/B/invDiag': all(x in cuda for x in ('d.Q.data()', 'd.B.data()', 'd.invDiag.data()')),
    'host staged halo MPI': 'MPI_Sendrecv' in cuda and 'faces_out.get' in cuda and 'faces_in.put' in cuda,
    'CPU parallel backend preserved': '#pragma omp parallel for' in mpi and 'MPI_Allreduce' in shared,
}
for label, passed in checks.items():print(('PASS' if passed else 'FAIL') + ': ' + label)
sys.exit(0 if all(checks.values()) else 1)
