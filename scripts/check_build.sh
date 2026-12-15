#!/usr/bin/env bash
set -euo pipefail
command -v mpic++ >/dev/null
command -v nvcc >/dev/null || test -x /usr/local/cuda-10.2/bin/nvcc
mpic++ --showme:compile >/dev/null
make
ls -l poisson_cuda
