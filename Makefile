# Task_GPU_2026: must expose ARCH and HOST_COMP, both used by nvcc.
# Build with ARCH=sm_35 to validate required minimum, or ARCH=sm_60 for Tesla P100.
ARCH ?= sm_35
HOST_COMP ?= mpicc
MPICXX ?= mpic++
NVCC ?= /usr/local/cuda-10.2/bin/nvcc
CUDA_DIR ?= /usr/local/cuda-10.2
MPI_CPPFLAGS ?= $(filter-out -pthread,$(shell $(HOST_COMP) --showme:compile))
NVFLAGS = -O3 -std=c++11 -arch=$(ARCH) -ccbin $(HOST_COMP) $(MPI_CPPFLAGS)
.PHONY: all clean cpu mpi seq check
all: poisson_cuda seq mpi
poisson_cuda: src/cuda_main.cu common/variant2_domain.hpp
	$(NVCC) $(NVFLAGS) -x cu -c src/cuda_main.cu -o cuda_main.o
	$(MPICXX) cuda_main.o -L$(CUDA_DIR)/lib64 -Wl,-rpath,$(CUDA_DIR)/lib64 -lcudart -o $@
seq:
	$(MAKE) -C cpu_reference local
mpi:
	$(MAKE) -C cpu_reference mpi
cpu: seq mpi
check:
	bash scripts/check_build.sh
clean:
	rm -f poisson_cuda cuda_main.o
	$(MAKE) -C cpu_reference clean
