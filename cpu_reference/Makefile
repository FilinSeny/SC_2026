CXX ?= g++
MPICXX ?= mpic++
CXXFLAGS = -O3 -std=c++11 -Wall -Wextra -pedantic -fopenmp
.PHONY: all mpi local test clean
all: mpi
mpi: poisson
poisson: src/main.cpp src/local.cpp src/mpi_solver.cpp ../common/variant2_domain.hpp
	$(MPICXX) $(CXXFLAGS) src/main.cpp src/local.cpp src/mpi_solver.cpp -o $@

# Original sources are shared with GPU; compile only translation units below.
local: src/main.cpp src/local.cpp
	$(CXX) $(CXXFLAGS) -DLOCAL_ONLY $^ -o poisson_local
mpi_internal: tests/mpi_internal.cpp src/mpi_solver.cpp
	$(MPICXX) $(CXXFLAGS) tests/mpi_internal.cpp -o $@
test: poisson mpi_internal
	bash tests/run_all.sh
clean:
	rm -f poisson poisson_local mpi_internal
