#include <mpi.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../common/variant2_domain.hpp"

namespace mpi_solver {
struct Stats {int iterations;double stepNorm,relativeResidual,seconds;bool converged;};
Stats solve(Domain& d,double tol,int maxIter,std::vector<double>& w,bool fixed=false) {
    const std::size_t n=d.Q.size();
    w.assign(n,0);
    std::vector<double> r=d.B,z(n,0),p(n,0),Ap(n,0);
    double t=MPI_Wtime();
    #pragma omp parallel for schedule(static)
    for(int i=1;i<=d.nx;++i) for(int j=1;j<=d.ny;++j) {
        std::size_t k=d.id(i,j);z[k]=d.invDiag[k]*r[k];p[k]=z[k];
    }
    profile.vector_init+=MPI_Wtime()-t;
    double rho=d.dot(r,z),bNorm=std::sqrt(d.dot(d.B,d.B));
    bool converged=(bNorm==0);int count=0;double stepNorm=0;
    MPI_Barrier(d.comm); double start=MPI_Wtime();
    for(int it=0;it<maxIter && !converged;++it) {
        d.apply(p,Ap);
        double pAp=d.dot(p,Ap);
        if(!(pAp>0) || !std::isfinite(pAp)) throw std::runtime_error("PCG breakdown pAp");
        double alpha=rho/pAp;
        stepNorm=std::fabs(alpha)*std::sqrt(d.dot(p,p));
        t=MPI_Wtime();
        #pragma omp parallel for schedule(static)
        for(int i=1;i<=d.nx;++i) for(int j=1;j<=d.ny;++j) {
            std::size_t k=d.id(i,j);w[k]+=alpha*p[k];r[k]-=alpha*Ap[k];
        }
        profile.vector_update+=MPI_Wtime()-t;
        ++count;
        if(!fixed && stepNorm<tol) {converged=true;break;}
        t=MPI_Wtime();
        #pragma omp parallel for schedule(static)
        for(int i=1;i<=d.nx;++i) for(int j=1;j<=d.ny;++j) {
            std::size_t k=d.id(i,j);z[k]=d.invDiag[k]*r[k];
        }
        profile.direction+=MPI_Wtime()-t;
        double next=d.dot(r,z);
        if(!(next>=0) || !std::isfinite(next)) throw std::runtime_error("PCG breakdown rho");
        if(next==0) {converged=true;break;}
        double beta=next/rho;
        t=MPI_Wtime();
        #pragma omp parallel for schedule(static)
        for(int i=1;i<=d.nx;++i) for(int j=1;j<=d.ny;++j) {
            std::size_t k=d.id(i,j);p[k]=z[k]+beta*p[k];
        }
        profile.direction+=MPI_Wtime()-t;
        rho=next;
    }
    double duration=MPI_Wtime()-start,maxDuration=0;
    MPI_Allreduce(&duration,&maxDuration,1,MPI_DOUBLE,MPI_MAX,d.comm);
    d.apply(w,Ap);
    #pragma omp parallel for schedule(static)
    for(int i=1;i<=d.nx;++i) for(int j=1;j<=d.ny;++j) {
        std::size_t k=d.id(i,j);r[k]=d.B[k]-Ap[k];
    }
    double rel=std::sqrt(d.dot(r,r))/std::max(bNorm,1e-300);
    return Stats{count,stepNorm,rel,maxDuration,converged};
}
// Root receives only owned entries, reconstructs full CSV grid with physical boundary v0.
} // namespace mpi_solver



int runMPI(int argc,char** argv) {
    const std::chrono::steady_clock::time_point program_begin=std::chrono::steady_clock::now();
    int provided=0;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    const double mpi_init_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-program_begin).count();
    int worldRank=0;MPI_Comm_rank(MPI_COMM_WORLD,&worldRank);
    if(provided < MPI_THREAD_FUNNELED) {
        if(worldRank==0) std::cerr << "MPI_THREAD_FUNNELED not provided by MPI library\n";
        MPI_Abort(MPI_COMM_WORLD,1);
        return 1;
    }
    try {
        int M=80,N=80,maxIter=0,px=0,py=0,fixedSteps=0;
        double tol=1e-8;
        int requestedThreads=0;
        std::string mode="mpi";
        std::string output="none";
        for(int k=1;k<argc;++k) {
            std::string opt=argv[k];
            if(opt=="--help") {
                if(worldRank==0)std::cout<<"MPI: --mode mpi|hybrid --M 80 --N 80 --tol 1e-8 [--px P --py Q] [--threads T] [--max-iter K] [--output solution.csv|none]\n";
                MPI_Finalize();return 0;
            }
            if(opt=="--mode"||opt=="--M"||opt=="--N"||opt=="--tol"||opt=="--px"||opt=="--py"||opt=="--max-iter"||opt=="--fixed-steps"||opt=="--threads"||opt=="--output") {
                if(k+1>=argc) throw std::runtime_error("Missing value for "+opt);
                std::string val=argv[++k];
                if(opt=="--mode") {if(val!="mpi" && val!="hybrid")throw std::runtime_error("Invalid MPI mode");mode=val;}
                else if(opt=="--M")M=std::stoi(val);
                else if(opt=="--N")N=std::stoi(val);
                else if(opt=="--tol")tol=std::stod(val);
                else if(opt=="--px")px=std::stoi(val);
                else if(opt=="--py")py=std::stoi(val);
                else if(opt=="--max-iter")maxIter=std::stoi(val);
                else if(opt=="--fixed-steps")fixedSteps=std::stoi(val);
                else if(opt=="--threads")requestedThreads=std::stoi(val);
                else if(opt=="--output")output=val;
            } else throw std::runtime_error("Unknown option "+opt);
        }
        if(!(tol>0) || !std::isfinite(tol) || M<3 || N<3)throw std::runtime_error("Invalid grid/tolerance");
        if((px==0)!=(py==0))throw std::runtime_error("Specify both --px and --py");
        if(requestedThreads<0) throw std::runtime_error("--threads must be positive");
        int threads=1;
#ifdef _OPENMP
        omp_set_dynamic(0);
        if(mode=="mpi") omp_set_num_threads(1);
        else if(requestedThreads>0) omp_set_num_threads(requestedThreads);
        threads=omp_get_max_threads();
#else
        if(mode=="hybrid" && requestedThreads>1)throw std::runtime_error("Binary lacks OpenMP support");
#endif
        if(mode=="mpi" && requestedThreads>1)throw std::runtime_error("Use --mode hybrid for multiple threads");
        if(fixedSteps<0) throw std::runtime_error("--fixed-steps must be nonnegative");
        if(fixedSteps)maxIter=fixedSteps;
        double setup_t=MPI_Wtime();
        mpi_solver::Domain d(M,N,px,py,MPI_COMM_WORLD);
        if(maxIter==0) maxIter=std::min<long long>(static_cast<long long>(M-1)*(N-1),std::numeric_limits<int>::max());
        if(maxIter<1)throw std::runtime_error("max-iter must be positive");
        double assembly_t=MPI_Wtime();d.assemble();mpi_solver::profile.assembly+=MPI_Wtime()-assembly_t;
        int meta[4]={d.i0,d.j0,d.nx,d.ny};
        std::vector<int> allmeta;
        if(worldRank==0)allmeta.resize(4*d.size);
        MPI_Gather(meta,4,MPI_INT,worldRank==0?allmeta.data():NULL,4,MPI_INT,0,d.comm);
        if(worldRank==0) {
            std::cout<<"MPI decomposition: "<<d.dims[0]<<" x "<<d.dims[1]<<"\n";
            for(int r=0;r<d.size;++r)std::cout<<"Rank "<<r<<" i="<<allmeta[4*r]<<" j="<<allmeta[4*r+1]
                <<" nx="<<allmeta[4*r+2]<<" ny="<<allmeta[4*r+3]<<"\n";
        }
        std::vector<double> w;
        mpi_solver::Stats stats=mpi_solver::solve(d,tol,maxIter,w,fixedSteps>0);
        double io_t=MPI_Wtime();mpi_solver::saveCSV(d,w,output);
        mpi_solver::profile.io+=MPI_Wtime()-io_t;
        double pt[9]={mpi_solver::profile.assembly,mpi_solver::profile.apply,
            mpi_solver::profile.dot,mpi_solver::profile.vector_init,
            mpi_solver::profile.vector_update,mpi_solver::profile.direction,
            mpi_solver::profile.io,mpi_solver::profile.mpi_halo,
            mpi_solver::profile.mpi_allreduce};
        double worst[9]={};
        MPI_Reduce(pt,worst,9,MPI_DOUBLE,MPI_MAX,0,d.comm);
        if(worldRank==0) {
            std::cout<<std::setprecision(12)<<"Variant: 2\nGrid: "<<M<<" x "<<N
                 <<"\nMode: "<<mode<<"\nMPI ranks: "<<d.size<<"\nOpenMP threads per rank: "<<threads<<"\nPCG iterations: "<<stats.iterations
                 <<"\nStep norm (E): "<<stats.stepNorm<<"\nRelative true residual: "<<stats.relativeResidual
                 <<"\nSolver time (s): "<<stats.seconds<<"\nConverged by step criterion: "<<(stats.converged?"yes":"no")
                 <<"\nCSV: "<<output<<"\n";
            std::cout<<"TIMING_CSV_HEADER: mode,M,N,ranks,threads,iterations,total_s,solver_s,assembly_s,apply_s,dot_s,vector_init_s,vector_update_s,direction_s,io_s,mpi_halo_s,mpi_allreduce_s,gpu_h2d_s,gpu_d2h_s,mpi_init_s,relative_true_residual,converged\n";
            std::cout<<"TIMING_CSV_DATA: "<<mode<<","<<M<<","<<N<<","<<d.size<<","<<threads<<","<<stats.iterations<<","<<(MPI_Wtime()-setup_t)<<","<<stats.seconds;
            for(int i=0;i<9;++i)std::cout<<","<<worst[i];
            std::cout<<",0,0,"<<mpi_init_seconds<<","<<stats.relativeResidual<<","<<(stats.converged?1:0)<<"\n";
            if(fixedSteps)std::cout<<"Fixed steps complete: "<<(stats.iterations==fixedSteps?"yes":"no")<<"\n";
        }
        const std::chrono::steady_clock::time_point finalize_begin=std::chrono::steady_clock::now();
        MPI_Finalize();
        if(worldRank==0)std::cout<<"MPI finalize rank0 (s): "
            <<std::chrono::duration<double>(std::chrono::steady_clock::now()-finalize_begin).count()
            <<"\nTotal program rank0 (s): "
            <<std::chrono::duration<double>(std::chrono::steady_clock::now()-program_begin).count()<<"\n";
        return (stats.converged||(fixedSteps&&stats.iterations==fixedSteps))?0:2;
    } catch(const std::exception& e) {
        std::cerr<<"MPI rank "<<worldRank<<": "<<e.what()<<"\n";
        MPI_Abort(MPI_COMM_WORLD,1);
        return 1;
    }
}
