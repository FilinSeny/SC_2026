// Artemov Arseniy, variant 2: MPI + CUDA (FP64 PCG).
// Uses the exact Domain, theta, Q, F, B, invDiag and MPI decomposition from CPU MPI+OpenMP.
#include "../common/variant2_domain.hpp"
#include <cuda_runtime.h>
#include <sstream>
#include <memory>
#include <cstring>
#include <chrono>

namespace gpu {
static void check(cudaError_t v,const char* where) {
    if(v!=cudaSuccess) throw std::runtime_error(std::string(where)+": "+cudaGetErrorString(v));
}
static void sync(const char* where) {check(cudaGetLastError(),where);check(cudaDeviceSynchronize(),where);}
template<class T> struct Buffer {
    T* p; size_t n;
    explicit Buffer(size_t n_):p(NULL),n(n_) {check(cudaMalloc((void**)&p,n*sizeof(T)),"cudaMalloc");}
    ~Buffer() {if(p)cudaFree(p);}
    Buffer(const Buffer&)=delete; Buffer& operator=(const Buffer&)=delete;
    void put(const T* host) {check(cudaMemcpy(p,host,n*sizeof(T),cudaMemcpyHostToDevice),"cudaMemcpy H2D");}
    void get(T* host) {check(cudaMemcpy(host,p,n*sizeof(T),cudaMemcpyDeviceToHost),"cudaMemcpy D2H");}
    void zero(){check(cudaMemset(p,0,n*sizeof(T)),"cudaMemset");}
};
struct Grid {
    int nx,ny,s;
    double ix,iy;
    __device__ int at(int i,int j)const{return i*s+j;}
};
__global__ void start(Grid g,const double* rhs,const double* inv,double* r,double* p) {
    int k=blockIdx.x*blockDim.x+threadIdx.x, n=g.nx*g.ny;
    if(k<n) {int i=k/g.ny+1,j=k%g.ny+1,id=g.at(i,j);r[id]=rhs[id];p[id]=rhs[id]*inv[id];}
}
__global__ void apply(Grid g,const double* p,const double* q,double* ap) {
    int k=blockIdx.x*blockDim.x+threadIdx.x, n=g.nx*g.ny;
    if(k<n) {int i=k/g.ny+1,j=k%g.ny+1,z=g.at(i,j);
        ap[z]=(2*g.ix+2*g.iy+q[z])*p[z]-g.ix*(p[z-g.s]+p[z+g.s])-g.iy*(p[z-1]+p[z+1]);}
}
__global__ void update(Grid g,double* w,double* r,const double* p,const double* ap,double alpha) {
    int k=blockIdx.x*blockDim.x+threadIdx.x,n=g.nx*g.ny;
    if(k<n) {int z=g.at(k/g.ny+1,k%g.ny+1);w[z]+=alpha*p[z];r[z]-=alpha*ap[z];}
}
__global__ void direction(Grid g,double* p,const double* r,const double* inv,double beta) {
    int k=blockIdx.x*blockDim.x+threadIdx.x,n=g.nx*g.ny;
    if(k<n) {int z=g.at(k/g.ny+1,k%g.ny+1);p[z]=r[z]*inv[z]+beta*p[z];}
}
// CC 3.5 compatible two-stage warp-shuffle reduction without shared memory.
// One warp per CUDA block (32 lanes); each lane processes a strided segment.
// Doubles are shuffled as two 32-bit words, supported on SM 35.
enum { THREADS=256, REDUCE_THREADS=32, BLOCKS_MAX=1024 };
__device__ __forceinline__ double shuffle_down_double(double v, int delta) {
    int lo=__double2loint(v), hi=__double2hiint(v);
    lo=__shfl_down(lo,delta,32);
    hi=__shfl_down(hi,delta,32);
    return __hiloint2double(hi,lo);
}
__device__ __forceinline__ double2 warp_sum(double2 val) {
    for(int offset=16;offset>0;offset>>=1) {
        double2 t=make_double2(shuffle_down_double(val.x,offset),shuffle_down_double(val.y,offset));
        val.x+=t.x;val.y+=t.y;
    }
    return val;
}
__global__ void reduce(Grid g,const double* x,const double* y,
                       const double* inv,int op,double2* partial) {
    int lane=threadIdx.x;
    double2 val=make_double2(0.0,0.0);
    for(int k=blockIdx.x*32+lane;k<g.nx*g.ny;k+=gridDim.x*32) {
        int p=g.at(k/g.ny+1,k%g.ny+1);
        if(op==0) val.x+=x[p]*x[p]*inv[p];
        else if(op==1){val.x+=x[p]*y[p];val.y+=x[p]*x[p];}
        else if(op==2) val.x+=x[p]*x[p];
    }
    val=warp_sum(val);
    if(lane==0)partial[blockIdx.x]=val;
}
__global__ void reduce_final(const double2* partial,int n,double2* out){
    int lane=threadIdx.x;
    double2 val=make_double2(0.0,0.0);
    for(int i=lane;i<n;i+=32){double2 p=partial[i];val.x+=p.x;val.y+=p.y;}
    val=warp_sum(val);
    if(lane==0)out[0]=val;
}
// Faces layout: [i=1, i=nx] (length ny), [j=1,j=ny] (length nx).
__global__ void faces(Grid g,double* field,double* buf,bool pack){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    int count=2*(g.nx+g.ny);if(k>=count)return;
    int p;
    if(k<g.ny)p=g.at(pack?1:0,k+1);
    else if(k<2*g.ny)p=g.at(pack?g.nx:g.nx+1,k-g.ny+1);
    else if(k<2*g.ny+g.nx)p=g.at(k-2*g.ny+1,pack?1:0);
    else p=g.at(k-2*g.ny-g.nx+1,pack?g.ny:g.ny+1);
    if(pack)buf[k]=field[p];else field[p]=buf[k];
}
static void gpu_select(int rank) {
    MPI_Comm local=MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD,MPI_COMM_TYPE_SHARED,rank,MPI_INFO_NULL,&local);
    int lr=0,ls=0;MPI_Comm_rank(local,&lr);MPI_Comm_size(local,&ls);
    int count=0;check(cudaGetDeviceCount(&count),"cudaGetDeviceCount");
    if(count==0)throw std::runtime_error("No CUDA GPU visible to MPI rank");
    int device=(count==1)?0:lr;
    if(device>=count)throw std::runtime_error("Not enough distinct visible GPUs for local MPI ranks");
    check(cudaSetDevice(device),"cudaSetDevice");
    char pci[32]={};check(cudaDeviceGetPCIBusId(pci,sizeof(pci),device),"cudaDeviceGetPCIBusId");
    std::vector<char> all(32*ls,0);
    MPI_Allgather(pci,32,MPI_CHAR,all.data(),32,MPI_CHAR,local);
    for(int k=0;k<ls;++k)if(k!=lr && std::strcmp(pci,all.data()+32*k)==0)
        throw std::runtime_error("Two MPI ranks selected the same physical GPU: "+std::string(pci));
    char name[256]={};cudaDeviceProp prop;check(cudaGetDeviceProperties(&prop,device),"cudaGetDeviceProperties");
    std::strncpy(name,prop.name,255);
    size_t free_bytes=0,total_bytes=0;
    check(cudaMemGetInfo(&free_bytes,&total_bytes),"cudaMemGetInfo");
    std::cerr<<"GPU rank="<<rank<<" device="<<device<<" model="<<name<<" pci="<<pci
             <<" free_gib="<<(free_bytes/1073741824.0)
             <<" total_gib="<<(total_bytes/1073741824.0)<<"\n";
    MPI_Comm_free(&local);
}
// All times in seconds, local per MPI rank; the report uses rank-wise maxima.
struct Timings {
    double kernel_apply=0, kernel_update=0, kernel_direction=0,
           kernel_start=0, kernel_reduction=0, kernel_faces=0,
           h2d=0, d2h=0, mpi_halo=0, mpi_reduce=0;
};
static double now(){return MPI_Wtime();}
struct Stats {int it;double step,relative,time;bool converged;};
class Solver {
public:
    mpi_solver::Domain& d;
    Grid grid;int blocks,redblocks,faceblocks;
    Buffer<double> q,rhs,inv,w,r,p,ap,faces_out,faces_in;
    Buffer<double2> partial,total;
    std::vector<double> host_out,host_in;
    Timings timers;
    Solver(mpi_solver::Domain& domain):d(domain),
      grid{domain.nx,domain.ny,domain.ny+2,1.0/(domain.hx*domain.hx),1.0/(domain.hy*domain.hy)},
      blocks(std::min<int>(BLOCKS_MAX,(domain.nx*domain.ny+THREADS-1)/THREADS)),
      redblocks(std::min<int>(BLOCKS_MAX,(domain.nx*domain.ny+REDUCE_THREADS-1)/REDUCE_THREADS)),
      faceblocks((2*(domain.nx+domain.ny)+THREADS-1)/THREADS),
      q(domain.Q.size()),rhs(domain.Q.size()),inv(domain.Q.size()),w(domain.Q.size()),
      r(domain.Q.size()),p(domain.Q.size()),ap(domain.Q.size()),
      faces_out(2*(domain.nx+domain.ny)),faces_in(2*(domain.nx+domain.ny)),
      partial(redblocks),total(1),host_out(faces_out.n),host_in(faces_out.n,0) {
        double t=now();
        q.put(d.Q.data());rhs.put(d.B.data());inv.put(d.invDiag.data());
        timers.h2d+=now()-t;
        w.zero();r.zero();p.zero();ap.zero();
    }
    double2 sums(const double* x,const double* y,int op) {
        double t=now();
        reduce<<<redblocks,REDUCE_THREADS>>>(grid,x,y,inv.p,op,partial.p);
        reduce_final<<<1,REDUCE_THREADS>>>(partial.p,redblocks,total.p);
        sync("reduction kernel");
        timers.kernel_reduction+=now()-t;
        double2 value; t=now();total.get(&value);timers.d2h+=now()-t;
        double in[2]={value.x,value.y},out[2]={0,0};
        t=now(); MPI_Allreduce(in,out,2,MPI_DOUBLE,MPI_SUM,d.comm);
        timers.mpi_reduce+=now()-t;
        return make_double2(out[0]*d.hx*d.hy,out[1]*d.hx*d.hy);
    }
    void halo(double* field) {
        if(d.size==1)return;
        double t=now();
        faces<<<faceblocks,THREADS>>>(grid,field,faces_out.p,true);
        sync("face pack");timers.kernel_faces+=now()-t;
        t=now();faces_out.get(host_out.data());timers.d2h+=now()-t;
        const int nx=d.nx,ny=d.ny;
        // Every rank makes four matching send-receive calls in identical order.
        t=now();
        MPI_Sendrecv(host_out.data(),ny,MPI_DOUBLE,d.left,10,
                     host_in.data()+ny,ny,MPI_DOUBLE,d.right,10,d.comm,MPI_STATUS_IGNORE);
        MPI_Sendrecv(host_out.data()+ny,ny,MPI_DOUBLE,d.right,11,
                     host_in.data(),ny,MPI_DOUBLE,d.left,11,d.comm,MPI_STATUS_IGNORE);
        MPI_Sendrecv(host_out.data()+2*ny,nx,MPI_DOUBLE,d.down,12,
                     host_in.data()+2*ny+nx,nx,MPI_DOUBLE,d.up,12,d.comm,MPI_STATUS_IGNORE);
        MPI_Sendrecv(host_out.data()+2*ny+nx,nx,MPI_DOUBLE,d.up,13,
                     host_in.data()+2*ny,nx,MPI_DOUBLE,d.down,13,d.comm,MPI_STATUS_IGNORE);
        timers.mpi_halo+=now()-t;
        // Physical outer-boundary ghosts are always zero.
        if(d.left==MPI_PROC_NULL)std::fill(host_in.begin(),host_in.begin()+ny,0);
        if(d.right==MPI_PROC_NULL)std::fill(host_in.begin()+ny,host_in.begin()+2*ny,0);
        if(d.down==MPI_PROC_NULL)std::fill(host_in.begin()+2*ny,host_in.begin()+2*ny+nx,0);
        if(d.up==MPI_PROC_NULL)std::fill(host_in.begin()+2*ny+nx,host_in.end(),0);
        t=now();faces_in.put(host_in.data());timers.h2d+=now()-t;
        t=now();faces<<<faceblocks,THREADS>>>(grid,field,faces_in.p,false);
        sync("halo unpack kernel");timers.kernel_faces+=now()-t;
    }
    Stats solve(std::vector<double>& solution,double tol,int maxiter,bool fixed=false) {
        double bnorm=std::sqrt(d.dot(d.B,d.B));
        double t=now();start<<<blocks,THREADS>>>(grid,rhs.p,inv.p,r.p,p.p);
        sync("start kernel");timers.kernel_start+=now()-t;
        double rho=sums(r.p,NULL,0).x;
        MPI_Barrier(d.comm);double t0=MPI_Wtime();
        double step=0;bool converged=(bnorm==0);int it=0;
        while(it<maxiter && !converged) {
            halo(p.p);
            t=now();apply<<<blocks,THREADS>>>(grid,p.p,q.p,ap.p);
            sync("apply kernel");timers.kernel_apply+=now()-t;
            double2 dots=sums(p.p,ap.p,1);
            if(!(dots.x>0) || !std::isfinite(dots.x))throw std::runtime_error("PCG breakdown pAp");
            double alpha=rho/dots.x;
            step=std::fabs(alpha)*std::sqrt(std::max(0.0,dots.y));
            t=now();update<<<blocks,THREADS>>>(grid,w.p,r.p,p.p,ap.p,alpha);
            sync("update kernel");timers.kernel_update+=now()-t;
            ++it;
            // Prevent false convergence on very fine grids: small increments alone
            // do not guarantee that the residual of the system is small.
            if(!fixed && step<tol) {
                const double rnorm=std::sqrt(std::max(0.0,sums(r.p,NULL,2).x));
                if(rnorm/std::max(bnorm,1e-300)<tol) {converged=true;break;}
            }
            double next=sums(r.p,NULL,0).x;
            if(!(next>=0) || !std::isfinite(next))throw std::runtime_error("PCG breakdown rho");
            if(next==0){converged=true;break;}
            double beta=next/rho;
            t=now();direction<<<blocks,THREADS>>>(grid,p.p,r.p,inv.p,beta);
            sync("direction kernel");timers.kernel_direction+=now()-t;
            rho=next;
        }
        sync("finish PCG");
        double elapsed=MPI_Wtime()-t0,maxt=0;
        MPI_Allreduce(&elapsed,&maxt,1,MPI_DOUBLE,MPI_MAX,d.comm);
        solution.resize(d.Q.size());t=now();w.get(solution.data());timers.d2h+=now()-t;
        std::vector<double> aw(d.Q.size(),0),rr=d.B;
        d.apply(solution,aw);
        for(int i=1;i<=d.nx;++i)for(int j=1;j<=d.ny;++j)rr[d.id(i,j)]-=aw[d.id(i,j)];
        double residual=std::sqrt(d.dot(rr,rr))/std::max(bnorm,1e-300);
        // Check the true residual computed by the reference CPU operator too.
        converged=converged && std::isfinite(residual) && residual<tol;
        return Stats{it,step,residual,maxt,converged};
    }
};
}
int main(int argc,char** argv) {
    int provided=0;
    const std::chrono::steady_clock::time_point program_begin=std::chrono::steady_clock::now();
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    const double mpi_initialize_s=std::chrono::duration<double>(std::chrono::steady_clock::now()-program_begin).count();
    int rank=0;MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    if(provided<MPI_THREAD_FUNNELED){std::cerr<<"MPI_THREAD_FUNNELED unsupported\n";MPI_Abort(MPI_COMM_WORLD,1);}
    try {
        int M=80,N=80,px=0,py=0,maxiter=0,probe=0;double tol=1e-8;
        std::string output="none";
        for(int i=1;i<argc;++i){std::string key=argv[i];
            if(key=="--help"){
                if(rank==0)std::cout<<"--M INT --N INT [--px INT --py INT] --tol DOUBLE --output CSV|none [--max-iter INT] [--probe ITERATIONS]\n";
                MPI_Finalize();return 0;
            }
            if(i+1>=argc)throw std::runtime_error("Missing argument after "+key);
            std::string v=argv[++i];
            if(key=="--mode") {if(v!="cuda")throw std::runtime_error("mode must be cuda");}
            else if(key=="--M")M=std::stoi(v);
            else if(key=="--N")N=std::stoi(v);
            else if(key=="--px")px=std::stoi(v);
            else if(key=="--py")py=std::stoi(v);
            else if(key=="--tol")tol=std::stod(v);
            else if(key=="--max-iter")maxiter=std::stoi(v);
            else if(key=="--probe")probe=std::stoi(v);
            else if(key=="--output")output=v;
            else throw std::runtime_error("Unknown option "+key);
        }
        if(M<3||N<3||!(tol>0)||!std::isfinite(tol))throw std::runtime_error("Bad grid/tolerance");
        if((px==0)!=(py==0))throw std::runtime_error("Specify --px and --py together");
        if(probe<0)throw std::runtime_error("--probe must be positive");
        double setup_start=MPI_Wtime();
        gpu::gpu_select(rank);
        mpi_solver::Domain d(M,N,px,py,MPI_COMM_WORLD);
        if(maxiter==0)maxiter=std::min<long long>(1LL*(M-1)*(N-1),2147483647LL);
        if(probe>0)maxiter=probe;
        double assembly_start=MPI_Wtime();d.assemble();
        double assembly_s=MPI_Wtime()-assembly_start;
        double alloc_start=MPI_Wtime();gpu::Solver solver(d);
        double allocation_s=MPI_Wtime()-alloc_start;
        std::vector<double>w;
        gpu::Stats st=solver.solve(w,tol,maxiter,probe>0);
        double io_start=MPI_Wtime();mpi_solver::saveCSV(d,w,output);
        double io_s=MPI_Wtime()-io_start;
        double local[14]={solver.timers.kernel_start,solver.timers.kernel_apply,
            solver.timers.kernel_update,solver.timers.kernel_direction,
            solver.timers.kernel_reduction,solver.timers.kernel_faces,
            solver.timers.h2d,solver.timers.d2h,solver.timers.mpi_halo,
            solver.timers.mpi_reduce,assembly_s,allocation_s,io_s,mpi_initialize_s};
        double worst[14]={};MPI_Reduce(local,worst,14,MPI_DOUBLE,MPI_MAX,0,d.comm);
        if(rank==0)std::cout<<std::setprecision(12)
            <<"Variant: 2\nGrid: "<<M<<" x "<<N<<"\nMode: cuda\nMPI ranks: "<<d.size
            <<"\nGPUs: "<<d.size<<"\nPCG iterations: "<<st.it
            <<"\nStep norm (E): "<<st.step<<"\nRelative true residual: "<<st.relative
            <<"\nSolver time (s): "<<st.time<<"\nConverged by step criterion: "
            <<(st.converged?"yes":"no")<<"\nCSV: "<<output<<"\n";
        if(rank==0 && probe>0)std::cout<<"Probe completed: "<<(st.it==probe?"yes":"no")<<"\nMillion node updates/s: "
            <<(double(M-1)*(N-1)*st.it/std::max(st.time,1e-300)/1e6)<<"\n";
        if(rank==0) {
            const char* names[]={"kernel_start","kernel_apply","kernel_update",
                "kernel_direction","kernel_reduction","kernel_faces","gpu_h2d",
                "gpu_d2h","mpi_halo","mpi_allreduce","cpu_assembly",
                "gpu_allocation_initialization","csv_output","mpi_init"};
            std::cout<<"TIMING_CSV_HEADER: mode,M,N,ranks,iterations,solver_s";
            for(int i=0;i<14;++i)std::cout<<","<<names[i]<<"_s";
            std::cout<<",relative_true_residual,converged\nTIMING_CSV_DATA: cuda,"<<M<<","<<N<<","<<d.size<<","<<st.it<<","<<st.time;
            for(int i=0;i<14;++i)std::cout<<","<<worst[i];
            std::cout<<","<<st.relative<<","<<(st.converged?1:0)<<"\n";
        }
        const std::chrono::steady_clock::time_point finalize_begin=std::chrono::steady_clock::now();
        MPI_Finalize();
        if(rank==0)std::cout<<"MPI finalize rank0 (s): "
            <<std::chrono::duration<double>(std::chrono::steady_clock::now()-finalize_begin).count()
            <<"\nTotal program rank0 (s): "
            <<std::chrono::duration<double>(std::chrono::steady_clock::now()-program_begin).count()<<"\n";
        return (st.converged || (probe>0 && st.it==probe))?0:2;
    } catch(const std::exception& e){std::cerr<<"CUDA/MPI rank "<<rank<<": "<<e.what()<<"\n";MPI_Abort(MPI_COMM_WORLD,1);return 1;}
}
