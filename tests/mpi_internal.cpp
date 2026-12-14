// Tests domain partition, exact geometry, halo exchanges and distributed stencil.
// Compile independently as a test binary (C++11 and MPI).
#include "../src/mpi_solver.cpp"
#include <iostream>
#include <sstream>
#include <algorithm>

static void require(bool ok, const char* message, MPI_Comm comm) {
    int local=ok?0:1, any=0;
    MPI_Allreduce(&local,&any,1,MPI_INT,MPI_MAX,comm);
    if(any) {
        int rank=0; MPI_Comm_rank(comm,&rank);
        if(!ok) std::cerr << "FAIL rank " << rank << ": " << message << '\n';
        MPI_Abort(comm,9);
    }
}
static double pattern(int i, int j) {
    return 0.01*i+0.0001*j+0.003*std::sin(0.2*i+0.1*j);
}
int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    int rank=0,size=1; MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&size);
    int M=80,N=80, px=0,py=0;
    if(argc==5) {M=std::atoi(argv[1]);N=std::atoi(argv[2]);px=std::atoi(argv[3]);py=std::atoi(argv[4]);}
    try {
        // Analytic geometry tests: interior, exterior, whole triangle in rectangle.
        require(std::abs(mpi_solver::intersection(0.15,0.25,0.01,0.01)-0.0001)<1e-13,
                "inside cell area", MPI_COMM_WORLD);
        require(mpi_solver::intersection(1.3,1.3,0.01,0.01)<1e-14,
                "outside cell area", MPI_COMM_WORLD);
        require(std::abs(mpi_solver::intersection(0,0,4,4)-0.5)<1e-12,
                "triangle area 0.5", MPI_COMM_WORLD);
        mpi_solver::Domain d(M,N,px,py,MPI_COMM_WORLD);
        require(d.nx>0 && d.ny>0,"nonempty domains",d.comm);
        double ratio=double(d.nx)/d.ny;
        require(ratio >=0.5-1e-12 && ratio<=2.0+1e-12,
                "domain aspect ratio in [1/2, 2]",d.comm);
        int meta[4]={d.i0,d.j0,d.nx,d.ny};
        std::vector<int> all;
        if(rank==0)all.resize(size*4);
        MPI_Gather(meta,4,MPI_INT,rank==0?all.data():NULL,4,MPI_INT,0,d.comm);
        bool coverage=true;
        if(rank==0) {
            std::vector<unsigned char> visited(static_cast<std::size_t>(M+1)*(N+1),0);
            int minx=M,maxx=0,miny=N,maxy=0;
            for(int r=0;r<size;++r) {
                int x=all[4*r],y=all[4*r+1],nx=all[4*r+2],ny=all[4*r+3];
                minx=std::min(minx,nx);maxx=std::max(maxx,nx);
                miny=std::min(miny,ny);maxy=std::max(maxy,ny);
                for(int i=x;i<x+nx;++i) for(int j=y;j<y+ny;++j) {
                    if(i<1||i>=M||j<1||j>=N||++visited[static_cast<std::size_t>(i)*(N+1)+j]!=1) coverage=false;
                }
            }
            for(int i=1;i<M;++i) for(int j=1;j<N;++j)
                if(visited[static_cast<std::size_t>(i)*(N+1)+j]!=1)coverage=false;
            if(maxx-minx>1 || maxy-miny>1) coverage=false;
        }
        require(coverage,"complete nonoverlapping decomposition and balanced blocks",d.comm);

        std::vector<double> v(static_cast<std::size_t>(d.nx+2)*(d.ny+2),0);
        for(int i=1;i<=d.nx;++i) for(int j=1;j<=d.ny;++j)
            v[d.id(i,j)]=pattern(d.i0+i-1,d.j0+j-1);
        d.halo(v);
        bool haloOk=true;
        for(int j=1;j<=d.ny;++j) {
            int gj=d.j0+j-1;
            double left=d.left==MPI_PROC_NULL?0:pattern(d.i0-1,gj);
            double right=d.right==MPI_PROC_NULL?0:pattern(d.i0+d.nx,gj);
            if(std::abs(v[d.id(0,j)]-left)>1e-13 ||
               std::abs(v[d.id(d.nx+1,j)]-right)>1e-13)haloOk=false;
        }
        for(int i=1;i<=d.nx;++i) {
            int gi=d.i0+i-1;
            double down=d.down==MPI_PROC_NULL?0:pattern(gi,d.j0-1);
            double up=d.up==MPI_PROC_NULL?0:pattern(gi,d.j0+d.ny);
            if(std::abs(v[d.id(i,0)]-down)>1e-13 ||
               std::abs(v[d.id(i,d.ny+1)]-up)>1e-13)haloOk=false;
        }
        require(haloOk,"halo values from all four neighbors",d.comm);
        d.assemble();
        std::vector<double> Av(v.size(),0);
        d.apply(v,Av);
        double err=0, coefferr=0;
        const double ix=1/(d.hx*d.hx),iy=1/(d.hy*d.hy);
        for(int i=1;i<=d.nx;++i) for(int j=1;j<=d.ny;++j) {
            int gi=d.i0+i-1,gj=d.j0+j-1;
            const double center=pattern(gi,gj);
            const double l=gi==1?0:pattern(gi-1,gj),r=gi==M-1?0:pattern(gi+1,gj);
            const double b=gj==1?0:pattern(gi,gj-1),t=gj==N-1?0:pattern(gi,gj+1);
            const double theta=std::max(0.0,std::min(1.0,
                  mpi_solver::intersection(d.x(gi),d.y(gj),d.hx,d.hy)/(d.hx*d.hy)));
            const double expected=(2*ix+2*iy+(1-theta)*d.penalty)*center-ix*(l+r)-iy*(b+t);
            const double actual=Av[d.id(i,j)];
            err=std::max(err,std::abs(expected-actual)/std::max(1.,std::abs(expected)));
            coefferr=std::max(coefferr,std::abs(d.F[d.id(i,j)]-theta));
        }
        double globalError=0,globalCoeff=0;
        MPI_Allreduce(&err,&globalError,1,MPI_DOUBLE,MPI_MAX,d.comm);
        MPI_Allreduce(&coefferr,&globalCoeff,1,MPI_DOUBLE,MPI_MAX,d.comm);
        require(globalError<1e-10,"distributed stencil equals independent reference",d.comm);
        require(globalCoeff<1e-12,"coefficients agree with geometry",d.comm);
        if(rank==0)std::cout<<"PASS MPI internal: M="<<M<<" N="<<N<<" ranks="<<size
                            <<" dims="<<d.dims[0]<<"x"<<d.dims[1]
                            <<" halo/stencil/decomposition/geometry verified\n";
    } catch (const std::exception& e) {
        std::cerr<<"Rank "<<rank<<" exception: "<<e.what()<<'\n';
        MPI_Abort(MPI_COMM_WORLD,12);
    }
    MPI_Finalize();
    return 0;
}
