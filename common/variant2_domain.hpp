// Shared discretization for MPI+OpenMP and MPI+CUDA (Artemov Arseniy, variant 2).
// Do not duplicate these definitions in CUDA. Edits here affect both backends.
#pragma once
#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
namespace mpi_solver {
struct CPUProfile {double assembly=0, apply=0, dot=0, mpi_halo=0, mpi_allreduce=0,
    vector_init=0, vector_update=0, direction=0, io=0;};
static CPUProfile profile;

struct Point { double x,y; };
std::vector<Point> clip(const std::vector<Point>& poly,double a,double b,double c) {
    std::vector<Point> out;
    if(poly.empty()) return out;
    Point s=poly.back(); double fs=a*s.x+b*s.y+c;
    for(std::size_t i=0;i<poly.size();++i) {
        Point e=poly[i]; double fe=a*e.x+b*e.y+c;
        if ((fs>=0)!=(fe>=0)) {
            double t=fs/(fs-fe);
            out.push_back(Point{s.x+t*(e.x-s.x),s.y+t*(e.y-s.y)});
        }
        if(fe>=0) out.push_back(e);
        s=e;fs=fe;
    }
    return out;
}
double area(const std::vector<Point>& p) {
    double s=0;
    for(std::size_t i=0;i<p.size();++i) {
        const Point& a=p[i]; const Point& b=p[(i+1)%p.size()];
        s+=a.x*b.y-a.y*b.x;
    }
    return .5*std::fabs(s);
}
double intersection(double x,double y,double hx,double hy) {
    // Same exact polygon clipping on boundary cells as the original MPI+OpenMP
    // implementation, with fast half-plane rejection/acceptance elsewhere.
    const double xl=x-hx/2, xr=x+hx/2, yl=y-hy/2, yr=y+hy/2;
    if(yr<0 || xr+yr<0 || xl+2*yl>1)return 0.0;
    if(yl>=0 && xl+yl>=0 && xr+2*yr<=1)return hx*hy;
    std::vector<Point> p;
    p.push_back(Point{x-hx/2,y-hy/2}); p.push_back(Point{x+hx/2,y-hy/2});
    p.push_back(Point{x+hx/2,y+hy/2}); p.push_back(Point{x-hx/2,y+hy/2});
    p=clip(p,0,1,0);p=clip(p,1,1,0);p=clip(p,-1,-2,1);
    return area(p);
}

struct Block {int start, n;};
Block split(int total, int parts, int coord) {
    int q=total/parts, r=total%parts;
    return Block{coord*q+std::min(coord,r),q+(coord<r?1:0)};
}
struct Domain {
    int M,N,px,py,rank,size,cartRank,dims[2],coords[2],left,right,down,up;
    int i0,j0,nx,ny; // OWNED global interior indices: i0..i0+nx-1
    double hx,hy,penalty,epsilon;
    MPI_Comm comm;
    std::vector<double> Q,F,B,invDiag;
    Domain(int m,int n,int wantPx,int wantPy,MPI_Comm world):M(m),N(n),rank(0),size(0),comm(MPI_COMM_NULL) {
        MPI_Comm_rank(world,&rank); MPI_Comm_size(world,&size);
        if(M<3 || N<3) throw std::runtime_error("Grid needs M,N >= 3");
        hx=3.0/M; hy=2.0/N;double h=std::max(hx,hy);epsilon=h*h;penalty=1.0/(epsilon*epsilon);
        // Cartesian axis 0 is global i (x), axis 1 is j (y).
        dims[0]=wantPx;dims[1]=wantPy;
        if (wantPx<=0 || wantPy<=0) {
            // Choose factorization producing the most square LOCAL node blocks.
            double best=std::numeric_limits<double>::infinity();
            for(int a=1;a<=size;++a) if(size%a==0) {
                int b=size/a;
                if(a>M-1 || b>N-1)continue;
                double ratio=(double(M-1)/a)/(double(N-1)/b);
                double score=std::fabs(std::log(ratio));
                if(score<best) {best=score;dims[0]=a;dims[1]=b;}
            }
        }
        if(dims[0]*dims[1]!=size || dims[0]>M-1 || dims[1]>N-1)
            throw std::runtime_error("Invalid process grid for number of interior nodes");
        int periods[2]={0,0};
        if(MPI_Cart_create(world,2,dims,periods,0,&comm)!=MPI_SUCCESS || comm==MPI_COMM_NULL)
            throw std::runtime_error("MPI_Cart_create failed");
        MPI_Comm_rank(comm,&cartRank);MPI_Cart_coords(comm,cartRank,2,coords);
        Block xb=split(M-1,dims[0],coords[0]);Block yb=split(N-1,dims[1],coords[1]);
        i0=1+xb.start;j0=1+yb.start;nx=xb.n;ny=yb.n;
        MPI_Cart_shift(comm,0,1,&left,&right);
        MPI_Cart_shift(comm,1,1,&down,&up);
        std::size_t s=static_cast<std::size_t>(nx+2)*(ny+2);
        Q.assign(s,0);F.assign(s,0);B.assign(s,0);invDiag.assign(s,0);
    }
    ~Domain() { int finished=0; MPI_Finalized(&finished); if(!finished && comm!=MPI_COMM_NULL) MPI_Comm_free(&comm); }
    std::size_t id(int i,int j) const { return static_cast<std::size_t>(i)*(ny+2)+j; }
    double x(int globalI) const {return -1.5+globalI*hx;}
    double y(int globalJ) const {return -.5+globalJ*hy;}
    double v0(int globalI,int globalJ) const{return std::sin(x(globalI)+y(globalJ));}
    void assemble() {
        double ix=1/(hx*hx),iy=1/(hy*hy);
        #pragma omp parallel for schedule(static)
        for(int i=1;i<=nx;++i) for(int j=1;j<=ny;++j) {
            int gi=i0+i-1, gj=j0+j-1;std::size_t k=id(i,j);
            double theta=intersection(x(gi),y(gj),hx,hy)/(hx*hy);
            theta=std::max(0.0,std::min(1.0,theta));
            F[k]=theta;Q[k]=(1-theta)*penalty;
            invDiag[k]=1.0/(2*ix+2*iy+Q[k]);
            double b=F[k]+Q[k]*v0(gi,gj);
            if(gi==1)b+=ix*v0(0,gj);
            if(gi==M-1)b+=ix*v0(M,gj);
            if(gj==1)b+=iy*v0(gi,0);
            if(gj==N-1)b+=iy*v0(gi,N);
            B[k]=b;
        }
    }
    // MPI_Sendrecv transmits contiguous rows and packed columns.
    // All ranks execute the same four exchanges; MPI_PROC_NULL provides zero boundary ghosts.
    void halo(std::vector<double>& v) const {
        double t=MPI_Wtime();
        MPI_Sendrecv(&v[id(1,1)],ny,MPI_DOUBLE,left,10,
                     &v[id(nx+1,1)],ny,MPI_DOUBLE,right,10,comm,MPI_STATUS_IGNORE);
        MPI_Sendrecv(&v[id(nx,1)],ny,MPI_DOUBLE,right,11,
                     &v[id(0,1)],ny,MPI_DOUBLE,left,11,comm,MPI_STATUS_IGNORE);
        std::vector<double> sendDown(nx),sendUp(nx),recvDown(nx,0),recvUp(nx,0);
        for(int i=1;i<=nx;++i){sendDown[i-1]=v[id(i,1)];sendUp[i-1]=v[id(i,ny)];}
        MPI_Sendrecv(sendDown.data(),nx,MPI_DOUBLE,down,12,
                     recvUp.data(),nx,MPI_DOUBLE,up,12,comm,MPI_STATUS_IGNORE);
        MPI_Sendrecv(sendUp.data(),nx,MPI_DOUBLE,up,13,
                     recvDown.data(),nx,MPI_DOUBLE,down,13,comm,MPI_STATUS_IGNORE);
        for(int i=1;i<=nx;++i) {v[id(i,0)]=(down==MPI_PROC_NULL?0:recvDown[i-1]);
                                  v[id(i,ny+1)]=(up==MPI_PROC_NULL?0:recvUp[i-1]);}
        profile.mpi_halo+=MPI_Wtime()-t;
    }
    void apply(std::vector<double>& v,std::vector<double>& Av) const {
        halo(v);
        double t=MPI_Wtime();
        const double ix=1/(hx*hx),iy=1/(hy*hy);
        #pragma omp parallel for schedule(static)
        for(int i=1;i<=nx;++i) for(int j=1;j<=ny;++j) {
            std::size_t k=id(i,j);
            Av[k]=(2*ix+2*iy+Q[k])*v[k]
               -ix*(v[id(i-1,j)]+v[id(i+1,j)])
               -iy*(v[id(i,j-1)]+v[id(i,j+1)]);
        }
        profile.apply+=MPI_Wtime()-t;
    }
    double dot(const std::vector<double>& a,const std::vector<double>& b) const {
        double t=MPI_Wtime();
        double local=0,global=0;
        #pragma omp parallel for reduction(+:local) schedule(static)
        for(int i=1;i<=nx;++i) for(int j=1;j<=ny;++j) local+=a[id(i,j)]*b[id(i,j)];
        local*=hx*hy;
        profile.dot+=MPI_Wtime()-t;
        t=MPI_Wtime();MPI_Allreduce(&local,&global,1,MPI_DOUBLE,MPI_SUM,comm);
        profile.mpi_allreduce+=MPI_Wtime()-t;
        return global;
    }
};

inline void saveCSV(const Domain& d,const std::vector<double>& w,const std::string& path) {
    if(path=="/dev/null" || path=="none") return;
    std::vector<double> packed(static_cast<std::size_t>(d.nx)*d.ny);
    for(int i=0;i<d.nx;++i)for(int j=0;j<d.ny;++j) packed[static_cast<std::size_t>(i)*d.ny+j]=w[d.id(i+1,j+1)];
    int localCount=static_cast<int>(packed.size());
    std::vector<int> counts,displs,allmeta;
    if(d.cartRank==0){counts.resize(d.size);displs.resize(d.size);allmeta.resize(4*d.size);}
    MPI_Gather(&localCount,1,MPI_INT,d.cartRank==0?counts.data():NULL,1,MPI_INT,0,d.comm);
    int meta[4]={d.i0,d.j0,d.nx,d.ny};
    MPI_Gather(meta,4,MPI_INT,d.cartRank==0?allmeta.data():NULL,4,MPI_INT,0,d.comm);
    std::vector<double> gathered;
    if(d.cartRank==0){int off=0;for(int i=0;i<d.size;++i){displs[i]=off;off+=counts[i];}gathered.resize(off);}
    MPI_Gatherv(packed.data(),localCount,MPI_DOUBLE,d.cartRank==0?gathered.data():NULL,
                d.cartRank==0?counts.data():NULL,d.cartRank==0?displs.data():NULL,MPI_DOUBLE,0,d.comm);
    if(d.cartRank!=0)return;
    std::vector<double> full(static_cast<std::size_t>(d.M+1)*(d.N+1),0);
    for(int r=0;r<d.size;++r) {
        int startI=allmeta[4*r],startJ=allmeta[4*r+1],nx=allmeta[4*r+2],ny=allmeta[4*r+3];
        for(int i=0;i<nx;++i)for(int j=0;j<ny;++j)
            full[static_cast<std::size_t>(startI+i)*(d.N+1)+startJ+j]=gathered[displs[r]+i*ny+j];
    }
    std::ofstream out(path.c_str());
    if(!out)throw std::runtime_error("Cannot open output "+path);
    out<<std::setprecision(17)<<"i,j,x,y,u,inside_fraction,Q,F\n";
    for(int i=0;i<=d.M;++i)for(int j=0;j<=d.N;++j) {
        double x=d.x(i),y=d.y(j);
        bool boundary=(i==0||j==0||i==d.M||j==d.N);
        double u=boundary?d.v0(i,j):full[static_cast<std::size_t>(i)*(d.N+1)+j];
        double f=boundary?0:std::max(0.0,std::min(1.0,intersection(x,y,d.hx,d.hy)/(d.hx*d.hy)));
        double q=boundary?0:(1-f)*d.penalty;
        out<<i<<','<<j<<','<<x<<','<<y<<','<<u<<','<<f<<','<<q<<','<<f<<'\n';
    }
}

} // namespace mpi_solver
