#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

struct CPUProfile {double assembly=0, apply=0, dot=0, vector_init=0, vector_update=0, direction=0, output=0, total=0;};
static CPUProfile profile;
static double time_now(){return omp_get_wtime();}
struct Point { double x, y; };

// Clip a convex polygon against a*x+b*y+c >= 0.
std::vector<Point> clip(const std::vector<Point>& poly, double a, double b, double c) {
    std::vector<Point> out;
    if (poly.empty()) return out;
    auto eval = [&](Point p) { return a*p.x + b*p.y + c; };
    Point s = poly.back();
    double fs = eval(s);
    for (Point e : poly) {
        double fe = eval(e);
        const bool ins = fs >= 0.0, ine = fe >= 0.0;
        if (ins != ine) {
            double t = fs / (fs - fe);
            out.push_back({s.x + t*(e.x-s.x), s.y+t*(e.y-s.y)});
        }
        if (ine) out.push_back(e);
        s = e; fs = fe;
    }
    return out;
}

double polygonArea(const std::vector<Point>& p) {
    if (p.size() < 3) return 0.0;
    double twice = 0.0;
    for (std::size_t i=0; i<p.size(); ++i) {
        const Point& a=p[i]; const Point& b=p[(i+1)%p.size()];
        twice += a.x*b.y - b.x*a.y;
    }
    return 0.5*std::abs(twice);
}

// Domain: y >= 0, x+y >= 0, x+2*y <= 1.
double intersectionArea(double cx, double cy, double hx, double hy) {
    double x0=cx-hx/2, x1=cx+hx/2, y0=cy-hy/2, y1=cy+hy/2;
    if(y1<0 || x1+y1<0 || x0+2*y0>1)return 0.0;
    if(y0>=0 && x0+y0>=0 && x1+2*y1<=1)return hx*hy;
    std::vector<Point> p={{x0,y0},{x1,y0},{x1,y1},{x0,y1}};
    p=clip(p,0,1,0);
    p=clip(p,1,1,0);
    p=clip(p,-1,-2,1);
    return polygonArea(p);
}

// In seq mode, no OpenMP parallel region is entered.
// In omp mode, iterations are distributed over OpenMP threads.
template <typename F>
void forRows(int first, int last, bool parallel, const F& body) {
    if (parallel) {
        #pragma omp parallel for schedule(static)
        for (int i=first; i<last; ++i) body(i);
    } else {
        for (int i=first; i<last; ++i) body(i);
    }
}

struct Grid {
    int M, N;
    double xmin=-1.5, xmax=1.5, ymin=-0.5, ymax=1.5;
    double hx, hy, epsilon, penalty;
    std::vector<double> Q, F, B, invDiag;

    Grid(int m, int n) : M(m), N(n) {
        if (M < 2 || N < 2) throw std::invalid_argument("M and N must be >= 2");
        hx=(xmax-xmin)/M; hy=(ymax-ymin)/N;
        double h=std::max(hx,hy);
        epsilon=h*h;
        penalty=1.0/(epsilon*epsilon);
        std::size_t sz=static_cast<std::size_t>(M+1)*(N+1);
        Q.assign(sz,0); F.assign(sz,0); B.assign(sz,0); invDiag.assign(sz,0);
    }
    std::size_t idx(int i,int j) const { return static_cast<std::size_t>(i)*(N+1)+j; }
    double x(int i) const { return xmin+i*hx; }
    double y(int j) const { return ymin+j*hy; }
    double v0(int i,int j) const { return std::sin(x(i)+y(j)); }
    bool interior(int i,int j) const { return i>0 && i<M && j>0 && j<N; }
    void assemble(bool parallel) {
        double invHx2=1.0/(hx*hx), invHy2=1.0/(hy*hy);
        forRows(1, M, parallel, [&](int i) { for(int j=1;j<N;++j) {
            auto id=idx(i,j);
            // Centered cell Pi_ij = [x_i +- hx/2] x [y_j +- hy/2].
            double area=intersectionArea(x(i),y(j),hx,hy);
            double theta=std::max(0.0, std::min(1.0, area/(hx*hy)));
            F[id]=theta;
            Q[id]=(1.0-theta)*penalty;
            double diagonal=2*invHx2+2*invHy2+Q[id];
            invDiag[id]=1.0/diagonal;
            double rhs=F[id]+Q[id]*v0(i,j);
            if (i==1) rhs += invHx2*v0(0,j);
            if (i==M-1) rhs += invHx2*v0(M,j);
            if (j==1) rhs += invHy2*v0(i,0);
            if (j==N-1) rhs += invHy2*v0(i,N);
            B[id]=rhs;
        }});
    }
};

void applyOperator(const Grid& g, const std::vector<double>& w, std::vector<double>& Aw, bool parallel) {
    double t=time_now();
    std::fill(Aw.begin(),Aw.end(),0.0);
    double invHx2=1.0/(g.hx*g.hx), invHy2=1.0/(g.hy*g.hy);
    forRows(1, g.M, parallel, [&](int i) { for(int j=1;j<g.N;++j) {
        auto id=g.idx(i,j);
        // Boundary values in PCG vectors are zero. Dirichlet contribution is in B.
        Aw[id]=(2*invHx2+2*invHy2+g.Q[id])*w[id]
              -invHx2*(w[g.idx(i-1,j)]+w[g.idx(i+1,j)])
              -invHy2*(w[g.idx(i,j-1)]+w[g.idx(i,j+1)]);
    }});
    profile.apply+=time_now()-t;
}

double dot(const Grid& g, const std::vector<double>& x,
           const std::vector<double>& y, bool parallel) {
    double t=time_now();
    double s=0.0;
    if (parallel) {
        #pragma omp parallel for reduction(+:s) schedule(static)
        for (int i=1;i<g.M;++i)
            for (int j=1;j<g.N;++j)
                s += x[g.idx(i,j)]*y[g.idx(i,j)];
    } else {
        for (int i=1;i<g.M;++i)
            for (int j=1;j<g.N;++j)
                s += x[g.idx(i,j)]*y[g.idx(i,j)];
    }
    profile.dot+=time_now()-t;
    return s*g.hx*g.hy;
}

struct Stats { int iterations; double stepNorm, relativeResidual, seconds; bool converged; };
Stats solvePCG(const Grid& g, double tol, int maxIter, std::vector<double>& w, bool parallel, bool fixed=false) {
    const std::size_t size=g.B.size();
    w.assign(size,0.0);
    std::vector<double> r=g.B,z(size,0),p(size,0),Ap(size,0);
    double phase_t=time_now();
    forRows(1, g.M, parallel, [&](int i) { for(int j=1;j<g.N;++j) {
        auto id=g.idx(i,j);
        z[id]=g.invDiag[id]*r[id]; p[id]=z[id];
    }});
    profile.vector_init+=time_now()-phase_t;
    double rho=dot(g,r,z,parallel), bNorm=std::sqrt(dot(g,g.B,g.B,parallel));
    int performed=0; double stepNorm=0;
    bool converged=(bNorm==0);
    double begin=omp_get_wtime();
    for (int k=0;k<maxIter && !converged;++k) {
        applyOperator(g,p,Ap,parallel);
        double pAp=dot(g,p,Ap,parallel);
        if (!(pAp>0) || !std::isfinite(pAp)) throw std::runtime_error("PCG breakdown: (p,Ap) <= 0");
        double alpha=rho/pAp;
        stepNorm=std::abs(alpha)*std::sqrt(dot(g,p,p,parallel));
        phase_t=time_now();
        forRows(1, g.M, parallel, [&](int i) { for(int j=1;j<g.N;++j) {
            auto id=g.idx(i,j);
            w[id]+=alpha*p[id]; r[id]-=alpha*Ap[id];
        }});
        profile.vector_update+=time_now()-phase_t;
        ++performed;
        if (!fixed && stepNorm<tol) { converged=true; break; }
        phase_t=time_now();
        forRows(1, g.M, parallel, [&](int i) { for(int j=1;j<g.N;++j) {
            auto id=g.idx(i,j); z[id]=g.invDiag[id]*r[id];
        }});
        profile.direction+=time_now()-phase_t;
        double next=dot(g,r,z,parallel);
        if (!(next>=0) || !std::isfinite(next)) throw std::runtime_error("PCG breakdown: bad rho");
        if (next==0) { converged=true; break; }
        double beta=next/rho;
        phase_t=time_now();
        forRows(1, g.M, parallel, [&](int i) { for(int j=1;j<g.N;++j) {
            auto id=g.idx(i,j); p[id]=z[id]+beta*p[id];
        }});
        profile.direction+=time_now()-phase_t;
        rho=next;
    }
    double end=omp_get_wtime();
    // Recompute the true residual, rather than trusting recurrent residual only.
    applyOperator(g,w,Ap,parallel);
    forRows(1, g.M, parallel, [&](int i) { for(int j=1;j<g.N;++j) {
        auto id=g.idx(i,j); r[id]=g.B[id]-Ap[id];
    }});
    double rel=std::sqrt(dot(g,r,r,parallel))/std::max(bNorm,1e-300);
    return {performed,stepNorm,rel,end-begin,converged};
}

void writeCSV(const Grid& g,const std::vector<double>& w,const std::string& file) {
    if(file=="none" || file=="/dev/null") return;
    std::ofstream out(file);
    if (!out) throw std::runtime_error("Cannot open output file: "+file);
    out<<std::setprecision(17)<<"i,j,x,y,u,inside_fraction,Q,F\n";
    for(int i=0;i<=g.M;++i) for(int j=0;j<=g.N;++j) {
        auto id=g.idx(i,j);
        double val=g.interior(i,j)?w[id]:g.v0(i,j);
        out<<i<<','<<j<<','<<g.x(i)<<','<<g.y(j)<<','<<val<<','
           <<g.F[id]<<','<<g.Q[id]<<','<<g.F[id]<<'\n';
    }
}

int runLocal(int argc,char** argv) {
    try {
        int M=80,N=80; double tol=1e-8; int maxIter=0; int threads=0; int fixedSteps=0;
        std::string mode="seq";
        std::string output="solution.csv";
        for(int k=1;k<argc;++k) {
            const std::string a=argv[k];
            auto value=[&]()->std::string { if(k+1>=argc) throw std::invalid_argument("Missing value for "+a); return argv[++k]; };
            if(a=="--M") M=std::stoi(value());
            else if(a=="--N") N=std::stoi(value());
            else if(a=="--tol") tol=std::stod(value());
            else if(a=="--max-iter") maxIter=std::stoi(value());
            else if(a=="--fixed-steps") fixedSteps=std::stoi(value());
            else if(a=="--output") output=value();
            else if(a=="--threads") threads=std::stoi(value());
            else if(a=="--mode") mode=value();
            else if(a=="--help") {std::cout<<"Usage: ./poisson --M 80 --N 80 --tol 1e-8 --output solution.csv [--max-iter K] [--mode seq|omp] [--threads P]\n";return 0;}
            else throw std::invalid_argument("Unknown argument: "+a);
        }
        if(!(tol>0) || !std::isfinite(tol)) throw std::invalid_argument("tol must be positive finite");
        if (fixedSteps<0) throw std::invalid_argument("fixed-steps must be nonnegative");
        if (fixedSteps) maxIter=fixedSteps;
        if (threads<0) throw std::invalid_argument("threads must be >= 0");
        if (mode!="seq" && mode!="omp") throw std::invalid_argument("mode must be seq or omp");
        const bool parallel=(mode=="omp");
        if (!parallel && threads>0) throw std::invalid_argument("--threads is only supported with --mode omp");
        if (parallel) { omp_set_dynamic(0); if (threads>0) omp_set_num_threads(threads); }
        double whole_start=time_now();
        Grid g(M,N);
        double assembly_start=time_now();g.assemble(parallel);
        profile.assembly+=time_now()-assembly_start;
        const long long unknowns=static_cast<long long>(M-1)*(N-1);
        if (maxIter==0) maxIter=static_cast<int>(std::min<long long>(unknowns,std::numeric_limits<int>::max()));
        if(maxIter<1 || static_cast<long long>(maxIter)>unknowns) throw std::invalid_argument("max-iter must be in 1..(M-1)*(N-1)");
        std::vector<double> w;
        Stats s=solvePCG(g,tol,maxIter,w,parallel,fixedSteps>0);
        double io_start=time_now();writeCSV(g,w,output);
        profile.output+=time_now()-io_start;
        profile.total=time_now()-whole_start;
        std::cout<<std::setprecision(12)
                 <<"Variant: 2\nGrid: "<<M<<" x "<<N<<"\n"
                 <<"hx: "<<g.hx<<" hy: "<<g.hy<<" epsilon: "<<g.epsilon<<"\n"
                 <<"Unknowns: "<<unknowns<<"\n"
                 <<"Mode: "<<mode<<"\n"
                 <<"Threads: "<<(parallel?omp_get_max_threads():1)<<"\n"
                 <<"PCG iterations: "<<s.iterations<<"\nStep norm (E): "<<s.stepNorm
                 <<"\nRelative true residual: "<<s.relativeResidual
                 <<"\nSolver time (s): "<<s.seconds
                 <<"\nConverged by step criterion: "<<(s.converged?"yes":"no")
                 <<"\nCSV: "<<output<<'\n';
        std::cout<<"TIMING_CSV_HEADER: mode,M,N,ranks,threads,iterations,total_s,solver_s,assembly_s,apply_s,dot_s,vector_init_s,vector_update_s,direction_s,io_s,mpi_halo_s,mpi_allreduce_s,gpu_h2d_s,gpu_d2h_s,relative_true_residual,converged\n";
        std::cout<<"TIMING_CSV_DATA: "<<mode<<","<<M<<","<<N<<",1,"<<(parallel?omp_get_max_threads():1)<<","<<s.iterations<<","<<profile.total<<","<<s.seconds<<","<<profile.assembly<<","<<profile.apply<<","<<profile.dot<<","<<profile.vector_init<<","<<profile.vector_update<<","<<profile.direction<<","<<profile.output<<",0,0,0,0,"<<s.relativeResidual<<","<<(s.converged?1:0)<<"\n";
        if(fixedSteps)std::cout<<"Fixed steps complete: "<<(s.iterations==fixedSteps?"yes":"no")<<"\n";
        return (s.converged||(fixedSteps&&s.iterations==fixedSteps))?0:2;
    } catch(const std::exception& e) { std::cerr<<"Error: "<<e.what()<<'\n';return 1; }
}
