#include <iostream>
#include <string>
#include <exception>
int runLocal(int argc, char** argv);
#ifndef LOCAL_ONLY
int runMPI(int argc, char** argv);
#endif
int main(int argc, char** argv) {
    std::string mode="seq";
    for (int i=1;i+1<argc;++i) if(std::string(argv[i])=="--mode") mode=argv[i+1];
    if(mode=="mpi" || mode=="hybrid") {
#ifndef LOCAL_ONLY
        return runMPI(argc,argv);
#else
        std::cerr << "MPI unavailable in local-only build; use make mpi on Polus.\n";
        return 1;
#endif
    }
    return runLocal(argc,argv);
}
