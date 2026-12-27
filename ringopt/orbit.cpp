#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <limits>
#include <cstring>

// Minimize a spin objective by traversing non-improving phase defects.
// Each move disallows its own immediate reversal. Keep the best prefix.
extern "C" int traverse(double* x, double* f, const double* j, int n, int steps, int tenure,int matrix) {
    if (!x || !f || !j || n<1 || n>65536 || steps<1 || steps>65536 || tenure<0 || tenure>=n) return -1;
    try {
        std::vector<int> path(steps), unlock(n);
        double cost=0, record=0;
        int end=0,done=0;
        for(int t=0;t<steps;++t) {
            double best=std::numeric_limits<double>::infinity();
            int site=-1;
            for(int i=0;i<n;++i){
                double d=-2*x[i]*f[i];
                if (d<best && unlock[i]<=t){best=d; site=i;}
            }
            if(site<0)break;
            cost+=best;
            path[t]=site;done=t+1;
            unlock[site]=t+tenure+1;
            if(cost<record){record=cost;end=t+1;}
            x[site]=-x[site];
            double delta=2*x[site];
            const double* col=matrix ? j+size_t(n)*site : j+n-site;
            for(int i=0;i<n;++i)f[i]+=delta*col[i];
        }
        for(int t=done-1;t>=end;--t)x[path[t]]=-x[path[t]];
        return end;
    }catch(...){return -1;}
}

// Pack two copies (including the partial last word) for arbitrary lengths.
extern "C" int correlate(const double* x, double* out, int n){
    if(!x || !out || n<1 || n>65536) return -1;
    try{
        std::vector<uint64_t> b(2*n/64+3);
        for(int i=0;i<2*n;i++) if(x[i%n]>0)b[i/64]|=uint64_t(1)<<(i%64);
        out[0]=n;
        for(int d=1;d<=n/2;++d){
            const auto* p=b.data()+d/64;
            int shift=d%64, diff=0;
            for(int t=0;t<(n+63)/64;++t){
                uint64_t w=p[t]>>shift;
                if(shift)w|=p[t+1]<<(64-shift);
                w^=b[t];
                if(64*t+64>n)w&=(uint64_t(1)<<(n%64))-1;
                diff+=__builtin_popcountll(w);
            }
            out[d]=out[n-d]=n-2*diff;
        }
        return 0;
    }catch(...){return -1;}
}
