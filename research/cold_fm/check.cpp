// SPDX-License-Identifier: MIT
// Independent original pair objective: sum selected rows against the exclusive prefix.
#include "format.hpp"
#include <cmath>
#include <cstdio>
#include <type_traits>

int main(int argc,char**argv) try {
    using namespace coldfm;
    require(argc==3,"check input output");
    Data d(argv[1]);
    File f(argv[2]);
    require(f.size==16+8*d.b+size_t(d.b)*d.n && !memcmp(f.base,"FMR1",4)
            && !memcmp(f.base+4,d.base+4,12),"output shape");
    double verified[32];
    for(int r=0;r<d.b;r++) {
        double claimed,z[64]={},sum=0,correction=0;
        memcpy(&claimed,f.base+16+8*r,8);
        require(std::abs(d.offset[r])<=1e12,"invalid offset");
        auto x=f.base+16+8*d.b+r*d.n;
        auto scan=[&](auto rank){
            const int k=rank.value?rank.value:d.k;
            for(int i=0;i<d.n;i++) {
                require(x[i]==0 || x[i]==1,"binary");
                int p=r*d.n+i;
                double a=d.w[p];
                const float *v=d.v+p*k;
                require(std::abs(a)<=262144.,"invalid coefficients");
                if(k>16 && !x[i]) {
                    checked_norm(v,k);
                    continue;
                }
                double norm=0;
                #pragma omp simd reduction(+:a,norm)
                for(int j=0;j<k;j++) {
                    double u=v[j],b=x[i]*u;
                    norm+=u*u;
                    a+=z[j]*b;
                    z[j]+=b;
                }
                require(norm<1048576.-1e-6 || exact_norm_ok(v,k),"invalid vector norm");
                double inc=x[i]*a-correction,t=sum+inc;
                correction=(t-sum)-inc;sum=t;
            }
        };
        if(d.k==8) scan(std::integral_constant<int,8>{});
        else if(d.k==32) scan(std::integral_constant<int,32>{});
        else scan(std::integral_constant<int,0>{});
        require(std::isfinite(sum) && std::isfinite(claimed) &&
                std::abs(claimed-(sum+d.offset[r]))<=1e-9*std::max(1.,std::abs(sum)),"energy mismatch");
        verified[r]=sum;
    }
    for(int r=0;r<d.b;r++) require(printf("%.17g\n",verified[r])>=0,"stdout error");
    require(!fflush(stdout),"stdout error");
    return 0;
} catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
