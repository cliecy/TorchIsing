// SPDX-License-Identifier: MIT
#define main unused_cold_cli
#include "../cold_fm/solve.cpp"
#undef main
#include <chrono>
namespace ram {
using namespace coldfm;
using Clock=std::chrono::steady_clock;

// Recompute the original off-diagonal terms in FP64, in input order.
template<int K> double raw(const Row<K>& r,const Bits& x){
    const int k=K?K:r.dim;
    D prefix(k);
    double energy=0;
    for(int i=0;i<r.n;i++) if(x[i]){
        auto u=r.v+i*k;
        energy+=double(r.linear[i])+dot(u,prefix.data(),k);
        add(prefix.data(),u,1,k);
    }
    require(std::isfinite(energy),"invalid score");
    return energy;
}

// Restart at the price assignment. Mix low-margin variables with small
// vectors, which can correct the residual without a large quadratic fee.
template<int K> void patch(Row<K>& r,unsigned seed,int mode){
    const int k=K?K:r.dim;
    vector<std::pair<double,int>> order;
    order.reserve(r.n);
    for(int i=0;i<r.n;i++){
        double a=r.h[i]+dot(r.y.data(),r.v+i*k,k);
        if((a<0)!=r.x[i])r.flip(i);
        if(r.linear[i]>r.h[i])order.emplace_back(std::abs(a),i);
    }
    int m=std::min(144,int(order.size()));
    if(m<2)return;
    int core=mode==2?m:std::min(m,48);
    std::partial_sort(order.begin(),order.begin()+core,order.end());
    auto key=[&](const auto& a){
        return a.first+.02*(r.linear[a.second]-r.h[a.second]);
    };
    std::partial_sort(order.begin()+core,order.begin()+m,order.end(),
        [&](const auto&a,const auto&b){return key(a)<key(b);});
    r.walk(order,m,64,seed^0xd14295u);
}

template<int K> double run(const float* v,const float*w,int n,int k,unsigned seed,
                          int mode,unsigned char*out,double*stats){
    auto start=Clock::now();
    Row<K> r(v,w,n,k,false,false);
    Bits best(n);
    int first=int(std::min_element(w,w+n)-w);
    double value=std::min(0.,double(w[first]));
    if(value<0)best[first]=1;
    auto consider=[&](){
        double score=raw(r,r.x);
        if(score<value){value=score;best=r.x;}
    };
    if(n<=16)r.enumerate();
    else r.improve(72,seed);
    consider();
    auto mid=Clock::now();
    if(mode && n>16){
        patch(r,seed,mode);
        consider();
    }
    if(mode && mode!=3 && n>16){
        // Coordinate descent from half-price signs also covers nearly
        // collinear factors where clipped price iteration can overshoot.
        std::fill(r.z.begin(),r.z.end(),0);
        D half(k);
        for(int i=0;i<n;i++)add(half.data(),v+i*k,.5,k);
        for(int i=0;i<n;i++){
            r.x[i]=r.h[i]+dot(half.data(),v+i*k,k)<0;
            if(r.x[i])add(r.z.data(),v+i*k,1,k);
        }
        for(int pass=0;pass<2;pass++)for(int i=0;i<n;i++){
            double gain=(1-2*r.x[i])*(r.h[i]+dot(r.z.data(),v+i*k,k))+(w[i]-r.h[i]);
            if(gain<0)r.flip(i);
        }
        consider();
    }
    std::copy(best.begin(),best.end(),out);
    stats[0]=std::chrono::duration<double,std::milli>(mid-start).count();
    stats[1]=std::chrono::duration<double,std::milli>(Clock::now()-mid).count();
    return value;
}
}
extern "C" int ram_solve(const float*v,const float*w,int n,int k,unsigned seed,int mode,
                         unsigned char*out,double*stats)try{
    if(n<1||n>1048576||k<1||k>64||mode<0||mode>3)return 1;
    stats[2]=(k==16?ram::run<16>:ram::run<0>)(v,w,n,k,seed,mode,out,stats);
    return 0;
}catch(const std::bad_alloc&){return 2;}catch(...){return 1;}
