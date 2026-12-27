// SPDX-License-Identifier: MIT
#include "format.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#include <random>
#include <charconv>
#include <type_traits>
#include <string_view>
namespace coldfm {
using std::vector;
using Bits=vector<unsigned char>;
using D=vector<double>;

template<class T,class U>
static inline double dot(const T* a,const U* b,int k){
    double s=0;
    #pragma omp simd reduction(+:s)
    for(int j=0;j<k;j++) s+=double(a[j])*b[j];
    return s;
}
static inline void add(double* z,const float* v,double c,int k){
    #pragma omp simd
    for(int j=0;j<k;j++) z[j]+=c*v[j];
}
// Solve SPD system by Gaussian elimination. A ridge of at least 1 is included.
void direction(D& a,D& b,int k){
    for(int i=0;i<k;i++) for(int j=i+1;j<k;j++){
        double h=a[j*k+i]/a[i*k+i];
        b[j]-=h*b[i];
        for(int l=i+1;l<k;l++) a[j*k+l]-=h*a[i*k+l];
    }
    for(int i=k-1;i>=0;i--){
        for(int j=i+1;j<k;j++) b[i]-=a[i*k+j]*b[j];
        b[i]/=a[i*k+i];
    }
}

template<int K> struct Row {
    const float *v;
    int n;
    const int dim;
    Bits x;
    D h,z,y;
    double cost=0,scale=0,curv=0,mean_norm=0;
    Row(const float* data,const float* w,int n,int rank):v(data),n(n),dim(rank),x(n),h(n),z(rank),y(rank){
        const int k=K?K:dim;
        double mass=0;
        for(int i=0;i<n;i++){
            auto u=v+i*k;
            double diag=checked_norm(u,k);
            require(std::abs(w[i])<=262144.,"invalid coefficients");
            double c=w[i]-.5*diag;
            h[i]=c;
            x[i]=c<0;cost+=c*x[i];add(z.data(),u,x[i],k);
            scale+=std::abs(c)+diag;
            mean_norm+=diag;
            mass+=(std::abs(c)<.1)*diag;
        }
        scale=std::max(scale/n,1e-15);
        mean_norm/=n;
        curv=1+mass/(.2*k);
    }
    void flip(int i){
        const int k=K?K:dim;
        double d=1-2*x[i];
        x[i]^=1; cost+=h[i]*d;
        add(z.data(),v+i*k,d,k);
    }
    double energy() const {return cost+.5*dot(z.data(),z.data(),dim);}
    // All subsets for tiny rows, via Gray-code changes in the projection.
    void enumerate(){
        std::fill(x.begin(),x.end(),0);
        std::fill(z.begin(),z.end(),0);
        cost=0;
        double best=0;
        Bits saved=x;
        for(unsigned t=1;t<(1u<<n);++t){
            int j=0;
            while(!(t&(1u<<j))) ++j;
            flip(j);
            if(energy()<best){best=energy();saved=x;}
        }
        x=saved;
    }
    void improve(int replicas,unsigned seed){
        const int k=K?K:dim;
        int m=std::min(n,k>12?(n>8192?320:384):256);
        // Large coherent fields may conceal a narrow transition around
        // half the total projection. Only accept the shift if measured.
        if(scale>4*mean_norm && mean_norm>0) {
            D center(k);
            for(int i=0;i<n;i++) add(center.data(),v+i*k,.5,k);
            double dev=0;
            for(int i=0;i<n;i++) dev+=std::abs(h[i]+dot(center.data(),v+i*k,k));
            if(dev<.2*n*scale) {
                y=center;
                scale=std::max(dev/n,1e-12*mean_norm);
                double mass=0;
                for(int i=0;i<n;i++){
                    double a=h[i]+dot(center.data(),v+i*k,k);
                    if((a<0)!=x[i]) flip(i);
                    if(std::abs(a)<.15*scale) mass+=dot(v+i*k,v+i*k,k);
                }
                double stiffness=1+mass/(.3*scale*k);
                for(int j=0;j<k;j++) y[j]+=(z[j]-center[j])/stiffness;
            }
        }
        bool small=n<=8192;
        vector<int> ids;
        ids.reserve(n/4);
        double width=scale*std::min(1.,std::max(32.*k/n,.026));
        bool flat=curv<.06*n*mean_norm/(scale*k);
        bool full_start=small && k>16 && dot(y.data(),y.data(),k)==0;
        if(full_start) {
            for(int j=0;j<k;j++) y[j]=z[j]/curv;
            if(dot(y.data(),y.data(),k)>.005*k*scale*scale)
                std::fill(y.begin(),y.end(),0);
        }
        if(!small && dot(y.data(),y.data(),k)==0) {
            for(int j=0;j<k;j++) y[j]=z[j]/curv;
            // Probe the curvature in the proposed direction. A dominant
            // mode can amplify the scalar estimate by as much as k.
            double projected=0;
            int stride=std::max(1,n/512);
            for(int i=0;i<n;i+=stride) {
                double a=dot(v+i*k,y.data(),k);
                projected+=a*a;
            }
            if(projected*stride*k>1.8*mean_norm*n*dot(y.data(),y.data(),k) && !flat) {
                D matrix(k*k);
                for(int j=0;j<k;j++) matrix[j*k+j]=1;
                double t=.16*scale;
                stride=std::max(1,n/16384);
                for(int i=0;i<n;i+=stride) if(std::abs(h[i])<t) {
                    auto u=v+i*k;
                    for(int j=0;j<k;j++) add(matrix.data()+j*k,u,.5*stride*u[j]/t,k);
                }
                y=z;
                direction(matrix,y,k);
                width=.065*scale;
            } else if(flat || dot(y.data(),y.data(),k)>.002*k*scale*scale) {
                // Match the signed projection removed along z. Estimate
                // differences against the full, exactly known sign projection.
                double norm=std::sqrt(dot(z.data(),z.data(),k));
                if(norm>0) {
                    for(int j=0;j<k;j++) y[j]=z[j]/norm;
                    int step=std::max(n/16384,1);
                    D slopes;
                    for(int i=0;i<n;i+=step) slopes.push_back(dot(v+i*k,y.data(),k));
                    double lo=0,hi=norm;
                    for(int it=0;it<20;it++) {
                        double u=(lo+hi)*.5, change=0;
                        int i=0;
                        for(double a:slopes) {
                            change+=a*(int(h[i]+u*a<0)-x[i]);
                            i+=step;
                        }
                        if(norm+change*step>u) lo=u; else hi=u;
                    }
                    for(double& a:y) a*=lo;
                    width=std::max(width,std::min(.17*scale,.7*lo/std::sqrt(k)));
                }
            }
        }
        auto screen=[&] {
            ids.clear();
            for(int i=0;i<n;i++){
                double a=h[i]+dot(v+i*k,y.data(),k);
                if((a<0)!=x[i]) flip(i);
                if((std::abs(a)<width || small) && dot(v+i*k,v+i*k,k)>0) ids.push_back(i);
            }
        };
        screen();
        D a(k*k),r(k);
        // A clipped linear response has derivative -1/(2t) only inside
        // the ramp. Assemble the exact Jacobian of this restricted system.
        auto newton=[&](double t){
            std::fill(a.begin(),a.end(),0);
            for(int j=0;j<k;j++){a[j*k+j]=1;r[j]=z[j]-y[j];}
            for(int i:ids){
                auto u=v+i*k;
                double s=h[i]+dot(u,y.data(),k);
                if(std::abs(s)<t){
                    add(r.data(),u,(.5-x[i])-.5*s/t,k);
                    for(int j=0;j<k;j++) add(a.data()+j*k,u,.5*u[j]/t,k);
                } else if((s<0)!=x[i]) add(r.data(),u,1-2*x[i],k);
            }
            direction(a,r,k);
            for(double entry:r) require(std::isfinite(entry),"unstable price step");
            double step=std::min(1.,t*std::sqrt(k/std::max(1e-50,dot(r.data(),r.data(),k))));
            for(int j=0;j<k;j++) y[j]+=step*r[j];
        };
        if(full_start) {
            if(dot(y.data(),y.data(),k)==0)
                for(double t:{.6,.3,.15,.07,.035}) newton(scale*t);
            width=scale*std::min(1.,std::max(48.*k/n,.035));
            for(double t:{1.,.25,.07,.02}) newton(width*t);
        } else if(small) {
            for(double t:{.4,.2,.1,.05}) newton(scale*t);
        } else if(width>.04*scale || dot(z.data(),z.data(),k)>2*n) {
            for(double t:{.5,.25,.125}) newton(width*t);
            width=std::max(.025*scale,width*.25);
            screen();
        }
        if(!full_start) for(double t:{.65,.2,.06,.018}) newton(width*t);
        vector<std::pair<double,int>> order;
        order.reserve(ids.size());
        for(int i:ids){
            double s=h[i]+dot(v+i*k,y.data(),k);
            if((s<0)!=x[i]) flip(i);
            order.emplace_back(std::abs(s),i);
        }
        m=std::min(m,int(order.size()));
        if(m==0) return;
        if(m==1) {
            int i=order[0].second;
            auto u=v+i*k;
            if((1-2*x[i])*(h[i]+dot(z.data(),u,k))+.5*dot(u,u,k)<0) flip(i);
            return;
        }
        if(int(order.size())>m) std::nth_element(order.begin(),order.begin()+m,order.end());
        std::sort(order.begin(),order.begin()+m);
        walk(order,m,replicas,seed);
    }
    void walk(const vector<std::pair<double,int>>& order,int m,int reps,unsigned seed){
        const int k=K?K:dim;
        // Variables denote deviations from the price sign assignment.
        vector<float> gram(m*m),base(m),diag(m),g(m),sign(m),pen(m);
        D residual(k);
        for(int j=0;j<k;j++) residual[j]=z[j]-y[j];
        for(int a=0;a<m;a++){
            int i=order[a].second;
            auto u=v+i*k;
            int s=1-2*x[i];
            base[a]=order[a].first+s*dot(u,residual.data(),k);
            for(int b=0;b<=a;b++){
                int j=order[b].second;
                float q=0;
                #pragma omp simd reduction(+:q)
                for(int l=0;l<k;++l) q+=u[l]*v[j*k+l];
                q*=s*(1-2*x[j]);
                gram[a*m+b]=gram[b*m+a]=q;
            }
            diag[a]=.5f*gram[a*m+a];
        }
        Bits best(m);
        float bestval=0;
        std::mt19937 rng(seed);
        // Tabu proposals use float deltas. The output score uses double.
        vector<int> cooldown(8);
        for(int rep=0;rep<reps;rep++){
            g=base;
            std::fill(sign.begin(),sign.end(),1);
            std::fill(pen.begin(),pen.end(),0);
            float val=0;
            auto toggle=[&](int b){
                float d=sign[b];sign[b]=-d;
                val+=d*g[b]+diag[b];
                #pragma omp simd
                for(int i=0;i<m;i++) g[i]+=d*gram[b*m+i];
                if(val<bestval) {
                    bestval=val;
                    for(int i=0;i<m;i++) best[i]=sign[i]<0;
                }
            };
            if(rep){
                // Dense dithering near the sign boundary, plus occasional
                // moves on the wider set to diversify residual directions.
                int span=std::min(m,4+int(rng()%(2*k+24)));
                unsigned pick=rng();
                for(int i=0;i<span;i++){
                    if((i&31)==0) pick=rng();
                    if((pick>>(i&31))&1) toggle(i);
                }
                if(rep%3==0) for(int t=0;t<3;t++) toggle(rng()%m);
            }
            int tabu=std::min(m-1,2+rep%7);
            for(int it=0;it<48;it++){
                // Independent minima keep the pivot search vectorizable.
                float lane[8];
                int id[8]{};
                std::fill_n(lane,8,1e31f);
                int i=0;
                for(;i+7<m;i+=8){
                    #pragma omp simd
                    for(int j=0;j<8;j++){
                        float c=sign[i+j]*g[i+j]+diag[i+j]+pen[i+j];
                        if(c<lane[j]) {lane[j]=c; id[j]=i+j;}
                    }
                }
                int l=int(std::min_element(lane,lane+8)-lane),b=id[l];
                float most=lane[l];
                for(;i<m;i++){
                    float c=sign[i]*g[i]+diag[i]+pen[i];
                    if(c<most){most=c;b=i;}
                }
                toggle(b);
                if(it>=tabu) pen[cooldown[it%tabu]]=0;
                cooldown[it%tabu]=b;
                pen[b]=1e30f;
            }
        }
        // Complete each low-penalty core subset with up to one wider
        // cancellation. Toggle a single core bit in Gray order and update
        // the entire list of completion deltas with its signed Gram row.
        if(n<=8192 && k<=16) {
            // Keep the tabu result unless an independently recomputed
            // double-precision residual objective actually improves it.
            auto objective=[&](const Bits& proposal){
                D q=residual;
                double margin=0;
                for(int a=0;a<m;a++) if(proposal[a]) {
                    int i=order[a].second;
                    add(q.data(),v+i*k,1-2*x[i],k);
                    margin+=order[a].first;
                }
                return margin+.5*dot(q.data(),q.data(),k);
            };
            Bits keeper=best;
            double lowest=objective(keeper);
            int width=std::min(m,96);
            int budget=std::min(262144,reps*220);
            std::vector<int> core;
            auto pass=[&](int steps) {
                g=base;
                std::fill(sign.begin(),sign.end(),1);
                float val=0;
                for(int t=1;t<steps;t++) {
                    int a=0;
                    while(!(t&(1<<a))) ++a;
                    int b=core[a];
                    float d=sign[b];
                    sign[b]=-d;
                    val+=d*g[b]+diag[b];
                    float low=0;
                    #pragma omp simd reduction(min:low)
                    for(int i=0;i<width;i++) {
                        g[i]+=d*gram[b*m+i];
                        low=std::min(low,sign[i]*g[i]+diag[i]);
                    }
                    if(val+low<bestval) {
                        int pick=-1;
                        float gain=0;
                        for(int i=0;i<width;i++) {
                            float delta=sign[i]*g[i]+diag[i];
                            if(delta<gain){pick=i;gain=delta;}
                        }
                        if(val+gain<bestval){
                            bestval=val+gain;
                            for(int i=0;i<m;i++) best[i]=(sign[i]<0)^(pick==i);
                        }
                    }
                }
            };
            // Bound drift by restarting the Gray walk, first on a
            // deterministic prefix and then on subsampled low-cost sets.
            for(int round=0;budget>0;round++) {
                core.clear();
                for(int i=0;i<std::min(width,round?14:16);i++) core.push_back(i);
                if(round) {
                    int span=std::min(width,16+round%16);
                    for(int i=core.size();i<span;i++) {
                        int j=rng()%(i+1);
                        if(j<int(core.size())) core[j]=i;
                    }
                }
                int steps=std::min(1<<core.size(),budget);
                bestval=0;
                std::fill(best.begin(),best.end(),0);
                pass(steps);
                double value=objective(best);
                if(value<lowest) {keeper=best;lowest=value;}
                budget-=steps;
                if(width<=16) break;
            }
            best=keeper;
        }
        for(int i=0;i<m;i++) if(best[i]) flip(order[i].second);
    }
};
// Re-evaluate using the actual selected coefficients, not accumulated gains.
double score(const float* v,const D& h,const Bits& x,int k){
    D z(k);
    double c=0,err=0;
    for(size_t i=0;i<x.size();i++) if(x[i]){
        double y=h[i]-err,t=c+y;
        err=(t-c)-y;
        c=t;
        add(z.data(),v+i*k,1,k);
    }
    return c+.5*dot(z.data(),z.data(),k);
}
void solve(const Data& d,const char* out,int reps,unsigned seed){
    D scores(d.b);
    Bits bits(d.b*d.n);
    for(int r=0;r<d.b;r++){
        require(std::abs(d.offset[r])<=1e12,"invalid offset");
        auto run=[&](auto rank){
            const float* w=d.w+r*d.n;
            Row<decltype(rank)::value> row(d.v+r*d.n*d.k,w,d.n,d.k);
            int first=int(std::min_element(w,w+d.n)-w);
            double best=std::min(0.,double(w[first]));
            auto start=bits.begin()+r*d.n;
            if(best<0) start[first]=1;
            auto accept=[&](double e){
                if(e<best) {best=e;std::copy(row.x.begin(),row.x.end(),start);}
            };
            if(!reps) {
                accept(row.energy());
                for(int i=0;i<d.n;i++) if(row.x[i]!=(w[i]<0)) row.flip(i);
                accept(row.energy());
            } else {
                if(d.n<=16) row.enumerate();
                else row.improve(reps,seed+r);
                // The projection is updated with every flip. Recompute
                // from scratch after enumeration or severe cancellation.
                double value=row.energy();
                if(d.n<=16 || std::abs(value)<.001*std::abs(row.cost))
                    value=score(row.v,row.h,row.x,d.k);
                accept(value);
            }
            scores[r]=best+d.offset[r];
        };
        if(d.k==32) run(std::integral_constant<int,32>{});
        else if(d.k==8) run(std::integral_constant<int,8>{});
        else run(std::integral_constant<int,0>{});
    }
    FILE* f=fopen(out,"wbx");
    require(f,"cannot create new output");
    bool ok=fwrite("FMR1",1,4,f)==4 && fwrite(d.base+4,1,12,f)==12 &&
        fwrite(scores.data(),8,d.b,f)==size_t(d.b) &&
        fwrite(bits.data(),1,bits.size(),f)==bits.size();
    if(fclose(f)||!ok) {std::remove(out);throw std::runtime_error("output error");}
}
unsigned parse(const char* s){
    unsigned a=0;
    auto end=s+std::strlen(s);
    auto res=std::from_chars(s,end,a);
    require(res.ec==std::errc{} && res.ptr==end,"expected unsigned integer");
    return a;
}
}
int main(int argc,char** argv) try {
    using namespace coldfm;
    require(argc>=3 && argc<=6,"solve INPUT NEW_OUTPUT [auto|trials [seed [--loop]]]");
    unsigned seed=argc>4?parse(argv[4]):0;
    bool loop=argc==6;
    require(!loop || std::string_view(argv[5])=="--loop","expected --loop");
    do {
        Data d(argv[1]);
        unsigned trials=argc>3 && std::string_view(argv[3])!="auto"?parse(argv[3]):
            (d.n<=8192?768:144);
        require(trials<=4096,"too many trials");
        solve(d,argv[2],trials,seed);
        if(loop){require(std::puts("done")>=0 && !std::fflush(stdout),"stdout error");}
    } while(loop && std::getchar()=='\n');
    return 0;
} catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
