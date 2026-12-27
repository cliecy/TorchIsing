// CPU first incumbent for integral signed cuts. Original rows are additive.
#include <Python.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace {
struct Edge {int v,w;};
struct Random {
    uint64_t state;
    uint32_t next() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        return uint32_t((state * 2685821657736338717ULL) >> 32);
    }
};
}

// Internal entry point. Caller owns contiguous buffers. Budget the
// incidence count and total weight before allocating or narrowing.
extern "C" Py_EXPORTED_SYMBOL int flash_open(
    int n, int m, const int *a, const int *b, const double *w,
    unsigned seed, int rounds, unsigned char *out) try {
    if (n<=0 || n>32768 || m<0 || m>1000000 || rounds<1 || rounds>1024) return -1;
    std::vector<int> ptr(n+1),field(n),order(n);
    double mass=0, squares=0;
    for (int e=0;e<m;++e) {
        if (unsigned(a[e])>=unsigned(n) || unsigned(b[e])>=unsigned(n) ||
            !std::isfinite(w[e]) || std::trunc(w[e])!=w[e]) return -1;
        mass+=std::abs(w[e]);
        if (mass>=536870912.) return -1;
        if (a[e]==b[e] || !w[e]) continue;
        ++ptr[a[e]+1]; ++ptr[b[e]+1];
        squares+=w[e]*w[e];
    }
    std::partial_sum(ptr.begin(),ptr.end(),ptr.begin());
    auto cursor=ptr;
    std::vector<Edge> edges(ptr.back());
    for(int e=0;e<m;++e) if(a[e]!=b[e] && w[e]){
        edges[cursor[a[e]]++]={b[e],int(w[e])};
        edges[cursor[b[e]]++]={a[e],int(w[e])};
    }
    Random rng{0x9e3779b97f4a7c15ULL+seed};
    std::iota(order.begin(),order.end(),0);
    for(int i=n-1;i>0;--i) std::swap(order[i],order[rng.next()%(i+1)]);
    std::vector<int> spin(n);
    // field[v] is the signed sum of neighbor spins, excluding loops.
    for(int u:order){
        int s=field[u]? (field[u]>0?-1:1) : (rng.next()&1?1:-1);
        spin[u]=s;
        for(int k=ptr[u];k<ptr[u+1];++k)field[edges[k].v]+=s*edges[k].w;
    }
    const double scale=std::sqrt(2*squares/n);
    for(int pass=0;pass<rounds;++pass){
        const int left=rounds-pass-1;
        const double temp=scale*.30*std::max(0,left-1)/rounds;
        // One random loss threshold per attempted flip, with a table
        // for the frequent small losses.
        double prob[64]={};
        if(temp>0)for(int k=1;k<64;++k)prob[k]=4294967296.*std::exp(-k/temp);
        for(int j=0;j<n;++j){
            int u=order[pass&1?j:n-1-j],s=spin[u];
            int gain=s*field[u];
            if(gain<=0){
                if(!left)continue;
                if(!gain){if(!(rng.next()&1))continue;}
                else if(!temp || rng.next()>=(-gain<64?prob[-gain]:4294967296.*std::exp(gain/temp)))continue;
            }
            spin[u]=-s;
            for(int k=ptr[u];k<ptr[u+1];++k)field[edges[k].v]-=2*s*edges[k].w;
        }
    }
    for(int i=0;i<n;++i)out[i]=spin[i]>0;
    return 0;
} catch (...){return -2;}

static PyModuleDef mod={PyModuleDef_HEAD_INIT,"_flash",nullptr,-1,nullptr};
PyMODINIT_FUNC PyInit__flash(){return PyModule_Create(&mod);}
