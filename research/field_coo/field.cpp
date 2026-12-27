// Signed binary objective, always maximized internally. No auxiliary spin.
#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>
static_assert(sizeof(int)==4);

namespace {
struct Model {
    int n;
    std::vector<int> w, b;
    explicit Model(int n) : n(n), w(n*n), b(n) {}
};

struct Walk {
    const Model& a;
    int n;
    std::vector<int> d, g, until, best;
    int score = 0, peak = 0;
    std::mt19937_64 rng;

    Walk(const Model& a, uint64_t seed)
        : a(a), n(a.n), d(n,1), g(a.b), until(n), best(d), rng(seed) {
        for (int i=0; i<n; ++i) if (rng() & 1) flip(i);
        save();
    }
    void flip(int i) {
        score += g[i];
        const int* row = a.w.data()+i*n;
        int s = d[i];
        for (int j=0; j<n; ++j) g[j] += s*d[j]*row[j];
        d[i] = -s;
        g[i] = -g[i];
    }
    bool save() {
        if (score <= peak) return false;
        peak = score;
        best = d;
        return true;
    }
    void run(int steps, int pairs) {
        int stale = 0;
        for (int t=0; t<steps; ++t) {
            int k=-1, top=-(1<<30);
            // Cyclic start avoids a persistent index preference on ties.
            int start=rng()%n;
            auto scan = [&](int lo, int hi) {
                for (int i=lo; i<hi; ++i)
                    if (g[i]>top && (until[i]<=t || score+g[i]>peak)) {
                        top=g[i]; k=i;
                    }
            };
            scan(start,n);
            scan(0,start);
            if (k<0) break;
            flip(k);
            stale = save() ? 0 : stale+1;
            until[k] = t+1+std::min<int>(n-1, 3+rng()%(1+n/25)+std::min(stale/n,5));
        }
        for (int i=0; i<n; ++i) if (d[i]!=best[i]) flip(i);
        for (int t=0; t<pairs; ++t) {
            int p=-1, q=-1, gain=0;
            for (int i=0; i<n; ++i) {
                if (g[i]>gain) { p=i; q=-1; gain=g[i]; }
                for (int j=0; j<i; ++j) {
                    int v=g[i]+g[j]+d[i]*d[j]*a.w[i*n+j];
                    if (v>gain) { p=i; q=j; gain=v; }
                }
            }
            if (p<0) break;
            flip(p);
            if (q>=0) flip(q);
            save();
        }
    }
};
}
extern "C" Model* make_field(int n,int m,const int* i,const int* j,const int* w,
                             const int* b,int sign) noexcept {
    try {
        auto a=new Model(n);
        for (int k=0;k<n;++k) a->b[k]=sign*b[k];
        for (int k=0;k<m;++k) {
            int u=i[k], v=j[k], c=sign*w[k];
            if (u==v) a->b[u]+=c;
            else { a->w[u*n+v]+=c; a->w[v*n+u]+=c; }
        }
        return a;
    } catch (...) { return nullptr; }
}
extern "C" void drop_field(Model* a) { delete a; }
extern "C" int walk_field(const Model* a,uint64_t seed,int steps,int pairs,uint8_t* x) noexcept {
    try {
        Walk walk(*a,seed);
        walk.run(steps,pairs);
        for (int i=0;i<a->n;++i) x[i]=(1-walk.best[i])/2;
        return walk.peak;
    } catch (...) { return -1; }
}
