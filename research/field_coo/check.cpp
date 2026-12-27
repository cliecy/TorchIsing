// Compile as a standalone test, never linked into kernel.so.
#include "field.cpp"
#include <cassert>

int main() {
    std::mt19937 rand(7740021);
    for (int n=1; n<=10; ++n) {
        Model a(n);
        for (int i=0; i<n; ++i) {
            a.b[i]=int(rand()%11)-5;
            for (int j=0; j<i; ++j)
                a.w[i*n+j]=a.w[j*n+i]=int(rand()%17)-8;
        }
        if (n==1) a.b[0]=1<<28;
        Walk walk(a,rand());
        auto eval = [&](int mask) {
            int64_t value=0;
            for (int i=0; i<n; ++i) if (mask>>i&1) {
                value+=a.b[i];
                for (int j=0; j<i; ++j) if (mask>>j&1) value+=a.w[i*n+j];
            }
            return value;
        };
        for (int mask=0; mask<(1<<n); ++mask) {
            for (int i=0; i<n; ++i)
                if ((walk.d[i]<0)!=bool(mask>>i&1)) walk.flip(i);
            assert(walk.score==eval(mask));
            for (int i=0; i<n; ++i) {
                assert(walk.score+walk.g[i]==eval(mask^(1<<i)));
                for (int j=0; j<i; ++j)
                    assert(walk.score+walk.g[i]+walk.g[j]+walk.d[i]*walk.d[j]*a.w[i*n+j]
                           ==eval(mask^(1<<i)^(1<<j)));
            }
        }
        walk.run(16384,16);
    }
}
