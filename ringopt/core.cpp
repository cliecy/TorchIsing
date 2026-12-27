// Optional local acceleration, called only with checked, contiguous buffers.
#include <cstdint>
#include <cstring>
#include <vector>
#include <new>
#include <algorithm>

extern "C" int check_ring(const unsigned char* a, int n, int width, int full) {
    if (!a || n < 1 || n > 1000000 || (width != 4 && width != 8)) return 0;
    const size_t row = size_t(n) * width;
    try {
        std::vector<unsigned char> zero(full ? 0 : row, 0);
        for (int i=1; i<n; ++i) {
            const auto* p = a + i*row;
            size_t k = size_t(i)*width;
            if (std::memcmp(p, full ? a+row-k : zero.data(), k) ||
                std::memcmp(p+k, a, row-k)) return 0;
        }
    } catch (const std::bad_alloc&) {return 0;}
    return 1;
}

// J contains two periods, diagonal zero. The effective uniform field
// already includes the diagonal cost for binary variables.
extern "C" void descend(double* x, double* f, const double* J,
                        int n, int steps, int spin) {
    if (!x || !f || !J || n<1 || n>1000000) return;
    for (int t=0; t<steps; ++t) {
        double best=0;
        int j=-1;
        for (int i=0;i<n;++i) {
            double gain=(2*x[i]-(spin?0:1))*f[i];
            if (gain>best) { j=i; best=gain; }
        }
        if (j<0) break;
        double delta=(spin?0:1)-2*x[j];
        x[j]+=delta;
        const double* col=J+n-j;
        for (int i=0;i<n;++i) f[i]+=delta*col[i];
    }
}
