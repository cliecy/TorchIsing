// MIT. Only this function is compiled for AVX2 + FMA.
#if defined(__FAST_MATH__) || __FINITE_MATH_ONLY__ > 0
#error "Tide requires IEEE arithmetic"
#endif
#include <stddef.h>
#include <math.h>
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
int tide_available(void) {
    // Reject flush-to-zero, denormals-are-zero and directed rounding.
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")
        && !(_mm_getcsr() & 0xe040u);
}

__attribute__((target("avx2,fma"), noinline))
static double rows(const float *a, const double *s, size_t n, double *mass) {
    double total = 0, bound = 0;
    const __m256d sign = _mm256_set1_pd(-0.);
    for (size_t i = 0; i < n; ++i) {
        const float *p = a + i*n;
        __m256d u = _mm256_setzero_pd(), v = u, b = u;
        size_t j = 0;
        for (; j+8 <= n; j+=8) {
            __m256 z = _mm256_loadu_ps(p+j);
            __m256d lo = _mm256_cvtps_pd(_mm256_castps256_ps128(z));
            __m256d hi = _mm256_cvtps_pd(_mm256_extractf128_ps(z,1));
            u = _mm256_fmadd_pd(lo, _mm256_loadu_pd(s+j), u);
            v = _mm256_fmadd_pd(hi, _mm256_loadu_pd(s+j+4), v);
            b = _mm256_add_pd(b, _mm256_add_pd(_mm256_andnot_pd(sign,lo),
                                                 _mm256_andnot_pd(sign,hi)));
        }
        double r[4], m[4];
        _mm256_storeu_pd(r, _mm256_add_pd(u,v));
        _mm256_storeu_pd(m,b);
        double row = r[0]+r[1]+r[2]+r[3];
        bound += m[0]+m[1]+m[2]+m[3];
        for (; j<n; ++j) {
            row += (double)p[j]*s[j];
            bound += fabs((double)p[j]);
        }
        total += row*s[i];
    }
    *mass = bound;
    return total;
}
#else
int tide_available(void) { return 0; }
#endif

double tide_quadratic(const float *a, const double *s, size_t n, double *mass) {
#if defined(__x86_64__) && defined(__GNUC__)
    if (tide_available()) return rows(a,s,n,mass);
#endif
    return NAN;
}
