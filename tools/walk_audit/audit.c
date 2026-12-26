// Build without -march=native. Only the dispatched function uses AVX-512.
#include <stddef.h>
#if defined(__x86_64__) && defined(__GNUC__)
int audit_available(void) {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma");
}
__attribute__((target("avx512f,fma"), noinline))
static double rows(const float *a, const double *x, size_t n) {
    double total=0;
    for(size_t i=0;i<n;i++){
        double row=0;
        #pragma omp simd reduction(+:row)
        for(size_t j=0;j<n;j++) row+=(double)a[i*n+j]*x[j];
        total+=row*x[i];
    }
    return total;
}
double audit(const float *a, const double *x, size_t n) {
    return audit_available() ? rows(a,x,n) : 0.;
}
#else
int audit_available(void) {return 0;}
#endif
