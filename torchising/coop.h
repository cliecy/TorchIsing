// Metal annealing with one threadgroup per replica.
// z lives in threadgroup memory and updates are split across the group's lanes.
// The sequential dot-product order of the low-rank reference is preserved.
// K must be <= 4096.
#include <metal_stdlib>
using namespace metal;

kernel void anneal(device float *x, device float *z, device const float *a,
 device const float *w, device int *ids, device const float *u,
 device const float *temp, device int *counts,
 constant int &N, constant int &K, constant int &R, constant int &S,
 constant int &sign, constant int &low,
 uint tg [[threadgroup_position_in_grid]],
 uint tid [[thread_position_in_threadgroup]],
 uint tgs [[threads_per_threadgroup]]) {
    threadgroup float sh[4096];
    threadgroup int s_i;
    threadgroup float s_d;
    threadgroup int s_ok;
    const int p = int(tg);
    const int batch = p / R;
    device float *xp = x + p * N;
    device int *idsp = ids + p * S;
    device const float *up = u + p * S;
    for (int j = int(tid); j < K; j += int(tgs)) sh[j] = z[p * K + j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float score = 0, best = 0;
    int end = 0, accepted = 0;
    for (int t = 0; t < S; ++t) {
        if (tid == 0) {
            const int i = idsp[t];
            const int h = batch * N + i;
            const float bit = xp[i];
            const float d = 1 - 2 * bit;
            device const float *v = a + h * K;
            float field = w[h];
            if (low) {
                float dot = 0;
                for (int j = 0; j < K; ++j) dot += v[j] * (sh[j] - bit * v[j]);
                field += dot;
            } else {
                field = 2 * sh[i] + field * d;
            }
            const float gain = sign * d * field;
            const bool ok = (gain >= 0) || (up[t] < metal::exp(gain / temp[t]));
            s_i = i;
            s_d = d;
            s_ok = ok ? 1 : 0;
            if (ok) {
                xp[i] = 1 - bit;
                ++accepted;
                score += gain;
                if (score > best) { best = score; end = t + 1; }
            } else idsp[t] = -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s_ok) {
            const int h = batch * N + s_i;
            const float d = s_d;
            device const float *v = a + h * K;
            for (int j = int(tid); j < K; j += int(tgs)) sh[j] += d * v[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        counts[p] = accepted;
        for (int t = S - 1; t >= end; --t) {
            int i = idsp[t];
            if (i >= 0) xp[i] = 1 - xp[i];
        }
    }
}
