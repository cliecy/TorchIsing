// Instrumented copy of torchising/loop.h for one FP32 replica. The FP32
// statements match the kernel, so the trajectory must match it bit for bit.
// At every proposal the same state is also evaluated in FP64 from scratch.
#include <math.h>
#include <stdlib.h>
#include <string.h>

static double gain64(const double *z, const double *v, double linear, int i, int K,
                     double bit, double d, int sign, int low) {
    if (!low) return sign * d * (2 * z[i] + linear * d);
    double field = linear;
    for (int j = 0; j < K; ++j) field += v[j] * (z[j] - bit * v[j]);
    return sign * d * field;
}
static void project(double *z, const double *a, const float *x, int N, int K) {
    memset(z, 0, K * sizeof(double));
    for (int i = 0; i < N; ++i)
        if (x[i])
            for (int j = 0; j < K; ++j) z[j] += a[(size_t)i * K + j];
}
static int take(double gain, double u, double temp) {
    return gain >= 0 || u < exp(gain / temp);
}

// a, w: rounded FP32 inputs. ar, wr: the same values widened. ao, wo: original
// FP64 inputs. out holds four gains per step: kernel, FP32 with a fresh
// projection, FP64 on rounded inputs, FP64 on original inputs. flags bits mark
// a decision that differs from the kernel for each of the last three.
int trace(float *x, float *z, const float *a, const float *w, const double *ar,
          const double *wr, const double *ao, const double *wo, int *ids, const float *u,
          const float *temp, int N, int K, int S, int sign, int low, double *out,
          unsigned char *flags, double *info) {
    double *zr = malloc(K * sizeof(double)), *zo = malloc(K * sizeof(double));
    float *zf = malloc(K * sizeof(float));
    if (!zr || !zo || !zf) { free(zr); free(zo); free(zf); return -1; }
    project(zr, ar, x, N, K);
    project(zo, ao, x, N, K);
    float score = 0, best = 0;
    double actual = 0, peak = 0, kept = 0;
    int end = 0, accepted = 0;
    for (int t = 0; t < S; ++t) {
        const int i = ids[t];
        const float bit = x[i], d = 1 - 2 * bit;
        const float *v = a + (size_t)i * K;
        float field = w[i], fresh = w[i];
        for (int j = 0; j < K; ++j) zf[j] = (float)zr[j];
        if (low) {
            float dot = 0;
            for (int j = 0; j < K; ++j) dot += v[j] * (z[j] - bit * v[j]);
            field += dot;
            dot = 0;
            for (int j = 0; j < K; ++j) dot += v[j] * (zf[j] - bit * v[j]);
            fresh += dot;
        } else {
            field = 2 * z[i] + field * d;
            fresh = 2 * zf[i] + fresh * d;
        }
        const float gain = sign * d * field, clean = sign * d * fresh;
        const double gr = gain64(zr, ar + (size_t)i * K, wr[i], i, K, bit, d, sign, low);
        const double go = gain64(zo, ao + (size_t)i * K, wo[i], i, K, bit, d, sign, low);
        const int ok = gain >= 0 || u[t] < expf(gain / temp[t]);
        const int ok1 = clean >= 0 || u[t] < expf(clean / temp[t]);
        out[4 * (size_t)t] = gain;
        out[4 * (size_t)t + 1] = clean;
        out[4 * (size_t)t + 2] = gr;
        out[4 * (size_t)t + 3] = go;
        flags[t] = (ok != ok1) | (ok != take(gr, u[t], temp[t])) << 1 |
                   (ok != take(go, u[t], temp[t])) << 2 | ok << 3;
        if (ok) {
            x[i] = 1 - bit;
            for (int j = 0; j < K; ++j) z[j] += d * v[j];
            project(zr, ar, x, N, K);
            project(zo, ao, x, N, K);
            ++accepted;
            score += gain;
            actual += go;
            if (actual > peak) peak = actual;
            if (score > best) { best = score; end = t + 1; kept = actual; }
        } else ids[t] = -1;
    }
    double drift = 0;
    for (int j = 0; j < K; ++j) drift = fmax(drift, fabs(z[j] - zr[j]));
    for (int t = S - 1; t >= end; --t) {
        int i = ids[t];
        if (i >= 0) x[i] = 1 - x[i];
    }
    // Final projection drift, best true gain on the path, true gain at the
    // incumbent the FP32 score selected, and that FP32 score.
    info[0] = drift; info[1] = peak; info[2] = kept; info[3] = best;
    free(zr); free(zo); free(zf);
    return accepted;
}
