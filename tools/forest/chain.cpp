#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
using namespace std;
using U = uint64_t;
struct Random {
  U state;
  U draw() { return mix(state += 0x9e3779b97f4a7c15ULL); }
  static U mix(U a) {
    a = (a ^ (a >> 30)) * 0xbf58476d1ce4e5b9ULL;
    a = (a ^ (a >> 27)) * 0x94d049bb133111ebULL;
    return a ^ (a >> 31);
  }
};
struct Arc {
  int j, w;
};
struct Chain {
  int n, score = 0, high;
  Random rng;
  vector<int> order, ptr, h;
  vector<Arc> edges;
  vector<unsigned char> x, best;
  double scale;
  Chain(int n, int m, const int *i, const int *j, const int *w, int sign,
        U seed)
      : n(n), rng{Random{seed}.draw()}, order(n), ptr(n + 1), h(n), x(n) {
    vector<int> inv(n);
    for (auto &a : x)
      a = rng.draw() >> 63;
    iota(order.begin(), order.end(), 0);
    for (int k = n - 1; k > 0; k--)
      swap(order[k], order[rng.draw() % (k + 1)]);
    auto raw = x;
    for (int k = 0; k < n; k++) {
      inv[order[k]] = k;
      x[k] = raw[order[k]];
    }
    double norm = 0;
    for (int k = 0; k < m; k++)
      if (i[k] != j[k] && w[k]) {
        ptr[inv[i[k]] + 1]++;
        ptr[inv[j[k]] + 1]++;
        norm += double(w[k]) * w[k];
      }
    scale = sqrt(2 * norm / max(n, 1));
    partial_sum(ptr.begin(), ptr.end(), ptr.begin());
    edges.resize(ptr[n]);
    auto cur = ptr;
    for (int k = 0; k < m; k++)
      if (i[k] != j[k] && w[k]) {
        int a = inv[i[k]], b = inv[j[k]], v = sign * w[k];
        edges[cur[a]++] = {b, v};
        edges[cur[b]++] = {a, v};
        h[a] += (1 - 2 * x[b]) * v;
        h[b] += (1 - 2 * x[a]) * v;
        if (x[a] != x[b])
          score += v;
      }
    high = score;
    best = x;
  }
  // Optimize an orientation per agreement/disagreement component. Relative
  // to a, flipping exactly one end adds w if the edge was uncut, else -w.
  int fuse(const vector<unsigned char> &a, const vector<unsigned char> &b,
           vector<unsigned char> &out, bool star) {
    vector<int> id(n, -1), seq, begin;
    vector<unsigned char> color;
    seq.reserve(n);
    for (int u = 0; u < n; u++)
      if (id[u] < 0) {
        int c = color.size();
        color.push_back(a[u] ^ b[u]);
        begin.push_back(seq.size());
        id[u] = c;
        seq.push_back(u);
        for (size_t q = begin.back(); q < seq.size(); q++) {
          int v = seq[q];
          for (int z = ptr[v]; z < ptr[v + 1]; z++) {
            int j = edges[z].j;
            if (id[j] < 0 && (a[j] ^ b[j]) == color[c]) {
              id[j] = c;
              seq.push_back(j);
            }
          }
        }
      }
    begin.push_back(n);
    int largest[2] = {};
    for (size_t k = 0; k < color.size(); k++)
      largest[color[k]] = max(largest[color[k]], begin[k + 1] - begin[k]);
    fragmented = 4 * (n - largest[0] - largest[1]) >= n;
    int count = color.size();
    vector<int> sum(count), mark(count, -1), margin(count), pos(count + 1);
    vector<unsigned char> flipped(count);
    vector<Arc> links;
    int gain = 0;
    for (int c = 0; c < count; c++) {
      pos[c] = links.size();
      if (color[c])
        continue;
      for (int q = begin[c]; q < begin[c + 1]; q++) {
        int v = seq[q];
        for (int z = ptr[v]; z < ptr[v + 1]; z++) {
          auto [j, w] = edges[z];
          int d = id[j];
          if (d == c)
            continue;
          if (mark[d] != c) {
            mark[d] = c;
            sum[d] = links.size();
            links.push_back({d, 0});
          }
          int value = a[v] == a[j] ? w : -w;
          links[sum[d]].w += value;
          margin[d] += value;
        }
      }
    }
    pos[count] = links.size();
    for (int v : margin)
      gain += max(0, v);
    // B is independent. Moving one A block changes optimized B rewards
    // from max(0,h) to max(w,h-w) relative to the old baseline.
    if (star)
      for (int pass = 0; pass < 4; pass++) {
        bool improved = false;
        for (int c = 0; c < count; c++) {
          int delta = 0;
          for (int z = pos[c]; z < pos[c + 1]; z++) {
            auto [d, w] = links[z];
            int h = margin[d];
            if (flipped[c])
              w = -w;
            delta += max(w, h - w) - max(0, h);
          }
          if (delta <= 0)
            continue;
          for (int z = pos[c]; z < pos[c + 1]; z++) {
            auto [d, w] = links[z];
            margin[d] -= 2 * (flipped[c] ? -w : w);
          }
          flipped[c] ^= 1;
          gain += delta;
          improved = true;
        }
        if (!improved)
          break;
      }
    for (int c = 0; c < count; c++)
      if (color[c])
        flipped[c] = margin[c] > 0;
    for (int v = 0; v < n; v++)
      out[v] = a[v] ^ flipped[id[v]];
    return gain;
  }
  U cycles = 0;
  bool fragmented = false;
  long long stats[7] = {};
  Random local{0x9284712ULL};
  void chase(int rounds) {
    auto save = x;
    auto old = h;
    int initial = score;
    x = best;
    score = high;
    for (int a = 0; a < n; a++) {
      int d = 0;
      for (int k = ptr[a]; k < ptr[a + 1]; k++)
        d += (1 - 2 * x[edges[k].j]) * edges[k].w;
      h[a] = d;
    }
    for (int t = 0; t < rounds; t++) {
      double temp = scale * .118 * (1. - double(t) / rounds);
      U cutoff[33] = {};
      for (int d = 1; d <= 32; d++) {
        cutoff[d] = U(exp(-d / temp) * 4294967296.);
        if (!cutoff[d])
          break;
      }
      for (int k = 0; k < n; k++) {
        int a = t % 2 ? k : n - 1 - k;
        int delta = 1 - 2 * x[a], g = delta * h[a];
        if (g < 0 &&
            (local.draw() >> 32) >=
                (g >= -32 ? cutoff[-g] : U(exp(g / temp) * 4294967296.)))
          continue;
        if (!g && (local.draw() & 1))
          continue;
        score += g;
        x[a] ^= 1;
        for (int z = ptr[a]; z < ptr[a + 1]; z++)
          h[edges[z].j] -= 2 * delta * edges[z].w;
      }
      if (score > high) {
        best = x;
        high = score;
      }
    }
    x.swap(save);
    h.swap(old);
    score = initial;
  }

  // Rank the hubs by the estimated residual barrier after relaxing their
  // neighbors. This estimate ignores conflicts and is never a score.
  void hubs() {
    if (n < 2)
      return;
    vector<unsigned char> y = best;
    vector<int> field(n), blocked(n, -1);
    auto rebuild = [&]() {
      for (int a = 0; a < n; a++) {
        int d = 0;
        for (int z = ptr[a]; z < ptr[a + 1]; z++)
          d += (1 - 2 * y[edges[z].j]) * edges[z].w;
        field[a] = d;
      }
    };
    rebuild();
    auto gain = [&](int a) { return (1 - 2 * y[a]) * field[a]; };
    int floor = max(8, 2 * int(edges.size() / n));
    vector<pair<double, int>> candidates;
    for (int a = 0; a < n; a++) {
      int degree = ptr[a + 1] - ptr[a];
      if (degree < floor)
        continue;
      int estimate = gain(a);
      for (int z = ptr[a]; z < ptr[a + 1]; z++) {
        auto [j, w] = edges[z];
        int before = gain(j);
        estimate += max(0, before - 2 * w * (1 - 2 * y[a]) * (1 - 2 * y[j])) -
                    max(0, before);
      }
      candidates.push_back({estimate / sqrt(degree), a});
    }
    int count = min(10, int(candidates.size()));
    partial_sort(candidates.begin(), candidates.begin() + count,
                 candidates.end(), greater<pair<double, int>>());
    auto base = field;
    for (int r = 0; r < count; r++) {
      int center = candidates[r].second;
      int val = high;
      auto flip = [&](int a) {
        val += gain(a);
        int delta = 2 * (1 - 2 * y[a]);
        y[a] ^= 1;
        for (int z = ptr[a]; z < ptr[a + 1]; z++)
          field[edges[z].j] -= delta * edges[z].w;
      };
      // Force center, then solve a conditionally independent subset of
      // neighbors. Incident parallel edges have already been summed in field.
      flip(center);
      for (int z = ptr[center]; z < ptr[center + 1]; z++) {
        int a = edges[z].j;
        if (blocked[a] == r || gain(a) <= 0)
          continue;
        flip(a);
        blocked[a] = r;
        for (int t = ptr[a]; t < ptr[a + 1]; t++)
          blocked[edges[t].j] = r;
      }
      for (int pass = 0; pass < 12; pass++) {
        for (int k = 0; k < n; k++) {
          int a = pass % 2 ? k : n - k - 1;
          if (a == center && pass < 8)
            continue;
          if (gain(a) > 0 || (!gain(a) && pass < 10 && (local.draw() & 1)))
            flip(a);
        }
        if (val > high) {
          best = y;
          high = val;
          base = field;
        }
      }
      y = best;
      field = base;
    }
  }
#include "strip.inc"
  using Bits = vector<unsigned char>;
#include "island.inc"
  int cursor = 0, epoch = INT32_MIN;
  vector<unsigned char> guide, anchor;
  int published = INT32_MIN;
  int run(int sweeps, int mode, unsigned char *out, int *trace) {
    if (trace && mode >= 2)
      return INT32_MIN;
    if ((mode == 6 || mode == 13) && cycles && schedule()) {
      island();
      return publish(mode, out);
    }
    bool explore = mode >= 2 && cycles;
    if (mode >= 6) {
      sweeps = cycles == 0 ? 48 : cycles == 1 ? 640 : cycles == 2 ? 2304 : 3328;
    }
    if (!cursor) {
      stats[0] += sweeps;
      epoch = INT32_MIN;
      if (explore)
        anchor = best;
    }
    int visited = 0;
    bool paged = mode == 6 || mode == 9 || mode == 13;
    int quota =
        paged ? max(1, 3200000 / max(1, n + int(edges.size() / 12))) : sweeps;
    if (cursor >= sweeps / 2)
      quota *= 2;
    int end = min(sweeps, cursor + quota);
    if (sweeps - end < quota / 4)
      end = sweeps;
    for (int s = cursor; s < end; s++) {
      ++visited;
      int previous = score;
      double f = double(s) / sweeps;
      double temp = scale * (mode != 1 ? 0.48 - 0.54 * f : 0.245 - 0.245 * f);
      if (s + 2 >= sweeps)
        temp = 0;
      uint64_t thresholds[65] = {};
      if (temp > 0) {
        thresholds[0] = 1ULL << 32;
        for (int d = 1; d <= 64; d++) {
          thresholds[d] = uint64_t(exp(-d / temp) * 4294967296.);
          if (!thresholds[d])
            break;
        }
      }
      rng.draw();
      if (!trace && temp > 0) {
        // Only losing moves consume a random variate. Speculate the draw
        // to remove the unpredictable zero-gain branch.
        U state = rng.state;
        for (int a = 0; a < n; ++a) {
          int delta = 1 - 2 * x[a], g = delta * h[a];
          state += U(g < 0) * 0x9e3779b97f4a7c15ULL;
          int loss = max(0, -g);
          U cutoff =
              loss <= 64 ? thresholds[loss] : U(exp(g / temp) * 4294967296.);
          if ((Random::mix(state) >> 32) >= cutoff)
            continue;
          score += g;
          x[a] ^= 1;
          for (int k = ptr[a]; k < ptr[a + 1]; ++k)
            h[edges[k].j] -= 2 * delta * edges[k].w;
        }
        rng.state = state;
      } else
        for (int a = 0; a < n; a++) {
          int delta = 1 - 2 * x[a], g = delta * h[a];
          bool accept = g > 0;
          if (!accept && temp > 0) {
            if (!g)
              accept = true;
            else {
              U u = rng.draw() >> 32;
              auto cutoff =
                  g >= -64 ? thresholds[-g] : U(exp(g / temp) * 4294967296.);
              accept = u < cutoff;
            }
          }
          if (accept) {
            score += g;
            x[a] ^= 1;
            for (int k = ptr[a]; k < ptr[a + 1]; k++)
              h[edges[k].j] -= 2 * delta * edges[k].w;
          }
          if (trace) {
            *trace++ = order[a];
            *trace++ = g;
            *trace++ = accept;
            *trace++ = score;
          }
        }
      if (explore && score > epoch) {
        guide = x;
        epoch = score;
      }
      if (score > high) {
        high = score;
        best = x;
      }
      // Strict improvement is the only admissible move at zero.
      // No-change implies all later passes are identical. Preserve draws.
      if (mode >= 6 && temp <= 0 && previous == score) {
        end = sweeps;
        rng.state += U(sweeps - 1 - s) * 0x9e3779b97f4a7c15ULL;
        break;
      }
    }
    stats[1] += visited;
    cursor = end == sweeps ? 0 : end;
    if (!cursor)
      ++cycles;
    if (!cursor && explore && !anchor.empty()) {
      vector<unsigned char> child(n);
      int gain = mode == 8 ? 0
                           : fuse(best, epoch < high ? guide : anchor, child,
                                  mode >= 3);
      stats[2] += gain;
      if (mode != 8 && gain) {
        best.swap(child);
        high += gain;
      }
      if (mode >= 6 && mode != 8) {
        int prior = high;
        if (mode != 7)
          hubs();
        stats[3] += high - prior;
        prior = high;
        chase(96);
        if (mode != 9)
          improve();
        stats[4] += high - prior;
      }
      stats[5] += fragmented;
      stats[6]++;
    }
    return publish(mode, out);
  }
  int publish(int mode, unsigned char *out) {
    if (mode == 13 && published == high)
      return INT32_MAX;
    published = high;
    for (int a = 0; a < n; a++)
      out[order[a]] = best[a];
    return high;
  }
};
extern "C" Chain *create(int n, int m, int *i, int *j, int *w, int sign,
                         U seed) try {
  return new Chain(n, m, i, j, w, sign, seed);
} catch (...) {
  return nullptr;
}
extern "C" void destroy(Chain *p) { delete p; }
extern "C" int run(Chain *p, int sweeps, int mode, unsigned char *out,
                   int *trace) try {
  return p->run(sweeps, mode, out, trace);
} catch (...) {
  return INT32_MIN;
}

extern "C" int probe(Chain *p, unsigned char *a, unsigned char *b,
                     unsigned char *out, int star) try {
  vector<unsigned char> u(p->n), v(p->n), child(p->n);
  for (int j = 0; j < p->n; ++j) {
    u[j] = a[p->order[j]];
    v[j] = b[p->order[j]];
  }
  int gain = p->fuse(u, v, child, star);
  for (int j = 0; j < p->n; ++j)
    out[p->order[j]] = child[j];
  return gain;
} catch (...) {
  return INT32_MIN;
}

extern "C" void counters(Chain *p, long long *out) {
  copy(p->stats, p->stats + 7, out);
}

// Test hook: exercise the production recurrence on a supplied rectangle.
extern "C" int test_patch(Chain *p, const int *v, int len, int width,
                          unsigned char *out) try {
  if (len < 1 || len > 512)
    return INT32_MIN;
  vector<int> vs(len), index(p->n, -1), inverse(p->n);
  for (int a = 0; a < p->n; ++a)
    inverse[p->order[a]] = a;
  for (int k = 0; k < len; k++) {
    if (v[k] < 0 || v[k] >= p->n)
      return INT32_MIN;
    vs[k] = inverse[v[k]];
  }
  p->patch(vs, width, index);
  for (int a = 0; a < p->n; ++a)
    out[p->order[a]] = p->best[a];
  return p->high;
} catch (...) {
  return INT32_MIN;
}
extern "C" U patches(Chain *p) { return p->strips; }

extern "C" int check(int m, const int *i, const int *j, const int *w,
                     const unsigned char *bits) {
  int v = 0;
  for (int k = 0; k < m; k++)
    v += w[k] * (bits[i[k]] != bits[j[k]]);
  return v;
}
