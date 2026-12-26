#include <Python.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>
using namespace std;
struct Edge {
  int j;
  double w;
};
using Bits = vector<unsigned char>;

// Dense vectors per integer gain allow random ties and constant-time erase.
struct Queue {
  vector<vector<int>> bins;
  vector<int> pos, slot;
  int top = -1;
  Queue(int n, bool use) : bins(use ? 8193 : 0), pos(n), slot(n, -1) {}
  void erase(int i) {
    int k = slot[i];
    if (k < 0)
      return;
    auto &a = bins[k];
    int j = a.back();
    a[pos[i]] = j;
    pos[j] = pos[i];
    a.pop_back();
    slot[i] = -1;
  }
  void put(int i, double g) {
    erase(i);
    int k = int(g) + 4096;
    slot[i] = k;
    pos[i] = bins[k].size();
    bins[k].push_back(i);
    top = max(top, k);
  }
  int pick(mt19937_64 &rng) {
    while (top >= 0 && bins[top].empty())
      --top;
    if (top < 0)
      return -1;
    auto &a = bins[top];
    return a[rng() % a.size()];
  }
};

extern "C" Py_EXPORTED_SYMBOL int breakout(int n, int m, int limit, int tenure,
                                           int flags, int warm, uint64_t seed,
                                           double seconds, const int *u,
                                           const int *v, const double *w,
                                           const double *b, unsigned char *out,
                                           int64_t *stats, double *trace) try {
  if (n <= 0 || m < 0 || m >= (1 << 30)) return 1;
  for (int k = 0; k < m; ++k)
    if (u[k] < 0 || u[k] >= n || v[k] < 0 || v[k] >= n || u[k] == v[k])
      return 1;
  using Clock = chrono::steady_clock;
  auto start = Clock::now();
  mt19937_64 rng(seed);
  vector<int> ptr(n + 1);
  vector<double> bound(n);
  bool integral = !(flags & 8);
  for (int i = 0; i < n; i++) {
    bound[i] = abs(b[i]);
    integral &= trunc(b[i]) == b[i];
  }
  for (int k = 0; k < m; k++) {
    ptr[u[k] + 1]++;
    ptr[v[k] + 1]++;
    bound[u[k]] += abs(w[k]);
    bound[v[k]] += abs(w[k]);
    integral &= trunc(w[k]) == w[k];
  }
  integral &= *max_element(bound.begin(), bound.end()) <= 4096;
  stats[1] = integral;
  for (int i = 1; i <= n; i++)
    ptr[i] += ptr[i - 1];
  auto cursor = ptr;
  vector<Edge> adj(2 * m);
  for (int k = 0; k < m; k++) {
    adj[cursor[u[k]]++] = {v[k], w[k]};
    adj[cursor[v[k]]++] = {u[k], w[k]};
  }
  Queue q(n, integral);
  vector<int> until(n), ring(tenure + 1, -1);
  vector<double> gain(n);
  Bits x(n), best, anchor, goal;
  double value = 0, record = -INFINITY;
  int step = 0;
  auto save = [&]() {
    if (value > record) {
      best = x;
      record = value;
    }
  };
  auto reset = [&]() {
    value = 0;
    for (int i = 0; i < n; i++) {
      double h = b[i];
      value += b[i] * x[i];
      for (int a = ptr[i]; a < ptr[i + 1]; a++) {
        auto e = adj[a];
        h += e.w * x[e.j];
        if (i < e.j)
          value += e.w * x[i] * x[e.j];
      }
      gain[i] = (1 - 2 * x[i]) * h;
      until[i] = 0;
      if (integral)
        q.put(i, gain[i]);
    }
    fill(ring.begin(), ring.end(), -1);
    save();
  };
  if (flags & 128)
    copy(out, out + n, x.begin());
  else
    for (auto &z : x)
      z = rng() & 1;
  reset();
  if (trace)
    copy(x.begin(), x.end(), trace);
  bool heating = false;
  auto flip = [&](int i) {
    if (trace) {
      trace[n + 3LL * step] = i;
      trace[n + 3LL * step + 1] = gain[i];
      trace[n + 3LL * step + 2] = value;
    }
    value += gain[i];
    gain[i] = -gain[i];
    x[i] ^= 1;
    if (!heating && integral)
      q.erase(i);
    until[i] = step + tenure + 1;
    ring[until[i] % ring.size()] = i;
    for (int a = ptr[i]; a < ptr[i + 1]; a++) {
      auto e = adj[a];
      int j = e.j;
      gain[j] += e.w * (2 * x[i] - 1) * (1 - 2 * x[j]);
      if (!heating && integral && until[j] <= step)
        q.put(j, gain[j]);
    }
    ++step;
    int j = ring[step % ring.size()];
    if (!heating && integral && j >= 0 && until[j] == step)
      q.put(j, gain[j]);
    save();
  };
  auto expired = [&]() {
    return seconds > 0 &&
           chrono::duration<double>(Clock::now() - start).count() >= seconds;
  };
  if (warm) {
    heating = true;
    double scale = 0;
    for (int k = 0; k < m; k++)
      scale = hypot(scale, w[k]);
    scale *= sqrt(.5 / n);
    for (int i = 0; i < n; i++)
      cursor[i] = i;
    shuffle(cursor.begin(), cursor.begin() + n, rng);
    // Quantile table for thermal thresholds. A random half of neutral
    // proposals move, breaking deterministic zero-field cycles.
    double tab[2048];
    for (int k = 0; k < 2048; k++)
      tab[k] = log((k + .5) / 2048.);
    uint64_t state = rng() | 1;
    for (int t = 0; t < warm && !expired(); t++) {
      double f = double(t) / warm;
      double temp = flags & 64
                        ? scale * .5 * (1 - f)
                        : scale * .55 / (1 + 3 * f) * (1 - f * f * f * f);
      for (int k = 0; k < n; k++) {
        int i = cursor[k];
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        if (gain[i] == 0 ? (state & 1) : gain[i] > temp * tab[state >> 53])
          flip(i);
      }
      stats[5] += n;
    }
    stats[6] = step;
    step = 0;
    heating = false;
    if (trace)
      trace += 3LL * stats[6];
    reset();
  }
  // Diversify after a dry period. A path locks matched bits implicitly.
  int dry = 0, stale = 0, kick = 0, path = 0;
  vector<int> diff;
  bool random = false, linked = false;
  double local = value;
  while (step < limit) {
    if (expired())
      break;
    if (!path && (flags & 2) && stale >= 2LL * n && n > 2) {
      anchor = best;
      // Walk to a new random assignment via flips, retaining intermediate
      // records.
      for (int i = 0; i < n && step < limit; i++)
        if ((rng() & 1) && !expired())
          flip(i);
      reset();
      local = value;
      stale = dry = kick = path = 0;
      stats[2]++;
      linked = false;
      continue;
    }
    if (!linked && stale >= n && (flags & 36)) {
      linked = true;
      goal = best;
      diff.clear();
      // Independent components have additive gains. Internal interactions
      // need the quadratic correction once, even with nonzero fields.
      if (flags & 32) {
        Bits seen(n);
        vector<int> component;
        for (int j = 0; j < n && step < limit && !expired(); j++) {
          if (seen[j] || x[j] == goal[j])
            continue;
          component.clear();
          component.push_back(j);
          seen[j] = 1;
          double delta = 0;
          for (size_t a = 0; a < component.size(); a++) {
            int k = component[a];
            delta += gain[k];
            for (int z = ptr[k]; z < ptr[k + 1]; z++) {
              auto e = adj[z];
              int l = e.j;
              if (x[l] == goal[l])
                continue;
              if (k < l)
                delta += e.w * (1 - 2 * x[k]) * (1 - 2 * x[l]);
              if (!seen[l]) {
                seen[l] = 1;
                component.push_back(l);
              }
            }
          }
          if (delta > 0 && int(component.size()) <= limit - step &&
              component.size() <= size_t(n / 4)) {
            for (int k : component)
              flip(k);
            stats[7]++;
          }
        }
        if (step >= limit || expired())
          break;
      }
      if (flags & 4) {
        for (int j = 0; j < n; j++)
          if (x[j] != goal[j])
            diff.push_back(j);
        if (int(diff.size()) > n / 20) {
          shuffle(diff.begin(), diff.end(), rng);
          path = diff.size();
        }
      }
    }
    int i = -1;
    if (path) {
      int pick = 0;
      for (int k = 1; k < min(path, 48); k++)
        if (gain[diff[k]] > gain[diff[pick]])
          pick = k;
      i = diff[pick];
      diff[pick] = diff[--path];
      stats[3]++;
    } else {
      if (integral)
        i = q.pick(rng);
      else {
        int first = rng() % n;
        for (int a = 0, j = first; a < n; a++, j = (j + 1 == n ? 0 : j + 1))
          if (until[j] <= step && (i < 0 || gain[j] > gain[i]))
            i = j;
      }
      // Aspiration for an improving forbidden move.
      if (i < 0 || value + gain[i] <= record) {
        for (int j : ring)
          if (j >= 0 && until[j] > step && value + gain[j] > record &&
              (i < 0 || gain[j] > gain[i]))
            i = j;
      }
      if (i < 0)
        i = rng() % n;
      if (!kick && gain[i] <= 0 && dry >= max(8, n / 20) && !(flags & 16)) {
        bool repeat = x == anchor;
        anchor = x;
        int scale =
            (flags & 1) ? 1 + int(repeat) * 2 + stale / max(1, n / 4) : 1;
        kick = min(n, max(2, n / 100) * scale);
        random = rng() % 4 == 0 || scale >= 5;
        dry = 0;
        stats[4]++;
      }
      if (kick) {
        --kick;
        if (random)
          i = rng() % n;
      }
    }
    double prev = record;
    flip(i);
    if (record > prev && !path)
      linked = false;
    stale = record > prev ? 0 : stale + 1;
    if (value > local) {
      local = value;
      dry = 0;
    } else
      dry++;
  }
  stats[0] = step;
  copy(best.begin(), best.end(), out);
  return 0;
} catch (const bad_alloc &) {
  return 1;
} catch (...) {
  return 2;
}
static PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_breakout", nullptr, -1,
                          nullptr};
PyMODINIT_FUNC PyInit__breakout() { return PyModule_Create(&mod); }
