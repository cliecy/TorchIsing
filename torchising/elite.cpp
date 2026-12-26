// Stateful binary maximization. All graph and replica storage is owned here.
#include <Python.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
namespace {
using namespace std;
struct Edge {
  int j;
  double w;
};
struct State {
  vector<unsigned char> x;
  vector<double> h;
  double score;
  explicit State(int n) : x(n), h(n), score(0) {}
};
struct Stream {
  uint64_t s;
  uint64_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
};
struct Elite {
  int n;
  vector<int> ptr, order, part, mark;
  vector<Edge> adj;
  vector<double> b;
  vector<State> pool;
  State cur, peak;
  double scale = 0;
  bool symmetric = true;
  uint64_t epoch = 0;
  int64_t visits = 0, flips = 0, merges = 0;
  vector<double> table;
  Elite(int n, int m, const int *u, const int *v, const double *w,
        const double *l)
      : n(n), ptr(n + 1), order(n), mark(n), adj(2 * m), b(l, l + n), cur(n),
        peak(n), table(8192) {
    for (int k = 0; k < m; k++) {
      ++ptr[u[k] + 1];
      ++ptr[v[k] + 1];
      scale = hypot(scale, w[k]);
    }
    scale *= sqrt(.5 / n);
    partial_sum(ptr.begin(), ptr.end(), ptr.begin());
    auto at = ptr;
    for (int k = 0; k < m; k++) {
      adj[at[u[k]]++] = {v[k], w[k]};
      adj[at[v[k]]++] = {u[k], w[k]};
    }
    fill(mark.begin(), mark.end(), -1);
    for (int i = 0; i < n; i++) {
      double field = 2 * b[i];
      for (int k = ptr[i]; k < ptr[i + 1]; k++) {
        Edge e = adj[k];
        if (mark[e.j] == i)
          throw 1;
        mark[e.j] = i;
        field += e.w;
      }
      symmetric &= field == 0;
    }
    for (int i = 0; i < 8192; i++)
      table[i] = log((i + .5) / 8192.);
    part.reserve(n);
    pool.reserve(5);
  }
  void rebuild(State &a) {
    a.h = b;
    a.score = 0;
    for (int i = 0; i < n; i++) {
      a.score += b[i] * a.x[i];
      for (int k = ptr[i]; k < ptr[i + 1]; k++) {
        auto e = adj[k];
        a.h[i] += e.w * a.x[e.j];
        if (i < e.j)
          a.score += e.w * a.x[i] * a.x[e.j];
      }
    }
  }
  double gain(int i) const { return (1 - 2 * cur.x[i]) * cur.h[i]; }
  void flip(int i) {
    double d = 1 - 2 * cur.x[i];
    cur.x[i] ^= 1;
    cur.score += d * cur.h[i];
    for (int k = ptr[i]; k < ptr[i + 1]; k++) {
      auto e = adj[k];
      cur.h[e.j] += d * e.w;
    }
    ++flips;
  }
  // Contributions are separable across components of x XOR y. For one
  // component the exact gain is the sum of single gains plus internal
  // second differences. Orientation is only free on zero-field instances.
  int merge(const State &other) {
    int distance = 0;
    for (int i = 0; i < n; i++)
      distance += cur.x[i] != other.x[i];
    int invert = symmetric && distance > n / 2;
    fill(mark.begin(), mark.end(), 0);
    int count = 0;
    for (int i = 0; i < n; i++) {
      if (mark[i] || (cur.x[i] ^ other.x[i]) == invert)
        continue;
      part.clear();
      part.push_back(i);
      mark[i] = 1;
      double delta = 0;
      for (size_t p = 0; p < part.size(); p++) {
        int j = part[p];
        delta += gain(j);
        for (int k = ptr[j]; k < ptr[j + 1]; k++) {
          auto e = adj[k];
          int h = e.j;
          if ((cur.x[h] ^ other.x[h]) == invert)
            continue;
          if (j < h)
            delta += e.w * (1 - 2 * cur.x[j]) * (1 - 2 * cur.x[h]);
          if (!mark[h]) {
            mark[h] = 1;
            part.push_back(h);
          }
        }
      }
      if (delta > 0) {
        for (int j : part)
          flip(j);
        count++;
        merges++;
      }
    }
    return count;
  }
  void quench() {
    for (int pass = 0; pass < 4; pass++) {
      auto before = flips;
      for (int i = 0; i < n; i++) {
        visits++;
        if (gain(i) > 0)
          flip(i);
        for (int k = ptr[i]; k < ptr[i + 1]; k++) {
          auto e = adj[k];
          int j = e.j;
          if (j < i)
            continue;
          visits++;
          if (gain(i) + gain(j) +
                  e.w * (1 - 2 * cur.x[i]) * (1 - 2 * cur.x[j]) >
              0) {
            flip(i);
            flip(j);
          }
        }
      }
      if (before == flips)
        break;
    }
  }
  void update() {
    if (cur.score > peak.score)
      peak = cur;
  }
  void run(uint64_t seed, int sweeps, int mode) {
    Stream rng{(seed + 0x9e3779b97f4a7c15ULL) | 1ULL};
    // Mix consecutive seeds, including those that differ only in the low bit.
    rng.s ^= seed * 0xbf58476d1ce4e5b9ULL;
    if (!rng.s)
      rng.s = 1;
    visits = flips = merges = 0;
    int active = 0;
    bool zoom = mode == 2 && pool.size() >= 2 && epoch % 3 != 0;
    if (zoom) {
      cur = pool.front();
      const auto &other = pool[1 + rng.next() % (pool.size() - 1)];
      merge(other);
      // Include the low-field frontier even if a component was inherited.
      for (int i = 0; i < n; i++)
        if (mark[i] || abs(cur.h[i]) <= .55 * scale)
          order[active++] = i;
      if (active < 2)
        zoom = false;
    }
    if (!zoom) {
      for (auto &bit : cur.x)
        bit = rng.next() >> 63;
      rebuild(cur);
      active = n;
      iota(order.begin(), order.end(), 0);
    }
    peak = cur;
    for (int k = active - 1; k > 0; k--)
      swap(order[k], order[rng.next() % (k + 1)]);
    int rounds = zoom ? max(1, sweeps / 2) : sweeps;
    double hot = scale * (zoom ? .30 : .49);
    auto *x = cur.x.data();
    auto *h = cur.h.data();
    for (int t = 0; t < rounds; t++) {
      double temp = hot * (rounds - t) / rounds;
      for (int k = 0; k < active; k++) {
        int i = order[k];
        double g = (1 - 2 * x[i]) * h[i];
        if (g > temp * table[rng.next() >> 51])
          flip(i);
      }
      update();
    }
    visits += int64_t(rounds) * active;
    cur = peak;
    quench();
    update();
    if (mode) {
      for (auto &other : pool)
        if (merge(other)) {
          quench();
          update();
        }
    }
    cur = peak;
    rebuild(cur);
    epoch++;
    for (auto &a : pool) {
      int d = 0;
      for (int i = 0; i < n; i++)
        d += cur.x[i] != a.x[i];
      if (symmetric)
        d = min(d, n - d);
      if (d <= n / 100) {
        if (cur.score > a.score)
          a = cur;
        rank();
        return;
      }
    }
    pool.push_back(cur);
    rank();
    if (pool.size() > 4)
      pool.pop_back();
  }
  void rank() {
    sort(pool.begin(), pool.end(),
         [](const State &a, const State &b) { return a.score > b.score; });
  }
};
} // namespace
extern "C" Py_EXPORTED_SYMBOL int elite_new(int n, int m, const int *u,
                                            const int *v, const double *w,
                                            const double *b, void **p) try {
  if (n <= 0 || m < 0 || m >= (1 << 30)) return 1;
  for (int k = 0; k < m; ++k)
    if (u[k] < 0 || u[k] >= n || v[k] < 0 || v[k] >= n || u[k] == v[k])
      return 1;
  *p = new Elite(n, m, u, v, w, b);
  return 0;
} catch (int) {
  return 1;
} catch (...) {
  return 2;
}
extern "C" Py_EXPORTED_SYMBOL void elite_delete(Elite *p) { delete p; }
extern "C" Py_EXPORTED_SYMBOL int elite_run(Elite *p, uint64_t seed, int sweeps,
                                            int mode, unsigned char *out,
                                            int64_t *stats, double *score) try {
  p->run(seed, sweeps, mode);
  auto &best = p->pool.front();
  copy(best.x.begin(), best.x.end(), out);
  stats[0] = p->flips;
  stats[1] = p->visits;
  stats[2] = p->merges;
  stats[3] = p->pool.size();
  *score = best.score;
  return 0;
} catch (...) {
  return 1;
}

// Diagnostic entry point for independent recombination and gain audits.
extern "C" Py_EXPORTED_SYMBOL int
elite_audit(Elite *p, const unsigned char *a, const unsigned char *b,
            unsigned char *child, double *gains, double *value) try {
  State other(p->n);
  copy(a, a + p->n, p->cur.x.begin());
  copy(b, b + p->n, other.x.begin());
  p->rebuild(p->cur);
  p->merge(other);
  copy(p->cur.x.begin(), p->cur.x.end(), child);
  for (int i = 0; i < p->n; i++)
    gains[i] = p->gain(i);
  *value = p->cur.score;
  return 0;
} catch (...) {
  return 1;
}

// A conditional forest pass on an existing graph. Vertex numbers remain
// original throughout. Parent order is also a topological order of the
// induced forest, since each accepted vertex has <= 1 earlier neighbor.
extern "C" Py_EXPORTED_SYMBOL int elite_forest(Elite *g, int n, uint64_t seed,
                                               int passes, unsigned char *bits,
                                               unsigned char *selected,
                                               int64_t *stats) try {
  if (!g || n != g->n || passes <= 0)
    return 1;
  auto &a = g->cur;
  copy(bits, bits + n, a.x.begin());
  g->rebuild(a);
  Stream rng{seed ^ 0xd1b54a32d192ed03ULL};
  if (!rng.s)
    rng.s = 1;
  vector<int> parent(n), order(n), sequence;
  vector<double> weight(n), margin(n);
  sequence.reserve(n);
  auto before = g->flips;
  for (int pass = 0; pass < passes; pass++) {
    fill(parent.begin(), parent.end(), -2);
    sequence.clear();
    // A random cyclic scan favors sites with weak local fields and
    // disagreement with a different pool member. Random thinning changes
    // which edges a later pass can include.
    int start = rng.next() % n;
    const State *guide = g->pool.size() < 2
                             ? nullptr
                             : &g->pool[1 + rng.next() % (g->pool.size() - 1)];
    int k = 0, tail = n;
    for (int j = 0; j < n; j++) {
      int i = (start + j) % n;
      if (selected) {
        if (selected[i])
          order[k++] = i;
      } else {
        bool weak = abs(a.h[i]) <= g->scale || (guide && a.x[i] != guide->x[i]);
        if (weak && rng.next() % 4)
          order[k++] = i;
        else
          order[--tail] = i;
      }
    }
    if (!selected) {
      for (int j = k - 1; j > 0; --j)
        swap(order[j], order[rng.next() % (j + 1)]);
      for (int j = n - 1; j > k; --j)
        swap(order[j], order[k + rng.next() % (j - k + 1)]);
      k = n;
    }
    for (int j = 0; j < k; j++) {
      int i = order[j], par = -1;
      double field = a.h[i];
      for (int z = g->ptr[i]; z < g->ptr[i + 1]; z++) {
        auto e = g->adj[z];
        if (parent[e.j] == -2)
          continue;
        if (par != -1) {
          par = -2;
          break;
        }
        par = e.j;
        weight[i] = e.w;
        field -= e.w * a.x[par];
      }
      if (par == -2)
        continue;
      parent[i] = par;
      margin[i] = field;
      sequence.push_back(i);
    }
    // Strip the old child contribution before adding its exact message.
    // margin[i] = subtree score(1) - subtree score(0), excluding parent.
    for (auto it = sequence.rbegin(); it != sequence.rend(); ++it) {
      int i = *it, p = parent[i];
      if (p >= 0) {
        double d = margin[i], w = weight[i];
        margin[p] += max(0., d + w) - max(0., d) - w * a.x[i];
      }
    }
    for (int i : sequence) {
      int p = parent[i];
      double d = margin[i] + (p < 0 ? 0. : weight[i] * a.x[p]);
      if (d == 0. ? bool(rng.next() & 1) : (d > 0.) != bool(a.x[i]))
        g->flip(i);
    }
    stats[0] += sequence.size();
    if (selected)
      for (int i = 0; i < n; i++)
        selected[i] = parent[i] != -2;
  }
  stats[1] = g->flips - before;
  g->rebuild(a);
  copy(a.x.begin(), a.x.end(), bits);
  if (!selected && !g->pool.empty() && a.score > g->pool.front().score)
    g->pool.front() = a;
  return 0;
} catch (...) {
  return 2;
}
