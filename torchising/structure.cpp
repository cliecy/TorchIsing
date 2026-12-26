// Exact bounded-width max-sum elimination and independent fast first answers.
#include <Python.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <queue>
#include <set>
#include <vector>
namespace {
using namespace std;
using I = int64_t;
using Bits = vector<unsigned char>;
struct Factor {
  vector<int> ids;
  vector<I> data;
};
struct Decision {
  vector<int> ids;
  Bits take;
};
struct Graph {
  int n, m;
  vector<int> ptr, j;
  vector<I> w, b;
  double scale = 0;
  Graph(int n, int m, const int *u, const int *v, const I *coef,
        const I *linear)
      : n(n), m(m), ptr(n + 1), j(2 * m), w(2 * m), b(linear, linear + n) {
    for (int k = 0; k < m; k++) {
      if (u[k] < 0 || v[k] < 0 || u[k] >= n || v[k] >= n || u[k] == v[k])
        throw 1;
      ptr[u[k] + 1]++;
      ptr[v[k] + 1]++;
      scale += double(coef[k]) * coef[k];
    }
    scale = sqrt(.5 * scale / n);
    partial_sum(ptr.begin(), ptr.end(), ptr.begin());
    auto idx = ptr;
    for (int k = 0; k < m; k++) {
      int a = idx[u[k]]++, z = idx[v[k]]++;
      j[a] = v[k];
      j[z] = u[k];
      w[a] = w[z] = coef[k];
    }
    fill(idx.begin(), idx.end(), -1);
    for (int i = 0; i < n; i++)
      for (int k = ptr[i]; k < ptr[i + 1]; k++) {
        if (idx[j[k]] == i)
          throw 1;
        idx[j[k]] = i;
      }
  }
  // Plan all scopes before allocating any exponential table.
  bool solve(int width, int *order, unsigned char *out, I *stats) {
    if (n > 2048 || m > 10 * n || width < 0 || width > 14)
      return false;
    vector<set<int>> adj(n);
    using Item = pair<int, int>;
    priority_queue<Item, vector<Item>, greater<Item>> q;
    for (int i = 0; i < n; i++) {
      for (int k = ptr[i]; k < ptr[i + 1]; k++)
        if (w[k])
          adj[i].insert(j[k]);
      q.emplace(adj[i].size(), i);
    }
    vector<int> rank(n, -1);
    vector<Decision> trace(n);
    I work = 0;
    for (int t = 0; t < n; t++) {
      while (!q.empty() && (rank[q.top().second] >= 0 ||
                            int(adj[q.top().second].size()) != q.top().first))
        q.pop();
      if (q.empty())
        return false;
      auto item = q.top();
      q.pop();
      int d = item.first, i = item.second;
      if (d > width)
        return false;
      work += (I(1) << d) * (d + 1);
      if (work > 300000)
        return false;
      order[t] = i;
      rank[i] = t;
      trace[t].ids.assign(adj[i].begin(), adj[i].end());
      for (int a : adj[i]) {
        adj[a].erase(i);
        for (int z : adj[i])
          if (z != a)
            adj[a].insert(z);
        q.emplace(adj[a].size(), a);
      }
    }
    vector<vector<Factor>> bucket(n);
    vector<int> pos(n);
    I total = 0;
    for (int t = 0; t < n; t++) {
      int i = order[t];
      auto &scope = trace[t].ids;
      int d = scope.size(), size = 1 << d;
      stats[1] = max<I>(stats[1], d);
      stats[2] += size;
      for (int a = 0; a < d; a++)
        pos[scope[a]] = a;
      vector<I> low(size), high(size, b[i]);
      for (int k = ptr[i]; k < ptr[i + 1]; k++)
        if (w[k] && rank[j[k]] > t) {
          int bit = 1 << pos[j[k]];
          for (int s = 0; s < size; s++)
            if (s & bit)
              high[s] += w[k];
        }
      for (const auto &f : bucket[t]) {
        work += I(size) * f.ids.size();
        if (work > 2000000)
          return false;
        for (int s = 0; s < size; s++) {
          int mask = 0, own = 0;
          for (size_t k = 0; k < f.ids.size(); k++) {
            int a = f.ids[k];
            if (a == i)
              own = 1 << k;
            else
              mask |= ((s >> pos[a]) & 1) << k;
          }
          low[s] += f.data[mask];
          high[s] += f.data[mask | own];
        }
      }
      trace[t].take.resize(size);
      for (int s = 0; s < size; s++)
        if (high[s] > low[s]) {
          low[s] = high[s];
          trace[t].take[s] = 1;
        }
      if (!d)
        total += low[0];
      else {
        int next = n;
        for (int a : scope)
          next = min(next, rank[a]);
        bucket[next].push_back({scope, move(low)});
      }
    }
    for (int t = n - 1; t >= 0; t--) {
      int mask = 0, k = 0;
      for (int v : trace[t].ids)
        mask |= int(out[v]) << k++;
      out[order[t]] = trace[t].take[mask];
    }
    stats[0] = total;
    return true;
  }
  void search(uint64_t seed, int sweeps, int tabu, unsigned char *out,
              I *stats) {
    uint64_t r = (seed + 0x9e3779b97f4a7c15ULL) ^ 0xa0761d6478bd642fULL;
    if (!r)
      r = 1;
    auto draw = [&]() {
      r ^= r << 13;
      r ^= r >> 7;
      r ^= r << 17;
      return r;
    };
    Bits x(n);
    vector<int> order(n);
    iota(order.begin(), order.end(), 0);
    for (int i = n - 1; i > 0; i--)
      swap(order[i], order[draw() % (i + 1)]);
    vector<I> h = b;
    for (auto &z : x)
      z = draw() >> 63;
    I value = 0;
    for (int i = 0; i < n; i++) {
      value += b[i] * x[i];
      for (int k = ptr[i]; k < ptr[i + 1]; k++) {
        h[i] += w[k] * x[j[k]];
        if (i < j[k])
          value += w[k] * x[i] * x[j[k]];
      }
    }
    I record = value;
    copy(x.begin(), x.end(), out);
    auto flip = [&](int i) {
      int d = 1 - 2 * x[i];
      value += d * h[i];
      x[i] ^= 1;
      for (int k = ptr[i]; k < ptr[i + 1]; k++)
        h[j[k]] += d * w[k];
      stats[3]++;
    };
    auto save = [&]() {
      if (value > record) {
        record = value;
        copy(x.begin(), x.end(), out);
      }
    };
    static const auto table = []() {
      vector<double> a(4096);
      for (int k = 0; k < 4096; k++)
        a[k] = log((k + .5) / 4096);
      return a;
    }();
    for (int t = 0; t < sweeps; t++) {
      double temp = .53 * scale * (sweeps - 1 - t) / sweeps;
      for (int i : order)
        if ((1 - 2 * x[i]) * h[i] > temp * table[draw() >> 52])
          flip(i);
      save();
    }
    stats[4] = I(n) * sweeps;
    // Cheap joint moves after cooling, then aspiration on small residuals.
    for (int i : order) {
      if ((1 - 2 * x[i]) * h[i] > 0)
        flip(i);
      for (int k = ptr[i]; k < ptr[i + 1]; k++)
        if (i < j[k] && ptr[i + 1] - ptr[i] <= 128 &&
            ptr[j[k] + 1] - ptr[j[k]] <= 128) {
          int v = j[k], di = 1 - 2 * x[i], dv = 1 - 2 * x[v];
          if (di * h[i] + dv * h[v] + di * dv * w[k] > 0) {
            flip(i);
            flip(v);
          }
        }
    }
    stats[4] += n + m;
    save();
    if (tabu && n <= 512) {
      vector<int> until(n);
      int tenure = 1 + int(sqrt(n));
      for (int t = 0; t < 2 * n; t++) {
        int best = -1;
        I top = INT64_MIN;
        for (int i = 0; i < n; i++) {
          I g = (1 - 2 * x[i]) * h[i];
          if (g > top && (until[i] <= t || value + g > record)) {
            best = i;
            top = g;
          }
        }
        if (best < 0)
          break;
        flip(best);
        until[best] = t + tenure;
        save();
        stats[4] += n;
      }
    }
    stats[0] = record;
  }
};
} // namespace
extern "C" Py_EXPORTED_SYMBOL int structure_new(int n, int m, const int *i,
                                                const int *j, const I *w,
                                                const I *b, void **p) try {
  if (n < 1 || n > 200000 || m < 0 || m > 1000000)
    return 1;
  *p = new Graph(n, m, i, j, w, b);
  return 0;
} catch (int) {
  return 1;
} catch (...) {
  return 2;
}
extern "C" Py_EXPORTED_SYMBOL void structure_free(Graph *p) { delete p; }
extern "C" Py_EXPORTED_SYMBOL int structure_run(Graph *p, uint64_t seed,
                                                int width, int sweeps, int tabu,
                                                int *order, unsigned char *out,
                                                I *stats) try {
  if (p->solve(width, order, out, stats))
    return 1;
  stats[1] = stats[2] = 0;
  p->search(seed, sweeps, tabu, out, stats);
  return 0;
} catch (...) {
  return -1;
}
static PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_structure", nullptr, -1,
                          nullptr};
PyMODINIT_FUNC PyInit__structure() { return PyModule_Create(&mod); }
