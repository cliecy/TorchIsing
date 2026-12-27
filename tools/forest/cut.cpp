// Two-parent lower envelope for integer cuts. No external flow library.
#include <algorithm>
#include <cstdint>
#include <vector>
using namespace std;
using Byte = unsigned char;
using Cost = int64_t;

struct Network {
  struct Edge {
    int to, next;
    Cost cap;
  };
  vector<Edge> e;
  vector<int> head, level, cursor, queue, path;
  int s, t;
  Network(int n, int m)
      : head(n + 2, -1), level(n + 2), queue(n + 2), s(n), t(n + 1) {
    e.reserve(2 * (m + n));
    path.reserve(n + 2);
  }
  void link(int a, int b, Cost w, bool both = false) {
    e.push_back({b, head[a], w});
    head[a] = int(e.size()) - 1;
    e.push_back({a, head[b], both ? w : 0});
    head[b] = int(e.size()) - 1;
  }
  bool levels() {
    fill(level.begin(), level.end(), -1);
    level[s] = 0;
    queue[0] = s;
    for (int i = 0, end = 1; i < end; i++) {
      int v = queue[i];
      for (int z = head[v]; z != -1; z = e[z].next) {
        int u = e[z].to;
        if (e[z].cap && level[u] < 0) {
          level[u] = level[v] + 1;
          queue[end++] = u;
          if (u == t)
            return true;
        }
      }
    }
    return false;
  }
  Cost solve() {
    Cost flow = 0;
    while (levels()) {
      cursor = head;
      int v = s;
      while (true) {
        if (v == t) {
          Cost add = INT64_MAX;
          for (int z : path)
            add = min(add, e[z].cap);
          for (int z : path) {
            e[z].cap -= add;
            e[z ^ 1].cap += add;
          }
          flow += add;
          path.clear();
          v = s;
          continue;
        }
        int &z = cursor[v];
        while (z != -1 && (!e[z].cap || level[e[z].to] != level[v] + 1))
          z = e[z].next;
        if (z != -1) {
          path.push_back(z);
          v = e[z].to;
          continue;
        }
        if (v == s)
          break;
        level[v] = -1;
        v = e[path.back() ^ 1].to;
        path.pop_back();
      }
    }
    return flow;
  }
};

// Internal ABI. The caller validates dimensions, ranges and bits.
extern "C" int combine(int n, int m, const int *i, const int *j, const int *w,
                       int sign, const Byte *x, const Byte *y,
                       const Byte *guide, Byte *out, Cost *info) try {
  Network net(n, m);
  vector<Cost> h(n);
  Cost a = 0, b = 0, constant = 0;
  for (int k = 0; k < m; k++) {
    int u = i[k], v = j[k];
    if (u == v)
      continue;
    Cost c = Cost(sign) * w[k];
    if (x[u] != x[v])
      a += c;
    if (y[u] != y[v])
      b += c;
    Cost gain = x[u] == x[v] ? c : -c;
    if (gain < 0)
      net.link(u, v, -gain, true);
    if (gain > 0) {
      int d = (x[u] ^ y[u]) - (x[v] ^ y[v]);
      if (!d && guide)
        d = (x[u] ^ guide[u]) - (x[v] ^ guide[v]);
      h[u] += d * gain;
      h[v] -= d * gain;
    }
  }
  for (int v = 0; v < n; v++) {
    if (h[v] > 0) {
      net.link(net.s, v, h[v]);
      constant += h[v];
    } else if (h[v] < 0)
      net.link(v, net.t, -h[v]);
  }
  Cost bound = constant - net.solve();
  for (int v = 0; v < n; v++)
    out[v] = x[v] ^ (net.level[v] >= 0);
  Cost score = 0;
  for (int k = 0; k < m; k++)
    if (out[i[k]] != out[j[k]])
      score += Cost(sign) * w[k];
  // The complement of the vertices able to reach t is also a
  // minimum source side. Compare both on the original objective.
  fill(net.level.begin(), net.level.end(), 0);
  net.level[net.t] = 1;
  net.queue[0] = net.t;
  for (int q = 0, end = 1; q < end; q++) {
    int v = net.queue[q];
    for (int z = net.head[v]; z != -1; z = net.e[z].next) {
      int u = net.e[z].to;
      if (net.e[z ^ 1].cap && !net.level[u]) {
        net.level[u] = 1;
        net.queue[end++] = u;
      }
    }
  }
  Cost other = 0;
  for (int k = 0; k < m; k++)
    if ((x[i[k]] ^ net.level[i[k]]) != (x[j[k]] ^ net.level[j[k]]))
      other += Cost(sign) * w[k];
  if (other > score) {
    score = other;
    for (int v = 0; v < n; v++)
      out[v] = x[v] ^ !net.level[v];
  }
  if (bound < max(Cost(0), b - a) || score < a + bound)
    return -1;
  info[0] = sign * score;
  info[1] = bound;
  return 0;
} catch (...) {
  return -2;
}

#include <cmath>
#include <numeric>
// Short exploratory trajectories, not a sampler. An exponential quantile
// replaces per-move exp; ties move freely until the final greedy passes.
struct Stream {
  uint64_t state;
  uint64_t next() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
  }
};
// A proposal can be resumed at any sweep boundary. The one-shot API
// below uses the same state and transition rules.
struct Proposal {
  struct Arc {
    int v, w;
  };
  Stream rng;
  vector<int> order, ptr, field;
  vector<Byte> bits, peak;
  vector<Arc> adj;
  int val = 0, best = INT32_MIN, t = 0;
  double table[2048];
  Proposal(int n, int m, const int *i, const int *j, const int *w, int sign,
           uint64_t seed, const Byte *start)
      : rng{seed ? seed : 1}, order(n), ptr(n + 1), field(n), bits(n), peak(n) {
    for (int k = 0; k < 8; k++)
      rng.next();

    iota(order.begin(), order.end(), 0);
    for (int a = n - 1; a > 0; a--)
      swap(order[a], order[rng.next() % (a + 1)]);
    for (int a = 0; a < n; a++)
      bits[a] = start ? start[a] : rng.next() >> 63;
    double sq = 0;

    for (int k = 0; k < m; k++)
      if (i[k] != j[k] && w[k]) {
        ptr[i[k] + 1]++;
        ptr[j[k] + 1]++;
        sq += w[k] * w[k];
        val += sign * w[k] * (bits[i[k]] != bits[j[k]]);
      }
    partial_sum(ptr.begin(), ptr.end(), ptr.begin());
    adj.resize(ptr[n]);
    auto cur = ptr;
    for (int k = 0; k < m; k++)
      if (i[k] != j[k] && w[k]) {
        int u = i[k], v = j[k], c = sign * w[k];
        adj[cur[u]++] = {v, c};
        adj[cur[v]++] = {u, c};
        field[u] += (1 - 2 * bits[v]) * c;
        field[v] += (1 - 2 * bits[u]) * c;
      }
    double heat = sqrt(2 * sq / max(1, n)) * (start ? .19 : .48);
    for (int k = 0; k < 2048; k++)
      table[k] = log((k + .5) / 2048.) * heat;
  }
  void advance(int rounds, int batch) {
    const int stop = t + min(batch, rounds + 4 - t);
    for (; t < stop; t++) {
      double f = double(max(0, rounds - t)) / rounds;
      for (int a : order) {
        int delta = 1 - 2 * bits[a], gain = delta * field[a];
        if (gain <= f * table[rng.next() >> 53])
          continue;
        val += gain;
        bits[a] ^= 1;
        for (int z = ptr[a]; z < ptr[a + 1]; z++)
          field[adj[z].v] -= 2 * delta * adj[z].w;
      }
      if (val > best) {
        best = val;
        peak = bits;
      }
    }
  }
};
extern "C" int propose(int n, int m, const int *i, const int *j, const int *w,
                       int sign, uint64_t seed, Byte *out, int rounds,
                       int warm) try {
  if (rounds < 1 || rounds > 8192) return INT32_MIN;
  Proposal q(n, m, i, j, w, sign, seed, warm ? out : nullptr);
  q.advance(rounds, rounds + 4);
  copy(q.peak.begin(), q.peak.end(), out);
  return q.best * sign;
} catch (...) {
  return INT32_MIN;
}

extern "C" int stall_parent_abi() { return 1; }
extern "C" Proposal *new_parent(int n, int m, const int *i, const int *j,
                                const int *w, int sign, uint64_t seed) try {
  return new Proposal(n, m, i, j, w, sign, seed, nullptr);
} catch (...) {
  return nullptr;
}
extern "C" void drop_parent(Proposal *p) { delete p; }
extern "C" int advance_parent(Proposal *p, int rounds, int batch, Byte *out) {
  if (!p || !out || rounds < 1 || rounds > 8192 || batch < 1) return -1;
  p->advance(rounds, batch);
  if (p->t < rounds + 4)
    return 0;
  copy(p->peak.begin(), p->peak.end(), out);
  return 1;
}
