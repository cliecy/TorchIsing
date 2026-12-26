// Iterative level graph blocking flows. All arrays are owned by the Python
// caller.
#include <Python.h>
#include <algorithm>
#include <cstdint>
#include <vector>
using namespace std;
using I = int64_t;
namespace {
struct Arc {
  int v, next;
  I cap;
};
} // namespace
extern "C" Py_EXPORTED_SYMBOL int flow_cut(int n, int m, const int *u,
                                           const int *v, const I *cap, I *flow,
                                           unsigned char *side, I *budget) try {
  if (n < 2 || n > 100002 || m < 0 || m > 500000)
    return -1;
  vector<int> head(n, -1), level(n), queue(n), path(n), cur(n);
  vector<Arc> arcs;
  arcs.reserve(2 * m);
  auto add = [&](int a, int b, I c) {
    arcs.push_back({b, head[a], c});
    head[a] = int(arcs.size()) - 1;
  };
  for (int k = 0; k < m; k++) {
    if (u[k] < 0 || v[k] < 0 || u[k] >= n || v[k] >= n || cap[k] < 0 ||
        cap[k] > (I(1) << 50))
      return -1;
    add(u[k], v[k], cap[k]);
    add(v[k], u[k], 0);
  }
  int s = n - 2, t = n - 1;
  for (;;) {
    if ((*budget -= n) < 0)
      return 1;
    fill(level.begin(), level.end(), -1);
    queue[0] = s;
    level[s] = 0;
    int tail = 1;
    for (int r = 0; r < tail; r++) {
      int a = queue[r];
      for (int e = head[a]; e != -1; e = arcs[e].next) {
        if (--*budget < 0)
          return 1;
        auto &z = arcs[e];
        if (z.cap && level[z.v] < 0) {
          level[z.v] = level[a] + 1;
          queue[tail++] = z.v;
        }
      }
    }
    if (level[t] < 0)
      break;
    cur = head;
    int a = s, d = 0;
    for (;;) {
      if (--*budget < 0)
        return 1;
      if (a == t) {
        if ((*budget -= 2 * d) < 0)
          return 1;
        I amt = INT64_MAX;
        for (int k = 0; k < d; k++)
          amt = min(amt, arcs[path[k]].cap);
        for (int k = 0; k < d; k++) {
          int e = path[k];
          arcs[e].cap -= amt;
          arcs[e ^ 1].cap += amt;
        }
        a = s;
        d = 0;
        continue;
      }
      int &e = cur[a];
      while (e != -1 && (!arcs[e].cap || level[arcs[e].v] != level[a] + 1)) {
        if (--*budget < 0)
          return 1;
        e = arcs[e].next;
      }
      if (e == -1) {
        if (!d)
          break;
        level[a] = -1;
        a = arcs[path[--d] ^ 1].v;
      } else {
        path[d++] = e;
        a = arcs[e].v;
      }
    }
  }
  for (int k = 0; k < m; k++)
    flow[k] = arcs[2 * k + 1].cap;
  for (int k = 0; k < n - 2; k++)
    side[k] = level[k] >= 0;
  return 0;
} catch (...) {
  return -1;
}
static PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_flow", nullptr, -1, nullptr};
PyMODINIT_FUNC PyInit__flow() { return PyModule_Create(&mod); }
