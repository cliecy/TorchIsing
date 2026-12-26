// One conditional-expectation pass without building a bidirectional graph.
#include <Python.h>
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
extern "C" Py_EXPORTED_SYMBOL int sparse_open(int n, int m, const int *i,
                                              const int *j, const double *w,
                                              const double *b, int sign,
                                              unsigned char *x) try {
  if (n < 1 || m < 0)
    return 1;
  vector<double> h(b, b + n);
  bool sorted = true;
  for (int k = 0; k < m; k++) {
    if (i[k] < 0 || j[k] < 0 || i[k] >= n || j[k] >= n || i[k] == j[k])
      return 1;
    sorted &= i[k] < j[k] && (!k || i[k - 1] <= i[k]);
    h[i[k]] += .5 * w[k];
    h[j[k]] += .5 * w[k];
  }
  // For unsorted COO, group edges by the earlier endpoint in linear time.
  vector<int> ends, order;
  if (!sorted) {
    ends.resize(n);
    order.resize(m);
    for (int k = 0; k < m; k++)
      ends[min(i[k], j[k])]++;
    int pos = 0;
    for (int &a : ends) {
      int count = a;
      a = pos;
      pos += count;
    }
    for (int k = 0; k < m; k++)
      order[ends[min(i[k], j[k])]++] = k;
  }
  int pos = 0;
  for (int a = 0; a < n; a++) {
    x[a] = (sign * h[a] > 0);
    double delta = x[a] - .5;
    if (sorted) {
      while (pos < m && i[pos] == a) {
        h[j[pos]] += delta * w[pos];
        pos++;
      }
    } else {
      while (pos < ends[a]) {
        int k = order[pos++];
        h[max(i[k], j[k])] += delta * w[k];
      }
    }
  }
  // Reverse coordinate pass using the stored fields of earlier vertices.
  if (sorted) {
    for (int a = n - 1; a >= 0; a--) {
      double gain = h[a];
      while (pos && i[pos - 1] == a) {
        --pos;
        gain += (x[j[pos]] - .5) * w[pos];
      }
      x[a] = (sign * gain > 0);
    }
  }
  return 0;
} catch (...) {
  return 2;
}
static PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_opening", nullptr, -1,
                          nullptr};
PyMODINIT_FUNC PyInit__opening() { return PyModule_Create(&mod); }
