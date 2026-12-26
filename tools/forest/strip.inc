// Local rectangular patches. No assumption about the global embedding.
int width_at(int v) const { return ptr[v + 1] - ptr[v]; }
int corner(int a, int b, int omit) const {
  if (width_at(a) > 4 || width_at(b) > 4)
    return -2;
  int hit = -1;
  for (int i = ptr[a]; i < ptr[a + 1]; i++) {
    int c = edges[i].j;
    if (c == omit)
      continue;
    for (int j = ptr[b]; j < ptr[b + 1]; j++)
      if (edges[j].j == c) {
        if (hit >= 0)
          return -2;
        hit = c;
      }
  }
  return hit;
}
int straight(int prev, int v) const {
  if (width_at(v) > 4)
    return -1;
  int next = -1;
  for (int z = ptr[v]; z < ptr[v + 1]; z++) {
    int u = edges[z].j;
    if (u != prev && corner(prev, u, v) == -1) {
      if (next >= 0)
        return -1;
      next = u;
    }
  }
  return next;
}
struct Site {
  int ext = 0, left = 0, up = 0;
};
// The last W flip decisions form the frontier. The oldest decision
// is forgotten only after its last possible edge has been charged.
int patch(const vector<int> &vs, int W, vector<int> &index) {
  int len = vs.size();
  if (W < 1 || W > 8 || len > 512 || !len || len % W)
    return 0;
  struct Reset {
    const vector<int> &vs;
    vector<int> &index;
    ~Reset() {
      for (int v : vs)
        index[v] = -1;
    }
  } reset{vs, index};
  for (int k = 0; k < len; k++) {
    int a = vs[k];
    if (index[a] != -1)
      return 0;
    index[a] = k;
  }
  vector<Site> cost(len);
  for (int k = 0; k < len; k++) {
    int a = vs[k];
    for (int z = ptr[a]; z < ptr[a + 1]; z++) {
      auto [j, w] = edges[z];
      if (best[j] != best[a])
        w = -w;
      int l = index[j];
      if (l < 0)
        cost[k].ext += w;
      else if (l < k) {
        if (l == k - W)
          cost[k].up += w;
        else if (k % W && l == k - 1)
          cost[k].left += w;
        else
          return 0;
      }
    }
  }
  int L = 1 << W, H = L / 2;
  vector<int> d(L), e(L);
  vector<unsigned char> take(len * L);
  for (int k = 0; k < len; k++) {
    auto [ext, left, up] = cost[k];
    int tie = walk.draw() & 1;
    for (int tail = 0; tail < H; tail++) {
      int a = d[tail], b = d[tail + H];
      int pos = 2 * tail;
      e[pos] = max(a, b + up) + (tail & 1 ? left : 0);
      e[pos + 1] = max(a + up, b) + ext + (tail & 1 ? 0 : left);
      take[k * L + pos] = b + up + tie > a;
      take[k * L + pos + 1] = b + tie > a + up;
    }
    d.swap(e);
  }
  int mask = max_element(d.begin(), d.end()) - d.begin();
  int gain = d[mask];
  if (gain >= 0) {
    for (int k = len - 1; k >= 0; k--) {
      best[vs[k]] ^= mask & 1;
      mask = (mask >> 1) + H * take[k * L + mask];
    }
    high += gain;
  }
  return gain;
}
Random walk{0x77f632bc1ULL};
U strips = 0;
int strip_gain = 0;
void improve() {
  if (n < 16 || edges.size() > size_t(5) * n)
    return;
  vector<int> index(n, -1), vs;
  constexpr int W = 8;
  int cells = 0;
  for (int t = 0; t < 48 && cells < min(n, 2304); ++t) {
    int a = walk.draw() % n;
    if (width_at(a) != 4)
      continue;
    int b = edges[ptr[a] + walk.draw() % 4].j;
    int c = -1;
    for (int z = ptr[a]; z < ptr[a + 1]; z++) {
      int v = edges[z].j;
      if (v != b && corner(v, b, a) >= 0) {
        c = v;
        break;
      }
    }
    if (c < 0)
      continue;
    vs = {a, b};
    while (vs.size() < W) {
      int v = straight(vs[vs.size() - 2], vs.back());
      if (v < 0)
        break;
      vs.push_back(v);
    }
    if (vs.size() != W)
      continue;
    for (int r = 1; r < 64; r++) {
      int k = r * W;
      int v = r == 1 ? c : straight(vs[k - 2 * W], vs[k - W]);
      if (v < 0 || v == a || (r > 1 && straight(vs[k - W], v) == a))
        break;
      vs.push_back(v);
      for (int q = k + 1; q < k + W; q++) {
        int u = corner(vs[q - W], vs[q - 1], vs[q - W - 1]);
        if (u < 0)
          break;
        vs.push_back(u);
      }
      if (int(vs.size()) != k + W) {
        vs.resize(k);
        break;
      }
    }
    if (vs.size() >= W * 3) {
      strip_gain += patch(vs, W, index);
      ++strips;
      cells += vs.size();
    }
  }
}
