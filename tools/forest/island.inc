// Short reheats retain a private state per island. Large fan-out spins
// are pinned in distinct orientations to avoid freezing the same basin.
struct Island {
  Bits bits;
  int value = INT32_MIN;
};
Island pool[8];
vector<int> pins;
Random migrate{0x739a35121ULL};
U turn = 0, tick = 0;
bool active = false;
bool schedule() {
  if (tick++ == 0) {
    if (n + edges.size() / 12 > 3200000 / 256)
      return false;
    int large = 0, total = 0;
    for (int a = 0; a < n; a++)
      if (width_at(a) > max(16., sqrt(double(edges.size())))) {
        ++large;
        total += width_at(a);
      }
    active = large >= 2 && large <= 4 && total * 10 >= int(edges.size());
  }
  return active && (tick <= 8 || tick % 3 == 0);
}
void island() {
  if (!n)
    return;
  if (!turn) {
    for (int a = 0; a < n; a++)
      if (width_at(a) > max(16., sqrt(double(edges.size()))))
        pins.push_back(a);
    sort(pins.begin(), pins.end(),
         [&](int a, int b) { return width_at(a) > width_at(b); });
  }
  int id = turn++ % 8;
  auto &p = pool[id];
  Bits y = p.bits.empty() ? (guide.empty() ? best : guide) : p.bits;
  Bits lock(n);
  for (int i = 0; i < int(pins.size()); ++i) {
    y[pins[i]] = (id >> i) & 1;
    lock[pins[i]] = 1;
  }
  vector<int> field(n);
  int val = 0;
  for (int a = 0; a < n; ++a)
    for (int z = ptr[a]; z < ptr[a + 1]; ++z) {
      auto [b, w] = edges[z];
      field[a] += (1 - 2 * y[b]) * w;
      if (y[a] != y[b] && a < b)
        val += w;
    }
  double start = p.bits.empty() ? .42 : (id & 1 ? .24 : .15);
  for (int t = 0; t < 256; t++) {
    double temp = scale * start * (1 - t / 256.);
    U table[65] = {};
    for (int d = 1; d <= 64 && temp > 0; d++) {
      table[d] = U(exp(-d / temp) * 4294967296.);
      if (!table[d])
        break;
    }
    for (int a = 0; a < n; a++) {
      if (lock[a])
        continue;
      int delta = 1 - 2 * y[a], g = delta * field[a];
      if (g < 0 && (migrate.draw() >> 32) >=
                       (g >= -64 ? table[-g] : U(exp(g / temp) * 4294967296.)))
        continue;
      val += g;
      y[a] ^= 1;
      for (int z = ptr[a]; z < ptr[a + 1]; ++z)
        field[edges[z].j] -= 2 * delta * edges[z].w;
    }
    if (val > p.value) {
      p.bits = y;
      p.value = val;
    }
  }
  if (p.value > high) {
    high = p.value;
    best = p.bits;
  } else {
    Bits child(n);
    int gain = fuse(best, p.bits, child, true);
    if (gain) {
      high += gain;
      best.swap(child);
    }
  }
}
