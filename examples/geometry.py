"""二维二进制最大化：一次建路径，多次查值，按需展开并复核。"""
from fractions import Fraction

from torchising.low_rank_geometry import (
    prepare_geometry, verify_geometry, verify_geometry_batch,
)

V = [[1, 0], [0, 2]]
c, d, offset = (0, 0), (1, 0), -1
path = prepare_geometry(V, c, d, offset=offset)
assert verify_geometry(V, c, d, path, offset=offset)

ticks = [0, -1, -2, -1]  # 分母为 2，含重复交界点
batch = path.query(ticks, denominator=2)
bits = path.decode(batch.ids)
assert verify_geometry_batch(
    V, c, d, path, ticks, batch, denominator=2, offset=offset, bits=bits
)
for t, num, x in zip(ticks, batch.numerators, bits):
    print(Fraction(t, 2), Fraction(int(num), batch.denominator), x.tolist())
