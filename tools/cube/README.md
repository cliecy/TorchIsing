# 有界稠密块求证

仅供显式单线程 CPU 调用。不改变现有路由。依赖本仓库的 torchising/cut_blocks.py、examples/qubo_blocks.py、NumPy 与 NetworkX，需支持 __builtin_ctz 的 GCC 或 Clang。仓库根目录执行：

```sh
g++ -std=c++17 -O3 -fPIC -shared tools/cube/exact.cpp -o tools/cube/core.so
python -m pytest -q tools/cube/test_exact.py
python - <<'PY'
from tools.cube.exact import solve, verify, solve_qubo, verify_qubo
from itertools import combinations
ij = tuple(zip(*combinations(range(22),2)))
args = (22, ij, [1,-3,7]*77)
p = solve(*args)
print(verify(p,*args),list(p.bits))
q = dict(indices=([0,1],[1,2]),values=[-7,4],linear=[1,1,-3],offset=2)
print(verify_qubo(solve_qubo(**q),**q))
PY
```

输入与 docs/cut_blocks.md 一致，端点对用二元组或列表，各向量用一维整数数组、列表、元组或 range。0 至 2048 点、20000 原边、偏置及原边绝对值和不超过 2^50。平行与反向相加，自环及抵消忽略，原式仍逐条验分。默认最大割，最小化取负。QUBO 默认最小化，原质量不超过 2^48，增加一锚后仍须满足各限制。其证明绑定到归约后的两倍目标，verify_qubo 返回原式分数与解。

按边双连通块拆分，每块至多 30 点，互补对称固定一位，按绝对权度递减，优先决定相互影响大的位。关节点处整体翻转对齐。跨块重建和证明依据同 cut_blocks。每块的证明为 4 字节小端长度及先序字节树。0 表示固定边贡献加逐点最优外场加剩余正边之和不超过证人。1 表示剩余不超过六位，预存内部割值，用 Gray 码每次只改单个场项。2/3 依次访问两支，低位是先访问的值。4/5 只走优势支，须严格证明其外场优势大于所有剩余邻边绝对值和。深度最多 30。所有算术以整数完成，各边只计一次，int64 足够。验证器直接扫边重建条件场和界，普通二进制枚举叶内全部赋值，检查各块原式证人达到界并且树恰好耗尽。哈希检测误改，不认证来源。等价最优证人重新生成绑定后仍可有效。

证明树总长至多 500000 字节，节点加叶赋值至多 800 万，可用 limit 调低生成上限。每块只需至多 30×30 矩阵、64 项表和有界栈。超过上限抛 BlockLimit，没有中途最优声明或硬实时保证。拒证可用原分块法另试。非可信输入仅使用 Python 接口，不直接调用裸指针；不要反序列化不可信 pickle。
