# 整数 QUBO 先分块、再补证

这是源码示例，保留原包默认行为。在有项目依赖、NumPy 和 NetworkX 的环境里，从源码根目录运行。只走分块时不需要编译。补证及其回验使用仓库已有的 [CPU 工具](../tools/cube/README.md)，以下命令适用于 Linux 和支持 C++17、__builtin_ctz 的 GCC。

```sh
python -m examples.qubo_proof
g++ -std=c++17 -O3 -fPIC -shared tools/cube/exact.cpp -o tools/cube/core.so
python -m pytest -q tests/test_qubo_proof.py
```

下面的例子最小化 (Σ xᵢ)² − 17，归约后是 22 点完全图。

```python
from itertools import combinations
from examples.qubo_proof import solve, verify

q = dict(indices=tuple(zip(*combinations(range(21), 2))),
         values=[2]*210, linear=[1]*21, offset=-17, maximize=False)
answer = solve(**q)
print(answer.route, answer.value, list(answer.bits))  # cube, -17, 全零
# 接收方用自己的原始 q 重新建模、回放 answer.proof 并核对原式
value, bits = verify(answer, **q)
```

目标为 offset + Σ bᵢxᵢ + Σ cᵢⱼxᵢxⱼ。默认最小化，最大化传 maximize=True。端点对用元组或列表，向量使用一维整数数组、列表、元组或 range。支持孤点、自环和重边。返回原式整数值和每点一字节的解。底层证书针对两倍目标，见[锚点归约](cut_blocks.md)。验证检查证明、方向、偏置、位串及原式分数，不重跑路线选择，不认证发送者。勿载入不可信 pickle。
只在可信源码目录中使用自己编译的 core.so。验证端按固定模块路径加载该库，证书不能指定库路径。示例不随 wheel 安装。

- 首先按分块法求解。仅在该求解调用抛出 BlockLimit 时尝试 cube。归约、合并重边并去掉自环与抵消项后，每个双连通块最多 30 点，块内出现的锚点和割点都计入。任何一块超限就拒绝整张图。两路均超限会抛出异常。缺失 core.so 时，需调用原生代码的补证或验证抛 OSError。非法输入、内存异常、程序错误和回验失败均直接传播。
- 原变量至多 2047，加锚点后全图至多 2048 点，含常数的系数绝对值和至多 2^48，归约后至多 20000 行。分块宽度上限 18，选序扫描 600 万，消息 400 万项，加权工作 8000 万，每桶数组载荷估计上限 48 MiB。cube 的所有块共享预算，证明树总长至多 500000 字节，节点与叶赋值合计至多 800 万。均不保证实时期限，载荷上限也不是进程内存上限。
- 快照和每次锚点归约均需与输入规模成正比的工作与空间。切换时已消耗的分块工作不退还，补证重新建模。超过 29 个原变量时，求解端和接收端各自从原输入额外预检分区，增加一次归约和图遍历。分区不取自证书。solve 包含一次完整回验，接收方 verify 再独立回验一次。分块回验重建消元表，cube 回验逐节点扫描块内边、检查剪枝并穷举叶内赋值。只需编译一次，没有新增编译目标。

## 多个块共享锚点

编译后从源码根目录运行下例。两组变量的目标为各组已选个数的平方之和减 17。
42 个变量加一个锚点，形成两个共享锚点的 22 点块。第二次改成单组 30 个变量，
加锚点后形成 31 点块，超出补证范围。上限适用于 cube，分块法本身仍可处理更大的低宽度块。

```python
from itertools import combinations
from examples.qubo_proof import solve, verify, BlockLimit

def squares(groups):
    edges = [e for group in groups for e in combinations(group, 2)]
    return dict(indices=tuple(zip(*edges)), values=[2] * len(edges),
                linear=[1] * sum(map(len, groups)), offset=-17)

q = squares([range(21), range(21, 42)])
a = solve(**q)
assert a.route == "cube" and verify(a, **q) == (-17, bytes(42))
try:
    solve(**squares([range(30)]))
except BlockLimit:
    print("单块超限，未获证")
else:
    raise AssertionError("expected a refusal")
```
