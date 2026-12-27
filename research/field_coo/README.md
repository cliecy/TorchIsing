# Field · 单线程整数 QUBO 启发式

独立目录，需 NumPy、Python 3.10+ 和 Linux C++17 编译器（32 位 int）。
仅供研究，遵循仓库 [MIT 许可](../../LICENSE)。使用可信的独立源码副本，从仓库根运行，动态库在首次调用时加载，缺库抛 OSError，无自动回退。

```sh
python -m pip install numpy pytest
g++ -O3 -std=c++17 -shared -fPIC research/field_coo/field.cpp -o research/field_coo/kernel.so
python - <<'PY'
from research.field_coo.field import Field
import numpy as np
i,j,w,b=map(np.array,([0,1,2],[1,2,0],[5,-3,1],[-4,2,-1]))
for maximize, offset in [(False, 7), (True, -7)]:
    model = Field((i, j), w, linear=b, offset=offset, maximize=maximize)
    choose = max if maximize else min
    v, x = choose((model.step(s) for s in range(5)), key=lambda r: r[0])
    assert x.shape == b.shape and np.isin(x, [0, 1]).all()
    assert v == offset + int(b @ x) + int(w @ (x[i] * x[j]))
    print(maximize, v, x)
PY
python -m pytest -q research/field_coo
g++ -std=c++17 -O1 -fsanitize=undefined -fno-sanitize-recover=all research/field_coo/check.cpp -o ./check-field && ./check-field
```

求 offset + Σ bᵢxᵢ + Σ wᵢⱼxᵢxⱼ，x 为 0/1。零基一维 NumPy 整数数组，每行计一次，
反向与重复项相加，自环并入线性项。1–1024 位，至多 524288 行，原始线性与边权绝对值总和
≤2²⁸，Python int 偏置绝对值 ≤2⁶²，maximize 为 bool。初始化持有副本，模型不可复制，
原始缓冲在构造期间不可并发修改，C 入口仅供受检 Python 调用。

step(seed, steps=16*n, pairs=4) 返回 Python int 原值和独立 uint8 向量。
每次从随机位串出发，保留全零基准，严格改善才替换，调用间不共享解。seed 为 0 到 2⁶⁴−1 的
Python int，步数 0–16384，二翻轮数 0–16。相同输入和种子可重放，不保证最优或硬截止。
多次调用由使用者按方向保留最佳，截止必须包括返回、验分和打包。

内部统一最大化，dᵢ=1−2xᵢ，单翻收益 gᵢ=dᵢ(bᵢ+Σ wᵢⱼxⱼ)。翻 i 后对 j≠i
加 dᵢdⱼwᵢⱼ，自身取反。禁忌期随停滞增加，打破纪录允许提前解禁。
回到最佳后同时检查单翻和 gᵢ+gⱼ+dᵢdⱼwᵢⱼ，只有严格改善才动作。
单项与原值受总量约束，二翻中间和不超过三倍总量，偏置留在 Python。
构造 O(m+n²)，矩阵最多 4 MiB，另有输入暂存。每步调用 O(n²+n·steps+n²·pairs)。
面向中小型高密度输入，超大稀疏图应使用专用稀疏方法。无需因子或锚点，未更改主包。

## 使用边界

本目录不随 wheel 安装。只加载自己在可信目录编译的同目录普通文件，换库后重启进程。
运行模型只依赖 NumPy，pytest 仅用于测试。最后一条命令另编译小图穷举检查，
逐状态核对原式、单翻和双翻增益，不参与求解。

COO 只描述输入。内部仍存稠密矩阵，稀疏或度分布不均时可能落后于专用稀疏算法。
全零起点的原值为偏置，平分保留先前最佳。单翻从随机起点循环扫描，平分取先遇到者。
整数数组不接受浮点、布尔或越界值。总量在合并重复边之前检查，不能用相消绕过。
调用前保证数组为合法可读缓冲区，返回位串可自行修改。验证任意合法输入时，
可用 Python int 逐项累加，避免用原数组的窄整数类型求和。

步数是工作量上限。冷进程包含启动、导入、首次加载、输入校验与建模，
另列手动编译成本。每次返回后仍需 O(m+n) 原式验分和输出，超时结果保留作诊断，
不计按时交付。异常、未返回或验分不符均无有效交付。该搜索不提供最优性证书。
