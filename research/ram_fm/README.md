# 主存中的单行二元 FM 最小化

从本项目源码根目录编译，需 Linux、GCC C++17 和 NumPy。使用本机指令，换机器重新编译。只开 SIMD，不开 OpenMP 线程。无需安装扩展，未生成库时调用会报 OSError。

```sh
g++ -std=c++17 -O3 -march=native -ffp-contract=off -fno-fast-math -fopenmp-simd -fPIC -shared research/ram_fm/kernel.cpp -o research/ram_fm/kernel.so
python -m pytest -q research/ram_fm/test_api.py
python - <<'PY'
import numpy as np
from research.ram_fm.api import solve
rng = np.random.default_rng(876421)
v = rng.normal(size=(1003, 7)).astype('f') / 4
w = rng.normal(size=len(v)).astype('f')
value, bits = solve(v, w, offset=.25)
x = bits.astype(float)
z = v * x[:,None]
check = x @ w + (z[1:] * z[:-1].cumsum(0)).sum() + .25
assert np.isclose(value, check, rtol=1e-11, atol=1e-9)
print(value, bits.shape)
PY
```

目标为 offset + w·x + Σᵢ<ⱼ xᵢxⱼ(vᵢ·vⱼ)。v 和 w 为主机 FP32 NumPy 数组，形状 (n,k) 和 (n,)，n 在 1 至 1048576，k 在 1 至 64，无对齐倍数要求。必要时复制到对齐行优先数组，调用中不得改写输入。系数有限，行平方范数至多 2²⁰，线性绝对值至多 2¹⁸，偏置绝对值至多 10¹²。seed 为 Python int，范围 [0,2³²)。返回 Python float 和独立 uint8 数组。仅调用 Python API，裸指针不作安全边界。

复用同仓 cold_fm 的 Row 核与系数检查，编译时重命名原命令行入口，不调用文件接口。n≤16 用原小图枚举，较大时从头建模、定价、做 72 条轨迹，再回到价格符号解，取至多 48 个绝对边际最小的位置，另补至多 96 个按绝对边际加 0.01 倍行平方范数排序的位置，用另一随机流做 64 条轨迹。短向量翻转的二次代价小，有机会抵消投影残差。另取半和价格符号解，以增量投影做两遍坐标下降，用于弥补因子近共线时定价失衡。各候选都用原始前缀内积 FP64 重算，连同空解及最优单点择优。秩 16 用相同公式的编译期循环，其余走动态秩。仅缓存动态库符号，不缓存输入、价格或解。

输入空间 O(nk)，额外工作包括必要的连续副本、线性向量、排序和固定上限局部 Gram，无全量 n×n 矩阵。启发式，无最优或硬截止承诺，强相关、普通场和极端消去可能影响排序或外验误差。特别是偏置远大于目标差时，建议另以零偏置求解并保存去偏置值。外部核对失败应拒用。

## 使用边界

这是仅随源码检出的研究工具，不进入项目 wheel 或 sdist，也不改变默认求解器。
在可信源码目录和独立 Python 环境里安装 `python -m pip install numpy pytest`，
保留相邻的 `research/cold_fm` 源码，再按上方命令手工构建。仅导入模块不会编译或加载库。
首次求解从 api.py 所在目录加载常规文件 kernel.so，拒绝符号链接。重新编译后请重启 Python。

允许只读输入、负步长、广播和 v 与 w 共享存储。非连续或未对齐的副本计入调用成本。
复制前检查 NumPy 视图可追溯的底层数组地址范围。调用者须保证底层缓冲区真实有效且
在整个调用中保持存活和不变，不能用伪造的指针、无效映射或不受信任的数组描述符。
仅接受单行，不同秩、规模或数据分布上可能没有收益。
