# 环形二次优化（独立可选模块）

将 ringopt 目录放入 Python 导入路径。在仓库根目录运行，要求 Python 3.10+、NumPy 1.24+。可选 Linux 本地加速只用于严格矩阵识别和单点下降。无编译器可略过第一行。

```sh
g++ -std=c++17 -O3 -shared -fPIC ringopt/core.cpp -o ringopt/core.so
python -m unittest ringopt.test_ring
python - <<'PY'
import numpy as np
from ringopt import PreparedRing
row = np.array([0., 1., -.25, 1.])
Q = np.triu(np.stack([np.roll(row,i) for i in range(len(row))]))
for solver in (PreparedRing(row, model="ising"),
               PreparedRing.from_matrix(Q, model="ising")):
    for x, score in solver.run():
        print(x, score)
        assert score == x @ Q @ x
PY
```

原式为 xᵀQx + field·sum(x) + offset，默认最小化，maximize=True 最大化。model="ising" 取 ±1，"qubo" 取 0/1。field 是统一实标量。默认 layout="upper" 仅读作上三角，每对一次，严格要求下三角为零。layout="full" 逐项计入双向项。row 是包括对角元在内的完整首行，必须有限、反射对称。矩阵模式逐行严格比较，包括对角。只支持长度 1 到 10⁶ 的 FP32/64 实数组，拒绝过大幅值、近似环和非均匀场。构造后保留首行快照，不要在构造过程中并发写入。

run(warm_start=None,modes=12,steps=128,pairs=8) 依次返回方波、占空比池、单点、双点四个检查点，后两项设零即略过。每次返回独立 int8 数组和浮点分数，按严格改进更新，平局保留早先解。每个调用独立，可在检查点停止，没有硬实时保证。

离散傅里叶模按目标方向排序。每个模仅取一个平移和镜像代表。周期 m 中宽 w 的连续相位窗与平移 r 的重叠损失为 min(w,m−w,r,m−r)。把耦合按折叠相移分桶，再对尾和累加，可线性扫描全部占空比。候选筛选用浮点 FFT，双点限于单翻成本最低的至多 96 个位置。入围者通过 FFT 自相关取最近整数，偏离大于 1/8 时报错，之后网格安全时直接点积，否则按二进制有理数累加，含常数前后均不以显示分数判断并列。FFT 取整有数值假设，不提供区间证明、全局最优或所有等价解。完整矩阵读取 Θ(N²)，直接核输入不能代替该准备成本，搜索额外空间按固定候选预算为 O(N)。

此目录仅随源码提供，不进入 torchising wheel，也不修改默认路由。只在自己控制的干净目录编译，导入时会加载同目录下自行构建的 core.so。换平台或工具链时使用无该文件的干净副本，重新启动 Python 即可使用 NumPy 路径。禁止使用 fast-math。若从包外使用，请把 ringopt 的父目录加入 Python 导入路径。非均匀场、非循环边界或近似对称的矩阵请使用一般稠密接口。为避免输入合并时静默舍入，传入原生 FP32/64 数组，避免掩码和混合类型列表。标量整数须能精确转成 binary64。所有系数、统一场和偏置的绝对值不得超过 10³⁰⁰ / N²。
