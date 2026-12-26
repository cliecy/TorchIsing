# PreparedAxis

显式调用，适用于近相关因子和反向行。CPU 使用 NumPy 和 PyTorch。首次调用可能超过 100 ms，复用不能保证改善。

```python
from torchising.low_rank_axis import PreparedAxis
import numpy as np

g = np.random.default_rng(33)
V = g.normal(size=(2, 1536, 24)) / 24**0.5
V[:, :, 4] = V[:, :, 0] - .55 * V[:, :, 1] + 1e-4 * V[:, :, 4]
w = .5 * ((V*V).sum(2) - (V @ V.sum(1)[:, :, None])[:, :, 0])
w += .005 * g.normal(size=w.shape)
job = PreparedAxis(V, w, seed=17, offset=np.array([1., -3.]), device="cpu")
first = job.step()
print(first.best_solution.shape, first.best_energy, first.solver_metadata)
second = job.step()
```

传 device="cuda" 启用 GPU，主搜索需要 SM80+ 和 Triton。V 为 [N,K] 或 [B,N,K]，w 与可选 warm_start 为 V.shape[:-1]，偏置为标量或 [B]。使用稠密的 NumPy 数组或 Torch 张量，建议 float32 或 float64，热启动仅接受 0/1。对象持有私有快照，同一输入串行调用，独立试验新建。每轮输出整批 CPU 位串和含偏置 FP64 分数，保留上轮解、用户初值、全零、全一参与竞争。构造时间另列，外部计时应从构造前开始，直到结果可核验。

支持 B≤16、N≤8192、K≤64。主算法限 N≥512、K≤48 的最小化，常规量级且不过度离散。过小或不安全的模型、最大化走原版 solve 后与已有候选复比，满足工作区的 N≤10 直接穷举。非法输入、数值异常、超限精算、设备或内存不可用可能报错。不同设备和数学选项下结果可变。
