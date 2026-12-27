# Ridge · 固定因子，逐步更新线性项

安装后显式选择 [Pulse](flux_pulse.md) 的变体。它与黑箱采集器 fmqa_ridge 无关。沿用 [Flux](flux.md) 的限制及 Pulse 行模检查。CUDA 需要 SM80+。从源码根目录运行 python -I -m pytest tests/test_low_rank_ridge.py。step 替换整个 w，replace 按下标绝对覆盖，类型应与最近一次 w 相同。

```python
import torch
from torchising.low_rank_ridge import Ridge

rng = torch.Generator().manual_seed(18)
V = torch.randn(2, 8192, 16, generator=rng) / 4
w = torch.randn(2, 8192, generator=rng)
solver = Ridge(V, device="cpu", seed=5)  # 也可以指定 device="cuda"
first = solver.step(w, offset=1.)
next_result = solver.replace(torch.tensor([[3], [9]]), torch.tensor([[1.], [-1.]]))
print(next_result.best_solution.shape, next_result.best_energy)
```

最小化二元 FM，目标为当轮 offset + w·x + Σ(i<j) xᵢxⱼ vᵢ·vⱼ。每次给出完整 CPU 位串与 FP64 分数。offset 逐轮指定，默认零。每个对象只串行处理一条序列。更新失败后可重试。CPU 或无 Triton 使用 Torch 提案，启动与吞吐有别。新建 CUDA 对象及首个新形状可能有编译成本。

常规 FP32 输入用一次分块读取同时产生投影和曲率近似，原式对角和绝对质量另以 FP64 分块计算。对偶价格附近的平均绝对边距小于行均平方范数的 0.00035 倍时，全批沿各自首轮残差继续走两组不重叠列。选列代价为绝对边距加 0.008 或 0.08 倍列平方范数，后组偏向短向量。增量只用于提案。第一组原候选仍独立参加最终比较，补偿路径按估计累计收益提名一个挑战者。整行候选、上次位串、用户热启和零解均按当前原始系数全量重算，近并列或严重抵消沿用 Pulse 区间判别与整数回退。歧义超过工作上限会明确报错。高共模、尖峰、FP64 和过窄窗口沿用已有保护。固定大小局部 Gram 不随 N 平方增长。

这是启发式方法。浮点提案、GPU 归约和候选筛选会改变路径，单行可能退步。没有时间或全局最优保证。多次建模请复用同一对象，V 变化时新建。

For a synthetic CPU score replay see [lrcheck](../lrcheck/README.md).
