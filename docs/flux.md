# Flux · 固定因子、变化线性项的二元最小化

显式调用。默认设备为 CUDA，需要 SM80+，可用时自动选择 Triton。backend="torch" 可避免 Triton 首次编译。

```python
import torch
from torchising.low_rank_flux import Flux

g = torch.Generator().manual_seed(876)
v = torch.randn(2, 8192, 8, generator=g) / 8**0.5
w = torch.randn(2, 8192, generator=g)
run = Flux(v, device="cpu", seed=9)
first = run.step(w)
second = run.step(w + 0.001, offset=3.0, warm_start=first.best_solution)
last = run.replace(
    torch.tensor([[7, 10], [0, 9]]),
    torch.tensor([[0.0, -2.0], [1.0, -0.5]]),
    offset=3.0,
)
print(last.best_solution.shape, last.best_energy, last.solver_metadata)
```

目标为 offset + Σ wᵢxᵢ + Σᵢ<ⱼ xᵢxⱼ vᵢ·vⱼ，x 为 0/1。
V 形状 [N,K] 或 [B,N,K]，w 和可选热启动形状与 V 去掉最后一维相同。
V、w 为稠密 float32/64 张量。512 ≤ N ≤ 1048576，B、K 各不超过 32，
BNK ≤ 2²⁶。行模平方上限 2²⁰，|w| 上限 2¹⁸。offset 每轮另给标量或与批维匹配的浮点张量。
每个对象只用于一条序列，串行调用，同一设备流。首次调用 step 后才可 replace。
替换位置为零起始、每行互异的 int32 或 int64，下标和新值形状 [L] 或 [B,L]，
值与最近一次 w 同类型，按绝对值覆盖。所有输入独立快照，失败不提交新状态。
每次返回完整 CPU uint8 位串和 FP64 能量。固定环境与种子可复验，跨平台轨迹可能不同。

## 原理与限制

令 cᵢ=wᵢ−‖vᵢ‖²/2。任意价格 y 下，去掉常数后的目标可写成
‖Vᵀx−y‖²/2 + Σ(cᵢ+vᵢ·y)xᵢ − ‖y‖²/2。
近似求解平滑对偶，用协方差谱预调节。若大线性项主要被半满投影抵消，
按剩余场强降温，严重消去时围绕大价格只迭代修正量。
每行保留 256 个最小绝对边际（K>12 且 N≥4096 时为 512 个），缓存其局部 Gram 和其余位置的 FP64 投影。
对小替换只把变号的外部行增量加回，过大投影变化转入全局检查。
小密集扰动在外部符号不变时可复用，连续复用最多三次。其他轮按变号量与扰动
热校正或重建。任一行触发重建会影响整批。metadata.mode 显示 patch、reuse、refresh 或 build。

多尺度随机舍入后做带短期禁忌的单翻转，允许暂时变差。
每次只增量更新局部梯度，在八条短名单轨迹中用 FP64 局部残差选一条提案。
完整提案与零解、前解及用户热启动均按本轮原式独立重新评分，最后加偏置。
较高秩缓存复用时，以外部投影和边界软选择之和估计失衡，按局部曲率修正舍入价格。
下一轮沿用原全局价格，避免局部误差递推。连续替换的投影变动超过收紧阈值会转全量检查。
极端行模还加入线性项的符号解。提案使用 FP32，筛选没有安全固定证明，可能错过更好解。
用分块 FP64 投影和原始对角修正验分。大共模场用中心投影消去共同项后排序。
当保守误差估计显示名次不清或存在严重消去，按输入的实际二进制值用整数重算，
最多处理 800 万个需重算的已选因子元素，超限会抛错。误差筛选不是最优性证书。
大跳变、近共线和小问题未必有收益。冷启动包含 CUDA 和 Triton 首编译。
常驻空间 O(BNK + B·M² + B·M·R)，M≤512，R≤1024，没有 N×N 展开。即使稀疏替换也有完整评分及返回的成本。

另见 [Pulse 选择性补偿](flux_pulse.md)。
