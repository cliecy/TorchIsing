# Edge · 固定因子下的可选残差补偿

显式入口，沿用仓库 MIT 许可和 [Flux 输入约束](flux.md)。安装后从源码根目录运行 `python -m pytest tests/test_low_rank_edge.py`。

```python
import torch
from torchising.low_rank_edge import Edge

g = torch.Generator().manual_seed(35)
v = torch.randn(2, 8192, 16, generator=g) / 4
w = torch.randn(2, 8192, generator=g)
job = Edge(v, device="cpu", seed=17)
first = job.step(w)
next_answer = job.replace(torch.tensor([[7], [3]]), torch.tensor([[0.1], [-0.2]]))
print(next_answer.best_energy, next_answer.solver_metadata["boundary"])
```

最小化 offset + Σ wᵢ xᵢ + Σᵢ<ⱼ vᵢ·vⱼ xᵢ xⱼ。每步可选 offset 和 warm_start，
串行使用，每条序列单独建一个对象。推荐在 CUDA SM80+ 对长序列试用
`device="cuda"`。若在意首次 Triton 编译，可传 `backend="torch"`，代价是减少
轨迹、不做强场重采样，续算通常更慢，仍有导入和设备初始化。

新建或刷新边界时，保留每条轨迹的投影残差 z = Vᵀx − y，其中 y 为对偶价格。
当批中某行的边界平均绝对边际低于因子均方模的 0.00035 倍，尝试第二组互斥
位置。按绝对边际加 0.008 倍行模平方选出低代价、步幅小的列。在每条轨迹上
分别按原符号开始带禁忌的联合搜索。令 δ 为第二组变化、m 为其边际，
对应的能量差是 mᵀδ + (‖z + Aᵀδ‖² − ‖z‖²)/2。因而可以逐轨迹比较，无需
生成 R 条全长位串。metadata 中该路径名为 compensate。

强场的新建或大幅变化且仍有较大残差时，在同一支撑上收窄温度重新采样
（resample）。其余用单组轨迹（single）。复用旧边界、双精度中心校正、
无法容纳两个窗口时直接用旧舍入（flux）。批内共享一次路由，只保留第二组
的最佳提案。将其与第一组、零解、前解、可选热启动一起按本轮原始系数验分后
逐行取优。额外暂存提案在异常时也会释放。

这是优化启发式，没有全局证明或实时保证。局部支撑至多两组，每组 ≤512，
无需 N×N 展开。初次编译、额外候选的内存及完整回验都可能增加开销。
Edge 仍沿用 Flux 的精确回退上限，过度消去可能抛出 ValueError。

短时限下，额外搜索可能导致整批超时。放宽时限后，更多候选才可能转化为质量收益。
尤其在仅六步且线性项跳变大的序列上，额外开销可能使 Edge 落后于 Flux。
请分别记录冷建首答和预热后的复用延迟，并在相同截止时间比较。端到端应含输入、
构造或更新、同步、返回与外部验分，单独的求解时钟不能替代它。迟到的解不算及时交付。
