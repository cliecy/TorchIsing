# Azimuth · 低秩二元最小化

适用于主机上的中等规模输入。显式调用，不改变推荐器或默认策略。一次调用只用 CPU。长会话可以把第二轮起的受限搜索交给 CUDA，使用普通 PyTorch 算子，无需安装 Triton 或编译本模块内核。

```python
import torch
from torchising.low_rank_azimuth import PreparedAzimuth, solve_low_rank_azimuth

g = torch.Generator().manual_seed(42)
V = torch.randn(4, 1536, 24, generator=g) / 24**0.5
w = torch.randn(4, 1536, generator=g)
once = solve_low_rank_azimuth(V, w, seed=13)
print(once.best_energy)
problem = PreparedAzimuth(V, w, seed=13, refine_device="cpu")  # 可改为 "cuda"
for result in problem.run(3):
    print(result.best_solution.shape, result.best_energy, result.solver_metadata)
```

最小化 `offset + sum_i w_i x_i + sum_{i<j} <V_i,V_j> x_i x_j`，每位为 0 或 1。V 形状 [N,K] 或 [B,N,K]，w 形状去掉最后一维，系数使用主机 float32/64 NumPy 数组或 CPU 张量。offset 默认为 0，可用实数标量或按批的浮点向量。warm_start 是与 w 同形状的二元主机数组或张量。B≤16，32≤N≤8192，1≤K≤64，总因子数值个数不超过 2²²。系数须有限，因子绝对值不超过 4096，线性项绝对值不超过 2²⁴，每批成员的平均因子行范数平方为零或在 [1e−10,1e6] 内。

每个对象快照一批输入，绑定一个非负 63 位种子，串行调用 step() 或 run(rounds)。返回 Answer，含 CPU uint8 位串、CPU FP64 得分、元数据、用时。单次入口含构造，对象 step 单独计时，构造见 setup_seconds。续算保留各行历史最好解，使用 CUDA 时只传局部因子、候选和残差，第二轮才初始化 CUDA。首次进程导入、设备初始化和外部验算成本需由调用者另计。指定的 CUDA 不可用时，续算会报错。

设 cᵢ=wᵢ−‖Vᵢ‖²/2。以半满投影为中心，降温求解平滑对偶，保留非光滑下界较高的价格 y。按 c+Vy 符号舍入后，只对投影残差偏大的批成员扫描阈值，并记录 prefix_rows。后续只在低绝对边际的子集上，交替从历史解和舍入解出发，进行多起点单翻转和补偿翻转，保留访问过的最好前缀。搜索可暂时变差。最终按原始系数重排，考虑全零、全一及热启动，偏置最后加入。遇到严重抵消或名次不清可能触发整数复核，超过验证工作区时抛错。搜索近似使用 FP32 曲率，CUDA 局部步也使用 FP32，无全局最优保证。弱场、强相关、巨大偏移及首解质量需要按实际数据评估。
