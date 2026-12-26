# Meridian · 低秩二元最小化的分段入口

```python
import torch
from torchising.low_rank_meridian import PreparedMeridian

g = torch.Generator().manual_seed(42)
v = torch.randn(8, 1536, 24, generator=g) / 24**0.5
w = torch.randn(8, 1536, generator=g)
job = PreparedMeridian(v, w, seed=42, device="cpu")
early = job.step()                      # 纯主机首答
print(early.best_energy)
for answer in job.run(3):               # 在同一设备继续三轮
    print(answer.best_energy, answer.solver_metadata)
```

仅用 CPU 时指定 `device="cpu"`。若能提前准备 CUDA 且希望从第一轮就用双翻转，可用 `PreparedMeridian(v, w, first="cuda")`。这会在构造时上传静态模型。首次 GPU 搜索仍需即时编译，需要支持 Triton 的 NVIDIA SM80+ 环境。默认 `first="cpu", device="cuda"` 将设备初始化和编译推迟至首次续算。设备不可用时对应步骤报错，没有静默切换。用调用方墙钟衡量时需计入构造、首次编译、传输和外部核验，单步不可抢占。

输入和目标同 [Azimuth](azimuth.md)。仅主机 float32 或 float64 的 NumPy 数组或 CPU 张量，最小化 `offset + w·x + sum_{i<j} <V_i,V_j> x_i x_j`，位串取 0 或 1。V 为 [N,K] 或 [B,N,K]，w 去掉最后一维。CUDA 模式 N 至少 256，纯主机至少 32。其余系数、批量、秩、偏置和 warm_start 约束沿用 Azimuth。输出为 Answer，含 CPU uint8 位串、FP64 得分与单步时间，构造时间单列在 setup_seconds。

每个对象只用于一次串行求解。构造时复制输入，绑定目标、种子与可选初始位串。后续修改输入或返回位串不影响本次运行，更新系数需新建对象。对象间不共享指针缓存。

主机初答复用 Azimuth 平滑对偶和低边际子集，14 个起点各 11 步。纯主机后续使用 Azimuth 的扩大搜索。CUDA 搜索在 256 个位置同时围绕对偶解和已知优解重启，交替优先纳入分歧位置。两组各 512 条轨迹，混合随机舍入、互补随机数和双亲交叉。每轮用四个不同位置组的优先变量分别寻找搭档，比较单翻转和联合翻转，保留 36 步内的最好前缀。两组各取两个候选，仅回传局部索引和候选位，主机在原式上与已有解一起重排。近似搜索采用 FP32，最终排名和常数修正沿用 Azimuth 的 FP64 与歧义检查。没有全局最优或固定时间保证。

此模块依赖同树的 low_rank_azimuth 和 verification，独立于 Axis。旧入口及推荐默认值保持原状。
