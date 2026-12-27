# Pulse · 固定因子上的选择性补偿

显式选择 [Flux](flux.md) 与 [Edge](flux_edge.md) 的衍生策略，沿用项目 MIT 许可。CPU 只需 PyTorch。CUDA 需要 SM80+，
可用 Triton 时默认编译局部搜索与投影。指定 `backend="torch"` 可避开这些编译，
但仍有导入与设备初始化开销。旧入口默认行为不变。

```python
import torch
from torchising.low_rank_pulse import Pulse

g = torch.Generator().manual_seed(2027)
v = torch.randn(2, 8192, 16, generator=g) / 4
w = torch.randn(2, 8192, generator=g)
job = Pulse(v, device="cpu", seed=35)
a = job.step(w, offset=2.0)
b = job.replace(torch.tensor([[0], [2]]), torch.tensor([[0.03], [0.1]]))
print(b.best_energy, b.best_solution.shape, b.solver_metadata["boundary"])
```

输入、偏置、逐次绝对覆盖、可选 warm_start 和资源上限沿用 Flux。每条序列
独立新建，单流串行调用，返回完整 CPU 位串。计算
Σ wᵢ xᵢ + Σᵢ<ⱼ (vᵢ·vⱼ) xᵢ xⱼ + offset。每步只使用当下和此前的输入。

* 初始化时按 1024 行切分高瘦矩阵的 Gram 乘法，最后累加小矩阵。仅影响
  CUDA 提案的舍入顺序。核接收运行时的候选数，首次带前解无需为新数量专门编译。
  设备、列数、数据类型或首次走不同搜索分支仍可能触发编译。
* 缓存半满价格场，并在短刷新从同一价格对象起步时复用已提交的场。
  每批只要有一行的边界平均绝对边际小于本行均方模的 0.00035 倍，就在
  新建或刷新时尝试 Edge 的第二组互斥列，限 32 步。严重消去和旧支撑复用仍走
  Flux，强场直接走原始短名单，不做 Edge 的第二次重采样。第二组也须单独验分。
  路由由批内共享，混合批仍可能为少数行支付额外成本。
* 对原始 FP64 验分中近并列的位串，若绝对能量无需精确回退，则尝试证明
  估计赢家严格优于其余可能获胜者。令 d=x−y，h=Vᵀd，z=Vᵀy，
  两倍差为 2wᵀd−Σ dᵢ‖vᵢ‖²+hᵀ(2z+h)。只收集 d 支撑上最多 8192 个因子
  元素，用共同二进制分母做整数运算。每个 z 分量误差上界取
  8 × 2⁻⁵² × (块宽+块数+4) × max(1, 列绝对和向量的二范数)。
  位为 0 或 1，乘法可精确表示，块内及块间归约路径的加法次数不超过括号内的数。
  在 Flux 输入规模下，标准 binary64 逐次舍入界 γₗ=l·2⁻⁵³/(1−l·2⁻⁵³)
  远小于上述系数，正项质量估计的至多 2²⁰ 次归约相对误差也远小于一半；
  质量低于 1 时的绝对下限覆盖次正规舍入误差。区间半径为 2‖h‖₁ 乘此界。
  只在下界严格为正时剔除对手。不能判定、绝对值风险、严重偏置消去等仍用
  原整数验分，真并列按原池次序选取。保持标准浮点环境，不启用冲零或低精度归约。

无实时、跨平台位级一致或全局最优保证。大范围真并列仍可能触发高代价的
整数回退，超出 Flux 的 800 万选中因子元素预算会抛出 ValueError。
单条序列不保存所有历史解。测试命令如下。

```bash
python -m pytest -q tests/test_low_rank_{flux,edge,pulse}.py tests/test_flux_{difference,stream}.py
```

从源码根目录用 Bash 运行上述测试，需安装 test extra。仅 Pulse 启用差值证书和分块路径。
证书确认顺序时仍报告普通 FP64 分数，末位可能与整池精算不同。Flux 和 Edge
保留原排序与核。端到端请另计初始化、所有更新、同步和独立原式复核，
勿用单次热更新代替冷启动。短序列或频繁跳变可能无法摊销初始化。

Pulse 在继承 Flux 的 FP32 初筛后，还会在行模平方接近上限时按原系数精算，
例如 (1024, 2⁻²⁰) 会被拒绝。大量卡在边界的行会增加构建成本。
