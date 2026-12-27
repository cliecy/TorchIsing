# TorchIsing 快速开始

[合成配对自验与七项扩展检查](docs/paired.md) · [可选外部积分器诊断](sbcheck/README.md)

在当前源码根目录使用 Python 3.10 以上版本，建议 3.12。以下命令适用于 Linux 或 macOS。用新环境避免同名旧版覆盖本次安装。

```sh
python3 -m venv .env
. .env/bin/activate
python -m pip install .
python -I examples/frontier_start.py
python -I examples/frontier_tasks.py
```

第一例用 CPU 求解低秩模型和二元矩阵，代回原式检查，QUBO 得分应为 −2。第二例演示真实黑盒回调、低秩界和稀疏 COO。无需下载题库。安装依赖 PyTorch ≥2.3 和 NumPy ≥1.24。建议先安装适合目标平台的 PyTorch。

| 输入 | 建议入口 |
| --- | --- |
| 稠密 Q | 原有 torchising.solve，或显式使用 torchising.recommend.solve(Q=Q, device="cpu") |
| 低秩 V、线性项 w | 固定输入复用 PreparedPortfolio，换系数后重建，不要原地改输入 |
| 稀疏边 | [稀疏示例](examples/sparse_routes.py)，每条边计一次 |
| 需要最优性证明 | 验证低秩界后检查是否闭合。[二维几何路径](docs/low_rank_geometry.md) 仅适用特定最大化目标 |
| 黑盒 | [优化示例](examples/frontier_tasks.py) 中替换 observe，按真实调用计费 |

旧入口不自动启用新策略。稀疏接口加强整数与偏置检查，强相消时得分及排序可能变化。
启发式不保证最优。预算控制搜索投入，不能保证准时。比较时计入构建、同步与原式验分，超时另记。病态输入及近并列请独立高精度复核。

原生扩展需要 Python 开发头和 C/C++ 编译器。缺少扩展时部分搜索回退，原生稀疏续算和带边流求解不可用。CUDA 另需匹配驱动和 PyTorch，部分算法要求 Triton 和 SM80+。CUDA 12 稀疏 GPU 可选依赖用 `python -m pip install '.[sparse-gpu]'`。详见[选型说明](docs/integration.md)。

稠密续算示例 `python -I examples/dense_checkpoints.py` 会在 CPU 上按原式验分。
在 SM80+ 和匹配的 CUDA PyTorch、Triton 环境加 `--cuda`，可显式试用
选择性回传、DenseRamp 和 DenseWalk。短时限内第二次改进仍可能输给较强的首解，
首次编译或近并列精算也可能超时。见[使用条件和反例](docs/integration.md#dense-checkpoints)。

低秩多轮示例 `python -I examples/factor_updates.py` 用 CPU 逐轮代回原式。
固定目标可选 [Azimuth](docs/azimuth.md)、[Axis](docs/axis.md) 或
[Meridian](docs/meridian.md)。只改线性项时见 [Flux](docs/flux.md)，
旧分数不能直接与新目标比较。请分开记录首次准备和后续调用，近并列时
[分块复核](docs/fm_verification.md) 可能增加耗时或因资源上限报错。

有符号 Max-Cut 按每条跨边的原始权重计分。已编译可选 C++ 扩展时，运行
`python -I examples/sprint_cut.py` 验证 [SprintCut](docs/cut_sprint.md) 的路径首答。
长时搜索可用 [IslandCut](docs/cut_islands.md)，运行
`python -I examples/island_cut.py --cuda`，需要 CUDA 和 CuPy。
独立 [整数割工具](tools/forest/README.md) 需另编译，提供增量更新和双亲重组。
重组保证不劣于两个亲本，不保证整图全局最优。
