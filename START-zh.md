# TorchIsing 快速开始

这里使用 GitHub 分支 `cliecy/torchising-frontier`。安装元数据沿用 `0.4.0`，
没有发布新的 PyPI 版本。旧标签或同版本号的旧安装不能代表本分支。原求解器默认行为不变。
这是源码分支，非 GitHub Release。请在分支可用后指定分支名，普通 clone 取默认分支。
如只需旧版，见 [v0.4.0 安装](README.md#install-the-tagged-release)。项目采用 [MIT 许可](LICENSE)。

求解单个问题从下方 CPU 检查开始。复用、判证、黑盒任务见[选型](docs/integration.md)。
运行脚本请先[获取源码](#从源码安装并运行示例)，再看[示例索引](examples/README.md)。

[选型](docs/integration.md) · [合成与自备图配对](docs/paired.md) · [合成结果与复测](docs/paired_results.md) · [独立源码工具](docs/source-tools.md) · [外部积分器诊断](sbcheck/README.md)

## 先跑一次 CPU

使用全新环境，避免共享旧版或可编辑安装。以下以 Linux、Python 3.12 和 Git 为例。
macOS 或 CUDA 用户请把 CPU 专用索引那一行换成适配平台的 PyTorch 安装命令。

```sh
python3.12 -m venv .venv-frontier
. .venv-frontier/bin/activate
python -m pip install "torch>=2.3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install "git+https://github.com/cliecy/TorchIsing.git@cliecy/torchising-frontier"
python -I - <<'PY'
import torch
import torchising
from torchising.recommend import solve
from torchising.low_rank_ridge import Ridge  # Branch API check

q = torch.tensor([[-1., 1.], [0., -2.]], dtype=torch.double)
answer = solve(Q=q, device="cpu", seed=7)
x = answer.best_solution.double()
assert (x @ q @ x).item() == answer.best_energy.item() == -2
print(torchising.__file__, x.tolist(), answer.best_energy.item())

# Two binary variables with pair coefficient 2. Check the original terms.
v = torch.tensor([[1.], [2.]], dtype=torch.double)
w = torch.tensor([-1., -2.], dtype=torch.double)
fm = torchising.solve_low_rank(v, w, device="cpu", seed=7)
coo = torchising.solve_sparse(([0], [1]), [2], linear=w, mode="colored",
                              device="cpu", seed=7)
for result in (fm, coo):
    a, b = result.best_solution.tolist()
    assert result.best_energy.item() == -a - 2*b + 2*a*b
    print(result.best_energy.item())
PY
```

最小值为 −2，最优位串不唯一。`-I` 排除当前目录和 PYTHONPATH 干扰。
确认打印出的模块位于新环境的 site-packages 中。仅看版本号无法区分来源。

Ridge 导入用来识别新接口。最后两次求解分别用低秩和稀疏输入表示同一目标，
各自代回原式，不要求位串相同。稀疏 CPU 默认 hybrid 依赖原生扩展。
无编译器时可显式用 colored，限最大度 128，按 FP32 搜索和计分。
Git 安装后用 `python -m pip freeze` 记录解析出的提交，复装可把分支名替换为该提交。

## 从源码安装并运行示例

若需示例或工具，请在另一个装好 PyTorch 的干净环境中用下列命令代替上面的 Git 安装。
已有本分支源码时从根目录的安装命令开始。Python 要求 3.10 及以上。

```sh
git clone --single-branch --branch cliecy/torchising-frontier https://github.com/cliecy/TorchIsing.git
cd TorchIsing
git rev-parse HEAD
python -m pip install .
python -I examples/frontier_start.py
python -I examples/frontier_tasks.py
python -I review/gate/gate.py
```

测试可用 `python -m pip install ".[test]"` 安装 pytest 和 SciPy。
给 [gate](review/gate/README.md) 加 `--require-native` 会要求八项原生扩展，另见 [FlashCut](docs/cut_flash.md)。请保存 git rev-parse HEAD 的输出。wheel 安装 torchising，
sdist 另含构建源码、测试、部分辅助文件和[安装版测试入口](README.md#check-the-full-test-suite-against-a-wheel)。
完整示例、安装 gate、研究工具和比较脚本不随 wheel 安装，
请使用同一提交的源码。

直接从仓库根目录运行普通 pytest 可能优先导入源码，导致已安装扩展被误判为缺失。
安装测试依赖后，可这样检查非编辑安装的分支。完整开发测试请另用独立环境。

```sh
python -I -m pytest --import-mode=importlib -q -rs tests/test_recommend.py tests/test_layout_compact.py
```

第一例用 CPU 求解低秩模型和二元矩阵，代回原式检查，QUBO 得分应为 −2。第二例演示真实黑盒回调、低秩界和稀疏 COO。无需下载题库。安装依赖 PyTorch ≥2.3 和 NumPy ≥1.24。建议先安装适合目标平台的 PyTorch。

| 输入 | 建议入口 |
| --- | --- |
| 稠密 Q | 原有 torchising.solve，或显式使用 torchising.recommend.solve(Q=Q, device="cpu") |
| 低秩 V、线性项 w | 固定输入复用 PreparedPortfolio，换系数后重建，不要原地改输入 |
| 稀疏边 | [稀疏示例](examples/sparse_routes.py)，每条边计一次 |
| 需要最优性证明 | 验证低秩界后检查是否闭合。[二维几何路径](docs/low_rank_geometry.md) 仅适用特定最大化目标 |
| 整数 QUBO | 从源码根目录运行 `python -m examples.qubo_proof`，需 NetworkX。[分块与补证](docs/qubo_proof.md) 的稠密后备需另编译 |
| 黑盒 | [优化示例](examples/frontier_tasks.py) 中替换 observe，按真实调用计费。已知布局对齐且有独立源数据时可试[紧凑迁移](examples/compact_layout.md) |

旧入口不自动启用新策略。稀疏接口加强整数与偏置检查，强相消时得分及排序可能变化。
启发式不保证最优。预算控制搜索投入，不能保证准时。比较时计入构建、同步与原式验分，超时另记。病态输入及近并列请独立高精度复核。

原生扩展需要 Python 开发头和 C/C++ 编译器。缺少扩展时部分搜索回退，原生稀疏续算和带边流求解不可用。CUDA 另需匹配驱动和 PyTorch，部分算法要求 Triton 和 SM80+。CUDA 12 稀疏 GPU 可选依赖用 `python -m pip install '.[sparse-gpu]'`。详见[选型说明](docs/integration.md)。

稠密续算示例 `python -I examples/dense_checkpoints.py` 会在 CPU 上按原式验分。
在 SM80+ 和匹配的 CUDA PyTorch、Triton 环境加 `--cuda`，可显式试用
选择性回传、DenseRamp 和 DenseWalk。短时限内第二次改进仍可能输给较强的首解，
首次编译或近并列精算也可能超时。见[使用条件和反例](docs/integration.md#dense-checkpoints)。

低秩多轮示例 `python -I examples/factor_updates.py` 用 CPU 逐轮代回原式。
固定目标可选 [Azimuth](docs/azimuth.md)、[Axis](docs/axis.md) 或
[Meridian](docs/meridian.md)。只改线性项时见 [Flux](docs/flux.md) 和可选的 [Edge](docs/flux_edge.md)，
也可显式试用 [Pulse](docs/flux_pulse.md) 或 [Ridge](docs/flux_ridge.md)。旧分数不能直接与新目标比较。请分开记录首次准备和后续调用，近并列时
[分块复核](docs/fm_verification.md) 可能增加耗时或因资源上限报错。

有符号 Max-Cut 按每条跨边的原始权重计分。已编译可选 C++ 扩展时，运行
`python -I examples/sprint_cut.py` 验证 [SprintCut](docs/cut_sprint.md) 的路径首答。
长时搜索可用 [IslandCut](docs/cut_islands.md)，运行
`python -I examples/island_cut.py --cuda`，需要 CUDA 和 CuPy。
停滞后希望自动重启可选 [MosaicCut](docs/cut_mosaic.md)，短时可能尚未重启。
独立 [整数割工具](tools/forest/README.md) 需另编译，提供增量更新和双亲重组。
重组保证不劣于两个亲本，不保证整图全局最优。


## 复核结果

从源码根目录按[保存并回验合成返回](docs/paired.md#save-and-verify-the-actual-synthetic-solution--保存当次返回位串)运行 CPU 命令。
[低秩逐轮验分](lrcheck/README.md)用 `python -I lrcheck/sample.py`。
[实验性 GP 建议器](gpq/README.md)需源码和 SciPy，目标查询另计。
[布局几何表](docs/integration.md#repeated-layouts-and-independent-checks)仅适合位序一致的行优先方格，边长 2 至 4。
源训练和建表不在单次目标调用内，冷启动总成本应另计两者、进程启动和首次调用。
异常和未执行均不算交付，双方都未按时返回时无法比较按时解质量。
逐项读法和自备图格式见[配对记录](docs/paired.md)。先确定目标和截止时间，分别看验分达标
与按时达标，保留失败和迟到记录。历史公开表不代表本分支实测。
