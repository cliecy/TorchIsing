# Examples / 示例

Follow the [branch install](../README.md#run-this-checkout) or
[中文快速开始](../START-zh.md). Start at the root of the matching checkout
with the package installed. The scripts use synthetic inputs.

| Task | Command | What to check |
|---|---|---|
| Binary Q and fixed factors | `python -I examples/frontier_start.py` | CPU scores and three steps on one FM. Native sparse checks run only when built. |
| Black-box reward, FM bound and COO | `python -I examples/frontier_tasks.py` | CPU, actual callback count and whether the verified gap closes. |
| Guarded transfer | `python -I examples/guarded_layout.py` | Count source and target calls separately. [Table reuse](../docs/integration.md#repeated-layouts-and-independent-checks) is optional. |
| Fixed-factor verification | `python -I lrcheck/sample.py` | [Original score replay](../lrcheck/README.md) on synthetic inputs |
| Changing linear costs | `python -I examples/factor_updates.py` | CPU, keep V fixed and rescore against the new costs. |
| Two-dimensional geometry | `python -I examples/geometry.py` | CPU, [restricted maximum](../docs/low_rank_geometry.md), ordered query verification. |
| Sparse structure | `python -I examples/sparse_routes.py` | Requires the native structure extension. |
| Integer QUBO proof | `python -m examples.qubo_proof` | [Source only](../docs/qubo_proof.md), NetworkX. Dense fallback requires a separate C++17 build. |
| Ordered binary decisions | `python -I examples/binary_periodic.py` | CPU, maximize reward. Shuffling bits can waste early queries. |
| Dense continuation | `python -I examples/dense_checkpoints.py` | CPU score check. Add `--cuda` only for [supported hardware](../docs/integration.md#dense-checkpoints). |

For a comparison run `python -I benchmarks/paired.py dense --device cpu --pairs 2 --seed 37`.
Check [per-call records](../docs/paired.md) before comparing results.
See [source-only tools](../docs/source-tools.md) for separate builds.

以上命令从源码根目录运行。先用前两行检查安装，再按输入选例子。
修改系数后要按新目标验分，旧解的历史得分不能直接比较。
[配对自验](../docs/paired.md)区分质量、按时交付和失败。
