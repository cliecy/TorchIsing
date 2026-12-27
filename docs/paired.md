# Paired synthetic checks · 合成配对自验

Run from a source checkout after installing a regular wheel into a fresh
environment. The driver uses the installed package (`-I`). No datasets,
network calls or external optimizers are needed after installation.

```sh
python -m pip install .
python -I review/gate/gate.py --require-native
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -I benchmarks/paired.py cut --device cpu --pairs 2 > cut.jsonl
python -I benchmarks/paired.py dense --device cpu --seed 37
python -I benchmarks/paired.py factor --device cpu --weak
python -I benchmarks/paired.py layout --device cpu --pairs 2
```

The optional gate above imports all seven compiled modules. Without C/C++
compilers omit `--require-native`. The cut pair needs both native and breakout.
CPU dense can fall back to eager PyTorch. Check its backend in each record.
For a visible SM80+ CUDA GPU and compatible PyTorch/Triton, try
`python -I benchmarks/paired.py dense --device cuda` or
`python -I benchmarks/paired.py factor --device cuda --weak`.
Unsupported configurations fail explicitly.

| Case | Fixed synthetic input and direction | Calls compared |
|---|---|---|
| cut | Maximize signed integer cut on 256 sites, 1024 distinct pairs, weights ±1 or ±4 | Elite vs SparsePlus, one step each, checked directly on edges |
| dense | Minimize directed 512² QUBO with coefficients in sixteenths and offset 0.25 | CPU baseline short vs long work budgets, or CUDA DensePlus balanced vs first stabilized selective DenseAnytime checkpoint |
| factor | Minimize binary FM with offset 0.25, Gaussian 2048×8 or near-zero spin field 8192×16 with `--weak` | Flux vs Edge, first step, original pair terms by prefix sums as in [factor updates](../examples/factor_updates.py) |
| layout | Maximize 4×4 synthetic coverage less occupancy cost | Beam vs guarded transfer, same independent training bank and 64 paid target calls each, checked against observations and a separate formula |

Each pair uses NumPy default_rng with seed plus pair index and passes the
same seed to both solvers. Order alternates. JSONL starts with environment
and arguments. Each trial rebuilds from CPU inputs. Wall time includes model
conversion, solver preparation, search, transfer back, original objective
check and CUDA synchronization. Imports, device initialization, input
generation and source training are outside. Training counts and time repeat
on both layout rows but are shared once per pair. First use can include
compilation. `first_pair` marks the first pair in a shared process, not two
independent cold starts. No prepared-state reuse or equal-work claim.

加 `--ms 50 --target 0` 可检查截止逻辑，零仅为示例，请事先独立确定目标。
`quality` 表示原式复算达标（最大化 ≥，最小化 ≤），`hit` 还要求按时。
未给截止时仅看质量，未给目标时不报命中。超时不强行中断，保留 late 记录
但不能算交付。错误保留为 error 并返回非零退出码，参数或硬件预检拒绝直接
报错。比较时保留全部配对和失败，不从未命中推断速度倍数。弱场补偿可能更慢，
普通输入可走相同路径，错排布局可能误迁移。这里仅作功能自验。

See [existing benchmark protocols](reproducing.md) for full suites and
[external integrator diagnostics](../sbcheck/README.md) for an optional
numerical health check. The latter uses a separate environment and does
not measure relative performance.
