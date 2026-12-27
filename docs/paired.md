# Paired synthetic checks · 合成配对自验

[Synthetic results and replay commands · 合成结果与复测](paired_results.md)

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

The optional gate above imports the eight compiled modules. Without C/C++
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

## Local signed cut / 自备整数图

Use a trusted local NPZ file. No download, pickle or graph name is required.
The adapter accepts an integer scalar `n` (1–1,000,000) and equal-length
integer vectors `i, j, w` (1–2,000,000 edges). Use zero-based endpoints,
one row per undirected pair, no loops, and total absolute weight ≤ 2⁵¹.
The cut score is the sum of weights across different bits. The driver
converts each edge to w(xᵢ+xⱼ−2xᵢxⱼ) inside each timed call, then checks
the returned bits on the original edges with exact integer equality. File loading is outside the timer.

```sh
python -c "import numpy as np; np.savez('tiny.npz', n=4, i=[0,1,2,3], j=[1,2,3,0], w=[3,-2,1,4])"
python -I benchmarks/paired.py cut --device cpu --graph tiny.npz --pairs 2 --seed 37
python -m unittest benchmarks.test_paired
```

请用新文件名，示例写入会覆盖同名文件。自备图的多对种子仅代表同图重复，
不能当成独立图。记录源码版本、输入生成方式或自备文件摘要。所有自有基线
来自同一个安装包，版本字符串不足以标识分支。CPU 稠密短档为 8 副本、2N 步，
长档为 16 副本、8N 步。图割使用各自默认单步，布局共享训练但分别实付目标查询。
比较质量时逐对记录胜平负和未交付，按独立输入聚类估计区间。样本太少时只列原始计数。

Linux `process_peak_rss_kib` is the cumulative process high-water mark,
including setup and previous trials. CUDA `torch_peak_allocated_bytes`
tracks peak live PyTorch allocations during a trial, including live tensors
at reset, excluding other allocators. Neither gives isolated total device
or per-solver memory. Separate fresh processes, reuse tests, development
runs and held-out replications. Report delivery counts, score distributions
and verified latency quantiles per hardware and protocol. A few smoke-test
pairs cannot establish a speedup. No unpublished run is a result of this script.


## Reading the output / 如何读记录

Record the source commit alongside the output. Use unused file names.
The target and deadline illustrate accounting only. Choose meaningful
thresholds before your own run.

```sh
git rev-parse HEAD > revision.txt
python -I benchmarks/paired.py dense --device cpu --pairs 2 --seed 37 --ms 50 --target 0 > dense.jsonl
python -I - <<'PY'
import json
with open("dense.jsonl", encoding="utf-8") as stream:
    env, *rows = map(json.loads, stream)
assert env["kind"] == "environment" and len(rows) == 2 * env["pairs"]
for seed in range(env["seed"], env["seed"] + env["pairs"]):
    pair = [r for r in rows if r["seed"] == seed]
    assert len(pair) == 2 and {r["method"] for r in pair} == {"short", "long"}
    for r in pair:
        print(seed, r["method"], r["status"], r.get("score"), r["ms"])
        if r["status"] in ("device_error", "not_run"):
            raise RuntimeError("Incomplete device run")
        if r["status"] == "error":
            assert not r["hit"]
            continue
        assert r["quality"] == (r["score"] <= env["target"])
        assert r["hit"] == (r["quality"] and r["ms"] <= env["ms"])
PY
```

This checks accounting for a minimizing CPU dense pair. The driver
rescores returned bits. By default JSONL omits the bits. See `--save-bits` below.
Two pairs are a smoke test. Use multiple independent inputs and report
paired differences and uncertainty by input. Count every missed deadline.

For each trial, `quality` compares the independently checked objective with
a predeclared `--target`. With `--ms`, `hit` also requires on-time delivery.
Late scores remain visible for diagnosis. Errors count as misses. Without
a target neither field is reported. Isolate solver comparisons by revision,
hardware and protocol. Keep development, held-out and replication runs separate.

每次从 CPU 原始输入重新构建。计时含转换、准备、求解、返回、同步和独立验分，
不含导入、设备初始化、数据生成、读文件或独立源训练。每对轮换调用顺序；
首对可能有编译开销，不代表两个独立冷进程。布局训练耗时和调用数在两行重复，
每对只计一次。Linux 内存为进程累计峰值，CUDA 项仅为该次 PyTorch 分配峰值。
冷启动、复用和预计算分开报告，开发、留出和复验也应分开。旧版公开表沿用各自
协议，不代表当前分支的结果。本页不发布私有运行记录或从少量自验推算的性能表。

### CUDA failures

A failed solver or verifier still waits for queued work before the timer
stops. If synchronization succeeds, the original error counts as a miss.
A failed device preparation, drain or memory query invalidates the run
(exit nonzero). Inspect `device_error` and `stage`. A failed drain records
`run_ms`, `sync_ms`, total elapsed `ms` and `sync_error` / `sync_message`
alongside any original `error` / `message`. These measure time to failure,
not completion. Remaining arms keep their scheduled seeds and order as
`not_run`, without invented scores, hits or memory readings. Restart in a
fresh process. Never aggregate a device fault as a normal deadline miss.

### Save and verify the actual synthetic solution / 保存当次返回位串

From the same source revision with the wheel installed, choose a new output
file. The checker needs only Python and NumPy. Use the same NumPy/BLAS build
and thread settings for input generation, especially for weak fields.

```sh
python -m pip install .
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
umask 077
set -C  # POSIX shell: do not overwrite an existing regular file
python -I benchmarks/paired.py dense --device cpu --pairs 2 --seed 73 --ms 50 --target 0 --save-bits > example.jsonl &&
python -I benchmarks/check_paired.py example.jsonl
```

The flag is off by default and incompatible with local `--graph`. Treat stdout
as potentially sensitive, including exception text. The `synthetic-v1` header,
case, weak flag and seeds identify the fixed generators in the table above.
Keep the exact Git revision separately. Each ok/late row has `nbits` and
lowercase hex `bits`, index zero in the high bit of byte zero, zero padding
on the right. Layout uses the complete row-major design. The timer includes
the checked host copy and final CUDA drain. Bit packing, JSON and output are
outside. Capture may add overhead near a deadline. Use the same setting for
both arms. No additional solve, training, target query or RNG draw is made.

Run the commands in a fresh shell in a trusted checkout. If redirection
fails, stop rather than checking a stale file. If the driver wrote a fresh log
but exited nonzero, run the checker separately to audit failed trials. The checker regenerates inputs
only. It bounds the three-source call count and checks shared accounting
without replaying training. It checks the schedule, direction,
status, deadlines, hits and returned objective (exact for cut and dense,
relative 1e-11 or absolute 1e-9 for factor and layout). It prints status
counts. Exit zero means internally consistent, even for documented failures.
A mismatch fails the check. It cannot authenticate times, provenance, a
different equal-score solution, the training history or coordinated edits
to both data and claims. Preserve the original log and a trusted digest.

默认不保存。开关仅适用于内置合成输入，位串来自本次已验收解，超时也保留。
复制、回传、验分与同步计时，打包和写文件在计时外。每对布局训练仍只计一次。
复核器不调用求解器，不能用同种子重跑代替旧记录中缺失的位串。通过只说明
记录内部一致，仍须检查失败、超时和未运行计数。

### Layout random streams

For pair seed `s`, draw the three source demands and then the target demand
from `default_rng(s)` as before. Both arms share training. The new
`layout_stream="mask-child-2"` header and `generator="layout-v2"` rows use
`default_rng(SeedSequence(s, spawn_key=(2,)))` for random training masks.
The optimizers keep their existing children 0 and 1 and paired starts.
This also applies without bit capture. Commands and bit encoding are unchanged.

Legacy layout logs omit the stream field and use `generator="layout"`.
Their mask generator restarted `default_rng(s)`, reusing draws from the
demand sequence, including target draws 49–64. Keep those results separate.
The checker accepts both conventions and rejects mismatched labels. It
recomputes the unchanged target on the saved bits and cannot authenticate
which training process produced them.

布局新版只更换训练掩码随机流，需求和目标不变。旧记录仍可验分，
但旧训练掩码与目标需求共用随机数，不能合并两版结果。
