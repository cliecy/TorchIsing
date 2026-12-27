# Synthetic examples only · 合成配对示例与复测

These small historical runs illustrate [paired checks](paired.md). They do
not rank external solvers or estimate performance on other workloads.
Use the [branch install](../README.md#run-this-checkout) or [中文入门](../START-zh.md).
The public commits below identify the measurements more precisely than
package version 0.4.0. No logs or solutions ship here.

Each row uses 20 consecutive seeds starting at the listed seed, one call
per method per input, A then B on the first pair and alternating thereafter.
**On time / quality / hit** count timely answers, answers meeting the target
regardless of time, and their intersection. Each cell gives A/B counts
out of 20 each. W/T/L compares scores from A's perspective only when both
delivered on time. All missing deliveries were late, with no errors or
unrun calls. Different seeds across budgets preclude a deadline-only comparison.

- **cut** maximizes signed cut weight on 256 vertices and 1,024 distinct edges
  with weights ±1 or ±4. A/B are Elite / SparsePlus.
- **dense** minimizes directed binary xᵀQx + 0.25 on 512 variables, with
  independent integers from −32 through 32 divided by 16. CPU uses native
  baseline short / long. CUDA uses DensePlus balanced / the first stabilized
  selective DenseAnytime checkpoint.
- **factor / weak** minimize the binary FM with offset 0.25 using Flux / Edge
  first steps. V is FP32 Gaussian divided by four. Ordinary 2048×8 uses Gaussian
  w. Weak 8192×16 uses (row squared norms − V times the row sum vector)/2
  plus 0.003 times Gaussian noise.
- **layout** maximizes coverage less occupancy cost on a 4×4 grid with
  uniform demand in [0.85, 1.15]. Beam / guarded transfer share three source
  tasks and each spend 64 target queries per input.

## CPU · Linux x86-64, Ryzen 7 9700X, one thread

Python 3.12.16, NumPy 2.5.5, PyTorch 2.16.0+cpu, native extensions.
Targets were fixed as medians of separate references (layout exhaustive,
otherwise forward and reverse single-bit improvement from zero). A target
can be unattainable on an individual input. Cut and dense ties use equality,
others use relative tolerance 1e-11 or absolute 1e-9. P50 includes late calls.

### Rebuild the CPU thresholds

For each CPU command below, regenerate the 20 inputs with
`np.random.default_rng(seed + i)` for i = 0,…,19 using the corresponding
[paired generator](../benchmarks/paired.py). Compute one reference per
input **before** inspecting solver output. Start with all bits zero for
the first three tasks. Visit 0 through n−1 and immediately n−1 through 0
(including both endpoints on both passes), applying strict improvements
in place. Keep ties unchanged and stop after these two passes.

- **Cut** flip if the sum of incident uncut weights exceeds the sum of
  incident cut weights, including signs.
- **Dense** flip if (1−2xᵢ) [Qᵢᵢ + Σⱼ≠ᵢ (Qᵢⱼ + Qⱼᵢ)xⱼ] < 0.
- **Factor and weak** finish generating V and w in FP32, then promote both
  to FP64. Maintain z = Σⱼ xⱼVⱼ. For d = 1−2xᵢ flip if
  d [wᵢ + Vᵢ·(z−xᵢVᵢ)] < 0 and update z by dVᵢ on acceptance.
- **Layout** instead enumerate all 65,536 masks and maximize the target
  field on the fourth demand draw. Earlier correlated training masks
  are for diagnostics only.

Independently rescore each final selection on its original input with
[`objective`](../benchmarks/check_paired.py) (use `weak` for `factor --weak`).
Average sorted scores 10 and 11 (one-based) for the group median.
Use the full command literals for hit checks. Only the scorer uses the
threshold, and neither arm receives reference solutions or scores.
CUDA thresholds below were fixed separately.

### Original generators · `85a9fea4`

| Case | Seed | ms | Target | On time | Quality | Hit | W/T/L | P50 ms A/B |
|---|---:|---:|---:|---|---|---|---|---|
| cut | 73041100 | 30 | ≥569 | 20/20 | 20/20 | 20/20 | 6/2/12 | 0.394/0.360 |
| cut | 73041200 | 1 | ≥589.5 | 20/20 | 20/20 | 20/20 | 14/0/6 | 0.386/0.357 |
| dense | 73041300 | 100 | ≤−4906.21875 | 20/20 | 3/20 | 3/20 | 0/0/20 | 1.707/3.170 |
| dense | 73041400 | 5 | ≤−4798 | 20/20 | 2/20 | 2/20 | 0/0/20 | 1.589/3.213 |
| factor | 73041500 | 50 | ≤−1019.974575733238 | 20/20 | 20/20 | 20/20 | 0/20/0 | 3.076/3.072 |
| weak | 73041600 | 5 | ≤−1025.7553864836764 | 0/0 | 10/10 | 0/0 | 0/0/0 | 5.267/8.910 |

### Revised layout · `3d8a1123`

| Case | Seed | ms | Target | On time | Quality | Hit | W/T/L | P50 ms A/B | Shared training calls / ms |
|---|---:|---:|---:|---|---|---|---|---|---|
| layout | 73041700 | 100 | ≥0.5916143380002954 | 20/20 | 10/10 | 10/10 | 4/15/1 | 4.633/9.782 | 22452 / 162.584 |
| layout | 73041800 | 5 | ≥0.6031204226065566 | 19/0 | 10/10 | 9/0 | 0/0/0 | 4.699/9.652 | 23112 / 167.790 |

Training totals count each pair once. Only the revised mask stream (child 2)
is shown. Earlier masks reused demand draws. At 5 ms neither the weak CPU
case nor layout has a jointly timely pair. Zero comparisons mean no evidence
of a score advantage.

## CUDA · `85a9fea4`

Ubuntu 26.04.1, one Ryzen 7 9700X thread, one RTX 5090, Python 3.12.16,
NumPy 2.5.5, PyTorch 2.8.0+cu128, Triton 3.4.0. Targets were preset examples.
Ties use exact equality of reported scores. All late calls occurred in
the first pair. Each group started with an empty Triton cache.

| Case | Seed | ms | Target | On time | Quality | Hit | W/T/L | P50 ms A/B | First ms A/B |
|---|---:|---:|---:|---|---|---|---|---|---|
| dense | 9463101 | 20 | ≤−5000 | 19/19 | 20/20 | 19/19 | 15/2/2 | 2.84/1.55 | 1546.33/110.52 |
| factor | 9463201 | 20 | ≤−1000 | 19/20 | 20/20 | 19/20 | 0/19/0 | 1.77/1.79 | 1639.68/2.64 |
| weak | 9463301 | 50 | ≤−1000 | 19/19 | 13/13 | 12/12 | 0/11/8 | 2.52/3.13 | 1692.05/102.29 |

**CUDA weak, same 50 ms records** — preset ≤−1000 gave 12/20 hits each.
A post hoc ≤−2000 check gave 0/20 each. Neither threshold shows a hit gain.

## Replay from the source root · 复测

Use a fresh environment per build, with the matching PyTorch installed.
For historical runs select the indicated checkout before installing.
The historical layout rows use the guarded search at `3d8a1123`, before geometry
reuse was added. They measure neither the current implementation nor
the cost of building an optional feature table.
The current branch also supports these commands. Run the Bash setup and
then the desired lines. Use the CUDA lines only with one visible supported GPU.
Every invocation creates a private directory and a new log.

```bash
python -m pip install .
python -I review/gate/gate.py --require-native
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
paired_example() (
    set -euC
    umask 077
    out=$(mktemp -d ./paired.XXXXXXXX)
    echo "$out"
    export TRITON_CACHE_DIR="$out/cache"
    python -I benchmarks/paired.py "$1" --device "$2" --pairs 20 --seed "$3" \
        --ms "$4" --target "$5" --save-bits "${@:6}" > "$out/run.jsonl"
    python -I benchmarks/check_paired.py "$out/run.jsonl"
)
paired_example cut cpu 73041100 30 569
paired_example cut cpu 73041200 1 589.5
paired_example dense cpu 73041300 100 -4906.21875
paired_example dense cpu 73041400 5 -4798
paired_example factor cpu 73041500 50 -1019.974575733238
paired_example factor cpu 73041600 5 -1025.7553864836764 --weak
paired_example layout cpu 73041700 100 0.5916143380002954
paired_example layout cpu 73041800 5 0.6031204226065566
paired_example dense cuda 9463101 20 -5000
paired_example factor cuda 9463201 20 -1000
paired_example factor cuda 9463301 50 -1000 --weak
```

Budget for 40 solves per line. Summing timed calls gives about 1.23 s
across eight CPU groups and 5.35 s across three CUDA groups on those builds.
Real elapsed time also includes startup, imports, device initialization,
generation, training, encoding, writing and replay. No whole-process clock
was recorded. Timed calls include preparation, search, host transfer, original
objective check, bit snapshot and CUDA synchronization where applicable.
Each group shares one process, so the first pair is not two independent cold starts.

The checker reports status counts. Use [the JSONL fields](paired.md) to
count quality and hits. Keep late rows. For the stricter CUDA check count
only timely scores ≤−2000 in that same weak log. Historical checks also
independently rescored all 440 solutions including late ones. CPU used edge
XOR, integer QUBO sums, blocked Gram products or pointwise coverage. CUDA
used exact integer accumulation of binary coefficients. Replaying a new log
checks consistency, without authenticating timing or reproducing training history.

每行每侧 20 次，按时、达标、命中分别统计，命中须两者兼备。胜平负只看双方
按时的输入。CPU 弱场双方均无按时交付，CUDA 弱场两档阈值下双方命中数都相同。
这些小样本仅演示核算方法，不支持跨设备、跨版本或全族速度推断。
