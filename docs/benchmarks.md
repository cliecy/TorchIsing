# Benchmarks and Measurements

All archived benchmark datasets live under [`experiments/`](../experiments). Step-by-step commands to audit or reproduce every table below are in [`docs/reproducing.md`](reproducing.md).

## Contents

- [Equal-time comparison](#equal-time-comparison)
- [Reusing a sparse model](#reusing-a-sparse-model)
- [FP32 precision and objective scale](#fp32-precision-and-objective-scale)
- [Public and out-of-sample sparse comparisons (v0.4)](#public-and-out-of-sample-sparse-comparisons-v04)
- [CUDA scaling and dense polish (v0.3)](#cuda-scaling-and-dense-polish-v03)
- [Device latency, cooperative Metal, and dense Ocean (v0.2)](#device-latency-cooperative-metal-and-dense-ocean-v02)
- [Low-rank FM pilot measurements (v0.1)](#low-rank-fm-pilot-measurements-v01)

---

## Equal-time comparison

**Given the same wall-clock time, TorchIsing's sparse CPU solver returned equal or better mean scores on most tested cases. The lead shrinks as time grows and as competitors are tuned. On the 35 cases it had previously lost, there is no clear difference from tuned OpenJij at the longest budget.** This applies to the sparse CPU API, one thread, one AMD Ryzen 7 9700X, the listed problem families, and Ocean and OpenJij classical simulated annealing in the versions below. It says nothing about GPUs, other solvers or optimality.

### Protocol

- Each run starts from CPU edge arrays and repeats full calls with new seeds until the budget ends. Time includes model building, sampling, restarts and answer extraction. An answer counts only if its whole call returned in time. Budgets depend on variables plus interactions:

| Class | Size | Short / medium / long |
|---|---|---|
| XS | up to 1,000 | 5 / 15 / 50 ms |
| S | up to 10,000 | 20 / 60 / 200 ms |
| M | up to 40,000 | 100 / 300 / 1,000 ms |
| L | larger | 500 / 1,500 / 5,000 ms |

- **Ocean and OpenJij keep their converted model and temperature schedule between restarts**, which leaves their samples unchanged. TorchIsing had no such API when these runs were made and rebuilt on every call. [`SparseModel`](#reusing-a-sparse-model) now avoids that, but these results do not use it. Conversion can dominate a call: on bqp2500-1 a cold 8-read OpenJij call took 970 ms, but 88 ms with a prebuilt model, against 85 ms for TorchIsing. On such dense inputs, most of the single-call time advantage over OpenJij is model conversion, not search.
- *Archived settings* use 8 reads × 160 sweeps for all three. *Tuned settings* give each method 12 candidates and about 1,600 s of search on 66 development cases, then pick one per size class and budget by a pre-registered rule. All three chose the longest candidate (1 × 2,560) at the long budget in classes M and L, so longer runs might improve any of them.
- The historical panel is the 296 archived cases with new seeds 201–210. Its target is the highest archived mean of the three methods. The frozen panel is 160 cases drawn after commit `f59cce7` fixed code, versions, settings and metrics, seeded by the hash of the protocol file. Its target is the best score from separate reference seeds. 120 cases come from the six earlier families and 40 from two new ones: weighted cuts with communities, and sparse QUBOs with mixed-sign real weights.
- Seven runs shared the machine on separate physical cores, with method order rotated. In a pilot, sharing cost each method up to about 4% of its calls. Package versions are in [`protocol.json`](../experiments/equal-time/protocol.json).

### Results

Wins, ties and losses compare mean paired scores per case over seeds where both methods answered. "Net" is wins minus losses as a share of paired cases, with a 95% bootstrap interval over cases and no multiplicity correction. Hit rate counts every run, with missing answers as misses. Order is TorchIsing / Ocean / OpenJij.

| Panel, settings | Budget | No answer | Hit rate | vs Ocean W/T/L, net | vs OpenJij W/T/L, net |
|---|---|---|---|---|---|
| Historical 296, archived | short | 0.0%/6.7%/21.3% | 94.5%/68.7%/66.2% | 110/167/0, +0.40 [0.34, 0.45] | 91/142/2, +0.38 [0.31, 0.44] |
| Historical 296, archived | medium | 0.0%/0.0%/1.0% | 99.4%/77.4%/92.3% | 113/183/0, +0.38 [0.33, 0.44] | 94/195/4, +0.31 [0.25, 0.36] |
| Historical 296, archived | long | 0.0%/0.0%/0.0% | 100.0%/86.0%/99.0% | 95/200/1, +0.32 [0.26, 0.37] | 78/211/7, +0.24 [0.19, 0.29] |
| Historical 296, tuned | short | 0.0%/1.0%/12.9% | 98.5%/81.8%/68.2% | 132/160/1, +0.45 [0.39, 0.51] | 120/137/2, +0.46 [0.39, 0.52] |
| Historical 296, tuned | medium | 0.0%/1.0%/0.0% | 99.7%/95.5%/97.5% | 107/185/1, +0.36 [0.31, 0.42] | 91/195/10, +0.27 [0.22, 0.33] |
| Historical 296, tuned | long | 0.0%/0.0%/0.0% | 100.0%/99.4%/99.6% | 84/210/2, +0.28 [0.23, 0.33] | 59/222/15, +0.15 [0.09, 0.21] |
| Frozen 160, archived | short | 0.0%/0.0%/11.6% | 87.4%/75.5%/64.9% | 56/103/1, +0.34 [0.27, 0.42] | 57/87/0, +0.40 [0.32, 0.47] |
| Frozen 160, archived | medium | 0.0%/0.0%/0.0% | 91.9%/82.2%/85.6% | 40/120/0, +0.25 [0.18, 0.32] | 35/125/0, +0.22 [0.16, 0.29] |
| Frozen 160, archived | long | 0.0%/0.0%/0.0% | 94.1%/87.6%/89.5% | 30/130/0, +0.19 [0.13, 0.25] | 22/137/1, +0.13 [0.08, 0.19] |
| Frozen 160, tuned | short | 0.0%/0.0%/7.6% | 88.0%/73.0%/66.0% | 65/95/0, +0.41 [0.33, 0.48] | 60/87/1, +0.40 [0.32, 0.48] |
| Frozen 160, tuned | medium | 0.0%/0.0%/0.0% | 92.9%/83.1%/85.1% | 45/114/1, +0.28 [0.21, 0.35] | 38/121/1, +0.23 [0.16, 0.30] |
| Frozen 160, tuned | long | 0.0%/0.0%/0.0% | 96.5%/90.8%/91.4% | 32/128/0, +0.20 [0.14, 0.26] | 21/139/0, +0.13 [0.08, 0.19] |

Subgroups at the **long** budget with **tuned** settings, the hardest comparison here:

| Group | Cases | vs Ocean W/T/L, net | vs OpenJij W/T/L, net |
|---|---:|---|---|
| Historical: The 35 earlier losses | 35 | 21/13/1, +0.57 [0.37, 0.74] | 11/14/10, +0.03 [-0.23, 0.29] |
| Historical: outside development | 260 | 67/191/2, +0.25 [0.20, 0.30] | 47/201/12, +0.13 [0.08, 0.19] |
| Historical: G-set | 71 | 62/8/1, +0.86 [0.76, 0.94] | 47/12/12, +0.49 [0.31, 0.66] |
| Historical: OR-Library | 105 | 11/94/0, +0.10 [0.05, 0.17] | 4/99/2, +0.02 [-0.03, 0.07] |
| Frozen: known families | 120 | 16/104/0, +0.13 [0.07, 0.20] | 8/112/0, +0.07 [0.03, 0.12] |
| Frozen: new families | 40 | 16/24/0, +0.40 [0.25, 0.55] | 13/27/0, +0.33 [0.17, 0.47] |
| Frozen: community | 20 | 10/10/0, +0.50 [0.30, 0.70] | 8/12/0, +0.40 [0.20, 0.60] |
| Frozen: float | 20 | 6/14/0, +0.30 [0.10, 0.50] | 5/15/0, +0.25 [0.10, 0.45] |

- **The 35 earlier losses.** With tuned settings TorchIsing beat OpenJij on 24 of 29 paired cases at the short budget. At the long budget it was 11 / 14 / 10, so no advantage is established there.
- **Losses remain on G-set.** Tuned OpenJij had the higher mean at the long budget on G15, G38, G42, G51–G54, G58, G63, G64, G77 and G81, and also on bqp2500-5, bqp2500-9 and sk-512-0. Ocean was ahead on G52 and cut-512-0. These gaps are below 0.06% of the target, the largest being 11.3 of 26,831 on G63.
- **Ties dominate small problems.** Every frozen case has at most 576 variables and the methods often reach the same score, so that panel supports transfer to new small and medium instances, not to large graphs. The frozen losses were ea-576-0 (archived settings, long), sparse-512-3 (archived, short), sk-512-1 (tuned, short and medium) and cut-128-3 (tuned, medium).
- **Time to target.** With tuned settings, the ratio of median hit times was 3.3× against Ocean and 5.5× against OpenJij (median over the historical cases where both medians exist). Targets are archived means, which one call often reaches, so these ratios include the competitors' one-time model building. They are not asymptotic search speedups.
- Thirty-six of the 296 historical cases were also used for tuning. Excluding them changes no conclusion (row "outside development").

Every case, including misses, late answers and unpaired cases, is in the [historical](../experiments/equal-time/historical-scorecard.csv) and [frozen](../experiments/equal-time/frozen-scorecard.csv) scorecards. No run raised an error. The [records](../experiments/equal-time) hold every improving candidate as bits.

---

## Reusing a sparse model

`SparseModel` validates and prepares a problem once. The table gives the median time of one call over 15 seeds on one core of the same Ryzen 7 9700X, in the default `hybrid` mode. Both columns return identical solutions, and the time to build the model is not included.

| Case | Replicas × sweeps | `solve_sparse` | `SparseModel.solve` | Time saved |
|---|---|---:|---:|---:|
| bqp250-1 | 8 × 160 (default) | 2.26 ms | 2.14 ms | 5% |
| bqp250-1 | 1 × 160 | 0.48 ms | 0.31 ms | 36% |
| bqp250-1 | 1 × 40 | 0.30 ms | 0.13 ms | 56% |
| G1 | 8 × 160 (default) | 8.53 ms | 7.57 ms | 11% |
| G1 | 1 × 160 | 2.01 ms | 1.03 ms | 49% |
| G1 | 1 × 40 | 1.39 ms | 0.42 ms | 70% |
| G58 | 8 × 160 (default) | 46.21 ms | 44.60 ms | 3% |
| G58 | 1 × 160 | 7.37 ms | 5.71 ms | 23% |
| G58 | 1 × 40 | 3.36 ms | 1.70 ms | 49% |
| bqp2500-1 | 8 × 160 (default) | 79.04 ms | 55.55 ms | 30% |
| bqp2500-1 | 1 × 160 | 31.45 ms | 7.65 ms | 76% |
| bqp2500-1 | 1 × 40 | 27.54 ms | 3.93 ms | 86% |

The search itself is not faster, so the gain is small when a call does many sweeps on a sparse graph. These are call times, not solution quality at equal time.

---

## FP32 precision and objective scale

**On the tested dense and low-rank problems, FP32 did not cause a systematic loss of quality.** Scope: 128 and 512 variables, FM rank 8 and 64, 2,000 to 200,000 steps, ten seeds per cell, minimization, on the native CPU kernel. Data: [`experiments/precision/`](../experiments/precision).

An instrumented copy of the kernel follows one FP32 trajectory and recomputes every gain in FP64 from the current state. It reproduced the shipped kernel's accepted moves and returned bits in all 420 runs. "Float" inputs are standard normal, "integer" inputs small integers, and "hot" is the float objective multiplied by 0.01, which accepts about 46 to 149 times more moves over 200,000 steps and stresses accumulated drift.

| Input, 200,000 steps | Single-step error (max) | Accumulated drift (max) | Input rounding (max) | Changed accept decisions |
|---|---:|---:|---:|---:|
| Integer | 0 | 0 | 0 | 0 of 12 million |
| Float | 8.5e-05 | 2.0e-04 | 1.7e-05 | 0 of 12 million |
| Hot | 1.1e-06 | 9.7e-06 | 2.2e-07 | 12 of 12 million |

- **Trajectories.** With identical starts, proposals and thresholds, 2,877 of 2,880 float replicas and all 2,880 integer replicas ended on the same bits in FP32 and FP64. For hot inputs 833 of 960 did.
- **Final quality.** The best of 16 replicas was identical in every float and integer run. Over 60 hot runs FP32 was better 3 times and worse twice, and every 95% interval of the mean loss includes zero. The worst single loss was 0.056%. Reproduce it with `python -m benchmarks.precision free --one fm 512 8 hot --steps 200000 --seeds 4`.
- **Devices.** Metal (M4 Pro) and CUDA (RTX 4090) were checked for final quality only, against the CPU kernel on the same host. All 360 integer runs matched bit for bit. For float and hot inputs together, Metal's returned answer matched in all 240 runs, and CUDA was better in 3, equal in 235 and worse in 2 (worst 0.086%).
- **Periodic recomputation** of $z$ was planned only if a repeated loss appeared. None did, so its cost was not measured.
- **Objective scale is a temperature effect.** Multiplying a dense or FM objective by 0.1 or 10 changed mean best-of-16 quality by −0.23% to +0.35% (negative is better), and FP32 and FP64 agreed to about 0.01 percentage points. Scaling up by 10 hurt rank-8 FMs most: 0.18% to 0.35% in three of four cells. Scaling down by 0.1 helped dense 512 by 0.15% to 0.23%. The best factor depends on the problem, so tune it instead of applying one rule.
- **Sparse solvers** adapt their temperature. `colored` returned the same scores at all three scales, and `hybrid` did except on two integer cases that moved by at most 0.4. Certificates are reported apart: consistent integer graphs were certified at 1× and 10× but never at 0.1×, where weights stop being integers. The search still found the same optimum there.

---

## Public and out-of-sample sparse comparisons (v0.4)

This fixed-work comparison is kept as the historical baseline. See [equal-time results](#equal-time-comparison) for quality at matched time.

[Offline interactive explorer](https://github.com/cliecy/TorchIsing/releases/download/v0.4.0/explorer.html) · [Per-instance scorecard CSV](../experiments/validation/scorecard.csv) · [Validation archive](../experiments/validation) · [Development archive](../experiments/public)

### Reading the results

Each instance gets one vote. A pass means lower median end-to-end CPU time and an equal or higher mean maximization score against **each** comparator. Strict wins require higher mean scores against both. Equal scores are ties even when faster. Any lower mean or slower median is flagged for review; no case is dropped for unfavorable results. Time ratios divide each competitor's median by TorchIsing's median, then take the median across cases.

**TorchIsing had lower median time on all 296 cases. On 35 it scored below the stronger competing mean.** Of the other 261, it strictly beat both scores on 124 and tied the stronger score on 137.

| Fresh seeds | Instances | Strict wins | Score ties | Review | Ocean / TI median ratio | OpenJij / TI median ratio |
|---|---:|---:|---:|---:|---:|---:|
| Public, M4 Pro | 176 | 91 | 59 | 26 | 2.84× | 5.07× |
| New, Core Ultra 9 | 120 | 33 | 78 | 9 | 2.55× | 5.40× |

On the public panel TorchIsing had 123 higher, 53 equal, and zero lower mean scores against Ocean, and 96 higher, 54 equal, and 26 lower against OpenJij. On the new panel those counts were 43/72/5 against Ocean and 37/75/8 against OpenJij. No quality filter was applied to timing ratios; **these ratios do not establish equal-quality speedups.**

| Problem family | Passed | Cases with lower mean score |
|---|---:|---|
| G-set | 49/71 | G5, G14, G15, G19, G21, G25, G33, G35, G36, G37, G42, G51, G52, G53, G54, G58, G62, G63, G64, G66, G67, G77 |
| OR-Library | 101/105 | bqp100-7, bqp250-5, bqp500-2, bqpgka-41 |
| Random dense | 19/20 | dense-512-2 |
| Random sparse | 20/20 | None |
| SK | 20/20 | None |
| Edwards–Anderson | 16/20 | ea-144-0, ea-256-0, ea-256-1, ea-256-2 |
| FM | 18/20 | fm-256-2, fm-512-2 |
| Weighted cut | 18/20 | cut-64-2, cut-128-3 |

The most frequent losses were on G-set. Sparse graph search and lattice-specific moves merit further testing. The hybrid solver certified two public instances using parity; a tie with another heuristic does not otherwise prove optimality.

The first panel uses new seeds on known problems; the second panel was generated after freezing solver code at `73a7c97`. The panels use different hardware. Neither establishes a world ranking, provable general optimality, or advantage at a fixed target. Ten solver seeds per case quantify algorithmic variation on that input. The CSV includes SD and unadjusted 95% Student $t$ intervals for means. These descriptive comparisons have no significance threshold or multiplicity correction, and small observed leads can reverse on another run.

### Inputs and protocol

- **Apple M4 Pro** (macOS 27.2.1, Python 3.14.11): all 71 [Stanford G-set files](https://web.stanford.edu/~yyye/yyye/Gset/) and all 105 [OR-Library UBQPs](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/bqpinfo.html) including 45 GKA cases. Cuts are scored from the original signed edge weights; symmetric OR-Library inputs are evaluated with both off-diagonal entries. The largest graph has 20,000 vertices and 40,000 edges.
- **Core Ultra 9 285K** (Linux x86-64, Python 3.12.15): four independent instances for each of five sizes per family — dense and sparse random QUBO, fully connected $\pm 1$ SK, periodic square-lattice $\pm 1$ Edwards–Anderson, integer rank-8 FM, and random positive weighted Max-Cut. Sizes are 32, 64, 128, 256, and 512 (36, 64, 144, 256, and 576 for square lattices). FM interactions are pre-expanded for identical input to all samplers. This panel evaluates the sparse CPU API.
- **Software stack**: both machines used PyTorch 2.16.0, NumPy 2.5.5, `dwave-samplers` 1.9.0, `dimod` 0.12.24, OpenJij 0.13.0, `jij-cimod` 1.7.5, and `OMP_NUM_THREADS=1`. Comparators are classical Ocean `SimulatedAnnealingSampler` and OpenJij `SASampler`. No quantum hardware or paid services. CPU solvers use double-precision coefficients.
- **Timing scope**: fresh comparisons alternate execution order across seeds 101–110, 8 reads, and 160 requested sweeps per run. The timer starts at canonical CPU edge arrays and includes construction of each solver's model, sampling, and host winner extraction. Data download, parsing, imports, sampler object creation, and independent score checks are excluded. Reusing a compiled model, alternate sampler settings, or comparing only kernels could change the ranking. No core pinning or system isolation.
- **Work-budget caveat**: each sampler uses its own initialization, random stream, and temperature schedule. TorchIsing also evaluates three edge passes per replica and runs a short tabu phase for small inputs, or exits early with a parity certificate. **Equal nominal sweeps do not imply equal search work.** Raw logs record actual pair trials, tabu moves, and early certificates. OpenJij and Ocean use default schedules; TorchIsing received development tuning, so findings concern these configurations only.
- **Auditability**: every archive row contains the source hash, seed, score, milliseconds, and packed assignment. The audit checks each assignment against the original objective. Decode bits with `np.unpackbits(np.frombuffer(bytes.fromhex(row["bits"]), np.uint8))[:row["n"]]`. Timings are machine dependent.

### Development ablation

Before fresh validation, every fifth case by zero-based loader order was used for development (36 cases), and the remaining 140 were initially held out (8 reads, seeds 1–10). The numerator below counts faster with no lower mean than both comparators. The first two configurations and the primary 80-sweep configuration were frozen before examining held-out scores; subsequent changes used observed misses.

| Method | Requested sweeps (TI / others) | Cases passing |
|---|---:|---:|
| Single-bit cyclic scan | 20 / 20 | 47 / 140 |
| Shuffled scan and pair moves | 20 / 20 | 127 / 140 |
| Shuffled scan and pair moves | 80 / 80 | 121 / 140 |
| Longer shuffle run | 160 / 80 | 138 / 140 |
| Hybrid after inspecting G49 and bqp250-7 | 160 / 80 | 140 / 140 |

The last two rows are exploratory (more sweeps, and test cases informed design: G49 exposed a parity-consistent cut; bqp250-7 motivated the short tabu phase). Extra development configurations included cyclic pair moves and 48-sweep shuffling, and some comparisons ran in separate sessions. Only the fresh protocol rotates all three final methods together. A preliminary [loader pilot](../experiments/public-pilot) stopped before a large file finished downloading and used slower per-bit extraction; those 500 partial trial records are excluded from tables.

### Separate accelerator checks

On an RTX 4090, 170 public problems fit the fused width limit ($\le 8192$). With 64 replicas and 2,000 proposals, optional refinement (`polish=True`) strictly improved 1,118 of 1,700 paired scores and worsened none. The six larger graphs (G66, G67, G70, G72, G77, G81) used the independent-set (`colored`) backend; all 60 paired MPS and CUDA scores matched. Both experiments included one warm-up per case and do not compare GPU speed against CPU competitors. A separate sparse allocation smoke test verifies a million variables with a single edge.

---

## CUDA scaling and dense polish (v0.3)

Archived data: [`experiments/v0.3-cuda/`](../experiments/v0.3-cuda).

### Same solutions, same budget (width 1,024–8,192)

One RTX 4090 (driver 595.112.07), Linux, Python 3.12.15, PyTorch 2.16.0+cu132, and Triton 3.9.0. Compares v0.2.1 to the wider asynchronous v0.3.0 implementation on one fixed random integer dense `Q` per size: shared seed, 64 replicas, 2,000 proposals per replica, FP32 minimization, no polish. The harness asserts identical sorted solutions, energies, and total accepted moves before recording each pair, and checks winning energies in FP64.

Median warm wall milliseconds from GPU-resident `Q` through solver construction, transfers, preprocessing, search, scoring, and CPU winner retrieval (one warm-up per implementation and size; alternating order). Peak extra MiB measures PyTorch allocations above starting usage, excluding `Q`, pinned host buffers, driver, and allocator reserves.

| $N$ | v0.2.1 ms | v0.3 ms | Ratio of medians | Paired 95% bootstrap interval | Extra MiB (old → new) |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 2.041 | 1.939 | 1.05× | 1.05–1.06 | 13.86 → 13.86 |
| 1,536 | 234.907 | 1.784 | 131.71× | 130.98–132.89 | 20.50 → 19.24 |
| 2,048 | 235.646 | 1.953 | 120.66× | 120.15–121.05 | 32.00 → 26.62 |
| 4,096 | 236.174 | 2.901 | 81.42× | 81.25–81.64 | 128 → 76.13 |
| 8,192 | 239.606 | 7.609 | 31.49× | 31.39–31.56 | 512 → 271.14 |

30 solver seeds, 10,000 paired resamples. Intervals capture variation within this session only. These ratios measure removal of v0.2.1's eager PyTorch fallback above 1,024 variables (via 4-warp and 8-warp Triton kernels, in-place buffer scaling, `uint8` initial states, and non-blocking transfers from pinned CPU memory); no speed ranking against external solvers follows.

Archive notes: [`wide-pilot.jsonl`](../experiments/v0.3-cuda/wide-pilot.jsonl) tested wider kernels only; [`wide-final.jsonl`](../experiments/v0.3-cuda/wide-final.jsonl) was an intermediate synchronous run (39.6× median ratio at $N=2048$ with elevated preparation times on both sides); [`wide-async.jsonl`](../experiments/v0.3-cuda/wide-async.jsonl) is the table above. Session conditions varied, so differences between runs cannot be attributed solely to transfers.

### Paired dense polish quality trials

[`experiments/v0.3-cuda/quality.jsonl`](../experiments/v0.3-cuda/quality.jsonl) uses 30 matrices per family at $N = 1,536$, one solver seed per instance, one warm-up per family, and the same initial SA budget as above, followed by up to $N$ steepest improving single-bit flips per replica (`polish=True`).

| Family | Mean energy (plain → refined) | Median ms (plain → refined) | Optimal hits |
|---|---:|---:|---|
| Planted | −417,409.1 → −707,120.8 | 2.038 → 2.209 | 0/30 → 30/30 |
| Random dense | −24,513.7 → −35,945.5 | 1.884 → 2.252 | Unknown |

Both families improved on every trial. The planted objective is $\sum_{i<j} w_{ij} g_i g_j (x_i - x_j)^2$ with nonnegative weights and signs $g$ — an easy, unfrustrated family where $x = (1 + g)/2$ minimizes every edge separately. It does not establish a general quality multiplier; general local minima can remain suboptimal.

---

## Device latency, cooperative Metal, and dense Ocean (v0.2)

Archived data: [`experiments/v0.2-devices/`](../experiments/v0.2-devices).

### Host-to-host latency across devices

Warm median milliseconds with explicit device selection. CPU and MPS ran on an M4 Pro; CUDA ran on an RTX 4090 (driver 595.112.07, Triton 3.9.0); both used PyTorch 2.16.0. Because these are different machines, no hardware-normalized speedup is implied.

| FP32 objective | CPU C | Apple Metal | NVIDIA Triton |
|---|---:|---:|---:|
| Dense 16 | 0.2815 | 3.3881 | 0.5328 |
| Dense 256 | 0.5266 | 11.1827 | 0.6233 |
| FM 512 rank 8 | 0.5812 | 3.4458 | 0.6385 |
| 32 × FM 128 rank 8 | 11.9997 | 7.1893 | 5.6342 |

Ten seeds per fixed synthetic workload. All devices matched best energies and total accepted moves per seed, and every 16-variable run reached the exact minimum −36. These integer inputs do not guarantee parity on arbitrary floating-point coefficients.

### Cooperative Metal kernel

The single-thread Metal kernel was superseded for widths $K \le 4096$ by the cooperative threadgroup-per-replica kernel ([`torchising/coop.h`](../torchising/coop.h)). Measured on the same M4 Pro (PyTorch 2.16.0, explicit `device="mps"`, 64 replicas × 512 proposals, FP32): each value is the median of 16 seeds on one fixed integer problem, then the median of three paired before/after process runs (warm wall time through solver return including preprocessing and scoring).

| FP32 objective | Before ms | After ms | Ratio | Accepted moves / energy |
|---|---:|---:|---:|---|
| Dense 16 | 3.08 | 2.48 | noisy | identical |
| Dense 64 | 3.26 | 1.41 | 2.3× | identical |
| Dense 256 | 10.92 | 1.44 | 7.6× | identical |
| Dense 512 | 21.19 | 1.54 | 13.7× | identical |
| Dense 1024 | 46.00 | 1.87 | 24.6× | identical |
| FM 512 rank 8 | 2.30 | 1.76 | 1.3× | identical |
| FM 128 rank 64 | 5.83 | 3.17 | 1.8× | identical |
| 32 × FM 128 rank 8 | 7.64 | 6.00 | 1.3× | identical |
| 8 × dense 256 | 15.04 | 2.65 | 5.7× | identical |

Timings were collected on a running desktop and are not directly comparable to the historical host-to-host table above (`benchmarks.mps` includes host retrieval and verifies every batch winner, score, and move count outside the timed block). Explicit MPS on tiny host problems can still be slower than native CPU, which remains the automatic default on Macs for single host matrices up to 512 × 512, 64 replicas, and 2,048 steps.

### Classical Ocean dense comparison (M4 Pro)

FP64 minimization from the same dense NumPy matrix to a host winner (includes Ocean BQM construction and sample extraction, and TorchIsing tensor conversion and preprocessing; Ocean sampler reused, no model caching). Both used 64 reads × 512 proposals and geometric inverse temperatures 1 to 1,000. Ocean updates temperature per sweep; TorchIsing updates per proposal. Random streams and incumbent reporting differ. All winners were independently scored. No QPU.

Development instances 900–904 exposed a regression (`N=16` random TorchIsing took 0.3246 ms vs 0.2817 ms for sequential Ocean; `N=128` scored −843.91 vs −861.15). Adding `order="sequential"` was evaluated on held-out instances 1900–1904 without schedule tuning (5 instances per size × 30 seeds, 1 warm-up per method and instance):

| Held-out method | $N=16$ median ms | Exact hits | $N=128$ median ms | $N=128$ mean energy ↓ |
|---|---:|---:|---:|---:|
| Ocean sequential | 0.2968 | 150/150 | 2.7614 | −789.6600 |
| Ocean random | 0.4104 | 150/150 | 2.7906 | −771.5667 |
| TorchIsing sequential | 0.2495 | 150/150 | 0.4444 | −789.6933 |
| TorchIsing random | 0.3471 | 150/150 | 0.4596 | −772.8867 |

At $N=16$, median full-budget time ratio against sequential Ocean is 1.19× at observed exact quality. At $N=128$, sequential TorchIsing had a better mean on three instances, tied one, and lost one (on instance 1900, −709.00 vs −709.67 for Ocean). No statistical equivalence or time-to-target claim is made. These measurements preceded the final autocast guard.

---

## Low-rank FM pilot measurements (v0.1)

Archived data: [`experiments/v0.1-pilot/runs.jsonl`](../experiments/v0.1-pilot/runs.jsonl).

| $N$ | Batch | Backend | Median ms | Mean ms ± SD | 95% $t$ interval ms | Median extra MiB | Mean score | Exact hits |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | 1 | v0 | 63.949 | 64.047 ± 0.448 | 63.726–64.367 | 8.135 | 126.00 | 10 |
| 16 | 1 | torch | 63.989 | 63.917 ± 0.650 | 63.452–64.382 | 8.394 | 126.00 | 10 |
| 16 | 1 | triton | 0.544 | 0.538 ± 0.034 | 0.514–0.563 | 8.386 | 126.00 | 10 |
| 512 | 1 | v0 | 64.459 | 64.418 ± 0.975 | 63.720–65.115 | 10.375 | 32,665.00 | ? |
| 512 | 1 | torch | 63.550 | 63.433 ± 0.785 | 62.871–63.995 | 8.515 | 32,454.30 | ? |
| 512 | 1 | triton | 0.627 | 0.622 ± 0.035 | 0.598–0.647 | 8.507 | 32,454.30 | ? |
| 128 | 16 | v0 | 1028.028 | 1026.843 ± 8.264 | 1020.932–1032.754 | 8.312 | 4,930.71 | ? |
| 128 | 16 | torch | 71.416 | 71.319 ± 0.602 | 70.888–71.749 | 12.766 | 4,926.11 | ? |
| 128 | 16 | triton | 2.979 | 2.992 ± 0.057 | 2.951–3.032 | 12.694 | 4,926.11 | ? |

### Protocol and limitations

Warm GPU-resident FM input through host solution and score, including `v0` matrix construction, random generation, synchronization, and output transfers (model generation, batch stacking, CUDA startup, and one warm-up including JIT per shape excluded). Wall time, not kernel time. Run at `ab5adc9` on one RTX 4090 (49,140 MiB, driver 595.112.07), Python 3.12.15, PyTorch 2.16.0+cu132, Triton 3.9.0. Peak extra allocated PyTorch bytes exclude driver and reserved pools.

Each row uses 10 solver seeds on one fixed synthetic integer rank-8 FM or batch, FP32 maximize, 64 replicas × 512 proposals per problem. `v0` loops serially over batch items with `seed + item_index`, so streams overlap across batch trials; new backends share streams with each other, not `v0`. Every returned winner was checked by dense FP64 scoring. At $N=16$, all trials hit 126 (exhaustive) with median wall-time ratio `v0`/Triton ≈ 118× (full-budget latency, not first-hit time). At $N=512$ and in batch, Triton mean scores are lower than `v0`, optima are unknown, no equal-quality speedup is established, and batch peak allocation increased.
