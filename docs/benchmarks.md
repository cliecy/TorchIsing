# Benchmarks and Measurements

All archived benchmark datasets live under [`experiments/`](../experiments). Step-by-step commands to audit or reproduce every table below are in [`docs/reproducing.md`](reproducing.md).

## Contents

- [Public and out-of-sample sparse comparisons (v0.4)](#public-and-out-of-sample-sparse-comparisons-v04)
- [CUDA scaling and dense polish (v0.3)](#cuda-scaling-and-dense-polish-v03)
- [Device latency, cooperative Metal, and dense Ocean (v0.2)](#device-latency-cooperative-metal-and-dense-ocean-v02)
- [Low-rank FM pilot measurements (v0.1)](#low-rank-fm-pilot-measurements-v01)

---

## Public and out-of-sample sparse comparisons (v0.4)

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
