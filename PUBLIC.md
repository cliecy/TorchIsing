# Public and out-of-sample solver comparisons

[Interactive results](https://github.com/cliecy/TorchIsing/releases/download/v0.4.0/explorer.html) · [Per-instance CSV](experiments/validation/scorecard.csv) · [Validation trials](experiments/validation) · [Development trials](experiments/public)

## Reading the results

Each instance gets one vote. A pass means lower median end-to-end CPU time and an equal or higher mean maximization score against **each** comparator. Strict wins require higher mean scores against both. Equal scores are ties even when faster. We flag any lower mean or slower median for review. No case is dropped for unfavorable results. Time ratios divide each competitor’s median by TorchIsing’s median, then take the median across cases.

**TorchIsing had lower median time on all 296 cases. On 35 it scored below the stronger competing mean.** Of the other 261, it strictly beat both scores on 124 and tied the stronger score on 137.

| Fresh seeds | Instances | Strict wins | Score ties | Review | Ocean / TI median ratio | OpenJij / TI median ratio |
|---|---:|---:|---:|---:|---:|---:|
| Public, M4 Pro | 176 | 91 | 59 | 26 | 2.84× | 5.07× |
| New, Core Ultra 9 | 120 | 33 | 78 | 9 | 2.55× | 5.40× |

On the public panel TorchIsing had 123 higher, 53 equal and zero lower mean scores against Ocean. It had 96 higher, 54 equal and 26 lower against OpenJij. On the new panel those counts were 43/72/5 against Ocean and 37/75/8 against OpenJij. No quality filter was applied to timing ratios. **These ratios do not establish equal-quality speedups.**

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

The most frequent losses were on G-set. Sparse graph search and lattice-specific moves merit further testing. The hybrid solver certified two public instances using parity. A tie with another heuristic does not otherwise prove optimality.

The first panel uses new seeds on known problems. The second panel was generated after freezing solver code at 73a7c97. The panels use different hardware. Neither establishes a world ranking, provable general optimality, or advantage at a fixed target. Ten solver seeds per case quantify algorithmic variation on that input. The CSV includes SD and unadjusted 95% Student t intervals for means. These descriptive comparisons have no significance threshold or multiplicity correction. Small observed leads can reverse on another run.

## Inputs and protocol

* Apple M4 Pro, macOS 27.2.1, Python 3.14.11. All 71 [Stanford G-set files](https://web.stanford.edu/~yyye/yyye/Gset/) and all 105 [OR-Library UBQPs](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/bqpinfo.html) including 45 GKA cases. Score cuts from the original signed edge weights. Evaluate symmetric OR-Library inputs with both off-diagonal entries. The largest graph has 20,000 vertices and 40,000 edges.
* Core Ultra 9 285K, Linux x86-64, Python 3.12.15. Four independent instances for each of five sizes per family. Dense and sparse random QUBO, fully connected ±1 SK, periodic square-lattice ±1 Edwards–Anderson, integer rank-eight FM, and random positive weighted Max-Cut. Sizes are 32, 64, 128, 256 and 512, or 36, 64, 144, 256 and 576 for square lattices. FM interactions are pre-expanded for identical input to all samplers. This panel evaluates the sparse CPU API.
* Both machines used PyTorch 2.16.0, NumPy 2.5.5, dwave-samplers 1.9.0, dimod 0.12.24, OpenJij 0.13.0, jij-cimod 1.7.5 and OMP_NUM_THREADS=1. The comparators are the classical Ocean SimulatedAnnealingSampler and OpenJij SASampler. No quantum hardware or paid services. CPU solvers use double-precision coefficients.
* Fresh comparisons alternate execution order across seeds 101–110, eight reads and 160 requested sweeps per run. The timer starts at canonical CPU edge arrays, includes construction of each solver's model, sampling and host winner extraction. Data download, parsing, imports, sampler object creation and independent score checks are excluded. Reusing a compiled model, alternate sampler settings or comparing only kernels could change the ranking. No core pinning or isolation from other system activity.
* Each sampler uses its own initialization, random stream and temperature schedule. TorchIsing also evaluates three edge passes per replica and runs a short tabu phase for small inputs, or exits early with a parity certificate. Equal nominal sweeps do **not** imply equal search work. The raw log includes actual pair trials, tabu moves and early certificates. OpenJij and Ocean use default schedules. TorchIsing received development tuning, so the findings concern these configurations only.
* Every file contains the source hash, seed, score, milliseconds and packed assignment. The audit checks each assignment against the original objective. Decode with `np.unpackbits(np.frombuffer(bytes.fromhex(row["bits"]), np.uint8))[:row["n"]]`. Compressed logs include all timed validation trials. Timings are machine dependent.

## Sparse search

For a binary objective bᵀx + Σᵢ<ⱼ vᵢⱼxᵢxⱼ, cache hᵢ = bᵢ + Σⱼ vᵢⱼxⱼ. A flip changes the score by dᵢhᵢ with dᵢ = 1 − 2xᵢ. Update only adjacent fields after accepting. The joint change for an adjacent pair adds dᵢdⱼvᵢⱼ to the two individual changes. This is why the API rejects repeated undirected edges in pair modes. CSR construction and storage take O(n+m) time and space after input checks. Duplicate validation can cost O(m log m). One sweep takes O(n+m) worst case. Incumbents are saved at sweep boundaries.

The hybrid solver tries a sufficient optimality certificate before annealing. When 2bᵢ + Σⱼ vᵢⱼ = 0 everywhere, substituting x=(1+s)/2 leaves only signed spin pairs and a constant. A graph traversal assigns spin parities to satisfy every pair preference. Success attains the sum of pairwise upper bounds after sign adjustment. Only bounded integer coefficients are eligible. Otherwise the solver shuffles a permutation per replica, cools linearly relative to interaction RMS, tests profitable adjacent pairs late in the run and rescans each final assignment. For 4–512 variables it intensifies the best replica with up to n tabu flips and O(n²) candidate scans. A tabu move can return early if it improves the incumbent. The certificate, tabu search, coloring and paired moves use established ideas. No claim of algorithmic novelty.

The colored mode greedily partitions nonadjacent vertices. They can flip simultaneously since no interaction connects two vertices in the group. Padded neighbors cost O(n times maximum degree), stored noise costs O(replicas × sweeps × n). GPU peak storage and quality depend on this representation.

## Development results

Before fresh validation, every fifth case by zero-based loader order was used for development (36). The remaining 140 were initially held out. Eight reads and seeds 1–10. The numerator below counts faster with no lower mean than both. The first two configurations and the primary 80-sweep configuration were frozen before examining their held-out scores. Subsequent changes used the observed misses.

| Method | Requested sweeps TI / others | Cases passing |
|---|---:|---:|
| Single-bit cyclic scan | 20 / 20 | 47 / 140 |
| Shuffled scan and pair moves | 20 / 20 | 127 / 140 |
| Shuffled scan and pair moves | 80 / 80 | 121 / 140 |
| Longer shuffle run | 160 / 80 | 138 / 140 |
| Hybrid after inspecting G49 and bqp250-7 | 160 / 80 | 140 / 140 |

The last two rows are exploratory. They use more sweeps and the original test cases informed the design. G49 exposed a parity-consistent cut. bqp250-7 motivated the short tabu phase. Extra development configurations included cyclic pair moves and 48-sweep shuffling. Some comparisons ran in separate sessions, including the post-hoc hybrid. Only the fresh protocol rotates all three final methods together. A preliminary [loader pilot](experiments/pilot) stopped before a large file finished downloading and used slower per-bit extraction. Those 500 partial trial records are excluded from tables. The final downloader uses the compressed releases for the three largest files.

## Separate accelerator checks

On an RTX 4090, 170 public problems fit the existing fused width limit. With 64 replicas and 2,000 proposals, optional refinement strictly improved 1,118 of 1,700 paired scores and worsened none. The six larger graphs (G66, G67, G70, G72, G77, G81) used the independent-set backend. All 60 paired MPS and CUDA scores matched. Both experiments included one warm-up per case. These checks do not compare GPU speed against the CPU competitors. A separate sparse allocation test uses a million variables and a single edge, which is only a memory smoke test.

[Reproduction commands](benchmarks/PUBLIC.md)
