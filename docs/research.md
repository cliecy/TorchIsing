# Research Notes and Roadmap

Consolidated research context, literature notes, competitor screening matrix, chronological lab log, open technical questions, and planned work. BibTeX entries live in [`docs/references.bib`](references.bib).

## Initial hypothesis

The dense baseline (`v0`) updates fields, reduces energy, and copies incumbents across all $N$ variables on every proposal. The initial research question was whether caching the FM projection $z = \sum_i x_i v_i$ and replaying the best accepted prefix removes all three $O(N)$ scans while controlling replica count, precision, and proposal budget. Screening remains incomplete, especially regarding production limits and independent benchmark replication.

## Literature notes

- [FMQA](https://qubo-plus.github.io/en/python/FMQA) establishes the factorization-machine surrogate workflow.
- Rendle's FM identity (`rendle2010` in [`references.bib`](references.bib)) already avoids forming pair interactions for scoring; [low-rank initialization](https://arxiv.org/abs/2410.12747) concerns surrogate construction. Neither establishes novelty for incremental moves.
- [Microcanonical SA](https://arxiv.org/abs/2506.16240) (`micro2025`) motivates measuring random-number generation overhead separately.
- Simulated Bifurcation (`goto2021`) integrates classical oscillator dynamics; Simulated Quantum Annealing (SQA) samples an extended classical model of a quantum system. Neither is quantum hardware.

## Competitor screening matrix

Costs are estimates for representative formulations, not vendor internals ($n$ variables, $m$ edges, $d$ flipped degree, $r$ replicas). Unknown limits require measurement; no external vendor scores are validated here.

| Source / access | Architecture and work / storage | Quality evidence and replication risk |
|---|---|---|
| [OpenJij](https://github.com/Jij-Inc/OpenJij) (Apache-2.0) | CPU SA, SQA. Cached sparse SA $O(d)$ per accepted flip, $O(n+m)$ per model. Trotter slices multiply state. | Sample distributions, fix sweeps and schedule. SQA adds tuning. |
| [Ocean samplers](https://github.com/dwavesystems/dwave-samplers) (Apache-2.0) | CPU classical BQM SA, sparse as above, independent reads. | Reproducible seeds, compare conversion and sweep cost. No QPU needed. |
| [SB](https://github.com/bqth29/simulated-bifurcation-algorithm) (check release license) | PyTorch agents, dense $O(rn^2)$ per integration step, $O(n^2+rn)$ memory. | GPU-friendly matrix products, heuristic, vary integration step and restarts. |
| [Toshiba SBM](https://www.global.toshiba/ww/company/digitalsolution/articles/tsoul/tech/t0502.html) (commercial) | Ballistic and discrete SB, parallel oscillator updates, dense cost as above if explicit. | Vendor speed/accuracy examples require matched target and hardware. |
| [Fixstars Amplify](https://amplify.fixstars.com/) (commercial AE) | GPU annealing service, internal costs and quota plan dependent. | Separate network, queue, and solver timing. |
| [Fujitsu Digital Annealer](https://www.fujitsu.com/global/documents/digitalannealer/services/da-introduction.pdf) (proprietary) | Parallel trial hardware, dense interactions, version-specific capacity. | Check coefficient scaling and decomposition before reproducing vendor cases. |
| [NVIDIA cuOpt](https://github.com/NVIDIA/cuopt) (Apache-2.0 core) | GPU optimization, verify version capabilities. MILP fallback adds $O(m)$ product variables and constraints. | Check integer bounds and conversion, potentially exponential search. |
| [MQLib](https://github.com/MQLib/MQLib) (check license) | C++ portfolio, graph heuristics, $O(m+n)$ adjacency, candidate scans may cost $O(n)$. | Public instance suite, time budgets, portfolio selection needs held-out tests. |
| [QUBOBrute](https://github.com/AlexanderNenninger/QUBOBrute) (check license) | GPU exhaustive search, $2^n$ states, tiled memory implementation dependent. | Small-$n$ optimum reference, verify coefficient precision. |
| [Gurobi](https://www.gurobi.com/resources/faq/minlp-faq-practical-mixed-integer-nonlinear-modeling) (commercial) | MIQP branch and bound, CPU threads, potentially exponential tree and memory. | Report primal and dual bounds at timeout. |
| [SCIP](https://scipopt.org/) (Apache-2.0 modern releases) | CPU constraint integer programming, similar tree risk. | Open exact comparator, log presolve and gap. |
| [Juniper](https://lanl-ansi.github.io/Juniper.jl/v0.1.0/) (MIT) | Julia NLP-based branching, potentially exponential nodes, relaxation solver dependent memory. | Local NLP solutions cannot certify general nonconvex optima. |
| [IsingForge](https://github.com/zeitge/isingforge-engine) (license pending verification) | Rust WebGPU heuristic, limits unverified. | Audit source and adapters before comparing. |

## Chronological research log

- **v0.1 (Pilot)**: Dense `v0` scans the variable axis per proposal. Switching to eager factors alone barely changed single-problem latency; kernel fusion plus reverse replay reduced wall time on the pilot. Launch overhead was identified as a primary factor pending profiling. GPU test discovery initially scanned the environment cache and failed; restricting discovery to `tests/` passed all five cases. See [pilot measurements](benchmarks.md#low-rank-fm-pilot-measurements-v01) for score regressions and memory tradeoffs.
- **v0.2 (Devices)**: Added a shared CPU and Metal loop, extended Triton to dense fields, and compared random with sequential scans. Initial auto-device tests exposed CPU vs accelerator tensor mismatches; tests now transfer scores explicitly and pin the exhaustive oracle to CPU. See [device measurements](benchmarks.md#device-latency-cooperative-metal-and-dense-ocean-v02).
- **v0.3 (Wide CUDA & polish)**: Removed the 1,024-width CUDA fallback cliff through width 8,192 and added optional steepest-descent polish. Fixed a Triton compilation failure by replacing a loop `break` with an active predicate. See [CUDA scaling and polish](benchmarks.md#cuda-scaling-and-dense-polish-v03).
- **v0.4 (Sparse & public validation)**: The initial 20-sweep sparse CPU baseline passed 47 of 140 held-out cases against Ocean and OpenJij. Joint flips and shuffled visits improved development results. A three-sweep unit test revealed that thermal moves could undo a pair escape, so the last two pair-mode sweeps now quench. The exploratory hybrid solved two previous misses (G49 via parity, bqp250-7 via tabu), but fresh seeds and stronger external settings exposed 35 losses across 296 cases. Retain these cases as regressions; test future claims on independent inputs, prepared-model timings, and target-based protocols. See [public comparisons](benchmarks.md#public-and-out-of-sample-sparse-comparisons-v04).

## Open questions and roadmap

### Open technical questions

- Search for prior factor-cache and accepted-prefix replay implementations.
- Compare reverse-replay history memory against tiled checkpoints.
- Measure FP32 numerical drift on long trajectories against FP64.
- Characterize crossover points against sparse colored sweeps and Simulated Bifurcation.
- Verify licenses before importing any third-party code.

### Research queue

1. Match proposal streams against `v0`, profile RNG and launch costs, bound history memory with checkpoints, and measure cold start and time-to-target crossing distributions.
2. Compare Ocean, OpenJij, SB, and exact solvers with separate tuning and test sets across G-set, OR-Library, Biq Mac, MQLib, SK, EA, planted, and real FM workloads. Publish failures, optimality gaps, confidence intervals, and equal-time results.
3. Test sparse-plus-factor models, replica exchange, population methods, tabu search, large neighborhoods, and warm starts. Validate long FP32 trajectories against FP64 and explore native CPU and multi-GPU scaling before million-variable claims.
4. Evaluate ML inference integration against total application latency and licensing requirements (no commercial readiness claim).
