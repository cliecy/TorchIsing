# Screening matrix
Costs are estimates for representative formulations, not vendor internals. n variables, m edges, d flipped degree, r replicas. Unknown limits require measurement. No external scores validated.

|Source / access|Architecture and work / storage|Quality evidence and replication risk|
|---|---|---|
|[OpenJij](https://github.com/Jij-Inc/OpenJij) Apache-2.0|CPU SA, SQA. Cached sparse SA O(d) per accepted flip, O(n+m) per model. Trotter slices multiply state.|Sample distributions, fix sweeps and schedule. SQA adds tuning.|
|[Ocean samplers](https://github.com/dwavesystems/dwave-samplers) Apache-2.0|CPU classical BQM SA, sparse as above, independent reads|Reproducible seeds, compare conversion and sweep cost. No QPU needed.|
|[SB](https://github.com/bqth29/simulated-bifurcation-algorithm) check release license|PyTorch agents, dense O(rn²) per integration step, O(n²+rn) memory|GPU-friendly matrix products, heuristic, vary integration step and restarts.|
|[Toshiba](https://www.global.toshiba/ww/company/digitalsolution/articles/tsoul/tech/t0502.html) commercial|Ballistic and discrete SB, parallel oscillator updates, dense cost as above if explicit|Vendor speed/accuracy examples require matched target and hardware.|
|[Fixstars](https://amplify.fixstars.com/) commercial AE|GPU annealing service, internal costs and quota plan dependent|Separate network, queue and solver timing.|
|[Fujitsu](https://www.fujitsu.com/global/documents/digitalannealer/services/da-introduction.pdf) proprietary|Parallel trial hardware, dense interactions, version-specific capacity|Check coefficient scaling and decomposition before reproducing vendor cases.|
|[cuOpt](https://github.com/NVIDIA/cuopt) Apache-2.0 core|GPU optimization, verify version capabilities. MILP fallback adds O(m) product variables and constraints|Check integer bounds and conversion, potentially exponential search.|
|[MQLib](https://github.com/MQLib/MQLib) check license|C++ portfolio, graph heuristics, O(m+n) adjacency, candidate scans may cost O(n)|Public instance suite, time budgets, portfolio selection needs held-out tests.|
|[QUBOBrute](https://github.com/AlexanderNenninger/QUBOBrute) check license|GPU exhaustive search, 2^n states, tiled memory implementation dependent|Small-n optimum reference, verify coefficient precision.|
|[Gurobi](https://www.gurobi.com/resources/faq/minlp-faq-practical-mixed-integer-nonlinear-modeling) commercial|MIQP branch and bound, CPU threads, potentially exponential tree and memory|Report primal and dual bounds at timeout.|
|[SCIP](https://scipopt.org/) Apache-2.0 modern releases|CPU constraint integer programming, similar tree risk|Open exact comparator, log presolve and gap.|
|[Juniper](https://lanl-ansi.github.io/Juniper.jl/v0.1.0/) MIT|Julia NLP-based branching, potentially exponential nodes, relaxation solver dependent memory|Local NLP solutions cannot certify general nonconvex optima.|
|[IsingForge](https://github.com/zeitge/isingforge-engine) license pending verification|Rust WebGPU heuristic, limits unverified|Audit source and adapters before comparing.|
