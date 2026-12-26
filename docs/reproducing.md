# Reproducing Benchmarks and Audits

All scripts live in [`benchmarks/`](../benchmarks) and read/write from the repository root. Archived records are stored under [`experiments/`](../experiments). Keep Python assertions enabled when running audits, and use a clean directory (or move old local `*.jsonl` files aside) whenever code, hardware, or settings change.

## Benchmark scripts overview

| Suite | Scripts | Archived data |
|---|---|---|
| Equal-time comparison | `budget`, `budget_report`, `unseen`, `public_data` | `experiments/equal-time/` |
| Sparse model reuse | `sparse_model` | none, table in `docs/benchmarks.md` |
| FP32 precision & scale | `precision`, `precision_report` | `experiments/precision/` |
| v0.4 public & validation | `public_data`, `public`, `unseen`, `public_gpu`, `large_graph`, `public_report`, `validation`, `explorer` | `experiments/validation/`, `experiments/public/`, `experiments/public-pilot/` |
| v0.3 CUDA scaling & polish | `profile_cuda`, `transfers`, `wide`, `wide_report`, `quality`, `audit_v03` | `experiments/v0.3-cuda/` |
| v0.2 devices, Metal & Ocean | `devices`, `mps`, `ocean`, `report`, `check` | `experiments/v0.2-devices/` |
| v0.1 low-rank FM pilot | `v0`, `run`, `summary` | `experiments/v0.1-pilot/` |

---

## Equal-time comparison

Rebuild every table from the archived records. This decodes each candidate's bits and rescores it against the original objective, checks that successes, timeouts and errors add up to the planned runs, and takes about a minute:

```sh
python -m pip install -e ".[test]" openjij==0.13.0 jij-cimod==1.7.5 dimod==0.12.24 dwave-samplers==1.9.0
python -m benchmarks.public_data
python -m benchmarks.budget manifest       # regenerates the frozen panel, no diff expected
python -m benchmarks.budget_report frozen experiments/equal-time/frozen-reference.jsonl.gz experiments/equal-time/frozen.jsonl.gz
python -m benchmarks.budget_report historical experiments/equal-time/historical.jsonl.gz
git diff --exit-code experiments/equal-time
```

`experiments/equal-time/protocol.json` holds budgets, seeds, selected settings, package versions and source hashes. Its SHA-256 seeds the frozen panel, so editing the file changes the instances. New `frozen` runs also refuse to start unless the solver sources match those hashes, so check out `eb7d73f` first. Rebuilding tables works on any later commit. To run the same comparison on another Linux machine, pass physical core numbers to `--cpus` and leave the machine otherwise idle:

```sh
export OMP_NUM_THREADS=1
python -m benchmarks.budget frozen --arms reference --seeds 901 903 --cpus 1 2 3 4 --out frozen-reference.jsonl
python -m benchmarks.budget frozen --arms default tuned --seeds 201 210 --cpus 1 2 3 4 --out frozen.jsonl
python -m benchmarks.budget historical --arms default tuned --seeds 201 210 --cpus 1 2 3 4 --out historical.jsonl
```

Interrupted runs resume from the output file. A new comparison needs its own protocol: run `python -m benchmarks.budget calibrate`, set budgets, tune with `python -m benchmarks.budget dev --arms tune --seeds 1 2 --out dev.jsonl`, select with `python -m benchmarks.budget_report select dev.jsonl`, pin sources with `python -m benchmarks.budget freeze` and commit before generating any evaluation instance. The archived tuning log is `dev.jsonl.gz`, and `calibration.jsonl` holds the call times behind the budgets.

## Sparse model reuse

```sh
OMP_NUM_THREADS=1 taskset -c 2 python -m benchmarks.sparse_model bqp250-1 G1 G58 bqp2500-1
```

This needs the instances from `python -m benchmarks.public_data` and takes a few seconds. Drop `taskset` outside Linux.

## FP32 precision and objective scale

Audit the archive and print every table, including the command for the worst case:

```sh
python -m benchmarks.precision_report
```

Repeat the measurements. `trace` compiles `benchmarks/precision.c` and stops if its FP32 trajectory differs from the shipped kernel in accepted moves or returned bits:

```sh
python -m benchmarks.precision trace --workers 7 --out trace.jsonl
python -m benchmarks.precision free --workers 7 --out free.jsonl
python -m benchmarks.precision scale --steps 20000 --workers 7 --out scale.jsonl
python -m benchmarks.precision sparse --workers 3 --out sparse.jsonl
python -m benchmarks.precision device --device mps --out device-mps.jsonl     # Apple
python -m benchmarks.precision device --device cuda --out device-cuda.jsonl   # NVIDIA
```

Add `--one KIND N K VALUES --steps S --seeds SEED` to run a single case.

---

## Public and out-of-sample suite (v0.4)

Requires a C compiler and Python development headers so `torchising._native` is built. The published v0.4.0 runs used Python 3.14.11 on an Apple M4 Pro and Python 3.12.15 on Linux. Upstream benchmark files belong to their original publishers and are downloaded separately into `.data/`.

### Audit checked-in archives

```sh
python -m pip install -e . pytest torch==2.16.0 numpy==2.5.5 openjij==0.13.0 jij-cimod==1.7.5 dimod==0.12.24 dwave-samplers==1.9.0
python -m pytest -q tests
python -m benchmarks.public_data
python -m benchmarks.public_report
python -m benchmarks.validation
python -m benchmarks.explorer
```

The last three commands audit the archived trial records, regenerate the CSV summaries, and rebuild `experiments/validation/explorer.html`. File digests are computed on uncompressed bytes. Investigate any missing download, changed upstream file, missing trial, score mismatch, or recorded failure before interpreting results.

### Run fresh and unseen validation trials

Run the first command on macOS (public panel) and the second on Linux (new/unseen panel). These scripts append to `public-*.jsonl` at the repository root, skip completed keys on reruns, and record exceptions. Do not resume from a partial line after a crash. Collect all six output files in one working directory for the final audit.

```sh
OMP_NUM_THREADS=1 python -m benchmarks.public fresh ocean jij hybrid
OMP_NUM_THREADS=1 python -m benchmarks.public unseen ocean jij hybrid
```

In a **separate checkout**, run `python -m benchmarks.validation --archive` to replace that checkout's validation archive with your new trials, then `python -m benchmarks.explorer` to inspect them. Without `--archive`, `benchmarks.validation` audits the checked-in data.

### Earlier development and GPU protocols

Historical M4 Pro development groups (retaining exploratory modes):

```sh
export OMP_NUM_THREADS=1
python -m benchmarks.public dev ocean jij
python -m benchmarks.public test ocean jij
python -m benchmarks.public dev base ti
python -m benchmarks.public dev shuffle long plus
python -m benchmarks.public test ocean80 jij80 plus base shuffle
python -m benchmarks.public dev extended
python -m benchmarks.public test extended
python -m benchmarks.public dev hybrid
python -m benchmarks.public test hybrid
python -m benchmarks.large_graph mps
```

Linux GPU trials (run on an idle RTX 4090, driver 595.112.07, Triton 3.9.0, CUDA 13.2):

```sh
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.public_gpu
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.large_graph cuda
```

To pack local `public-*.jsonl` development logs into `experiments/public/` (excluding `fresh` and `unseen`), run `python -m benchmarks.public_report --archive` in a separate checkout. Method codes in `experiments/public/comparison.csv`: `base` (single flips), `ti` (cyclic + pair moves), `shuffle` (20 shuffled sweeps), `long` (48), `plus` (80), `extended` (160), and `hybrid` (160 + parity check + small-instance tabu). Positive deltas and ratios above 1 favor TorchIsing.

---

## CUDA wide kernels and dense polish (v0.3)

Run from a clean checkout on an idle CUDA machine. The `git archive` command extracts only the v0.2.1 Python solver into `baseline021/` for paired GPU comparison:

```sh
git fetch origin tag v0.2.1
mkdir baseline021
git archive v0.2.1 torchising | tar xf - -C baseline021 --strip-components=1
export CUDA_VISIBLE_DEVICES=0
python -m benchmarks.profile_cuda
python -m benchmarks.transfers
python -m benchmarks.wide
python -m benchmarks.quality
python -m benchmarks.wide_report experiments/v0.3-cuda/wide-async.jsonl
python -m benchmarks.audit_v03
```

`benchmarks.audit_v03` summarizes `experiments/v0.3-cuda/` by default (pass a directory path as the first argument to audit local `.jsonl` files instead).

---

## Device latency, cooperative Metal, and dense Ocean (v0.2)

From a fresh checkout with the optional C extension built:

```sh
python -m pip install -e . numpy dwave-samplers==1.9.0 dimod==0.12.24
python -m benchmarks.devices cpu mps
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.devices cuda
python -m benchmarks.mps
python -m benchmarks.ocean
python -m benchmarks.ocean --holdout
python -m benchmarks.report
python -m benchmarks.check
```

- `benchmarks.devices` appends `devices-<device>.jsonl` in the current directory.
- `benchmarks.report` prints descriptive statistics (group, count, median ms, mean ms, SD ms, mean score, exact hits) from `experiments/v0.2-devices/` by default, or pass `.` to summarize local runs.
- `benchmarks.check` audits device parity across 40 paired cases and checks Ocean holdout regressions from `experiments/v0.2-devices/` by default (or pass a directory path). `REVIEW` flags slower median time or worse mean energy relative to sequential Ocean without statistical significance testing.

---

## Low-rank FM pilot (v0.1)

On idle Linux CUDA hardware:

```sh
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.run
python -m benchmarks.summary
```

Keep local `runs.jsonl` to resume the same configuration. `benchmarks.summary` reads `experiments/v0.1-pilot/runs.jsonl` by default (pass `runs.jsonl` as an argument to format a local run). Avoid mixing results across versions.
