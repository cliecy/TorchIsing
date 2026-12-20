# v0.2 measurements

## Host-to-host latency

Warm median milliseconds. Each column uses a separate explicit device. CPU and MPS share an M4 Pro. CUDA ran on an RTX 4090, driver 595.112.07, Triton 3.9.0. Both systems use PyTorch 2.16.0. These are different machines. No hardware-normalized speedup is implied.

| FP32 objective | CPU C | Apple Metal | NVIDIA Triton |
|---|---:|---:|---:|
| Dense 16 | 0.2815 | 3.3881 | 0.5328 |
| Dense 256 | 0.5266 | 11.1827 | 0.6233 |
| FM 512 rank 8 | 0.5812 | 3.4458 | 0.6385 |
| 32 × FM 128 rank 8 | 11.9997 | 7.1893 | 5.6342 |

Ten seeds per fixed synthetic workload. All devices matched best energies and total accepted moves per seed. Every 16-variable run reached the exact minimum −36. These integer inputs do not establish parity on arbitrary floating-point coefficients. MPS single-problem latency remains a bottleneck.

## Cooperative Metal kernel

Superseded for most dense and low-rank shapes by a threadgroup-per-replica Metal kernel (`torchising/coop.h`). Replica `z` lives in threadgroup memory, the acceptance decision is made by lane zero, and accepted updates are split across the group. Low-rank dot products keep the reference summation order. Measured on the same M4 Pro with PyTorch 2.16.0, explicit `device="mps"`, 64 replicas × 512 proposals, FP32. Each value is the median of 16 solver seeds on one fixed integer problem, then the median of three paired before/after process runs; warm wall time through solver return, including preprocessing and scoring.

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

The historical script timed solver construction and the solve call, excluding host retrieval of the winner. It printed quality and acceptance statistics only for the last seed. The updated `benchmarks.mps` alternates both kernels, includes host retrieval, and checks all batch winners, scores and accepted-move totals for each seed outside the timed block. Its timings are not directly comparable to the historical table. `benchmarks.devices` validates scores after timing. Timings are noisy on a running desktop, so the before/after pairs were run back to back in separate processes. This is a development measurement on one machine and establishes no statistical significance or broader hardware claim. Explicit MPS on tiny host problems can still be slower than the native CPU path, which remains the automatic default for small host matrices.

```sh
python -m benchmarks.mps
python -m benchmarks.devices mps
python -m benchmarks.report .
```

`benchmarks.devices` appends a JSONL file in the current directory; `benchmarks.report` with no argument reads the archived `experiments/` results.

## Classical Ocean comparison on M4 Pro

FP64 minimization from the same dense NumPy matrix to a host winner. Includes Ocean BQM construction and sample extraction, and TorchIsing tensor conversion and preprocessing. Ocean sampler reused. No model caching. Both use 64 reads × 512 proposals, geometric inverse temperatures 1 to 1000. Ocean updates temperature per sweep, TorchIsing per proposal. Random streams and incumbent reporting differ. All winners independently scored. No QPU.

Development instances 900–904 exposed a regression. At N=16 random TorchIsing took 0.3246 ms versus 0.2817 ms for sequential Ocean. At N=128 it scored −843.91 versus −861.15. We added one cyclic-order option and evaluated on new instances 1900–1904 without schedule tuning.

| Held-out method | N=16 median ms | Exact hits | N=128 median ms | N=128 mean energy ↓ |
|---|---:|---:|---:|---:|
| Ocean sequential | 0.2968 | 150/150 | 2.7614 | −789.6600 |
| Ocean random | 0.4104 | 150/150 | 2.7906 | −771.5667 |
| TorchIsing sequential | 0.2495 | 150/150 | 0.4444 | −789.6933 |
| TorchIsing random | 0.3471 | 150/150 | 0.4596 | −772.8867 |

Five instances per size × 30 solver seeds. One warm-up per method and instance. The 16-variable comparison establishes a 1.19× ratio of median full-budget times at observed exact quality against sequential Ocean. At 128 variables, TorchIsing sequential had a better mean on three instances, tied one and lost one. No known optimum, statistical equivalence or time-to-target claim. Repeated seeds are not independent problem instances.

## Reproduction

From a fresh checkout with the optional C extension built, run the applicable commands on idle hardware. The scripts append to local JSONL files and resume by trial key. Move old files aside before changing hardware or code. Archived data live under experiments/. The report prints group, count, median ms, mean ms, sample SD ms, mean score and exact hits.

```sh
python -m pip install -e . numpy dwave-samplers==1.9.0 dimod==0.12.24
python -m benchmarks.devices cpu mps
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.devices cuda
python -m benchmarks.ocean
python -m benchmarks.ocean --holdout
python -m benchmarks.report
```

## Regression audit

Run `python -m benchmarks.check` for the archive or append a directory containing new device and holdout JSONL files. REVIEW flags slower median times or worse mean energy relative to sequential Ocean, without statistical significance testing. On instance 1900, sequential TorchIsing averaged −709.00 against −709.67 for Ocean. Do not interpret a pooled mean as a win on every instance.

These are development measurements before the final autocast guard. Cross-framework peak memory, energy consumption, cold starts, public graph suites and installation effort have no comparative score yet. Product-wide leadership remains unverified.
