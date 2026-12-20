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
