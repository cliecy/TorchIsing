# Changelog

## Unreleased

- **Compatibility**: `solve_sparse(mode="single")` now rejects repeated undirected edges like every other mode. It previously summed them. [Merge repeats first](docs/algorithms.md#repeated-edges) to keep old results.
- Added `SparseModel`, which validates and prepares a sparse problem once for many `solve` calls. Results are identical to `solve_sparse`. See [reusing a sparse model](docs/algorithms.md#reusing-a-sparse-model).
- `auto` now reports `solver_metadata["fallback_reason"]` and warns when a missing extension, Triton or Metal compiler causes eager PyTorch to run.
- Documented what `best_energy`, `parity_certificate`, `polish_moves` and `colored` FP32 scores mean, with regression tests.
- Published an [equal-time comparison](docs/benchmarks.md#equal-time-comparison) with tuned competitors, time to target and a panel generated after the protocol was frozen. The lead narrows with time, and OpenJij stays ahead on some G-set graphs.
- Published an [FP32 audit](docs/benchmarks.md#fp32-precision-and-objective-scale) against FP64 on CPU, Metal and CUDA.
- CPU continuous integration with a per-backend count of executed and skipped tests.
- Reorganized repository documentation under [`docs/`](docs/) and grouped archived benchmark data under [`experiments/`](experiments/).
- Cooperative threadgroup-per-replica Metal kernel in [`torchising/coop.h`](torchising/coop.h) for dense and low-rank runs up to width 4096, preserving accepted moves and energies. See [device benchmarks](docs/benchmarks.md#cooperative-metal-kernel).

## 0.4.0

- Added `solve_sparse` with native CPU CSR annealing, adjacent pair moves, a signed parity optimality check, and small-instance tabu refinement.
- Added bounded-degree GPU (`cuda`/`mps`) independent-set `colored` sparse solver.
- Published 296-case public and out-of-sample comparisons against Ocean and OpenJij. See [public benchmarks](docs/benchmarks.md#public-and-out-of-sample-sparse-comparisons-v04).

## 0.3.0

- Extended fused CUDA Triton kernels through width 8192 with asynchronous pinned transfers.
- Added one-call model helpers and optional dense steepest-descent polish (`polish=True`). See [CUDA scaling and polish](docs/benchmarks.md#cuda-scaling-and-dense-polish-v03).

## 0.2.1

- Added NumPy dependency for array interoperability and warning-free clean PyTorch startup.

## 0.2.0

- Automatic device and backend selection, native FP32/FP64 CPU, Metal, dense Triton, sequential proposals, one-call `solve`, and dense Ocean comparison. Default device changed from CPU to `auto`. See [device benchmarks](docs/benchmarks.md#device-latency-cooperative-metal-and-dense-ocean-v02).

## 0.1.0

- Initial experimental release with classical dense and FM annealing, Triton reverse replay, `v0` baseline, and pilot measurements. See [pilot benchmarks](docs/benchmarks.md#low-rank-fm-pilot-measurements-v01).
